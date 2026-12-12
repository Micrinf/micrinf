//! The chat front ends (TUI, one-shot `-p`) and how they get a model: attached to the resident server
//! (started in the background when none runs) or in-process.
use std::io::{IsTerminal, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;

use crate::chat::session::{done_line, AttachInfo, Session, SessionConfig, SessionEvent, EFFORTS};
use crate::tui::{self, App, LogBuffer, TuiOptions};
use micrinf_server::brand;
use micrinf_server::client::RemoteEngine;
use micrinf_server::daemon;
use micrinf_server::model::{self, ModelPaths};
use micrinf_server::template::ChatTemplate;
use micrinf_server::tokenizer::Tok;

#[derive(Args, Debug, Clone)]
pub struct ChatArgs {
    /// One-shot: answer this prompt on stdout and exit (`-` reads it from stdin). Uses the running server if there
    /// is one, else loads the model in-process
    #[arg(short = 'p', long = "prompt")]
    pub prompt: Option<String>,
    /// Where the model runs: auto (the resident server; started in the background if none runs), metal (in this
    /// process, no server), fake (in this process, canned replies)
    #[arg(long, default_value = "auto")]
    pub engine: String,
    /// Same as --engine fake
    #[arg(long)]
    pub fake: bool,
    /// Attach to the server at this URL (e.g. http://127.0.0.1:8484) instead of the one in the state file
    #[cfg_attr(not(target_os = "macos"), doc = " (Linux: default $MICRINF_SERVER)")]
    #[arg(long)]
    pub server: Option<String>,
    /// --engine auto: fail instead of starting a server when none runs
    #[arg(long)]
    pub no_autostart: bool,
    /// Address of a server started in the background
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    #[arg(long, default_value_t = brand::DEFAULT_PORT)]
    pub port: u16,
    /// Extra `serve` option for a server started in the background (repeatable, e.g. --serve-arg=--slots=8)
    #[arg(long = "serve-arg", allow_hyphen_values = true)]
    pub serve_args: Vec<String>,
    /// State directory of the background server; default $MICRINF_STATE_DIR or ~/.micrinf
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Model directory (laid out like the Hugging Face download); default $MICRINF_MODEL or
    #[cfg_attr(target_os = "macos", doc = " ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac")]
    #[cfg_attr(not(target_os = "macos"), doc = " ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Cuda")]
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// MTP speculative decoding of an in-process engine or of a server started here: draft tokens per cycle (0 = off)
    #[arg(long, default_value_t = micrinf_engine::engine::DEFAULT_MTP)]
    pub mtp: usize,
    /// Start even if the hardware / OS / model checks fail
    #[arg(long)]
    pub skip_checks: bool,
    /// Reasoning effort: xhigh | high | low | off (off: faster; high for hard questions)
    #[arg(long, default_value = "off")]
    pub effort: String,
    /// Sampling temperature, 0 = greedy [default: by effort: thinking 0.6, off 0.7]
    #[arg(long, alias = "temperature")]
    pub temp: Option<f32>,
    /// [default: by effort: thinking 0.95, off 0.8]
    #[arg(long)]
    pub top_p: Option<f32>,
    /// 0 = off [default: 20]
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Presence penalty, 0..2 [default: 0 for every effort]
    #[arg(long, value_parser = micrinf_server::serve::parse_presence)]
    pub presence_penalty: Option<f32>,
    /// Script-switch penalty, 0..10 (0 = off): against English words inserted into Korean text
    #[arg(long, default_value_t = micrinf_server::sampling::SCRIPT_PENALTY, value_parser = micrinf_server::serve::parse_script)]
    pub script_penalty: f32,
    #[command(flatten)]
    pub repeat: micrinf_server::serve::RepeatArgs,
    /// System prompt
    #[arg(long)]
    pub system: Option<String>,
    /// Max new tokens per reply
    #[arg(long, default_value_t = 32768)]
    pub max_tokens: u32,
    /// KV capacity in tokens of an in-process engine or of a server started here (attached: the server's)
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " (Linux: 0 = by the GPU's memory, smaller on small GPUs, 262144 when there is room)"
    )]
    #[arg(long, default_value_t = model::MAX_CONTEXT_ARG)]
    pub max_context: usize,
    /// KV cache format of an in-process engine or of a server started here: int8 (half the memory per token) or f16
    /// (bit-identical to the reference)
    #[arg(long, default_value = "int8")]
    pub kv_cache: micrinf_engine::kv::KvCache,
    /// Compact the conversation automatically when a prompt reaches this fraction of the context (0 = never)
    #[arg(long, default_value_t = 0.9)]
    pub compact_at: f32,
    /// Model id shown in the status bar
    #[arg(long, default_value = brand::MODEL_ID)]
    pub model_id: String,
    /// In-process engine: saved states (slots) of the prefix cache. One conversation only needs live / snap
    #[arg(long, default_value_t = 0)]
    pub slots: usize,
    #[arg(long, default_value_t = 1024)]
    pub slot_min_tokens: usize,
    /// TUI: start with thinking blocks expanded (Ctrl+T toggles); -p: print the thinking on stderr
    #[arg(long)]
    pub show_thinking: bool,
    /// -p: print the turn summary (✓ line) on stderr
    #[arg(short = 'v', long)]
    pub verbose: bool,
    /// TUI: capture the mouse for wheel scrolling (then select text with Shift/Option + drag)
    #[arg(long)]
    pub mouse: bool,
    /// Append logs to this file
    #[arg(long)]
    pub log: Option<PathBuf>,
}

fn init_logging(a: &ChatArgs, tui_mode: bool) -> Result<Option<LogBuffer>> {
    let file = match &a.log {
        Some(p) => Some(
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .with_context(|| format!("--log {}", p.display()))?,
        ),
        None => None,
    };
    let default_level = if tui_mode || a.log.is_some() { "info" } else { "warn" };
    let filter = tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| default_level.into());
    if tui_mode || file.is_some() {
        // the TUI owns the terminal: logs go to memory (loading screen) and the optional file
        let buf = LogBuffer::new(file);
        let _ = tracing_subscriber::fmt().with_env_filter(filter).with_writer(buf.clone()).with_ansi(false).try_init();
        Ok(Some(buf))
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(filter)
            .with_writer(std::io::stderr)
            .with_ansi(std::io::stderr().is_terminal())
            .try_init();
        Ok(None)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Auto,
    Metal,
    Fake,
}

fn mode(a: &ChatArgs) -> Result<Mode> {
    if a.fake {
        return Ok(Mode::Fake);
    }
    Ok(match a.engine.as_str() {
        "auto" | "server" | "daemon" => Mode::Auto,
        "metal" | "local" => Mode::Metal,
        "cuda" if cfg!(not(target_os = "macos")) => Mode::Metal,
        "fake" => Mode::Fake,
        e => bail!("--engine must be auto, metal or fake, got {e:?}"),
    })
}

fn load_assets(paths: &ModelPaths) -> Result<(Arc<Tok>, Arc<ChatTemplate>)> {
    Ok((Arc::new(Tok::load(&paths.tokenizer_json())?), Arc::new(ChatTemplate::load(&paths.chat_template())?)))
}

fn session_config(a: &ChatArgs, max_context: usize) -> SessionConfig {
    SessionConfig {
        model_id: a.model_id.clone(),
        effort: a.effort.clone(),
        system: a.system.clone().filter(|s| !s.is_empty()),
        sampling: micrinf_server::sampling::Overrides {
            temperature: a.temp,
            top_p: a.top_p,
            top_k: a.top_k,
            presence_penalty: a.presence_penalty,
        },
        script_penalty: a.script_penalty,
        repeat: a.repeat.get(),
        think_budgets: a.repeat.think_budget,
        max_new: a.max_tokens,
        max_context,
        compact_at: a.compact_at,
    }
}

/// Attach to the server at `url` (whose status is `status`).
fn attach(
    a: &ChatArgs,
    url: &str,
    key: Option<String>,
    status: &serde_json::Value,
    started: bool,
    state_dir: &Path,
) -> Result<Session> {
    // the server's tokenizer / template (always the ones its model uses)
    let server_dir = status.get("model_dir").and_then(|m| m.as_str()).map(PathBuf::from);
    let paths = match &server_dir {
        // Linux: a server in a container or on another host names a directory that is not here: the local model
        // (in docker mode the same directory, mounted into the container)
        #[cfg(not(target_os = "macos"))]
        Some(d) if !d.exists() => model::resolve(a.model.as_deref()).with_context(|| {
            format!(
                "the server's model directory {} is not on this machine: the chat needs the model's tokenizer here \
                 (--model <dir>, or `{} download`)",
                d.display(),
                brand::CLI
            )
        })?,
        Some(d) => model::resolve(Some(d))?,
        None => model::resolve(a.model.as_deref())?,
    };
    if let (Some(want), Some(have)) = (a.model.as_ref().and_then(|m| m.canonicalize().ok()), &server_dir) {
        if &want != have {
            eprintln!(
                "{}: note: the running server uses {}; `{} stop` first to switch to {}",
                brand::CLI,
                have.display(),
                brand::CLI,
                want.display()
            );
        }
    }
    let (tok, tpl) = load_assets(&paths)?;
    let max_context = status
        .get("max_context")
        .and_then(|m| m.as_u64())
        .map(|m| m as usize)
        .unwrap_or_else(|| model::resolve_context(a.max_context, None, a.kv_cache, a.mtp));
    let pid = status.get("pid").and_then(|p| p.as_u64()).unwrap_or(0) as u32;
    let info = AttachInfo { url: url.to_string(), pid, started, load_s: None };
    // the loading progress from the log of a server started here (Linux: not of one in Docker or elsewhere)
    let log = ((started || status.get("state").and_then(|s| s.as_str()) == Some("loading"))
        && daemon::mode() == daemon::Mode::Native)
        .then(|| daemon::log_file(state_dir));
    Ok(Session::attach(tok, tpl, RemoteEngine::new(url, key), info, session_config(a, max_context), log))
}

/// `serve` arguments for a background server started by the chat.
fn daemon_args(a: &ChatArgs, paths: &ModelPaths, state_dir: &Path) -> Vec<String> {
    let mut v: Vec<String> = vec![
        "--host".into(),
        a.host.clone(),
        "--port".into(),
        a.port.to_string(),
        "--state-dir".into(),
        state_dir.to_string_lossy().into_owned(),
        "--model".into(),
        paths.model_dir.to_string_lossy().into_owned(),
        "--max-context".into(),
        a.max_context.to_string(),
        "--mtp".into(),
        a.mtp.to_string(),
        "--kv-cache".into(),
        a.kv_cache.to_string(),
    ];
    if a.skip_checks {
        v.push("--skip-checks".into());
    }
    v.extend(a.serve_args.iter().cloned());
    v
}

fn build_session(a: &ChatArgs, one_shot: bool) -> Result<Session> {
    let state_dir = daemon::state_dir(a.state_dir.as_deref());
    let m = mode(a)?;
    if m == Mode::Auto {
        if let Some(url) = &a.server {
            let url = url.trim_end_matches('/').to_string();
            let st = micrinf_server::client::probe(&url, None, Duration::from_secs(5))
                .with_context(|| format!("no {} server answers at {url}", brand::SERVER_ID))?;
            return attach(a, &url, None, &st, false, &state_dir);
        }
        // Linux: the server at MICRINF_SERVER (attach only), or the Docker server of install.sh --docker (started on
        // demand)
        if daemon::mode() != daemon::Mode::Native {
            let (r, started) = daemon::ensure_running(&state_dir, &[], Duration::from_secs(60))?;
            return attach(a, &r.file.url, r.file.api_key.clone(), &r.status, started, &state_dir);
        }
        if let Some(r) = daemon::find_running(&state_dir) {
            return attach(a, &r.file.url, r.file.api_key.clone(), &r.status, false, &state_dir);
        }
        if a.no_autostart {
            bail!("no server is running (start one with `{} start` or `{} serve`)", brand::CLI, brand::CLI);
        }
        if !one_shot {
            let paths = super::choose::model(a.model.as_deref())?;
            let fake = a.serve_args.iter().any(|s| s == "--fake" || s == "--engine=fake");
            if !a.skip_checks && !fake {
                // fail here, with the friendly message, rather than in the background
                model::check_all(&paths.model_dir)?;
                let ctx = model::resolve_context(a.max_context, Some(&paths.model_dir), a.kv_cache, a.mtp);
                model::check_memory(&paths.model_dir, ctx, a.kv_cache, a.mtp > 0, false, false)?;
            }
            eprintln!("{}: starting the server in the background ({} stop unloads it)…", brand::CLI, brand::CLI);
            let (r, started) =
                daemon::ensure_running(&state_dir, &daemon_args(a, &paths, &state_dir), Duration::from_secs(60))?;
            if started {
                // the server stays after the chat: show it in the menu bar (Micrinf.app, when installed)
                crate::menubar::ensure(&state_dir, false);
            }
            return attach(a, &r.file.url, r.file.api_key.clone(), &r.status, started, &state_dir);
        }
        // one-shot without a server: in-process
    }
    let paths = super::choose::model(a.model.as_deref())?;
    let (tok, tpl) = load_assets(&paths)?;
    let max_context = model::resolve_context(
        a.max_context,
        (m != Mode::Fake).then_some(paths.model_dir.as_path()),
        a.kv_cache,
        a.mtp,
    );
    let cfg = session_config(a, max_context);
    Ok(match m {
        Mode::Fake => Session::spawn_fake(tok, tpl, micrinf_server::fake::FakeConfig::from_env(), cfg, a.slots),
        _ => {
            if !a.skip_checks {
                model::check_all(&paths.model_dir)?;
            }
            model::check_memory(&paths.model_dir, max_context, a.kv_cache, a.mtp > 0, a.skip_checks, false)?;
            let mut opts = model::engine_opts(&paths, max_context, a.mtp, &state_dir);
            #[cfg(not(target_os = "macos"))]
            {
                opts.capacity_auto = a.max_context == 0;
            }
            opts.kv_cache = a.kv_cache;
            opts.token_bytes = Some(tok.token_bytes());
            Session::spawn_metal(tok, tpl, opts, cfg, a.slots, a.slot_min_tokens)
        }
    })
}

pub fn run(a: ChatArgs) -> Result<()> {
    if a.mtp > 3 {
        bail!("--mtp must be 0 (off) to 3");
    }
    if !EFFORTS.contains(&a.effort.as_str()) {
        bail!("--effort must be one of {}", EFFORTS.join(", "));
    }
    if !(0.0..=1.0).contains(&a.compact_at) {
        bail!("--compact-at must be between 0 (off) and 1");
    }
    if let Some(p) = a.prompt.clone() {
        init_logging(&a, false)?;
        let text = if p == "-" {
            let mut s = String::new();
            std::io::stdin().read_to_string(&mut s)?;
            s
        } else {
            p
        };
        let code = one_shot(&a, &text)?;
        std::process::exit(code);
    }
    if !(std::io::stdin().is_terminal() && std::io::stdout().is_terminal()) {
        bail!("the chat needs a terminal; in scripts use micrinf -p \"question\" (or -p - to read it from stdin)");
    }
    let logs = init_logging(&a, true)?;
    crate::update::spawn_check();
    let mut session = build_session(&a, false)?;
    let mut app = App::new(session, a.show_thinking, logs);
    if let Some(line) = crate::update::notice_line() {
        app.note(line);
    }
    let result = tui::run(&mut app, &TuiOptions { mouse: a.mouse });
    session = app.session;
    if session.is_busy() && session.attached.is_none() {
        eprintln!("stopping the model…");
    }
    session.shutdown(Duration::from_secs(5));
    crate::update::print_notice();
    result
}

/// `-p`: print the answer (thinking on stderr with --show-thinking), return the exit status.
fn one_shot(a: &ChatArgs, text: &str) -> Result<i32> {
    if text.trim().is_empty() {
        bail!("-p: empty prompt");
    }
    let mut s = build_session(a, true)?;
    if let Err(e) = s.wait_ready() {
        bail!("the model failed to load: {e}");
    }
    s.submit(text).map_err(anyhow::Error::msg)?;
    sigint::install();
    sigint::set_busy(true);
    let mut out = std::io::stdout();
    let mut code = 0;
    let mut thinking_open = false;
    while s.is_busy() || s.has_pending_events() {
        if sigint::take() {
            s.interrupt();
            if !s.can_cancel() {
                // the backend generates to the end anyway (cancelled on the server's side, or drained): do not wait
                writeln!(out)?;
                s.shutdown(Duration::from_secs(1));
                return Ok(130);
            }
        }
        for ev in s.wait_timeout(Duration::from_millis(200)) {
            match ev {
                SessionEvent::Thinking(t) if a.show_thinking => {
                    eprint!("{t}");
                    thinking_open = true;
                }
                SessionEvent::AnswerStarted if thinking_open => {
                    eprintln!();
                    thinking_open = false;
                }
                SessionEvent::Text(t) => {
                    write!(out, "{t}")?;
                    out.flush()?;
                }
                SessionEvent::ToolCall { name, input } => {
                    writeln!(out, "\n[tool call] {name} {input}")?;
                }
                SessionEvent::Finished { stats, interrupted, truncated } => {
                    writeln!(out)?;
                    if a.verbose {
                        eprintln!("{}", done_line(&stats));
                    }
                    if truncated {
                        eprintln!("[max tokens reached]");
                    }
                    if interrupted {
                        code = 130;
                    }
                }
                SessionEvent::Error(e) | SessionEvent::RunnerFailed(e) => {
                    eprintln!("error: {e}");
                    code = 1;
                }
                _ => {}
            }
        }
    }
    sigint::set_busy(false);
    s.shutdown(Duration::from_secs(5));
    Ok(code)
}

/// SIGINT for `-p`: while a reply runs, Ctrl+C is recorded (the loop interrupts the turn);
/// a second Ctrl+C during the same reply, or one while idle, exits the process (status 130).
pub mod sigint {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static BUSY: AtomicBool = AtomicBool::new(false);
    static HITS: AtomicUsize = AtomicUsize::new(0);
    static PENDING: AtomicBool = AtomicBool::new(false);

    extern "C" fn on_sigint(_: libc::c_int) {
        if BUSY.load(Ordering::SeqCst) && HITS.fetch_add(1, Ordering::SeqCst) == 0 {
            PENDING.store(true, Ordering::SeqCst);
            return;
        }
        // SAFETY: _exit is async-signal-safe
        unsafe { libc::_exit(130) };
    }

    pub fn install() {
        // SAFETY: `on_sigint` has the sighandler_t ABI (extern "C" fn(c_int)) and is async-signal-safe: it only uses
        // lock-free atomics and _exit
        unsafe {
            libc::signal(libc::SIGINT, on_sigint as *const () as libc::sighandler_t);
        }
    }

    pub fn set_busy(b: bool) {
        HITS.store(0, Ordering::SeqCst);
        PENDING.store(false, Ordering::SeqCst);
        BUSY.store(b, Ordering::SeqCst);
    }

    /// Ctrl+C was pressed since the last call.
    pub fn take() -> bool {
        PENDING.swap(false, Ordering::SeqCst)
    }
}
