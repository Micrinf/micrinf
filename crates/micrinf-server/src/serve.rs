//! `serve`: the resident API server (loads the model once): the `micrinf-server` binary and `micrinf serve`.
use std::io::IsTerminal;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;

use crate::backend::Backend;
use crate::brand;
use crate::cache::{CheckpointConfig, Decoder, StateCache, TextMatch};
use crate::daemon::{self, ServerFile};
use crate::engine::Engine;
use crate::fake::{FakeBackend, FakeConfig};
use crate::model;
use crate::server::EFFORTS;
use crate::server::{router, AppState, Bound, Config, ServerInfo};
use crate::template::ChatTemplate;
use crate::tokenizer::Tok;

/// Options of `serve`.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Model directory (laid out like the Hugging Face download: tokenizer/, d4p-rows4/, dense-remote.safetensors, ...);
    #[cfg_attr(
        target_os = "macos",
        doc = " default $MICRINF_MODEL or ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"
    )]
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " default $MICRINF_MODEL or ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Cuda"
    )]
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Compute engine: metal (in-process Rust Metal engine) or fake (canned replies, no weights)
    #[cfg_attr(not(target_os = "macos"), doc = " (Linux: metal, alias cuda, is the in-process CUDA engine)")]
    #[arg(long, default_value = "metal")]
    pub engine: String,
    /// Same as --engine fake
    #[arg(long, alias = "fake-runner")]
    pub fake: bool,
    /// MTP speculative decoding: draft tokens per cycle (0 = off; greedy output is identical either way)
    #[arg(long, default_value_t = micrinf_engine::engine::DEFAULT_MTP)]
    pub mtp: usize,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// 0 = pick a free port (printed on stderr and written to the state file)
    #[arg(long, default_value_t = brand::DEFAULT_PORT)]
    pub port: u16,
    /// Model id reported by /v1/models (requests may use any model string; it is echoed back)
    #[arg(long, default_value = brand::MODEL_ID)]
    pub model_id: String,
    /// Require this key in x-api-key or Authorization: Bearer (default: no auth)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Effort when the request does not set one (xhigh|high|low|off)
    #[arg(long, default_value = "off")]
    pub default_effort: String,
    /// Effort of every request, whatever it asks (xhigh|high|low|off; over the x-micrinf-effort header and
    /// --anthropic-effort). The effort is the first line of the prompt: a change re-prefills the whole conversation
    #[arg(long, value_parser = parse_effort_arg)]
    pub force_effort: Option<String>,
    /// Effort of every /v1/messages request (xhigh|high|low|off), or "client" for the request's own. A request's
    /// x-micrinf-effort header takes precedence
    #[arg(long, default_value = "client", value_parser = parse_client_effort)]
    pub anthropic_effort: String,
    /// Sampling temperature when the request has none [default: by mode: thinking 0.6, effort off 0.7]
    #[arg(long)]
    pub temperature: Option<f32>,
    /// [default: by mode: thinking 0.95, effort off 0.8]
    #[arg(long)]
    pub top_p: Option<f32>,
    /// [default: 20]
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Presence penalty, 0..2, when the request has none [default: 0 in both modes]
    #[arg(long, value_parser = parse_presence)]
    pub presence_penalty: Option<f32>,
    /// Script-switch penalty, 0..10 (0 = off): subtracted from the logit of tokens that start an English (Latin)
    /// word right after Korean text, outside code and not after "(" (chat requests; not /v1/completions)
    #[arg(long, default_value_t = crate::sampling::SCRIPT_PENALTY, value_parser = parse_script)]
    pub script_penalty: f32,
    #[command(flatten)]
    pub repeat: RepeatArgs,
    /// Do not add the built-in hint to the system prompt of chat requests (no Hanja/kana in the output vocabulary;
    /// natural Korean words in Korean answers)
    #[arg(long)]
    pub no_system_hint: bool,
    /// Ignore temperature/top_p/top_k/presence_penalty from requests (Claude Code sends temperature 1)
    #[arg(long)]
    pub force_sampling: bool,
    /// KV capacity in tokens (preallocated; prompt + output must fit)
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " (Linux: 0 = by the GPU's memory, smaller on small GPUs, 262144 when there is room)"
    )]
    #[arg(long, alias = "capacity", default_value_t = crate::model::MAX_CONTEXT_ARG)]
    pub max_context: usize,
    /// KV cache format: int8 (half the memory per token) or f16 (bit-identical to the reference)
    #[arg(long, default_value = "int8")]
    pub kv_cache: micrinf_engine::kv::KvCache,
    /// Continuous batching (CUDA engine): up to this many requests decoded together, admitted and finished between
    /// decode passes (at most the engine's rows per pass); "auto" = by the load plan (the engine's rows per pass with
    /// the Resident strategy, 1 with Offload). 1 = one request at a time: the single-stream path with MTP and the
    /// prefix cache (batched requests are prefilled whole, without the prefix cache, and decoded without MTP)
    #[cfg(not(target_os = "macos"))]
    #[arg(long, default_value = "1", value_parser = parse_max_batch)]
    pub max_batch: usize,
    /// Tokens per batched sequence (prompt + output; 0 = the KV capacity, down to 36864 when the memory is short; then
    /// fewer slots). An explicit value stays: fewer slots when the memory is short
    #[cfg(not(target_os = "macos"))]
    #[arg(long, default_value_t = 0)]
    pub batch_context: usize,
    /// max_tokens when a request has none
    #[arg(long, default_value_t = 32768)]
    pub default_max_tokens: u32,
    /// Number of saved conversation states (LRU; each conversation's prefix stays warm)
    #[arg(long, default_value_t = 4)]
    pub slots: usize,
    /// Only save the live state into a slot when it holds at least this many tokens
    #[arg(long, default_value_t = 1024)]
    pub slot_min_tokens: usize,
    /// Host memory for prefix checkpoints (recurrent state at message boundaries, ~64 MB each; LRU). 0 = off
    #[arg(long, default_value_t = 512)]
    pub checkpoint_mb: u64,
    /// Also checkpoint every this many prompt tokens (0 = only at message boundaries)
    #[arg(long, default_value_t = 16384)]
    pub checkpoint_every: usize,
    /// No checkpoints before this position (a checkpoint saves this many tokens of prefill)
    #[arg(long, default_value_t = 2048)]
    pub checkpoint_min_tokens: usize,
    /// usage.input_tokens: "uncached" (Anthropic semantics: prompt - cache_read) or "full" (whole prompt)
    #[arg(long, default_value = "uncached", value_parser = ["uncached", "full"])]
    pub usage_input: String,
    /// Seconds between SSE pings / keep-alives while no other event is sent
    #[arg(long, default_value_t = 5.0)]
    pub ping_secs: f64,
    /// Start even if the hardware / OS / model checks fail
    #[arg(long)]
    pub skip_checks: bool,
    /// Do not lock the engine's memory with mlock (GPU buffers, n-gram tiers, prefix-cache snapshots). Unlocked, macOS
    /// may compress / swap it while the server idles, and the next request pages it back in (seconds to minutes under
    /// memory pressure). Same as MICRINF_MLOCK=off; MICRINF_MLOCK=cpu locks only the CPU-side data
    #[arg(long)]
    pub no_mlock: bool,
    /// Do not write the state file (clients then only find this server with --server)
    #[arg(long)]
    pub no_state_file: bool,
    /// State directory (server.json, server.log); default $MICRINF_STATE_DIR or ~/.micrinf
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Collect usage statistics (n-gram RAM / SSD lookups and row demand, expert routing; no text, but the n-gram row
    /// file can reveal which phrases occurred: keep it private) into <state dir>/stats/ (also MICRINF_STATS=1);
    /// `micrinf stats` shows them
    #[arg(long)]
    pub stats: bool,
}

impl ServeArgs {
    fn engine_kind(&self) -> Result<&'static str> {
        if self.fake {
            return Ok("fake");
        }
        match self.engine.as_str() {
            "metal" | "local" => Ok("metal"),
            "cuda" if cfg!(not(target_os = "macos")) => Ok("metal"),
            "fake" => Ok("fake"),
            e => bail!("--engine must be metal or fake, got {e:?}"),
        }
    }
}

fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .try_init();
}

type MakeBackend = Box<dyn FnOnce() -> Result<Box<dyn Backend>> + Send>;

pub fn run(a: ServeArgs) -> Result<()> {
    init_tracing();
    if !EFFORTS.contains(&a.default_effort.as_str()) {
        bail!("--default-effort must be one of {}", EFFORTS.join(", "));
    }
    let kind = a.engine_kind()?;
    if a.no_mlock {
        micrinf_engine::mlock::configure(micrinf_engine::mlock::Mode::Off);
    }
    let state_dir = daemon::state_dir(a.state_dir.as_deref());
    let stats_dir = crate::stats::dir(&state_dir);
    if a.stats || crate::stats::enabled_by_env() {
        // before the engine is created (its router index buffers get one slot per layer)
        micrinf_engine::stats::enable();
        crate::stats::spawn_saver(stats_dir.clone());
        tracing::info!("usage statistics on: {}", stats_dir.display());
    }
    if a.mtp > 3 {
        bail!("--mtp must be 0 (off) to 3");
    }
    let paths = model::resolve(a.model.as_deref())?;
    if kind == "metal" && !a.skip_checks {
        model::check_all(&paths.model_dir)?;
    }
    let max_context = model::resolve_context(
        a.max_context,
        (kind == "metal").then_some(paths.model_dir.as_path()),
        a.kv_cache,
        a.mtp,
    );
    if max_context == 0 || max_context > crate::memory::MAX_CONTEXT_LIMIT {
        bail!("--max-context must be between 1 and {}, got {}", crate::memory::MAX_CONTEXT_LIMIT, max_context);
    }
    let estimate = if kind == "metal" {
        let e = model::check_memory(&paths.model_dir, max_context, a.kv_cache, a.mtp > 0, a.skip_checks, true)?;
        if max_context > 131072 {
            eprintln!("note: contexts above 131072 tokens are experimental (not validated on the real model)");
        }
        Some(e.total())
    } else {
        None
    };
    if !a.no_state_file {
        if let Some(r) = daemon::find_running(&state_dir) {
            bail!(
                "a server is already running (pid {}, {}); stop it with `{} stop`, or pass --state-dir / --no-state-file",
                r.file.pid,
                r.file.url,
                brand::CLI
            );
        }
    }
    let tok = Arc::new(Tok::load(&paths.tokenizer_json())?);
    let tpl = Arc::new(ChatTemplate::load(&paths.chat_template())?);
    let label = crate::brand::engine_label(kind);
    tracing::info!("model {} (engine {label}, KV capacity {})", paths.model_dir.display(), max_context);

    let make: MakeBackend = match kind {
        "fake" => {
            let t = tok.clone();
            Box::new(move || Ok(Box::new(FakeBackend::new(t, FakeConfig::from_env())) as Box<dyn Backend>))
        }
        _ => {
            let mut opts = model::engine_opts(&paths, max_context, a.mtp, &state_dir);
            #[cfg(not(target_os = "macos"))]
            {
                opts.capacity_auto = a.max_context == 0;
            }
            opts.kv_cache = a.kv_cache;
            opts.token_bytes = Some(tok.token_bytes());
            #[cfg(not(target_os = "macos"))]
            let (mb, bc) = (a.max_batch, a.batch_context);
            #[cfg(not(target_os = "macos"))]
            let spawn = move || crate::backend::NativeEngine::spawn_batched(opts, mb, bc);
            #[cfg(target_os = "macos")]
            let spawn = move || crate::backend::NativeEngine::spawn(opts);
            Box::new(move || Ok(Box::new(spawn()?) as Box<dyn Backend>))
        }
    };
    let (sd, write_state) = (state_dir.clone(), !a.no_state_file);
    let cache = StateCache::new(a.slots, a.slot_min_tokens)
        .with_checkpoints(CheckpointConfig {
            boundary: tok.token_id("<|im_start|>"),
            boundaries: 2,
            every: a.checkpoint_every,
            min_tokens: a.checkpoint_min_tokens,
            max_bytes: a.checkpoint_mb << 20,
        })
        .with_decoder(
            {
                let t = tok.clone();
                Decoder(Arc::new(move |ids: &[u32]| t.decode(ids)))
            },
            // MICRINF_LOG_PROMPTS=1: quote the prompt text around a cache miss in the log
            std::env::var_os("MICRINF_LOG_PROMPTS").is_some_and(|v| v == "1"),
        )
        .with_text(TextMatch::new(tok.clone()))
        .with_capacity(max_context);
    let (engine, _worker) = Engine::start_with_status(make, cache, move |r| match r {
        Ok(()) => tracing::info!("model ready"),
        Err(e) => {
            tracing::error!("the model failed to load: {e}");
            // keep answering status requests for a while (clients show the error), then exit
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(10));
                if write_state {
                    daemon::remove_server_file(&sd, std::process::id());
                }
                std::process::exit(1);
            });
        }
    });
    let cfg = Config {
        model_id: a.model_id.clone(),
        display_name: brand::DISPLAY_NAME.into(),
        api_key: a.api_key.clone(),
        default_effort: a.default_effort.clone(),
        force_effort: a.force_effort.clone(),
        anthropic_effort: (a.anthropic_effort != "client").then(|| a.anthropic_effort.clone()),
        sampling: crate::sampling::Overrides {
            temperature: a.temperature,
            top_p: a.top_p,
            top_k: a.top_k,
            presence_penalty: a.presence_penalty,
        },
        force_sampling: a.force_sampling,
        script_penalty: a.script_penalty,
        repeat: a.repeat.get(),
        system_hint: !a.no_system_hint,
        max_context,
        default_max_tokens: a.default_max_tokens,
        usage_full_input: a.usage_input == "full",
        ping_interval: Duration::from_secs_f64(a.ping_secs.max(0.05)),
    };
    let info = ServerInfo {
        engine: kind.to_string(),
        model_dir: Some(paths.model_dir.clone()),
        slots: a.slots,
        memory_estimate: estimate,
        stats_dir: stats_dir.clone(),
        kv_cache: a.kv_cache,
        mtp: a.mtp > 0,
        skip_checks: a.skip_checks,
        state_dir: (!a.no_state_file).then(|| state_dir.clone()),
    };
    let state = Arc::new(AppState::new(cfg, tok, tpl, engine, info));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let pid = std::process::id();
    let result: Result<()> = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port))
            .await
            .with_context(|| format!("cannot listen on {}:{} (in use? pick another --port)", a.host, a.port))?;
        let addr = listener.local_addr()?;
        eprintln!("listening on http://{addr}");
        tracing::info!("model id {} (any requested model name is accepted)", a.model_id);
        if !a.no_state_file {
            daemon::write_server_file(
                &state_dir,
                &ServerFile {
                    pid,
                    url: format!("http://{addr}"),
                    model_id: a.model_id.clone(),
                    model_dir: Some(paths.model_dir.clone()),
                    engine: crate::brand::engine_label(kind).to_string(),
                    max_context,
                    started_unix: daemon::now_unix(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    api_key: a.api_key.clone(),
                },
            )?;
        }
        let st2 = state.clone();
        let (sd, write_state) = (state_dir.clone(), !a.no_state_file);
        let shutdown = async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async { match term.as_mut() { Some(t) => { t.recv().await; } None => std::future::pending().await } } => {}
                _ = st2.shutdown.notified() => {}
            }
            tracing::info!("shutting down");
            save_stats(stats_dir.clone()).await;
            // streams of cancelled jobs end at once; do not wait long for anything else
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(3)).await;
                tracing::warn!("open connections did not close; exiting");
                if write_state {
                    daemon::remove_server_file(&sd, std::process::id());
                }
                std::process::exit(0);
            });
        };
        axum::serve(listener, router(state, Bound::new(&a.host, addr))).with_graceful_shutdown(shutdown).await?;
        Ok(())
    });
    if !a.no_state_file {
        daemon::remove_server_file(&state_dir, pid);
    }
    rt.block_on(save_stats(crate::stats::dir(&state_dir)));
    result?;
    // the process exit unloads the model
    std::process::exit(0)
}

/// Saves the usage statistics (when on).
async fn save_stats(dir: PathBuf) {
    if micrinf_engine::stats::on() {
        if let Ok(Err(e)) = tokio::task::spawn_blocking(move || crate::stats::flush(&dir)).await {
            tracing::warn!("usage statistics: {e:#}");
        }
    }
}

/// `--force-effort`: xhigh|high|low|off (API aliases medium, max, none accepted)
pub fn parse_effort_arg(s: &str) -> std::result::Result<String, String> {
    crate::server::parse_effort(s)
        .map(str::to_string)
        .ok_or_else(|| format!("expected xhigh, high, low or off, got {s:?}"))
}

/// `--anthropic-effort`: an effort or `client`
pub fn parse_client_effort(s: &str) -> std::result::Result<String, String> {
    if s == "client" {
        return Ok(s.to_string());
    }
    parse_effort_arg(s)
}

/// `--script-penalty`: a number in 0..=10
pub fn parse_script(s: &str) -> std::result::Result<f32, String> {
    let b: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::sampling::check_script_penalty(b)
}

/// The repetition guard's options (`serve`, `chat`).
#[derive(Args, Debug, Clone)]
pub struct RepeatArgs {
    /// DRY repetition penalty multiplier, 0..5 (0 = off): a token that would extend a repeat of more than
    /// --dry-allowed-length tokens of the response gets multiplier * base^(length - allowed) subtracted from its logit
    /// (not across newlines or table cells, not in code; chat answers)
    #[arg(long, default_value_t = crate::sampling::REPEAT.multiplier, value_parser = parse_dry_multiplier)]
    pub dry_multiplier: f32,
    /// DRY base, 1..4
    #[arg(long, default_value_t = crate::sampling::REPEAT.base, value_parser = parse_dry_base)]
    pub dry_base: f32,
    /// DRY: repeats of up to this many tokens are free, 1..64
    #[arg(long, default_value_t = crate::sampling::REPEAT.allowed_len, value_parser = parse_dry_allowed_length)]
    pub dry_allowed_length: u32,
    /// End a chat response that ends in the same pattern (1..16 tokens, >= 4 characters) repeated this many times
    /// in a row, 2..100 (0 = off)
    #[arg(long, default_value_t = crate::sampling::REPEAT.loop_stop, value_parser = parse_loop_stop)]
    pub loop_stop: u32,
}

impl RepeatArgs {
    pub fn get(&self) -> crate::backend::Repeat {
        crate::backend::Repeat {
            multiplier: self.dry_multiplier,
            base: self.dry_base,
            allowed_len: self.dry_allowed_length,
            loop_stop: self.loop_stop,
        }
    }
}

/// `--dry-multiplier`: a number in 0..=5
pub fn parse_dry_multiplier(s: &str) -> std::result::Result<f32, String> {
    let m: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::sampling::check_repeat(crate::backend::Repeat { multiplier: m, ..Default::default() }).map(|r| r.multiplier)
}

/// `--dry-base`: a number in 1..=4
pub fn parse_dry_base(s: &str) -> std::result::Result<f32, String> {
    let b: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::sampling::check_repeat(crate::backend::Repeat { base: b, ..Default::default() }).map(|r| r.base)
}

/// `--dry-allowed-length`: an integer in 1..=64
pub fn parse_dry_allowed_length(s: &str) -> std::result::Result<u32, String> {
    let n: u32 = s.parse().map_err(|_| format!("expected an integer, got {s:?}"))?;
    crate::sampling::check_repeat(crate::backend::Repeat { allowed_len: n, ..Default::default() })
        .map(|r| r.allowed_len)
}

/// `--loop-stop`: 0 (off) or an integer in 2..=100
pub fn parse_loop_stop(s: &str) -> std::result::Result<u32, String> {
    let n: u32 = s.parse().map_err(|_| format!("expected an integer, got {s:?}"))?;
    crate::sampling::check_repeat(crate::backend::Repeat { loop_stop: n, ..Default::default() }).map(|r| r.loop_stop)
}

/// `--max-batch`: 1..=32 (the engine caps it at its max rows per pass), or "auto" (0: by the load plan).
#[cfg(not(target_os = "macos"))]
pub fn parse_max_batch(s: &str) -> std::result::Result<usize, String> {
    if s == "auto" {
        return Ok(0);
    }
    match s.parse::<usize>() {
        Ok(n) if (1..=32).contains(&n) => Ok(n),
        _ => Err(format!("expected 1..32 or auto, got {s:?}")),
    }
}

/// `--presence-penalty`: a number in 0..=2
pub fn parse_presence(s: &str) -> std::result::Result<f32, String> {
    let p: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::sampling::check_presence_penalty(p)
}
