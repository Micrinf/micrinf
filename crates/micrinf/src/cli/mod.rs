//! The `micrinf` command line (src/main.rs is a one-line wrapper):
//!   (no subcommand)   chat: TUI or one-shot `-p "question"`; attaches to the running server,
//!                     starting one in the background if none runs (`--engine metal` / `fake` = in-process)
//!   serve             the resident API server (Anthropic + OpenAI + engine endpoints), in the foreground
//!   start             start the server in the background (and wait until it listens); opens Micrinf.app as a
//!                     menu bar item when it is installed (`--no-menubar` skips that)
//!   stop              stop the background server (unloads the model)
//!   status            whether a server runs: pid, url, model, state, memory
//!   context [N]       change the running server's context size (KV capacity) to N tokens, keeping the
//!                     conversation; without N: the sizes this Mac can take
//!   download          download a model from Hugging Face (resumable; `--repo` picks another published model)
//!   stats             usage statistics of a server started with `--stats` (`--reset` drops them)
//!   ocr FILE          read an image (a crop of one text block, table or formula) with the document OCR model
//!   connect           Linux: settings for Claude Code (`connect claude-code`; on the Mac the app does this)
//! `micrinf-server` (crates/micrinf-server) = `micrinf serve`.
pub mod chat;
pub mod choose;
#[cfg(not(target_os = "macos"))]
pub mod connect;
#[cfg(target_os = "macos")]
pub mod ocr;

use std::path::PathBuf;
use std::time::Duration;

use anyhow::Result;
use clap::{Parser, Subcommand};

use micrinf_server::run::daemon;
use micrinf_server::run::serve::{self, ServeArgs};

pub use chat::ChatArgs;

/// Chat with the local Qwen4-35B-A3B, or run / control its resident server.
#[derive(Parser, Debug)]
#[command(name = micrinf_server::run::brand::CLI, version, args_conflicts_with_subcommands = true)]
pub struct Cli {
    #[command(subcommand)]
    pub command: Option<Cmd>,
    #[command(flatten)]
    pub chat: ChatArgs,
}

#[derive(Subcommand, Debug)]
pub enum Cmd {
    /// Run the API server in the foreground (loads the model once; Ctrl+C or `stop` ends it)
    Serve(ServeArgs),
    /// Start the server in the background; the arguments are `serve` options (without `--model` or $MICRINF_MODEL:
    /// the default model, chosen at the first run or in the app)
    Start {
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// seconds to wait until it listens
        #[arg(long, default_value_t = 60.0)]
        timeout: f64,
        /// Do not open Micrinf.app as a menu bar status item (also $MICRINF_NO_MENUBAR=1, or the app's setting)
        #[arg(long)]
        no_menubar: bool,
        /// `serve` options, e.g. `start -- --model ~/models/qwen4 --port 8484`
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        serve_args: Vec<String>,
    },
    /// Stop the background server (unloads the model, frees its memory)
    Stop {
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// seconds to wait for a graceful exit before SIGTERM / SIGKILL
        #[arg(long, default_value_t = 30.0)]
        timeout: f64,
    },
    #[cfg_attr(
        target_os = "macos",
        doc = " Download a Mac model (resumable): 1.9-bit (~25 GB), 2.5-bit (~39 GB), 3.8-bit (default, ~46 GB) or 5.2-bit (~51 GB)"
    )]
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " Download the model into ~/.micrinf/models/ (resumable): Qwen4-35B-A3B-Trellis-3.8bit-Cuda (~44 GB)"
    )]
    Download(crate::download::DownloadArgs),
    /// Show whether the server runs: pid, url, model, state, memory (exit status 1 if not running)
    Status {
        #[arg(long)]
        state_dir: Option<PathBuf>,
    },
    /// Change the running server's context size (KV capacity) without restarting it, keeping the conversation: N
    /// tokens, or 128K / 256K / 512K / 1M (K = 1024). Without N: the current size and the memory of each size.
    /// For this server process only (a restart uses `--max-context` / the app's setting).
    Context {
        /// tokens, e.g. 262144 or 256K
        #[arg(value_parser = parse_context)]
        tokens: Option<usize>,
        #[arg(long)]
        state_dir: Option<PathBuf>,
    },
    /// Usage statistics collected by a server started with `--stats` (`start -- --stats`): n-gram RAM hits and row
    /// demand, expert routing concentration
    Stats {
        #[arg(long)]
        state_dir: Option<PathBuf>,
        /// Drop the collected statistics
        #[arg(long)]
        reset: bool,
        /// The report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Read the text, table or formula of an image with the document OCR model (PaddleOCR-VL); Mac only
    #[cfg(target_os = "macos")]
    Ocr(ocr::OcrArgs),
    /// Write the settings that point another app at the server: `connect claude-code` writes
    /// ~/.micrinf/claude-code.json for `claude --settings ~/.micrinf/claude-code.json` (`--print-env`: shell exports)
    #[cfg(not(target_os = "macos"))]
    Connect(connect::ConnectArgs),
    /// Check for a newer release if a check is due (once a day) and print the result as JSON (for the Mac app)
    #[command(hide = true)]
    UpdateCheck,
}

/// `micrinf`
pub fn main() -> Result<()> {
    let cli = Cli::parse();
    // without `--model` / $MICRINF_MODEL the chat, `start` and `serve` use the default model (`choose`: the
    // remembered or an installed one; at the first run, in a terminal, the user picks one to download)
    match cli.command {
        None => chat::run(cli.chat),
        Some(Cmd::Serve(mut a)) => {
            if a.model.is_none() {
                a.model = Some(choose::model(None)?.model_dir);
            }
            serve::run(a)
        }
        Some(Cmd::Start { state_dir, timeout, no_menubar, serve_args }) => {
            crate::update::spawn_check();
            let dir = daemon::state_dir(state_dir.as_deref());
            let mut args = vec!["--state-dir".to_string(), dir.to_string_lossy().into_owned()];
            let has_model = serve_args.iter().any(|s| s == "--model" || s.starts_with("--model="));
            if !has_model && daemon::mode() == daemon::Mode::Native && daemon::find_running(&dir).is_none() {
                let paths = choose::model(None)?;
                args.extend(["--model".to_string(), paths.model_dir.to_string_lossy().into_owned()]);
            }
            args.extend(serve_args);
            let (r, started) = daemon::ensure_running(&dir, &args, Duration::from_secs_f64(timeout))?;
            println!(
                "{} server pid {} at {} (the model loads in the background; `{} status`)",
                if started { "started" } else { "already running:" },
                r.file.pid,
                r.file.url,
                micrinf_server::run::brand::CLI
            );
            if let Some(app) = crate::menubar::ensure(&dir, no_menubar) {
                println!("menu bar status: {} (--no-menubar skips it)", app.display());
            }
            crate::update::print_notice();
            Ok(())
        }
        Some(Cmd::Stop { state_dir, timeout }) => {
            let dir = daemon::state_dir(state_dir.as_deref());
            println!("{}", daemon::stop(&dir, Duration::from_secs_f64(timeout))?);
            Ok(())
        }
        Some(Cmd::Download(a)) => crate::download::run(a),
        #[cfg(target_os = "macos")]
        Some(Cmd::Ocr(a)) => ocr::run(a),
        Some(Cmd::UpdateCheck) => {
            crate::update::run_json();
            Ok(())
        }
        #[cfg(not(target_os = "macos"))]
        Some(Cmd::Connect(a)) => connect::run(a),
        Some(Cmd::Stats { state_dir, reset, json }) => {
            println!("{}", micrinf_server::run::stats::cli(&daemon::state_dir(state_dir.as_deref()), reset, json)?);
            Ok(())
        }
        Some(Cmd::Context { tokens, state_dir }) => context(&daemon::state_dir(state_dir.as_deref()), tokens),
        Some(Cmd::Status { state_dir }) => {
            let (text, running) = daemon::status_text(&daemon::state_dir(state_dir.as_deref()));
            println!("{text}");
            if !running {
                std::process::exit(1);
            }
            Ok(())
        }
    }
}

/// `micrinf context` argument: tokens, with an optional K (x 1024) or M (x 1048576) suffix.
pub fn parse_context(s: &str) -> std::result::Result<usize, String> {
    let t = s.trim().to_ascii_uppercase();
    let (num, mul) = match t.strip_suffix('K') {
        Some(n) => (n, 1usize << 10),
        None => match t.strip_suffix('M') {
            Some(n) => (n, 1 << 20),
            None => (t.as_str(), 1),
        },
    };
    let n: usize = num.trim().parse().map_err(|_| format!("expected tokens such as 262144 or 256K, got {s:?}"))?;
    match n.checked_mul(mul) {
        Some(v) if (1..=micrinf_server::run::memory::MAX_CONTEXT_LIMIT).contains(&v) => Ok(v),
        _ => Err(format!(
            "must be between 1 and {} (1M) tokens, got {s:?}",
            micrinf_server::run::memory::MAX_CONTEXT_LIMIT
        )),
    }
}

/// `micrinf context [N]` through the running server (`POST /engine/v1/context`, `GET /engine/v1/context/plan`).
fn context(dir: &std::path::Path, tokens: Option<usize>) -> Result<()> {
    use micrinf_server::api::client;
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let Some(r) = daemon::find_running(dir) else {
        anyhow::bail!(
            "no server is running (start one with `{} start -- --max-context N`)",
            micrinf_server::run::brand::CLI
        );
    };
    let key = r.file.api_key.as_deref();
    let Some(n) = tokens else {
        let p = client::get_json(&r.file.url, "/engine/v1/context/plan", key, Duration::from_secs(10))?;
        let u = |v: &serde_json::Value, k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
        println!(
            "context {} tokens ({} live), KV {}, memory estimate {}",
            u(&p, "max_context"),
            u(&p, "live_tokens"),
            p.get("kv_cache").and_then(|k| k.as_str()).unwrap_or("?"),
            gb(u(&p, "total_bytes"))
        );
        for c in p.get("candidates").and_then(|c| c.as_array()).into_iter().flatten() {
            let fits = c.get("fits").and_then(|f| f.as_bool()) == Some(true);
            println!(
                "  {:>8}  {:>8} ({:+.1} GB)  {}",
                u(c, "max_context"),
                gb(u(c, "total_bytes")),
                c.get("extra_bytes").and_then(|x| x.as_i64()).unwrap_or(0) as f64 / 1e9,
                if fits { "fits" } else { "does not fit" }
            );
        }
        if p.get("max_context_fits").is_some_and(|f| !f.is_null()) {
            println!(
                "largest context {} can switch to now: {}",
                micrinf_server::run::brand::THIS_MACHINE,
                u(&p, "max_context_fits")
            );
        }
        return Ok(());
    };
    let body = serde_json::json!({"max_context": n});
    let (status, v) =
        client::post_json_status(&r.file.url, "/engine/v1/context", key, &body, Duration::from_secs(600))?;
    if status != 200 {
        let msg = v.pointer("/error/message").and_then(|m| m.as_str()).map(str::to_string).unwrap_or(v.to_string());
        anyhow::bail!("context not changed (HTTP {status}): {msg}");
    }
    let u = |k: &str| v.get(k).and_then(|x| x.as_u64()).unwrap_or(0);
    println!(
        "context {} -> {} tokens in {:.1} s ({} tokens of the conversation kept); for this server only: a restart uses \
         --max-context or the app's setting",
        u("previous"),
        u("max_context"),
        v.get("seconds").and_then(|s| s.as_f64()).unwrap_or(0.0),
        u("kept_tokens")
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn context_sizes() {
        assert_eq!(parse_context("128K"), Ok(131072));
        assert_eq!(parse_context("256k"), Ok(262144));
        assert_eq!(parse_context("512K"), Ok(524288));
        assert_eq!(parse_context("1M"), Ok(1048576));
        assert_eq!(parse_context("100000"), Ok(100000));
        assert!(parse_context("2M").is_err() && parse_context("0").is_err() && parse_context("big").is_err());
    }
    /// Thinking is off unless asked for (the chat's `--effort`, `micrinf serve --default-effort`, a new session).
    #[test]
    fn effort_defaults_to_off() {
        assert_eq!(Cli::parse_from([micrinf_server::run::brand::CLI]).chat.effort, None);
        match Cli::parse_from(["micrinf", "serve"]).command {
            Some(Cmd::Serve(a)) => assert_eq!(a.default_effort, "off"),
            c => panic!("{c:?}"),
        }
        assert_eq!(crate::chat::session::SessionConfig::default().effort, "off");
    }

    /// `--mode korean|global` (also `--lm-head a|full`) on the chat and on `serve`; the chat without it uses its last
    /// /mode (none here), the server korean.
    #[cfg(target_os = "macos")]
    #[test]
    fn language_mode_options() {
        use micrinf_models::LangMode::{Global, Korean};
        let chat = |args: &[&str]| Cli::try_parse_from(["micrinf"].iter().chain(args)).map(|c| c.chat.mode);
        assert_eq!(chat(&[]).unwrap(), None);
        assert_eq!(chat(&["--mode", "global"]).unwrap(), Some(Global));
        assert_eq!(chat(&["--mode=korean"]).unwrap(), Some(Korean));
        assert_eq!(chat(&["--lm-head", "full"]).unwrap(), Some(Global));
        assert_eq!(chat(&["--lm-head", "a"]).unwrap(), Some(Korean));
        assert!(chat(&["--mode", "english"]).is_err());
        assert_eq!(Cli::parse_from(["micrinf"]).chat.saved_mode, None);
        let serve =
            |args: &[&str]| match Cli::try_parse_from(["micrinf", "serve"].iter().chain(args)).map(|c| c.command) {
                Ok(Some(Cmd::Serve(a))) => Ok(a.mode),
                Ok(c) => panic!("{c:?}"),
                Err(e) => Err(e),
            };
        assert_eq!(serve(&[]).unwrap(), Korean);
        assert_eq!(serve(&["--mode", "global"]).unwrap(), Global);
        assert_eq!(serve(&["--lm-head=full"]).unwrap(), Global);
        assert!(serve(&["--mode", "x"]).is_err());
    }
}
