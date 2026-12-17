//! `micrinf connect claude-code` (Linux; on the Mac the app's Settings › Connect other apps does this): writes
//! `<home>/claude-code.json` (`{"env": {...}}`, for `claude --settings <file>`) with the environment of docs/api.md
//! § Claude Code, for the running server (its URL, key and context) or the given URL. `--print-env` prints the
//! `export` lines instead. Your own Claude Code settings are not changed.
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Args, ValueEnum};

use micrinf_server::{run::brand, run::daemon};

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum)]
pub enum App {
    /// Claude Code (`claude --settings <home>/claude-code.json`)
    ClaudeCode,
}

#[derive(Args, Debug)]
pub struct ConnectArgs {
    /// The app to connect
    #[arg(value_enum)]
    pub app: App,
    /// The server's URL [default: the running server, $MICRINF_SERVER, else http://127.0.0.1:8484]
    #[arg(long)]
    pub url: Option<String>,
    /// The server's API key [default: the running server's, $MICRINF_API_KEY]
    #[arg(long)]
    pub api_key: Option<String>,
    /// The server's context in tokens, for Claude Code's auto-compact window [default: the running server's]
    #[arg(long, value_parser = super::parse_context)]
    pub context: Option<usize>,
    /// Print `export` lines for the shell instead of writing the settings file
    #[arg(long)]
    pub print_env: bool,
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
}

/// The smallest context for Claude Code: its 100K auto-compact window plus a reply and some margin (as the app's).
const CLAUDE_MIN_CONTEXT: usize = 131072;

/// Claude Code's environment (docs/api.md, as the app's `connect::claude_env`): the auto-compact window is 3/4 of the
/// context, at least 100K.
pub fn claude_env(url: &str, key: Option<&str>, model: &str, context: usize) -> Vec<(&'static str, String)> {
    let m = model.to_string();
    vec![
        ("ANTHROPIC_BASE_URL", url.trim_end_matches('/').to_string()),
        ("ANTHROPIC_AUTH_TOKEN", key.filter(|k| !k.is_empty()).unwrap_or("local").to_string()),
        ("ANTHROPIC_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", m),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".into()),
        ("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1".into()),
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".into()),
        ("CLAUDE_CODE_AUTO_COMPACT_WINDOW", (context * 3 / 4).max(100_000).to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "16000".into()),
        ("ANTHROPIC_CUSTOM_HEADERS", "x-micrinf-effort: low".into()),
    ]
}

/// `v` as one shell word (single-quoted when it has anything but [A-Za-z0-9_./:@%+=,-]).
fn shell_word(v: &str) -> String {
    if !v.is_empty() && v.chars().all(|c| c.is_ascii_alphanumeric() || "_./:@%+=,-".contains(c)) {
        v.to_string()
    } else {
        format!("'{}'", v.replace('\'', "'\\''"))
    }
}

/// A server bound to every interface is reached on the loopback address.
fn client_url(url: &str) -> String {
    url.trim_end_matches('/').replace("://0.0.0.0", "://127.0.0.1").replace("://[::]", "://127.0.0.1")
}

/// Writes `text` to `path` (0600: it may hold the API key), through a temporary file.
fn write_private(path: &Path, text: &str) -> Result<()> {
    if let Some(d) = path.parent() {
        std::fs::create_dir_all(d).with_context(|| format!("creating {}", d.display()))?;
    }
    let tmp = path.with_extension(format!("json.{}", std::process::id()));
    {
        let mut f = std::fs::OpenOptions::new().create(true).write(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(text.as_bytes())?;
    }
    std::fs::rename(&tmp, path).with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

pub fn run(a: ConnectArgs) -> Result<()> {
    let App::ClaudeCode = a.app;
    let dir = daemon::state_dir(a.state_dir.as_deref());
    // the running server (state file or $MICRINF_SERVER), unless --url names another one
    let running = match &a.url {
        Some(u) => {
            let key = a.api_key.clone().or_else(|| std::env::var("MICRINF_API_KEY").ok());
            micrinf_server::api::client::probe(u.trim_end_matches('/'), key.as_deref(), Duration::from_secs(3))
                .map(|s| (u.clone(), key, s))
        }
        None => daemon::find_running(&dir).map(|r| (r.file.url.clone(), r.file.api_key.clone(), r.status)),
    };
    let (url, key, model, server_context) = match &running {
        Some((u, k, s)) => (
            u.clone(),
            a.api_key.clone().or_else(|| k.clone()),
            s.get("model_id").and_then(|v| v.as_str()).unwrap_or(brand::MODEL_ID).to_string(),
            s.get("max_context").and_then(|v| v.as_u64()).map(|c| c as usize).filter(|&c| c > 0),
        ),
        None => (
            a.url
                .clone()
                .or_else(daemon::server_env)
                .unwrap_or_else(|| format!("http://127.0.0.1:{}", brand::DEFAULT_PORT)),
            a.api_key.clone().or_else(|| std::env::var("MICRINF_API_KEY").ok()),
            brand::MODEL_ID.to_string(),
            None,
        ),
    };
    let url = client_url(&url);
    let context = a.context.or(server_context).unwrap_or(CLAUDE_MIN_CONTEXT);
    let env = claude_env(&url, key.as_deref(), &model, context);
    let mut notes = Vec::new();
    if running.is_none() {
        notes.push(format!(
            "no server answers at {url} now: start one with `{} start -- --max-context 131072` (the settings assume a \
             context of {context})",
            brand::CLI
        ));
    }
    if context < CLAUDE_MIN_CONTEXT {
        notes.push(format!(
            "the context is {context} tokens; Claude Code needs 128K or more: `{} context 128K`",
            brand::CLI
        ));
    }
    if a.print_env {
        for (k, v) in &env {
            println!("export {k}={}", shell_word(v));
        }
        for n in notes {
            eprintln!("note: {n}");
        }
        return Ok(());
    }
    let path = daemon::home_dir().join("claude-code.json");
    let doc = serde_json::json!({
        "env": env.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect::<serde_json::Map<_, _>>()
    });
    write_private(&path, &(serde_json::to_string_pretty(&doc)? + "\n"))?;
    println!("wrote {} (server {url}, context {context})", path.display());
    for n in notes {
        println!("note: {n}");
    }
    println!("start Claude Code with:\n  claude --settings {}", shell_word(&path.to_string_lossy()));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claude_code_env() {
        let env = claude_env("http://127.0.0.1:8484/", None, "qwen4-35b-a3b", 131072);
        let get = |k: &str| env.iter().find(|(n, _)| *n == k).map(|(_, v)| v.as_str());
        assert_eq!(get("ANTHROPIC_BASE_URL"), Some("http://127.0.0.1:8484"));
        assert_eq!(get("ANTHROPIC_AUTH_TOKEN"), Some("local"));
        assert_eq!(get("CLAUDE_CODE_AUTO_COMPACT_WINDOW"), Some("100000"));
        assert_eq!(get("ANTHROPIC_CUSTOM_HEADERS"), Some("x-micrinf-effort: low"));
        let env = claude_env("http://h:1", Some("sk"), "m", 262144);
        assert_eq!(env[1].1, "sk");
        assert_eq!(env[9].1, "196608");
        assert_eq!(client_url("http://0.0.0.0:8484/"), "http://127.0.0.1:8484");
        assert_eq!(shell_word("x-micrinf-effort: low"), "'x-micrinf-effort: low'");
    }
}
