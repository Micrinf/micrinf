//! Ready-to-paste configuration for other clients of the server, filled with its address, API key, model id and
//! context size. Formats follow the clients' documentation (checked December 2026):
//! - Zed: https://zed.dev/docs/ai/use-api-access (`language_models.openai_compatible`; the key comes from the
//!   provider settings UI or `<PROVIDER_ID>_API_KEY`) and https://zed.dev/docs/ai/agent-settings (`agent.default_model`)
//! - Claude Code: docs/api.md (environment variables)
pub(crate) mod jsonc;

use serde_json::{json, Value};

pub struct Target {
    /// e.g. http://127.0.0.1:8484
    pub url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub context: u64,
    pub max_output: u64,
    /// the model takes images (the server's `status.images`)
    pub images: bool,
}

fn pretty(v: &Value) -> String {
    serde_json::to_string_pretty(v).unwrap_or_default()
}

impl Target {
    /// The OpenAI-compatible base URL (`.../v1`).
    pub fn v1(&self) -> String {
        format!("{}/v1", self.url.trim_end_matches('/'))
    }

    fn key(&self) -> Option<String> {
        self.api_key.clone().filter(|k| !k.is_empty())
    }
}

/// Zed's `language_models.openai_compatible.micrinf` (no key: Zed reads MICRINF_API_KEY or its provider settings).
pub fn zed_provider(t: &Target) -> Value {
    json!({
        "api_url": t.v1(),
        "available_models": [{
            "name": t.model,
            "display_name": "Qwen4 35B-A3B (Micrinf)",
            "max_tokens": t.context,
            "max_output_tokens": t.max_output,
            "capabilities": {"tools": true, "images": t.images, "parallel_tool_calls": false, "prompt_cache_key": false}
        }]
    })
}

/// The `ANTHROPIC_CUSTOM_HEADERS` value that pins Claude Code's reasoning effort on the server (docs/api.md: the
/// effort is the first line of the prompt, so a switch between turns would re-prefill the whole conversation).
pub const CLAUDE_EFFORT_HEADER: &str = "x-micrinf-effort: low";

/// The smallest context for Claude Code: its 100K auto-compact window plus a reply (up to 16K) and some margin.
pub const CLAUDE_MIN_CONTEXT: u64 = 131072;

/// Claude Code's environment (docs/api.md), in order. The auto-compact window is 3/4 of the context, at least 100K
/// (Claude Code's minimum: it reads a smaller value as 100K), so Claude Code needs a context of [`CLAUDE_MIN_CONTEXT`].
pub fn claude_env(t: &Target) -> Vec<(&'static str, String)> {
    let m = t.model.clone();
    vec![
        ("ANTHROPIC_BASE_URL", t.url.trim_end_matches('/').to_string()),
        ("ANTHROPIC_AUTH_TOKEN", t.key().unwrap_or_else(|| "local".into())),
        ("ANTHROPIC_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_HAIKU_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_SONNET_MODEL", m.clone()),
        ("ANTHROPIC_DEFAULT_OPUS_MODEL", m),
        ("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1".into()),
        ("CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS", "1".into()),
        ("CLAUDE_CODE_ATTRIBUTION_HEADER", "0".into()),
        ("CLAUDE_CODE_AUTO_COMPACT_WINDOW", (t.context * 3 / 4).max(100_000).to_string()),
        ("CLAUDE_CODE_MAX_OUTPUT_TOKENS", "16000".into()),
        ("ANTHROPIC_CUSTOM_HEADERS", CLAUDE_EFFORT_HEADER.into()),
    ]
}

/// Claude Code's sandbox and permission settings (`claude --settings` file, next to `env`): shell commands run in
/// the macOS sandbox (Seatbelt: writes only inside the project, network only to the listed package registries)
/// without a prompt, edits in the project are accepted, and auto mode is off (its safety check needs a Claude
/// model). A command that has to leave the sandbox still asks.
pub fn claude_guard() -> Value {
    json!({
        "sandbox": {
            "enabled": true,
            "autoAllowBashIfSandboxed": true,
            "network": {"allowedDomains": [
                "crates.io", "index.crates.io", "static.crates.io",
                "pypi.org", "files.pythonhosted.org", "registry.npmjs.org"
            ]}
        },
        "permissions": {"defaultMode": "acceptEdits", "disableAutoMode": "disable"}
    })
}

/// `v` as one shell word (single-quoted when it has anything but [A-Za-z0-9_./:@%+=,-]).
fn shell_word(v: &str) -> String {
    if !v.is_empty() && v.chars().all(|c| c.is_ascii_alphanumeric() || "_./:@%+=,-".contains(c)) {
        v.to_string()
    } else {
        format!("'{}'", v.replace('\'', "'\\''"))
    }
}

/// `[{id, title, where, text, note}]` (Claude Code's also `context` and `min_context`: the page warns below it)
pub fn snippets(t: &Target) -> Vec<Value> {
    let v1 = t.v1();
    let key = t.key();
    let zed = json!({
        "language_models": {"openai_compatible": {"micrinf": zed_provider(t)}},
        "agent": {"default_model": {"provider": "micrinf", "model": t.model}}
    });
    let zed_note = match &key {
        Some(k) => format!("Zed asks for the API key in Agent settings (provider micrinf): enter {k}, or start Zed with MICRINF_API_KEY={k} set."),
        None => "If Zed asks for an API key (provider micrinf), enter any text, e.g. local: the server has no key.".to_string(),
    };
    let claude: String =
        claude_env(t).iter().map(|(k, v)| format!("export {k}={}\n", shell_word(v))).collect::<String>() + "claude";
    let mut out = vec![
        json!({"id": "zed", "title": "Zed", "where": "settings.json (Zed > Settings > Open Settings)", "text": pretty(&zed), "note": zed_note}),
        json!({"id": "claude", "title": "Claude Code", "where": "the shell that runs claude", "text": claude,
               "context": t.context, "min_context": CLAUDE_MIN_CONTEXT,
               "note": "Claude Code's system prompt is about 20K tokens; the first request prefills it, later ones reuse it. \
                        The x-micrinf-effort header pins the effort to low (Claude Code 2.1.227 or later): Claude Code's /effort then has no effect, \
                        and an effort switch no longer re-prefills the conversation."}),
    ];
    out.push(json!({"id": "curl", "title": "Any OpenAI-compatible client", "where": "base URL",
        "text": format!("{v1}{}", key.as_ref().map(|k| format!("\nAPI key: {k}")).unwrap_or_default()),
        "note": format!("Model id {} (any model name is accepted).", t.model)}));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snippets_are_valid_and_filled() {
        let t = Target {
            url: "http://127.0.0.1:9000".into(),
            api_key: Some("sk-1".into()),
            model: "qwen4-35b-a3b".into(),
            context: 65536,
            max_output: 32768,
            images: true,
        };
        let s = snippets(&t);
        let zed: Value = serde_json::from_str(s[0]["text"].as_str().unwrap()).unwrap();
        assert_eq!(zed["language_models"]["openai_compatible"]["micrinf"]["api_url"], "http://127.0.0.1:9000/v1");
        assert_eq!(zed["language_models"]["openai_compatible"]["micrinf"]["available_models"][0]["max_tokens"], 65536);
        assert!(s[0]["note"].as_str().unwrap().contains("sk-1"));
        assert_eq!(
            zed["language_models"]["openai_compatible"]["micrinf"]["available_models"][0]["capabilities"]["images"],
            true
        );
        let text_only = Target {
            url: "http://x".into(),
            api_key: None,
            model: "m".into(),
            context: 1,
            max_output: 1,
            images: false,
        };
        assert!(snippets(&text_only)[0]["text"].as_str().unwrap().contains("\"images\": false"));
        let ids: Vec<&str> = s.iter().map(|x| x["id"].as_str().unwrap()).collect();
        assert_eq!(ids, ["zed", "claude", "curl"]);
        let cc = s[1]["text"].as_str().unwrap();
        assert!(
            cc.contains("ANTHROPIC_BASE_URL=http://127.0.0.1:9000\n") && cc.contains("ANTHROPIC_AUTH_TOKEN=sk-1\n")
        );
        assert!(cc.contains("export ANTHROPIC_CUSTOM_HEADERS='x-micrinf-effort: low'\n"), "{cc}");
        assert!(cc.contains("export CLAUDE_CODE_AUTO_COMPACT_WINDOW=100000\n"), "{cc}");
        assert_eq!((s[1]["context"].as_u64(), s[1]["min_context"].as_u64()), (Some(65536), Some(131072)));
        let window = |context| {
            let x = Target {
                url: "http://x".into(),
                api_key: None,
                model: "m".into(),
                context,
                max_output: 1,
                images: false,
            };
            claude_env(&x).into_iter().find(|(k, _)| *k == "CLAUDE_CODE_AUTO_COMPACT_WINDOW").unwrap().1
        };
        // Claude Code's minimum is 100K
        assert_eq!([window(65536), window(131072), window(262144)], ["100000", "100000", "196608"]);
        let no_key = snippets(&Target { api_key: None, ..t });
        assert!(no_key[1]["text"].as_str().unwrap().contains("ANTHROPIC_AUTH_TOKEN=local"));
    }
}
