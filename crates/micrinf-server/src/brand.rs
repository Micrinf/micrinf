//! Names shown to users and used for files, in one place (the product rename touches this file and the
//! `[[bin]]` names in Cargo.toml only).

/// The chat / daemon CLI (`<CLI> serve|stop|status`, `<CLI> -p "..."`).
pub const CLI: &str = "micrinf";
/// Identifies this server in /engine/v1/status (clients check it before attaching to a port).
pub const SERVER_ID: &str = "micrinf";
/// Home directory under ~ (server.json, server.log, start.lock, `cache/`, `models/`); `$MICRINF_HOME` overrides it.
pub const HOME_DIR_NAME: &str = ".micrinf";
pub const HOME_ENV: &str = "MICRINF_HOME";
/// The former state directory under ~/.cache (a server started there is still found).
pub const LEGACY_STATE_DIR_NAME: &str = "micrinf";
/// Environment variable that overrides the state directory.
pub const STATE_DIR_ENV: &str = "MICRINF_STATE_DIR";
/// The model: its Hugging Face repository (`micrinf download`) and its directory under `<home>/models/`.
pub const MODEL_REPO: &str = "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac";
pub const MODEL_DIR_NAME: &str = "Qwen4-35B-A3B-Trellis-3.8bit-Mac";
/// The published models (`micrinf download --repo`, the app's model choice): repository and a short description.
/// Same architecture and engine; the first is [`MODEL_REPO`].
pub const MODELS: &[(&str, &str)] = &[
    (MODEL_REPO, "3.8-bit experts (default): about 42 GB on disk, about 22 GB of memory at 64K"),
    (
        "Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac",
        "4-bit experts: about 44 GB on disk, about 23.5 GB of memory at 64K, slightly closer to the original",
    ),
];
/// Model id reported by default.
pub const MODEL_ID: &str = "qwen4-35b-a3b";
pub const DISPLAY_NAME: &str = "Qwen4 35B-A3B (local)";
/// Assistant label in the TUI.
pub const ASSISTANT: &str = "Qwen4";
/// Default port of `serve` (and of the daemon the chat starts). Not 8080: Zed takes any server on :8080 for llama.cpp.
/// Clients find a running server through its state file, so a daemon on another port (an older default) is still found.
pub const DEFAULT_PORT: u16 = 8484;
/// Default KV capacity in tokens (`--max-context` of serve and chat)
pub const DEFAULT_MAX_CONTEXT: usize = 65536;
