//! Names shown to users and used for files, in one place (the product rename touches this file and the
//! `[[bin]]` names in Cargo.toml only).

/// The chat / daemon CLI (`<CLI> serve|stop|status`, `<CLI> -p "..."`).
pub const CLI: &str = "micrinf";
/// Identifies this server in /engine/v1/status (clients check it before attaching to a port).
pub const SERVER_ID: &str = "micrinf";
/// The home directory (`~/.micrinf`: server.json, server.log, start.lock, `cache/`, `models/`, app.json) is overridden
/// by this variable.
pub const HOME_ENV: &str = micrinf_models::HOME_ENV;
/// Linux: environment variable for the models directory (default `<home>/models`)
#[cfg(not(target_os = "macos"))]
pub const MODELS_DIR_ENV: &str = micrinf_models::MODELS_DIR_ENV;
/// Environment variable that overrides the state directory.
pub const STATE_DIR_ENV: &str = "MICRINF_STATE_DIR";
/// The default model's Hugging Face repository (its directory: `<home>/models/<name>`). The published models
/// (`micrinf download --repo`, the model choices) are `micrinf_models::MODELS`.
pub const MODEL_REPO: &str = micrinf_models::DEFAULT.repo;
/// Words for the machine, its OS and its GPU API in memory messages ("this Mac", "macOS", "Metal" on the Mac)
#[cfg(target_os = "macos")]
pub const THIS_MACHINE: &str = "this Mac";
#[cfg(target_os = "macos")]
pub const OS_NAME: &str = "macOS";
#[cfg(target_os = "macos")]
pub const GPU_API: &str = "Metal";
#[cfg(not(target_os = "macos"))]
pub const THIS_MACHINE: &str = "this machine";
#[cfg(not(target_os = "macos"))]
pub const OS_NAME: &str = "Linux";
#[cfg(not(target_os = "macos"))]
pub const GPU_API: &str = "CUDA";
/// The engine's name in the status and the state file: `metal` (Linux: the CUDA engine, `cuda`)
pub fn engine_label(kind: &str) -> &str {
    if kind == "metal" && cfg!(not(target_os = "macos")) {
        "cuda"
    } else {
        kind
    }
}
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
