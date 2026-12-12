//! Names shown to users and used for files, in one place (the product rename touches this file and the
//! `[[bin]]` names in Cargo.toml only).

/// The chat / daemon CLI (`<CLI> serve|stop|status`, `<CLI> -p "..."`).
pub const CLI: &str = "micrinf";
/// Identifies this server in /engine/v1/status (clients check it before attaching to a port).
pub const SERVER_ID: &str = "micrinf";
/// Home directory under ~ (server.json, server.log, start.lock, `cache/`, `models/`); `$MICRINF_HOME` overrides it.
pub const HOME_DIR_NAME: &str = ".micrinf";
pub const HOME_ENV: &str = "MICRINF_HOME";
/// Linux: environment variable for the models directory (default `<home>/models`)
#[cfg(not(target_os = "macos"))]
pub const MODELS_DIR_ENV: &str = "MICRINF_MODELS_DIR";
/// The former state directory under ~/.cache (a server started there is still found).
pub const LEGACY_STATE_DIR_NAME: &str = "micrinf";
/// Environment variable that overrides the state directory.
pub const STATE_DIR_ENV: &str = "MICRINF_STATE_DIR";
/// The model: its Hugging Face repository (`micrinf download`) and its directory under `<home>/models/`.
#[cfg(target_os = "macos")]
pub const MODEL_REPO: &str = "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac";
#[cfg(target_os = "macos")]
pub const MODEL_DIR_NAME: &str = "Qwen4-35B-A3B-Trellis-3.8bit-Mac";
/// Linux (CUDA engine): the same 3.8-bit model, packaged for the CUDA engine
#[cfg(not(target_os = "macos"))]
pub const MODEL_REPO: &str = "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda";
#[cfg(not(target_os = "macos"))]
pub const MODEL_DIR_NAME: &str = "Qwen4-35B-A3B-Trellis-3.8bit-Cuda";
/// The published models (`micrinf download --repo`, the app's model choice): repository and a short description.
/// Same architecture and engine; the first is [`MODEL_REPO`].
#[cfg(target_os = "macos")]
pub const MODELS: &[(&str, &str)] = &[
    (MODEL_REPO, "3.8-bit experts (default): about 42 GB on disk, about 22 GB of memory at 64K"),
    (
        "Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac",
        "4-bit experts: about 44 GB on disk, about 23.5 GB of memory at 64K, slightly closer to the original",
    ),
    ("Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac", "3-bit experts: about 32 GB on disk, about 18 GB of memory at 64K"),
    (
        "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac",
        "2.5-bit experts: about 30 GB on disk, about 15.5 GB of memory at 64K, the smallest",
    ),
    (
        "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac",
        "5.2-bit experts: about 47 GB on disk, about 27.5 GB of memory at 64K (48 GB Macs and up)",
    ),
    (
        "Micrinf/Qwen4-35B-A3B-Trellis-6bit-Mac",
        "6-bit experts: about 51 GB on disk, about 31 GB of memory at 64K (48 GB Macs and up)",
    ),
];
#[cfg(not(target_os = "macos"))]
pub const MODELS: &[(&str, &str)] = &[(MODEL_REPO, "3.8-bit experts (default): about 43 GB on disk")];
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
