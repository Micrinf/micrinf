//! Micrinf for macOS: one window with a WKWebView (wry + tao) showing a static page embedded in the binary.
//! The page holds the conversation and the queue; this process attaches to (or starts) the resident server and
//! streams replies from its OpenAI-compatible endpoint. Messages: page -> app through `window.ipc.postMessage`
//! (JSON `{cmd, ...}`), app -> page through `window.micrinf([events])`.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
mod chat;
mod connect;
mod docsearch;
mod menu;
mod ocr;
mod quick;
mod server;
mod settings;
mod window;

use server::daemon;

/// `--menubar-only` and `--state-dir <dir>` (given by `micrinf start` when it opens the app as a menu bar item).
fn parse_args() -> (bool, Option<String>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let menubar_only = args.iter().any(|a| a == "--menubar-only");
    let state_dir = args.iter().enumerate().find_map(|(i, a)| match a.strip_prefix("--state-dir") {
        Some("") => args.get(i + 1).cloned(),
        Some(v) => v.strip_prefix('=').map(String::from),
        None => None,
    });
    (menubar_only, state_dir)
}

fn main() {
    // the reading helper (see ocr/helper.rs): the first thing, before the app does anything
    if std::env::args().nth(1).as_deref() == Some("--read-documents") {
        std::process::exit(ocr::helper::child::main());
    }
    let (menubar_only, state_dir) = parse_args();
    if let Some(d) = state_dir.filter(|d| !d.is_empty()) {
        // before any thread starts: the state file, the log and the CLI runs all follow it
        std::env::set_var("MICRINF_STATE_DIR", d);
    }
    // held while the app runs, so `micrinf start` does not open a second menu bar item
    let _app_lock = match daemon::lock_app() {
        Ok(f) => Some(f),
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && menubar_only => {
            return;
        }
        Err(_) => None,
    };
    window::run(menubar_only);
}

/// Standard base64 (for the header mark's data: URL; no crate needed for 5 KB).
fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
    }
}
