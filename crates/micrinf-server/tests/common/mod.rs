//! Shared test setup: a minimal model directory for the fake model (tokenizer + chat template only; no weights).
//!
//! `tests/fixtures/model/` holds the model's chat template and its tokenizer.json gzip-compressed (the plain file is
//! 13 MB); [`model_dir`] unpacks them once into a temporary directory laid out like a downloaded model
//! (`tokenizer/tokenizer.json`, `tokenizer/chat_template.jinja`).
#![allow(dead_code)]
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

fn fixtures() -> PathBuf {
    // also used by the tests of crates/micrinf (through `#[path]`)
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../micrinf-server/tests/fixtures/model")
}

/// The test model directory (created on first use; shared by every test binary of this crate).
pub fn model_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let gz = fixtures().join("tokenizer.json.gz");
        let size = std::fs::metadata(&gz).expect("tests/fixtures/model/tokenizer.json.gz").len();
        let dir = std::env::temp_dir().join(format!("micrinf-test-model-{size}"));
        let tdir = dir.join("tokenizer");
        std::fs::create_dir_all(&tdir).unwrap();
        install(&tdir.join("chat_template.jinja"), |tmp| {
            std::fs::copy(fixtures().join("chat_template.jinja"), tmp).map(|_| ())
        });
        install(&tdir.join("tokenizer.json"), |tmp| {
            let out = std::fs::File::create(tmp)?;
            let st = Command::new("gzip").arg("-dc").arg(&gz).stdout(out).status()?;
            if st.success() {
                Ok(())
            } else {
                Err(std::io::Error::other(format!("gzip -dc {} failed", gz.display())))
            }
        });
        dir
    })
    .clone()
}

/// A model directory whose model also has a vision part (`vision/`: empty files, the fake model reads none): the
/// server then takes images. Shares the tokenizer and template of [`model_dir`].
pub fn vision_model_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let base = model_dir();
        let dir = base.with_file_name(format!("{}-vision", base.file_name().unwrap().to_string_lossy()));
        let _ = std::fs::create_dir_all(dir.join("vision"));
        for f in ["config.json", "vision.safetensors"] {
            let p = dir.join("vision").join(f);
            if !p.is_file() {
                std::fs::write(&p, b"{}").unwrap();
            }
        }
        let link = dir.join("tokenizer");
        if !link.exists() {
            // (test binaries may race: the loser's error is fine when the link is there)
            let _ = std::os::unix::fs::symlink(base.join("tokenizer"), &link);
        }
        dir
    })
    .clone()
}

/// Writes `path` through a temporary file and a rename (test binaries may race), unless it already exists.
fn install(path: &Path, write: impl FnOnce(&Path) -> std::io::Result<()>) {
    if path.is_file() {
        return;
    }
    let tmp = path.with_extension(format!("tmp-{}-{:?}", std::process::id(), std::thread::current().id()));
    write(&tmp).unwrap_or_else(|e| panic!("creating {}: {e}", path.display()));
    std::fs::rename(&tmp, path).unwrap();
}

pub fn tokenizer_json() -> PathBuf {
    model_dir().join("tokenizer/tokenizer.json")
}

pub fn chat_template() -> PathBuf {
    model_dir().join("tokenizer/chat_template.jinja")
}

/// The value after `--api-key` in a server's arguments.
pub fn api_key<'a>(args: &[&'a str]) -> Option<&'a str> {
    args.iter().position(|a| *a == "--api-key").and_then(|i| args.get(i + 1)).copied()
}

/// Waits until a started server's status says the model is ready (`base` is `http://host:port`; `key`: the server's
/// `--api-key`). The server listens before its engine thread has set up the model, so a status read right after
/// "listening on" may still say `loading` and `can_cancel: false`; every test server starts through this.
pub fn wait_ready(base: &str, key: Option<&str>) {
    use std::io::{Read, Write};
    let addr = base.trim_start_matches("http://");
    let t0 = std::time::Instant::now();
    loop {
        if let Ok(mut c) = std::net::TcpStream::connect(addr) {
            c.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
            let auth = key.map(|k| format!("x-api-key: {k}\r\n")).unwrap_or_default();
            let req = format!("GET /engine/v1/status HTTP/1.1\r\nHost: {addr}\r\n{auth}Connection: close\r\n\r\n");
            let mut body = String::new();
            if c.write_all(req.as_bytes()).is_ok() && c.read_to_string(&mut body).is_ok() {
                assert!(!body.contains("\"state\":\"failed\""), "the fake model did not start: {body}");
                if body.contains("\"state\":\"ready\"") {
                    return;
                }
            }
        }
        assert!(t0.elapsed().as_secs() < 30, "the server was not ready after 30 s");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// The server's status (`url`: /engine/v1/status) once `done` holds for it: an answer goes out just before the server
/// counts its request as done and writes down what it did. At most 5 s; the caller checks the result.
pub async fn status_when(url: &str, done: impl Fn(&serde_json::Value) -> bool) -> serde_json::Value {
    let start = std::time::Instant::now();
    loop {
        let st: serde_json::Value = reqwest::get(url).await.unwrap().json().await.unwrap();
        if done(&st) || start.elapsed() > std::time::Duration::from_secs(5) {
            return st;
        }
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}
