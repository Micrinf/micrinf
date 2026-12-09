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
