//! Reading the documents that are ON for a chat happens in a short-lived helper process: the app's own binary started with
//! `--read-documents`, which locks itself so that it can read inside the folders of those documents and nothing else, and
//! returns plain data. The app never opens a document file for a chat itself; a flaw in reading or parsing a document
//! would find a process that can do nothing else. The review (the user looking at a document) reads through
//! [`super::sandbox`] in the app.
//!
//! The helper gets a cleared environment, no inherited files but stdin, stdout and stderr, and a time limit; its output is
//! size-limited and parsed by [`frames::decode`]. When it cannot be started, cannot lock itself, takes too long or sends
//! something wrong, nothing is read and the chat says the documents cannot be read.
pub mod child;
pub mod frames;
pub mod lock;

use std::io::{Read, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use frames::{Frame, MAX_TOTAL};

/// How long one run may take.
const TIME_LIMIT: Duration = Duration::from_secs(30);

/// The program started as the helper: this app's own binary (a test points it at the built binary).
fn helper_exe() -> Result<std::path::PathBuf, String> {
    // (a unit test is not the app: it uses the app's binary, built for the integration tests, in a folder above it)
    if cfg!(test) {
        let me = std::env::current_exe().map_err(|e| e.to_string())?;
        let found = me.ancestors().skip(1).map(|d| d.join("micrinf-app")).find(|b| b.is_file());
        return found.ok_or_else(|| "build the app first (cargo build -p micrinf-app)".to_string());
    }
    std::env::current_exe().map_err(|e| format!("cannot find the reading helper: {e}"))
}

/// Runs the helper for `request` (see [`child::Request`]) and returns what it sent.
pub fn run(request: &child::Request) -> Result<Vec<Frame>, String> {
    run_with(&helper_exe()?, request)
}

pub fn run_with(exe: &Path, request: &child::Request) -> Result<Vec<Frame>, String> {
    let body =
        serde_json::json!({"home": request.home, "load": request.load, "pictures": request.pictures}).to_string();
    let mut child = Command::new(exe)
        .arg("--read-documents")
        .env_clear()
        .current_dir("/")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start the reading helper: {e}"))?;
    let mut stdin = child.stdin.take().ok_or("no input for the reading helper")?;
    let writer = std::thread::spawn(move || {
        let _ = stdin.write_all(body.as_bytes());
    });
    let mut stdout = child.stdout.take().ok_or("no output from the reading helper")?;
    let mut stderr = child.stderr.take().ok_or("no output from the reading helper")?;
    let out = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = (&mut stdout).take(MAX_TOTAL + 2048).read_to_end(&mut v);
        v
    });
    let err = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = (&mut stderr).take(2048).read_to_end(&mut v);
        String::from_utf8_lossy(&v).trim().to_string()
    });
    let start = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(s)) => break s,
            Ok(None) if start.elapsed() > TIME_LIMIT => {
                let _ = child.kill();
                let _ = child.wait();
                return Err("reading the documents took too long".into());
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(5)),
            Err(e) => return Err(format!("the reading helper: {e}")),
        }
    };
    let _ = writer.join();
    let bytes = out.join().unwrap_or_default();
    let why = err.join().unwrap_or_default();
    if !status.success() {
        return Err(if why.is_empty() {
            "the reading helper stopped".into()
        } else {
            format!("the documents cannot be read: {why}")
        });
    }
    frames::decode(&bytes)
}
