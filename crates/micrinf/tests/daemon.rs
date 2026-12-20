//! The resident server as a daemon, driven through the `micrinf` binary with the fake model: start / status /
//! attach (one-shot) / cancel / stop, the start-up checks, and opening the menu bar app.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
#[path = "../../micrinf-server/tests/common/mod.rs"]
mod common;

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::time::{Duration, Instant};

use serde_json::Value;

struct Env {
    state: PathBuf,
    log: PathBuf,
}

impl Env {
    fn new(name: &str) -> Env {
        let state = std::env::temp_dir().join(format!("micrinf-daemon-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&state);
        std::fs::create_dir_all(&state).unwrap();
        let log = state.join("fake.jsonl");
        Env { state, log }
    }

    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_micrinf"));
        c.args(args)
            .env("MICRINF_STATE_DIR", &self.state)
            .env("MICRINF_FAKE_LOG", &self.log)
            .env("MICRINF_FAKE_TOKEN_DELAY_MS", "5")
            // never open the real Micrinf.app from a test (see menubar_item_opens_with_start)
            .env("MICRINF_NO_MENUBAR", "1")
            .env("MICRINF_APP_SETTINGS", self.state.join("app.json"))
            // models/ in the test's folder (never the user's), and no download can reach Hugging Face
            .env("MICRINF_HOME", &self.state)
            .env("HOME", &self.state)
            .env_remove("MICRINF_MODELS_DIR")
            .env("HF_ENDPOINT", "http://127.0.0.1:9")
            // no update check (a request to api.github.com) from a test
            .env("MICRINF_NO_UPDATE_CHECK", "1")
            .env_remove("MICRINF_MODEL")
            // the memory checks see a 64 GB Mac whatever runs the test (CI runners have a few GB)
            .env("MICRINF_WORKING_SET", (48u64 << 30).to_string())
            .env_remove("MICRINF_APP")
            .env_remove("RUST_LOG")
            .stdin(Stdio::null());
        c
    }

    fn run(&self, args: &[&str]) -> Output {
        self.cmd(args).output().unwrap()
    }

    fn run_stdin(&self, args: &[&str], input: &str) -> Output {
        let mut child =
            self.cmd(args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
        // (a program that ends without reading its input closes the pipe, maybe before this)
        if let Err(e) = child.stdin.take().unwrap().write_all(input.as_bytes()) {
            assert_eq!(e.kind(), std::io::ErrorKind::BrokenPipe, "{e}");
        }
        child.wait_with_output().unwrap()
    }

    fn server_file(&self) -> Option<Value> {
        serde_json::from_str(&std::fs::read_to_string(self.state.join("server.json")).ok()?).ok()
    }

    /// End reasons the fake logged, in order.
    fn ends(&self) -> Vec<String> {
        std::fs::read_to_string(&self.log)
            .unwrap_or_default()
            .lines()
            .map(|l| serde_json::from_str::<Value>(l).unwrap())
            .filter(|c| c["cmd"] == "end")
            .map(|c| c["reason"].as_str().unwrap().to_string())
            .collect()
    }
}

impl Drop for Env {
    fn drop(&mut self) {
        // never leave a daemon behind
        let _ = self.run(&["stop", "--timeout", "5"]);
        let _ = std::fs::remove_dir_all(&self.state);
    }
}

fn text(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn pid_alive(pid: u32) -> bool {
    // SAFETY: signal 0 only checks that the process exists; no memory is involved
    unsafe { libc::kill(pid as libc::pid_t, 0) == 0 }
}

fn root_args() -> Vec<String> {
    vec!["--model".into(), common::model_dir().to_string_lossy().into_owned()]
}

#[test]
fn start_status_attach_cancel_stop() {
    let e = Env::new("life");
    let root = root_args();
    let root: Vec<&str> = root.iter().map(String::as_str).collect();

    let o = e.run(&["status"]);
    assert_eq!(o.status.code(), Some(1));
    assert!(text(&o.stdout).contains("not running"), "{o:?}");

    // start in the background: returns once it listens
    let mut args = vec!["start", "--"];
    args.extend(&root);
    args.extend(["--fake", "--port", "0"]);
    let o = e.run(&args);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stdout).starts_with("started server pid "), "{}", text(&o.stdout));
    let f = e.server_file().expect("state file");
    let pid = f["pid"].as_u64().unwrap() as u32;
    assert!(pid_alive(pid));
    // a second start finds it
    let o = e.run(&args);
    assert!(text(&o.stdout).starts_with("already running"), "{}", text(&o.stdout));

    let o = e.run(&["status"]);
    assert!(o.status.success());
    let s = text(&o.stdout);
    assert!(s.contains(&format!("running · pid {pid} · {}", f["url"].as_str().unwrap())), "{s}");
    assert!(s.contains("engine fake") && s.contains("state ready") && s.contains("memory "), "{s}");

    // a second server on the same state dir refuses to start
    let mut sargs = vec!["serve"];
    sargs.extend(&root);
    sargs.extend(["--fake", "--port", "0"]);
    let o = e.run(&sargs);
    assert!(!o.status.success());
    assert!(text(&o.stderr).contains("already running"), "{}", text(&o.stderr));

    // one-shot through the daemon
    let mut p = root.clone();
    p.extend(["-p", "hello", "-v"]);
    let o = e.run(&p);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert_eq!(text(&o.stdout), "Hello! How can I help?\n");
    // the stats line (-v): `0.1s | Prefill … T/s (24 toks/ 0 cached) | Gen … T/s (8 toks)`
    assert!(text(&o.stderr).contains("| Prefill ") && text(&o.stderr).contains("| Gen "), "{}", text(&o.stderr));
    assert_eq!(e.ends(), vec!["eos"]);

    // without a terminal, the chat points to -p
    let o = e.run_stdin(&root, "hello\n");
    assert!(!o.status.success());
    assert!(text(&o.stderr).contains("micrinf -p"), "{}", text(&o.stderr));

    // Ctrl+C on a one-shot cancels the job on the server
    let mut p = root.clone();
    let long = format!("FAKE_REPLY<<t</think>{}>>", "word ".repeat(2000));
    p.extend(["-p", long.as_str()]);
    let mut child = e.cmd(&p).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().unwrap();
    let mut first = [0u8; 4];
    child.stdout.as_mut().unwrap().read_exact(&mut first).unwrap(); // the answer streams
                                                                    // SAFETY: kill(2) of our own child (not reaped yet, so the pid is still its own)
    unsafe { libc::kill(child.id() as libc::pid_t, libc::SIGINT) };
    assert_eq!(child.wait().unwrap().code(), Some(130));
    // the server's end record says "cancelled" (the reply of 2000 words would run for 10 s more)
    let t0 = Instant::now();
    while e.ends().len() < 2 && t0.elapsed() < Duration::from_secs(5) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(e.ends().last().map(String::as_str), Some("cancelled"), "{:?}", e.ends());

    // the context size changes without a restart; status shows it
    let o = e.run(&["context", "32K"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert!(text(&o.stdout).starts_with("context 65536 -> 32768 tokens"), "{}", text(&o.stdout));
    assert!(text(&e.run(&["status"]).stdout).contains(" / 32768 tokens (live)"));
    let o = e.run(&["context"]);
    assert!(text(&o.stdout).starts_with("context 32768 tokens"), "{}", text(&o.stdout));
    let o = e.run(&["context", "3M"]);
    assert!(!o.status.success());

    // stop: graceful, unloads (the process exits), the state file is gone
    let o = e.run(&["stop"]);
    assert!(o.status.success());
    assert!(text(&o.stdout).starts_with(&format!("stopped the server (pid {pid}")), "{}", text(&o.stdout));
    assert!(!pid_alive(pid));
    assert!(e.server_file().is_none());
    let o = e.run(&["status"]);
    assert_eq!(o.status.code(), Some(1));
    let o = e.run(&["stop"]);
    assert_eq!(text(&o.stdout).trim(), "not running");
}

#[test]
fn one_shot_in_process_and_startup_checks() {
    let e = Env::new("checks");
    // no server: -p runs in-process (here the fake)
    let mut args = root_args();
    args.extend(["--engine", "fake", "-p", "hello"].map(String::from));
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let o = e.run(&args);
    assert!(o.status.success(), "{}", text(&o.stderr));
    assert_eq!(text(&o.stdout), "Hello! How can I help?\n");
    assert!(e.server_file().is_none());

    // an incomplete model directory: a friendly error, no server
    let model = e.state.join("my-model");
    std::fs::create_dir_all(model.join("tokenizer")).unwrap();
    let o = e.run(&["serve", "--model", model.to_str().unwrap(), "--port", "0"]);
    assert!(!o.status.success());
    let err = text(&o.stderr);
    assert!(
        err.contains("start-up checks failed") && err.contains("incomplete") && err.contains("d4p-rows4/experts.bin"),
        "{err}"
    );
    assert!(err.contains("--skip-checks"), "{err}");
    // -p with no server runs in-process: it fails on the incomplete directory without starting a daemon
    let o = e.run(&["--model", model.to_str().unwrap(), "-p", "hello"]);
    assert!(!o.status.success());
    assert!(e.server_file().is_none());
    assert!(!Path::new(&e.state.join("server.log")).exists(), "no daemon was started");
}

/// Without `--model` (and `$MICRINF_MODEL`), `start` uses the remembered model (`model_dir` in the app's settings
/// file: the app's choice or the first run's); `--model` still wins.
#[test]
fn start_uses_the_app_model_choice() {
    let e = Env::new("appmodel");
    let model = common::model_dir();
    std::fs::write(e.state.join("app.json"), serde_json::json!({"model_dir": model}).to_string()).unwrap();
    let o = e.run(&["start", "--", "--fake", "--port", "0"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let s = text(&e.run(&["status"]).stdout);
    assert!(s.contains(&format!("· {}", std::path::absolute(&model).unwrap().display())), "{s}");
    assert!(e.run(&["stop"]).status.success());
    // a folder that is gone and no model installed: status says how to download one
    std::fs::write(e.state.join("app.json"), r#"{"model_dir": "/nonexistent/gone-model"}"#).unwrap();
    let s = text(&e.run(&["status"]).stdout);
    assert!(s.contains("no model is downloaded yet") && s.contains(micrinf_server::run::brand::MODEL_REPO), "{s}");
}

/// The remembered folder is gone: a published model fully downloaded in `<home>/models` starts instead, with no
/// question, and is remembered from then on.
#[test]
fn start_falls_back_to_an_installed_model() {
    let e = Env::new("installed");
    // an "installed" 5.2-bit model: the fixture's tokenizer and placeholders for the weights (the fake engine)
    let m = micrinf_models::MODELS.iter().find(|m| m.label == "5.2-bit").unwrap_or(micrinf_models::DEFAULT);
    let dir = e.state.join("models").join(m.name());
    std::fs::create_dir_all(dir.join("d4p-rows4")).unwrap();
    for f in ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    for file in micrinf_models::edition_files(m) {
        let path = dir.join(file);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, b"x").unwrap();
    }
    copy_dir(&common::model_dir().join("tokenizer"), &dir.join("tokenizer"));
    std::fs::write(e.state.join("app.json"), r#"{"model_dir": "/nonexistent/gone-model", "port": 9999}"#).unwrap();
    let o = e.run(&["start", "--", "--fake", "--port", "0"]);
    assert!(o.status.success(), "{}", text(&o.stderr));
    let s = text(&e.run(&["status"]).stdout);
    assert!(s.contains(&format!("· {}", std::path::absolute(&dir).unwrap().display())), "{s}");
    assert!(e.run(&["stop"]).status.success());
    // remembered, the other settings kept
    let saved: Value = serde_json::from_str(&std::fs::read_to_string(e.state.join("app.json")).unwrap()).unwrap();
    assert_eq!(saved["model_dir"].as_str(), Some(dir.to_str().unwrap()));
    assert_eq!(saved["port"], 9999);
}

/// No model at all and no terminal (a script, CI, a pipe): nothing is downloaded; the error lists the
/// `micrinf download --repo` commands of the published models.
#[test]
fn no_model_without_a_terminal_downloads_nothing() {
    let e = Env::new("nomodel");
    for args in [&["-p", "hello"][..], &["start"], &["serve", "--port", "0"]] {
        let o = e.run_stdin(args, "\n");
        assert!(!o.status.success(), "{args:?}");
        let err = text(&o.stderr);
        assert!(err.contains("no model is downloaded yet"), "{args:?}: {err}");
        assert!(err.contains(&format!("download --repo {}", micrinf_server::run::brand::MODEL_REPO)), "{err}");
        assert!(!err.contains("Which one"), "no question without a terminal: {err}");
    }
    assert!(!e.state.join("models").exists(), "nothing was downloaded");
    assert!(e.server_file().is_none());
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for f in std::fs::read_dir(from).unwrap().flatten() {
        if f.file_type().unwrap().is_dir() {
            copy_dir(&f.path(), &to.join(f.file_name()));
        } else {
            std::fs::copy(f.path(), to.join(f.file_name())).unwrap();
        }
    }
}

/// `micrinf start` opens the app as a menu bar item (`--menubar-only --state-dir <dir>`) unless it runs already
/// (holds `<state dir>/app.lock`), `--no-menubar`, `$MICRINF_NO_MENUBAR` or the app setting says not to. The app is
/// a stand-in script here (`$MICRINF_APP` naming an executable runs it directly).
#[test]
fn menubar_item_opens_with_start() {
    use std::os::unix::fs::PermissionsExt;
    let e = Env::new("menubar");
    let calls = e.state.join("app-calls.txt");
    let app = e.state.join("fake-app.sh");
    std::fs::write(&app, format!("#!/bin/sh\necho \"$@\" >> '{}'\n", calls.display())).unwrap();
    std::fs::set_permissions(&app, std::fs::Permissions::from_mode(0o755)).unwrap();
    let calls_now =
        || std::fs::read_to_string(&calls).unwrap_or_default().lines().map(String::from).collect::<Vec<_>>();
    let wait_calls = |n: usize| {
        let t0 = Instant::now();
        while calls_now().len() < n && t0.elapsed() < Duration::from_secs(5) {
            std::thread::sleep(Duration::from_millis(20));
        }
        calls_now()
    };
    let start = |extra: &[&str], envs: &[(&str, &str)]| {
        let mut args = vec!["start"];
        args.extend(extra);
        args.push("--");
        let root = root_args();
        let mut c = e.cmd(&args);
        c.args(&root).args(["--fake", "--port", "0"]).env_remove("MICRINF_NO_MENUBAR").env("MICRINF_APP", &app);
        for (k, v) in envs {
            c.env(k, v);
        }
        let o = c.output().unwrap();
        assert!(o.status.success(), "{}", text(&o.stderr));
        text(&o.stdout)
    };

    // started: the app is opened for this state directory
    let out = start(&[], &[]);
    assert!(out.contains("menu bar status: "), "{out}");
    let c = wait_calls(1);
    assert_eq!(c, vec![format!("--menubar-only --state-dir {}", e.state.display())]);

    // --no-menubar, $MICRINF_NO_MENUBAR and the app setting turn it off (the server runs already: start says so)
    let out = start(&["--no-menubar"], &[]);
    assert!(out.starts_with("already running") && !out.contains("menu bar"), "{out}");
    start(&[], &[("MICRINF_NO_MENUBAR", "1")]);
    std::fs::write(e.state.join("app.json"), r#"{"menubar_with_cli": false}"#).unwrap();
    start(&[], &[]);
    std::fs::remove_file(e.state.join("app.json")).unwrap();

    // an app that runs already (it holds the lock) is not opened again
    let lock =
        std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(e.state.join("app.lock")).unwrap();
    lock.lock().unwrap();
    let out = start(&[], &[]);
    assert!(!out.contains("menu bar"), "{out}");
    drop(lock);

    // the app missing: nothing special
    let out = start(&[], &[("MICRINF_APP", "/nonexistent/Micrinf.app")]);
    assert!(!out.contains("menu bar"), "{out}");

    // already running but no app: start opens it; none of the starts above did (the app script runs on its own, so
    // give a late call the time to show)
    start(&[], &[]);
    wait_calls(2);
    std::thread::sleep(Duration::from_millis(300));
    assert_eq!(calls_now().len(), 2);
}
