//! The menu bar status item for a server started from the command line (`micrinf start`, or a chat that starts the
//! server): if Micrinf.app is installed and not already running for this state directory, open it as a menu bar
//! item only (`--menubar-only`: no window, no Dock icon; it attaches to the server and quits a few seconds after
//! the server stops). Nothing is printed when the app is not found.
//!
//! The app holds an exclusive `flock` on `<state dir>/app.lock` while it runs (a normal launch too), so a held lock
//! means "already running". Turned off by `--no-menubar`, `$MICRINF_NO_MENUBAR=1`, or the app setting
//! `menubar_with_cli: false` (`~/.micrinf/app.json`, or `$MICRINF_APP_SETTINGS`).
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Path of the app to open: a `.app` bundle (opened with `open -g -a`) or an executable (run directly).
pub const APP_ENV: &str = "MICRINF_APP";
/// Set (to anything but `0`) to never open the app.
pub const OFF_ENV: &str = "MICRINF_NO_MENUBAR";
const APP_BUNDLE: &str = "Micrinf.app";
const APP_EXE: &str = "micrinf-app";
/// The lock the app holds while it runs (in the state directory it watches).
pub const LOCK_FILE: &str = "app.lock";

fn user_home() -> PathBuf {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"))
}

fn is_bundle(p: &Path) -> bool {
    p.join("Contents/MacOS").join(APP_EXE).is_file()
}

/// Micrinf.app: `$MICRINF_APP`, the bundle this binary is in, `target/Micrinf.app` next to a development build
/// (`target/release/micrinf`), then `/Applications` and `~/Applications`.
pub fn find_app() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os(APP_ENV).filter(|p| !p.is_empty()).map(PathBuf::from) {
        return (is_bundle(&p) || p.is_file()).then_some(p);
    }
    let mut candidates = vec![];
    if let Some(exe) = std::env::current_exe().ok().and_then(|e| e.canonicalize().ok()) {
        let dir = exe.parent().map(Path::to_path_buf).unwrap_or_default();
        // <X>.app/Contents/MacOS/micrinf
        if let Some(b) = dir.parent().and_then(Path::parent).filter(|b| b.extension().is_some_and(|e| e == "app")) {
            candidates.push(b.to_path_buf());
        }
        // <repo>/target/{release,debug}/micrinf -> <repo>/target/Micrinf.app (tools/bundle-macos-app.sh)
        if dir.file_name().is_some_and(|n| n == "release" || n == "debug") {
            if let Some(t) = dir.parent() {
                candidates.push(t.join(APP_BUNDLE));
            }
        }
    }
    candidates.push(Path::new("/Applications").join(APP_BUNDLE));
    candidates.push(user_home().join("Applications").join(APP_BUNDLE));
    candidates.into_iter().find(|p| is_bundle(p))
}

/// The app's settings file (`~/.micrinf/app.json`, or `$MICRINF_APP_SETTINGS`), if it reads.
fn app_settings() -> Option<serde_json::Value> {
    let path = std::env::var_os("MICRINF_APP_SETTINGS")
        .filter(|p| !p.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| user_home().join(".micrinf/app.json"));
    std::fs::read_to_string(path).ok().and_then(|t| serde_json::from_str(&t).ok())
}

/// The app setting (`menubar_with_cli`, default on), read from the app's settings file.
fn setting_on() -> bool {
    app_settings().and_then(|v| v.get("menubar_with_cli")?.as_bool()).unwrap_or(true)
}

/// The model folder chosen in the app (`model_dir` in its settings file), if it is a folder: the CLI's default model
/// after `--model` and `$MICRINF_MODEL`.
pub fn app_model() -> Option<PathBuf> {
    let dir = PathBuf::from(app_settings()?.get("model_dir")?.as_str()?);
    dir.is_dir().then_some(dir)
}

/// Whether the menu bar item should be opened (`--no-menubar` gives `no_flag`).
pub fn enabled(no_flag: bool) -> bool {
    let env_off = std::env::var(OFF_ENV).map(|v| !v.is_empty() && v != "0").unwrap_or(false);
    !no_flag && !env_off && setting_on()
}

/// An app (menu bar only or a normal launch) runs for the state directory `dir`: it holds `dir/app.lock`.
pub fn app_running(dir: &Path) -> bool {
    let Ok(f) = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join(LOCK_FILE)) else {
        return false;
    };
    // Ok: nobody holds it (released again when `f` is dropped)
    matches!(f.try_lock(), Err(std::fs::TryLockError::WouldBlock))
}

/// Open `app` as a menu bar item for the server in `dir`, without waiting for it.
pub fn launch(app: &Path, dir: &Path) -> std::io::Result<()> {
    let args = ["--menubar-only".into(), "--state-dir".into(), dir.as_os_str().to_owned()];
    if is_bundle(app) {
        // LaunchServices: no Dock bounce, not in the foreground; `open` does not pass our environment, so the
        // variables the app reads are forwarded
        let mut cmd = Command::new("/usr/bin/open");
        cmd.arg("-g").arg("-a").arg(app);
        for var in ["MICRINF_HOME", "MICRINF_MODEL", "MICRINF_APP_SETTINGS", "MICRINF_CLI"] {
            if let Some(v) = std::env::var_os(var).filter(|v| !v.is_empty()) {
                let mut kv = std::ffi::OsString::from(format!("{var}="));
                kv.push(v);
                cmd.arg("--env").arg(kv);
            }
        }
        cmd.arg("--args").args(args);
        let out = cmd.stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::piped()).output()?;
        if !out.status.success() {
            return Err(std::io::Error::other(String::from_utf8_lossy(&out.stderr).trim().to_string()));
        }
        return Ok(());
    }
    // an executable (a development build, or a test stand-in): its own session, no terminal
    let mut cmd = Command::new(app);
    cmd.args(args).stdin(Stdio::null()).stdout(Stdio::null()).stderr(Stdio::null());
    // SAFETY: setsid is async-signal-safe; detaches the app from our terminal and process group
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn()?;
    // reap it if it exits while we run
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

/// After a server started (or was found) in `dir`: open the menu bar item when enabled, installed and not running.
/// Returns the app opened.
pub fn ensure(dir: &Path, no_flag: bool) -> Option<PathBuf> {
    if !enabled(no_flag) {
        return None;
    }
    let app = find_app()?;
    if app_running(dir) {
        return None;
    }
    match launch(&app, dir) {
        Ok(()) => Some(app),
        Err(e) => {
            eprintln!("{}: could not open {} for the menu bar: {e}", micrinf_server::brand::CLI, app.display());
            None
        }
    }
}
