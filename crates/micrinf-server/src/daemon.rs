//! The resident server as a background daemon: state file, start (detached), stop, status.
//!
//! State directory (`--state-dir`, `$MICRINF_STATE_DIR`, default the home directory `$MICRINF_HOME` or `~/.micrinf`):
//!   * `server.json` - written by `serve` once it listens: pid, url, model, engine (0600: may hold the API key);
//!     removed when it exits;
//!   * `server.log`  - stdout / stderr of a daemon started in the background;
//!   * `start.lock`  - held while a client starts a daemon (two clients starting at once share one server);
//!   * `cache/lm4-*.bin` - the engine's 4-bit lm_head copy when the model has none (built at the first start, see
//!     micrinf-engine `EngineOpts::cache_dir`).
//!
//! The home directory also holds the model (`models/`, `micrinf download`).
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{anyhow, bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::brand;
use crate::client;

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).filter(|p| !p.is_empty()).map(PathBuf::from)
}

/// `$MICRINF_HOME`, else `~/.micrinf`.
pub fn home_dir() -> PathBuf {
    micrinf_models::home()
}

/// The models directory (`micrinf download`, the default model): `<home>/models`. Linux: `$MICRINF_MODELS_DIR`
/// overrides it (e.g. the model on a fast local disk, the binaries and settings in a home on a network drive).
pub fn models_dir() -> PathBuf {
    micrinf_models::models_dir()
}

/// `--state-dir`, else `$MICRINF_STATE_DIR`, else the home directory.
pub fn state_dir(over: Option<&Path>) -> PathBuf {
    over.map(Path::to_path_buf).or_else(|| env_dir(brand::STATE_DIR_ENV)).unwrap_or_else(home_dir)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ServerFile {
    pub pid: u32,
    /// http://host:port
    pub url: String,
    pub model_id: String,
    pub model_dir: Option<PathBuf>,
    /// metal | fake
    pub engine: String,
    pub max_context: usize,
    pub started_unix: u64,
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
    /// the server's `serve` options (None: not known, e.g. an older server; empty: none, all defaults);
    /// [`restart_args`]
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub args: Option<Vec<String>>,
}

/// The `serve` options to restart the server of `f` with: its own options with `set` applied (each `(option,
/// aliases, value)` replaces every form of the option: `--o v` and `--o=v`). Like any restart, a context resized at
/// run time goes back to the server's `--max-context`. None when the server's options are not known.
pub fn restart_args(f: &ServerFile, set: &[(&str, &[&str], String)]) -> Option<Vec<String>> {
    let mut v = f.args.clone()?;
    for (opt, aliases, val) in set {
        let names: Vec<&str> = std::iter::once(*opt).chain(aliases.iter().copied()).collect();
        let mut out = Vec::with_capacity(v.len() + 2);
        let mut it = v.into_iter();
        while let Some(a) = it.next() {
            if names.contains(&a.as_str()) {
                it.next(); // its value
            } else if !names.iter().any(|n| a.starts_with(&format!("{n}="))) {
                out.push(a);
            }
        }
        out.extend([opt.to_string(), val.clone()]);
        v = out;
    }
    Some(v)
}

pub fn now_unix() -> u64 {
    SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

pub fn server_file(dir: &Path) -> PathBuf {
    dir.join("server.json")
}

pub fn log_file(dir: &Path) -> PathBuf {
    dir.join("server.log")
}

pub fn read_server_file(dir: &Path) -> Option<ServerFile> {
    serde_json::from_str(&std::fs::read_to_string(server_file(dir)).ok()?).ok()
}

pub fn write_server_file(dir: &Path, f: &ServerFile) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let tmp = dir.join(format!("server.json.{}", std::process::id()));
    {
        let mut out = std::fs::OpenOptions::new().create(true).write(true).truncate(true).mode(0o600).open(&tmp)?;
        out.write_all(serde_json::to_string_pretty(f)?.as_bytes())?;
    }
    std::fs::rename(&tmp, server_file(dir))?;
    Ok(())
}

/// Remove the state file if it still describes process `pid`.
pub fn remove_server_file(dir: &Path, pid: u32) {
    if read_server_file(dir).map(|f| f.pid == pid).unwrap_or(false) {
        let _ = std::fs::remove_file(server_file(dir));
    }
}

/// The executable of process `pid` (None: gone, or not readable).
fn process_exe(pid: u32) -> Option<PathBuf> {
    #[cfg(target_os = "macos")]
    {
        let mut buf = vec![0u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
        // SAFETY: proc_pidpath writes at most `buffersize` bytes into the buffer and returns the length
        let n = unsafe { libc::proc_pidpath(pid as libc::c_int, buf.as_mut_ptr().cast(), buf.len() as u32) };
        if n <= 0 {
            return None;
        }
        buf.truncate(n as usize);
        Some(PathBuf::from(String::from_utf8_lossy(&buf).into_owned()))
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::fs::read_link(format!("/proc/{pid}/exe")).ok()
    }
}

/// Process `pid` runs a Micrinf binary (the CLI's `serve`, or micrinf-server): what `stop` may signal. A stale state
/// file's pid can name another program once the server is gone (pid reuse).
pub fn is_server_process(pid: u32) -> bool {
    process_exe(pid).is_some_and(|p| is_server_exe(&p))
}

fn is_server_exe(p: &Path) -> bool {
    // (not the app, micrinf-app: it never serves)
    p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n == brand::CLI || n == "micrinf-server")
}

pub fn pid_alive(pid: u32) -> bool {
    if pid == 0 {
        return false;
    }
    // SAFETY: signal 0 only checks for existence / permission
    let r = unsafe { libc::kill(pid as libc::pid_t, 0) };
    r == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// A server that answers: its state file and its status.
#[derive(Debug, Clone)]
pub struct Running {
    pub file: ServerFile,
    pub status: Value,
}

/// Linux: `MICRINF_SERVER`, the URL of a server started elsewhere (e.g. in a Docker container) that the CLI attaches
/// to instead of the state file's (`MICRINF_API_KEY`: its key). Always None on macOS.
pub fn server_env() -> Option<String> {
    #[cfg(not(target_os = "macos"))]
    {
        std::env::var("MICRINF_SERVER")
            .ok()
            .map(|s| s.trim().trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
    }
    #[cfg(target_os = "macos")]
    {
        None
    }
}

/// The server at `MICRINF_SERVER`, if it answers.
fn find_env(url: &str) -> Option<Running> {
    let key = std::env::var("MICRINF_API_KEY").ok().filter(|k| !k.is_empty());
    let status = client::probe(url, key.as_deref(), Duration::from_secs(3))?;
    let s = |k: &str| status.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let u = |k: &str| status.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
    let file = ServerFile {
        pid: u("pid") as u32,
        url: url.to_string(),
        model_id: s("model_id").unwrap_or_default(),
        model_dir: s("model_dir").map(PathBuf::from),
        engine: s("engine").unwrap_or_default(),
        max_context: u("max_context") as usize,
        started_unix: 0,
        version: s("version").unwrap_or_default(),
        api_key: key,
        args: None,
    };
    Some(Running { file, status })
}

/// How the CLI reaches its server (Linux; always [`Mode::Native`] on macOS): `MICRINF_SERVER` (or `--server`) names a
/// server started elsewhere, which the CLI only attaches to; `"mode": "docker"` in `<home>/config.json` (written by
/// install.sh --docker) is the Docker server of `<home>/docker/compose.yaml`, which the CLI starts and stops
/// (`docker compose up -d` / `stop`); otherwise the CLI runs `micrinf-server` itself.
#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    Native,
    Docker { profile: String, url: String, compose: PathBuf },
    Remote(String),
}

impl Mode {
    /// "native", "docker (rtx)", "remote <url>"
    pub fn label(&self) -> String {
        match self {
            Mode::Native => "native".into(),
            Mode::Docker { profile, .. } => format!("docker ({profile})"),
            Mode::Remote(u) => format!("remote {u}"),
        }
    }

    fn url(&self) -> Option<&str> {
        match self {
            Mode::Native => None,
            Mode::Docker { url, .. } | Mode::Remote(url) => Some(url),
        }
    }
}

/// The [`Mode`] of this CLI.
pub fn mode() -> Mode {
    #[cfg(not(target_os = "macos"))]
    {
        if let Some(u) = server_env() {
            return Mode::Remote(u);
        }
        let cfg: Option<Value> =
            std::fs::read_to_string(home_dir().join("config.json")).ok().and_then(|t| serde_json::from_str(&t).ok());
        if let Some(c) = cfg.filter(|c| c.get("mode").and_then(|m| m.as_str()) == Some("docker")) {
            let s = |k: &str| c.get(k).and_then(|v| v.as_str()).map(str::to_string);
            return Mode::Docker {
                profile: s("profile").unwrap_or_else(|| "rtx".into()),
                url: s("url")
                    .map(|u| u.trim_end_matches('/').to_string())
                    .unwrap_or_else(|| format!("http://127.0.0.1:{}", brand::DEFAULT_PORT)),
                compose: s("compose").map(PathBuf::from).unwrap_or_else(|| home_dir().join("docker/compose.yaml")),
            };
        }
    }
    Mode::Native
}

/// Runs `docker compose -f <compose> --profile <profile> <verb...>`; Ok(the command), Err naming it.
fn docker_compose(compose: &Path, profile: &str, verb: &[&str]) -> Result<String> {
    let mut args = vec!["compose".to_string(), "-f".into(), compose.to_string_lossy().into_owned()];
    args.extend(["--profile".to_string(), profile.to_string()]);
    args.extend(verb.iter().map(|v| v.to_string()));
    let text = format!("docker {}", args.join(" "));
    let st = Command::new("docker")
        .args(&args)
        .stdout(Stdio::null())
        .status()
        .with_context(|| format!("running `{text}`"))?;
    if !st.success() {
        bail!("`{text}` failed ({st})");
    }
    Ok(text)
}

/// The server described by the state file, if its process lives and answers. A stale file is removed. (Linux: the
/// server at `MICRINF_SERVER` instead, when set.)
pub fn find_running(dir: &Path) -> Option<Running> {
    if let Some(url) = mode().url() {
        return find_env(url);
    }
    find_in(dir)
}

fn find_in(dir: &Path) -> Option<Running> {
    let f = read_server_file(dir)?;
    if !pid_alive(f.pid) {
        let _ = std::fs::remove_file(server_file(dir));
        return None;
    }
    let status = client::probe(&f.url, f.api_key.as_deref(), Duration::from_secs(3))?;
    (status.get("pid").and_then(|p| p.as_u64()) == Some(f.pid as u64)).then_some(Running { file: f, status })
}

/// Exclusive lock held while starting a daemon (released on drop).
pub struct StartLock(#[allow(dead_code)] std::fs::File);

pub fn lock_start(dir: &Path) -> Result<StartLock> {
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("start.lock"))?;
    use std::os::fd::AsRawFd;
    // SAFETY: flock on an fd we own; blocks until the other starter is done
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX) } != 0 {
        bail!("locking {}: {}", dir.join("start.lock").display(), std::io::Error::last_os_error());
    }
    Ok(StartLock(f))
}

/// Last `n` lines of the daemon log.
pub fn log_tail(dir: &Path, n: usize) -> Vec<String> {
    let Ok(mut f) = std::fs::File::open(log_file(dir)) else { return vec![] };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(16 * 1024)));
    let mut s = String::new();
    let _ = f.read_to_string(&mut s);
    let lines: Vec<String> = s.lines().filter(|l| !l.trim().is_empty()).map(str::to_string).collect();
    lines[lines.len().saturating_sub(n)..].to_vec()
}

/// Start `<this binary> serve <args...>` in the background: own session (no terminal signals), stdin closed,
/// output appended to `server.log`. Returns its pid.
pub fn spawn_daemon(dir: &Path, serve_args: &[String]) -> Result<u32> {
    std::fs::create_dir_all(dir)?;
    let log = log_file(dir);
    if std::fs::metadata(&log).map(|m| m.len() > 8 << 20).unwrap_or(false) {
        let _ = std::fs::rename(&log, dir.join("server.log.1"));
    }
    let out = std::fs::OpenOptions::new().create(true).append(true).open(&log)?;
    let err = out.try_clone()?;
    let exe = std::env::current_exe().context("locating this binary")?;
    let mut cmd = Command::new(exe);
    cmd.arg("serve").args(serve_args).stdin(Stdio::null()).stdout(out).stderr(err);
    // SAFETY: setsid is async-signal-safe; detaches the daemon from our terminal and process group
    unsafe {
        cmd.pre_exec(|| {
            libc::setsid();
            Ok(())
        });
    }
    let mut child = cmd.spawn().context("starting the server")?;
    let pid = child.id();
    // reap it if it exits while we run (no zombie that would look alive)
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(pid)
}

/// Wait until the daemon `pid` has written the state file and answers.
pub fn wait_started(dir: &Path, pid: u32, timeout: Duration) -> Result<Running> {
    let t0 = Instant::now();
    loop {
        if let Some(f) = read_server_file(dir).filter(|f| f.pid == pid) {
            if let Some(status) = client::probe(&f.url, f.api_key.as_deref(), Duration::from_secs(2)) {
                return Ok(Running { file: f, status });
            }
        }
        if !pid_alive(pid) {
            let tail = log_tail(dir, 8).join("\n  ");
            bail!("the server exited during start-up; {}:\n  {tail}", log_file(dir).display());
        }
        if t0.elapsed() > timeout {
            bail!(
                "the server (pid {pid}) did not start listening within {:.0}s; see {}",
                timeout.as_secs_f64(),
                log_file(dir).display()
            );
        }
        std::thread::sleep(Duration::from_millis(50));
    }
}

/// The running daemon, or a new one started with `serve_args`. Returns (server, started now).
pub fn ensure_running(dir: &Path, serve_args: &[String], timeout: Duration) -> Result<(Running, bool)> {
    if let Some(r) = find_running(dir) {
        return Ok((r, false));
    }
    match mode() {
        Mode::Native => {}
        Mode::Remote(url) => bail!(
            "no {} server answers at MICRINF_SERVER={url} (attach only: start it where it runs)",
            brand::SERVER_ID
        ),
        // Linux, install.sh --docker: the container starts on demand
        Mode::Docker { profile, url, compose } => {
            eprintln!("{}: starting the server in Docker (`{} stop` stops it)…", brand::CLI, brand::CLI);
            docker_compose(&compose, &profile, &["up", "-d"])?;
            let t0 = Instant::now();
            loop {
                if let Some(r) = find_env(&url) {
                    return Ok((r, true));
                }
                if t0.elapsed() > timeout.max(Duration::from_secs(120)) {
                    bail!("the Docker server does not answer at {url} yet: see `docker logs micrinf`");
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
    }
    let _lock = lock_start(dir)?;
    // somebody else may have started one while we waited for the lock
    if let Some(r) = find_running(dir) {
        return Ok((r, false));
    }
    let pid = spawn_daemon(dir, serve_args)?;
    Ok((wait_started(dir, pid, timeout)?, true))
}

/// Stop the daemon: ask it to shut down, then SIGTERM / SIGKILL if it does not exit within `timeout`.
pub fn stop(dir: &Path, timeout: Duration) -> Result<String> {
    match mode() {
        Mode::Native => {}
        Mode::Remote(url) => {
            return Ok(format!(
                "the server at MICRINF_SERVER={url} was not started here: stop it where it runs (Docker: `docker stop \
                 micrinf`)"
            ))
        }
        Mode::Docker { profile, compose, .. } => {
            let cmd = docker_compose(&compose, &profile, &["stop"])?;
            return Ok(format!("stopped the Docker server container ({cmd})"));
        }
    }
    let Some(f) = read_server_file(dir) else { return Ok("not running".into()) };
    if !pid_alive(f.pid) {
        let _ = std::fs::remove_file(server_file(dir));
        return Ok(format!("not running (removed the stale state file of pid {})", f.pid));
    }
    // a stale state file whose pid now names another program (pid reuse): never signal it
    if !is_server_process(f.pid) && client::probe(&f.url, f.api_key.as_deref(), Duration::from_secs(2)).is_none() {
        let _ = std::fs::remove_file(server_file(dir));
        return Ok(format!(
            "not running (removed the stale state file: pid {} is another program, not signalled)",
            f.pid
        ));
    }
    // what it holds wired (macOS: its locked memory), to wait for its release after the exit
    let held = memory_held(&f);
    let asked = client::RemoteEngine::new(&f.url, f.api_key.clone()).shutdown().is_ok();
    let wait = |t: Duration| {
        let t0 = Instant::now();
        while pid_alive(f.pid) && t0.elapsed() < t {
            std::thread::sleep(Duration::from_millis(50));
        }
        !pid_alive(f.pid)
    };
    let how = if asked && wait(timeout) {
        "stopped"
    } else {
        // signals only to our own server's process (checked again: the pid may have been reused meanwhile)
        if !is_server_process(f.pid) {
            bail!("pid {} did not exit and is not a {} server process: not signalled", f.pid, brand::CLI);
        }
        // SAFETY: kill(2) has no memory-safety preconditions (the pid is the one in the state file, checked to be
        // our server process just above; its result is observed through pid_alive)
        unsafe { libc::kill(f.pid as libc::pid_t, libc::SIGTERM) };
        if wait(Duration::from_secs(5)) {
            "stopped (SIGTERM)"
        } else {
            if !is_server_process(f.pid) {
                bail!("pid {} is no longer a {} server process: not signalled", f.pid, brand::CLI);
            }
            // SAFETY: as above
            unsafe { libc::kill(f.pid as libc::pid_t, libc::SIGKILL) };
            if !wait(Duration::from_secs(5)) {
                return Err(anyhow!("pid {} did not exit", f.pid));
            }
            "killed (SIGKILL)"
        }
    };
    remove_server_file(dir, f.pid);
    let mut msg = format!("{how} the server (pid {}, {})", f.pid, f.url);
    if let Some((locked, before)) = held {
        // the kernel frees a large wired process some time after its exit: a server started before that cannot lock
        // its own memory (the wiring limit counts every wired page; seen as "0 MB GPU buffers locked" after a restart)
        let t0 = Instant::now();
        let ok = wait_released(locked, before, MEMORY_WAIT, wired_now, std::thread::sleep);
        let s = t0.elapsed().as_secs_f64();
        msg += &if ok {
            format!("; its memory was released ({s:.1} s)")
        } else {
            format!("; its memory was not released within {s:.0} s")
        };
    }
    Ok(msg)
}

/// Longest wait for a stopped server's memory ([`wait_released`]).
const MEMORY_WAIT: Duration = Duration::from_secs(15);

/// The server's locked bytes (its status) and the system's wired bytes now (macOS; None: unknown or nothing locked).
fn memory_held(f: &ServerFile) -> Option<(u64, u64)> {
    let st = client::probe(&f.url, f.api_key.as_deref(), Duration::from_secs(2))?;
    let locked = st.get("memory_locked_bytes").and_then(|v| v.as_u64()).filter(|&l| l > 0)?;
    Some((locked, wired_now()?))
}

#[cfg(target_os = "macos")]
fn wired_now() -> Option<u64> {
    micrinf_engine::mlock::system_wired()
}
#[cfg(not(target_os = "macos"))]
fn wired_now() -> Option<u64> {
    None
}

/// Waits until the system's wired memory (`wired`) is at least 3/4 of `locked` below `before` (what a stopped server
/// had locked has been freed), then until it stops falling (the rest of its wiring), at most `limit` in all. Returns
/// whether the first condition was met (an unknown reading counts as released).
fn wait_released(
    locked: u64,
    before: u64,
    limit: Duration,
    mut wired: impl FnMut() -> Option<u64>,
    mut sleep: impl FnMut(Duration),
) -> bool {
    const STEP: Duration = Duration::from_millis(100);
    let target = before.saturating_sub(locked / 4 * 3);
    let steps = (limit.as_millis() / STEP.as_millis()).max(1) as usize;
    let mut released = false;
    let mut last = u64::MAX;
    for _ in 0..steps {
        let Some(w) = wired() else { return true };
        if released && w + (64 << 20) > last {
            // no longer falling
            return true;
        }
        released |= w <= target;
        last = w;
        sleep(STEP);
    }
    released
}

pub fn fmt_bytes(b: u64) -> String {
    let gb = b as f64 / (1u64 << 30) as f64;
    if gb >= 1.0 {
        format!("{gb:.1} GB")
    } else {
        format!("{:.0} MB", b as f64 / (1u64 << 20) as f64)
    }
}

pub fn fmt_duration(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m{:02}s", s / 60, s % 60)
    } else {
        format!("{}h{:02}m", s / 3600, (s % 3600) / 60)
    }
}

/// Human-readable status; the bool says whether a server runs.
/// The language mode of a server whose model offers both (`korean` / `global`), from its status; None for a model
/// with one mode (or an older server).
pub fn mode_text(status: &Value) -> Option<&str> {
    let modes = status.get("lang_modes").and_then(|m| m.as_array()).map_or(0, |m| m.len());
    status.get("lang_mode").and_then(|m| m.as_str()).filter(|_| modes > 1)
}

pub fn status_text(dir: &Path) -> (String, bool) {
    let (text, running) = status_lines(dir);
    #[cfg(not(target_os = "macos"))]
    let text = format!("mode {}\n{text}", mode().label());
    (text, running)
}

fn status_lines(dir: &Path) -> (String, bool) {
    let Some(r) = find_running(dir) else {
        let mut text = format!("not running (state dir {})", dir.display());
        if let Err(e) = crate::model::resolve(None) {
            text += &format!("\n{e}");
        }
        return (text, false);
    };
    let s = &r.status;
    let get = |k: &str| s.get(k).cloned().unwrap_or(Value::Null);
    let state = get("state").as_str().unwrap_or("?").to_string();
    let mut lines = vec![format!("running · pid {} · {}", r.file.pid, r.file.url)];
    lines.push(format!(
        "model {} · engine {}{} · {}",
        get("model_id").as_str().unwrap_or("?"),
        get("engine").as_str().unwrap_or("?"),
        mode_text(s).map(|m| format!(" · mode {m}")).unwrap_or_default()
            + &s.get("speculate").and_then(|m| m.as_str()).map(|m| format!(" · speculative {m}")).unwrap_or_default(),
        get("model_dir").as_str().unwrap_or("-")
    ));
    let mut st = match state.as_str() {
        "ready" => format!("ready (loaded in {:.1}s)", get("load_s").as_f64().unwrap_or(0.0)),
        "failed" => format!("failed: {}", get("error").as_str().unwrap_or("?")),
        other => other.to_string(),
    };
    if get("busy").as_bool() == Some(true) {
        st.push_str(" · generating");
    }
    let queued = get("queued").as_u64().unwrap_or(0);
    if queued > 0 {
        st.push_str(&format!(" · {queued} queued"));
    }
    lines.push(format!(
        "state {st} · up {} · {} requests served · thermal {}",
        fmt_duration(get("uptime_s").as_f64().unwrap_or(0.0)),
        get("requests").as_u64().unwrap_or(0),
        get("thermal_state").as_str().unwrap_or("?")
    ));
    let mut estimate =
        get("memory_estimate_bytes").as_u64().map(|e| format!(" (estimate {})", fmt_bytes(e))).unwrap_or_default();
    if let Some(l) = get("memory_locked_bytes").as_u64() {
        estimate += &if l > 0 { format!(", {} locked", fmt_bytes(l)) } else { ", not locked".to_string() };
    }
    lines.push(format!(
        "memory {}{estimate} · context {} / {} tokens (live) · {} slots",
        get("memory_bytes").as_u64().map(fmt_bytes).unwrap_or_else(|| "?".into()),
        get("live_tokens").as_u64().map(|t| t.to_string()).unwrap_or_else(|| "?".into()),
        get("max_context").as_u64().unwrap_or(0),
        get("slots").as_u64().unwrap_or(0)
    ));
    // a conversation beyond memory (SSD tier) makes the requests run one at a time for now
    if let Some(note) = get("one_at_a_time").get("note").and_then(|n| n.as_str()) {
        lines.push(note.to_string());
    }
    // active requests (more than one sequence: --max-concurrency)
    if let Some(seqs) = get("sequences").as_array().filter(|a| a.len() > 1) {
        let busy: Vec<&Value> =
            seqs.iter().filter(|q| q.get("state").and_then(|s| s.as_str()).is_some_and(|s| s != "idle")).collect();
        lines.push(format!("active requests {} of {}", busy.len(), seqs.len()));
        for q in busy {
            let n = |k: &str| q.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
            let state = q.get("state").and_then(|v| v.as_str()).unwrap_or("?");
            // how far the prompt is read while it is (blocked: waiting for KV room)
            let progress = match state {
                "prefill" if n("prompt_tokens") > 0 => {
                    format!(" {}%", ((n("reused_tokens") + n("prefilled_tokens")) * 100 / n("prompt_tokens")).min(100))
                }
                "blocked" => " (waiting for memory)".to_string(),
                _ => String::new(),
            };
            lines.push(format!(
                "  seq {} · req#{} [{}] {} · {state}{progress} · prompt {} ({} reused) · {} generated",
                n("seq"),
                n("req_id"),
                q.get("label").and_then(|v| v.as_str()).unwrap_or("-"),
                q.get("priority").and_then(|v| v.as_str()).unwrap_or("-"),
                n("prompt_tokens"),
                n("reused_tokens"),
                n("gen_tokens"),
            ));
        }
    }
    let last = get("last");
    let timing = last.get("timing").and_then(|t| serde_json::from_value::<crate::timing::Timing>(t.clone()).ok());
    if let Some(mut t) = timing {
        let reused = last.get("reused_tokens").and_then(|v| v.as_u64()).unwrap_or(0);
        if t.cached_tokens == 0 && reused > 0 {
            t.cached_tokens = reused as usize;
        }
        lines.push(format!("last reply {} | reused {reused}", crate::timing::done_line(&t)));
    } else if let Some(g) = last.get("gen_tokens").and_then(|g| g.as_u64()) {
        let f = |k: &str| last.get(k).and_then(|v| v.as_f64()).unwrap_or(0.0);
        lines.push(format!(
            "last reply {g} tokens at {:.1} tok/s · prefill {:.0} tokens at {:.0} tok/s · {:.0} reused from the cache",
            f("decode_tok_s"),
            f("prefill_tokens"),
            f("prefill_tok_s"),
            f("reused_tokens")
        ));
    }
    (lines.join("\n"), true)
}

#[cfg(test)]
mod tests {
    use super::wait_released;
    use std::path::Path;
    use std::time::Duration;

    /// only Micrinf binaries are signalled by `stop`; this test process is not one, an unknown pid has no executable
    #[test]
    fn server_process_check() {
        assert!(super::is_server_exe(Path::new("/Applications/Micrinf.app/Contents/MacOS/micrinf")));
        assert!(super::is_server_exe(Path::new("/tmp/t/release/micrinf-server")));
        assert!(!super::is_server_exe(Path::new("/usr/bin/vim")));
        assert!(!super::is_server_exe(Path::new("/Applications/Micrinf.app/Contents/MacOS/micrinf-app")));
        let me = super::process_exe(std::process::id()).expect("own executable");
        assert!(me.is_absolute(), "{me:?}");
        assert!(super::process_exe(0x7fff_fff0).is_none());
    }

    /// A restart keeps the server's options and replaces the given ones in every spelling.
    #[test]
    fn restart_keeps_the_options() {
        let mut f = super::ServerFile {
            pid: 1,
            url: "http://127.0.0.1:8484".into(),
            model_id: "m".into(),
            model_dir: None,
            engine: "metal".into(),
            max_context: 131072,
            started_unix: 0,
            version: "0".into(),
            api_key: None,
            args: None,
        };
        let mode = |m: &str| [("--mode", &["--lm-head"][..], m.to_string())];
        assert_eq!(super::restart_args(&f, &mode("global")), None, "options unknown (older server)");
        // a server started without options: known, all defaults
        f.args = Some(vec![]);
        assert_eq!(super::restart_args(&f, &mode("global")).unwrap(), ["--mode", "global"]);
        let back: super::ServerFile = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
        assert_eq!(back.args, Some(vec![]));
        f.args = Some(
            ["--port", "8484", "--lm-head", "a", "--max-context", "65536", "--mode=korean", "--kv-tier", "ssd"]
                .map(String::from)
                .to_vec(),
        );
        assert_eq!(
            super::restart_args(&f, &mode("global")).unwrap(),
            ["--port", "8484", "--max-context", "65536", "--kv-tier", "ssd", "--mode", "global"]
        );
        // the state file round-trips the options; older files have none
        let back: super::ServerFile = serde_json::from_str(&serde_json::to_string(&f).unwrap()).unwrap();
        assert_eq!(back, f);
        let old = r#"{"pid":1,"url":"u","model_id":"m","model_dir":null,"engine":"metal","max_context":1,"started_unix":0,"version":"0"}"#;
        assert!(serde_json::from_str::<super::ServerFile>(old).unwrap().args.is_none());
        // the mode shows in `micrinf status` only for a model with both
        let st = serde_json::json!({"lang_mode": "global", "lang_modes": ["korean", "global"]});
        assert_eq!(super::mode_text(&st), Some("global"));
        assert_eq!(super::mode_text(&serde_json::json!({"lang_mode": "korean", "lang_modes": ["korean"]})), None);
        assert_eq!(super::mode_text(&serde_json::json!({})), None);
    }

    const GB: u64 = 1 << 30;

    /// Runs `wait_released` over scripted readings; returns (released, readings taken).
    fn run(locked: u64, before: u64, readings: &[u64]) -> (bool, usize) {
        let mut i = 0;
        let r = wait_released(
            locked,
            before,
            Duration::from_secs(1),
            || {
                let w = readings.get(i).or(readings.last()).copied();
                i += 1;
                w
            },
            |_| {},
        );
        (r, i)
    }

    #[test]
    fn waits_for_a_stopped_server_memory() {
        // 22 GB locked, 26 GB wired while it ran: the kernel frees it over a few readings, then wiring settles
        let (ok, n) = run(22 * GB, 26 * GB, &[26 * GB, 25 * GB, 12 * GB, 5 * GB, 4 * GB, 4 * GB]);
        assert!(ok);
        assert_eq!(n, 6, "stops once the wiring no longer falls");
        // never released: gives up after the limit (10 readings of 100 ms in 1 s)
        assert_eq!(run(22 * GB, 26 * GB, &[26 * GB]), (false, 10));
        // already released at the first reading
        let (ok, n) = run(22 * GB, 26 * GB, &[4 * GB]);
        assert!(ok && n == 2, "{n}");
    }

    #[test]
    fn unknown_wiring_does_not_wait() {
        let mut calls = 0;
        assert!(wait_released(
            GB,
            2 * GB,
            Duration::from_secs(5),
            || {
                calls += 1;
                None
            },
            |_| panic!("no wait")
        ));
        assert_eq!(calls, 1);
    }
}
