//! Finding, starting and stopping the resident server. The app never loads the model itself: it attaches to the
//! server named by the CLI's state file (`<state dir>/server.json`), or runs `micrinf start` (which runs the
//! CLI's start-up checks: Apple M5+, 32 GB, macOS 26, the model directory) and `micrinf stop`.
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

use serde::Serialize;
use serde_json::{json, Value};

use crate::http;

/// The CLI binary name and the server id in /engine/v1/status (see micrinf-server `src/brand.rs`).
pub const CLI: &str = "micrinf";
const SERVER_ID: &str = "micrinf";
const STATE_DIR_ENV: &str = "MICRINF_STATE_DIR";
const MODEL_ENV: &str = "MICRINF_MODEL";

fn home() -> PathBuf {
    std::env::var_os("HOME").map(PathBuf::from).unwrap_or_else(|| PathBuf::from("/tmp"))
}

/// Micrinf's home, as the CLI defines it: `$MICRINF_HOME`, else `~/.micrinf` (server.json, server.log, cache/,
/// models/, and the app's settings).
pub fn micrinf_home() -> PathBuf {
    match std::env::var_os("MICRINF_HOME").filter(|p| !p.is_empty()) {
        Some(p) => PathBuf::from(p),
        None => home().join(".micrinf"),
    }
}

/// A published model (micrinf-server `brand::MODELS`), for the model choice in Settings.
pub struct Model {
    pub repo: &'static str,
    /// in the Settings page, the menu bar item and the status line
    pub label: &'static str,
    /// the line under the label (English, Korean)
    pub note: (&'static str, &'static str),
    /// about the download size (`micrinf download` reports the exact total when it starts)
    pub bytes: u64,
    /// `d4p-rows4/experts.bin` (for the memory estimate while the model is not downloaded)
    pub experts: u64,
}

/// The first is the default (the first-run download).
pub const MODELS: &[Model] = &[
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac",
        label: "3.8-bit",
        note: ("default · about 22 GB of memory", "기본 · 메모리 약 22 GB"),
        bytes: 41_800_000_000,
        experts: 16_545_430_016,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-4bit-Mac",
        label: "4-bit",
        note: (
            "about 23.5 GB of memory · slightly closer to the original",
            "메모리 약 23.5 GB · 원본에 조금 더 가까움",
        ),
        bytes: 43_530_000_000,
        experts: 18_274_793_984,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac",
        label: "3-bit",
        note: (
            "about 18 GB of memory · smaller, more room for long context",
            "메모리 약 18 GB · 더 작음, 긴 문맥에 여유",
        ),
        bytes: 32_260_000_000,
        experts: 12_499_991_040,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac",
        label: "2.5-bit",
        note: ("about 15.5 GB of memory · the smallest", "메모리 약 15.5 GB · 가장 작음"),
        bytes: 29_760_000_000,
        experts: 9_999_989_248,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac",
        label: "5.2-bit",
        note: (
            "about 27.5 GB of memory · for Macs with 48 GB or more, closer to the original",
            "메모리 약 27.5 GB · 48 GB 이상 Mac용, 원본에 더 가까움",
        ),
        bytes: 47_420_000_000,
        experts: 22_169_991_680,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-6bit-Mac",
        label: "6-bit",
        note: (
            "about 31 GB of memory · for Macs with 48 GB or more, closest to the original",
            "메모리 약 31 GB · 48 GB 이상 Mac용, 원본에 가장 가까움",
        ),
        bytes: 50_600_000_000,
        experts: 25_352_681_984,
    },
];

impl Model {
    /// The folder name (the repository's name).
    pub fn name(&self) -> &'static str {
        self.repo.rsplit('/').next().unwrap_or(self.repo)
    }
    /// Where the download puts it: `~/.micrinf/models/<name>`.
    pub fn dir(&self) -> PathBuf {
        micrinf_home().join("models").join(self.name())
    }
}

/// The published model a folder holds, by its name.
pub fn known_model(dir: &Path) -> Option<&'static Model> {
    MODELS.iter().find(|m| dir.file_name().is_some_and(|n| n == m.name()))
}

/// Where the first-run download puts the model.
pub fn default_model_dir() -> PathBuf {
    MODELS[0].dir()
}

/// A complete model folder: the main files are there and no download is half done (`.part` files).
pub fn has_model(dir: &Path) -> bool {
    let files = ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"];
    files.iter().all(|f| dir.join(f).is_file()) && !has_part_files(dir)
}

fn has_part_files(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                _ if e.path().extension().is_some_and(|x| x == "part") => return true,
                _ => {}
            }
        }
    }
    false
}

/// The model choice in Settings: each published model, its folder, whether it is downloaded (else how much of it is,
/// and the free space), and which one `selected` (the folder the server starts with) is.
pub fn model_choices(selected: Option<&Path>) -> Value {
    let chosen = selected.and_then(known_model);
    MODELS
        .iter()
        .map(|m| {
            let is = chosen.is_some_and(|c| c.repo == m.repo);
            // the chosen folder may be elsewhere (the older ~/models/<name>, or a folder picked by hand)
            let dir = selected.filter(|_| is).map(Path::to_path_buf).unwrap_or_else(|| m.dir());
            let complete = has_model(&dir);
            json!({"repo": m.repo, "label": m.label, "note": [m.note.0, m.note.1], "size_bytes": m.bytes, "dir": dir,
                   "downloaded": complete, "partial_bytes": if complete { 0 } else { dir_bytes(&dir) },
                   "free_bytes": if complete { None } else { free_bytes(&dir) }, "selected": is})
        })
        .collect()
}

/// The model a server runs, for the menu bar and the status line: the published model's label, else the folder name.
pub fn model_label(model_dir: Option<&str>) -> Option<String> {
    let p = Path::new(model_dir?);
    Some(match known_model(p) {
        Some(m) => m.label.to_string(),
        None => p.file_name()?.to_string_lossy().into_owned(),
    })
}

/// The CLI's state directory (server.json, server.log): `$MICRINF_STATE_DIR`, else Micrinf's home; a server
/// started by an older CLI (state in `~/.cache/micrinf`) is still found when its files there are newer.
pub fn state_dir() -> PathBuf {
    if let Some(p) = std::env::var_os(STATE_DIR_ENV).filter(|p| !p.is_empty()) {
        return PathBuf::from(p);
    }
    let candidates = [micrinf_home(), home().join(".cache").join("micrinf")];
    let newest = |d: &PathBuf| {
        ["server.json", "server.log"]
            .iter()
            .filter_map(|f| std::fs::metadata(d.join(f)).and_then(|m| m.modified()).ok())
            .max()
    };
    candidates
        .iter()
        .filter_map(|d| newest(d).map(|t| (t, d)))
        .max_by_key(|(t, _)| *t)
        .map(|(_, d)| d.clone())
        .unwrap_or_else(|| candidates[0].clone())
}

/// The model directory: the app setting, else `$MICRINF_MODEL`, else `~/.micrinf/models/<model>` or the older
/// `~/models/<model>` if they hold a complete model ([`has_model`]; a half-done download is offered to resume instead).
pub fn model_dir() -> Option<PathBuf> {
    let set = crate::settings::load().model_dir.filter(|d| !d.is_empty()).map(PathBuf::from);
    let env = std::env::var_os(MODEL_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    let guess = [default_model_dir(), home().join("models").join(MODELS[0].name())].into_iter().find(|p| has_model(p));
    set.filter(|p| p.is_dir()).or(env).or(guess)
}

/// Free bytes on the volume that holds `p` (or its nearest existing parent), from `df -k`.
pub fn free_bytes(p: &Path) -> Option<u64> {
    let mut d = p;
    while !d.exists() {
        d = d.parent()?;
    }
    let out = Command::new("/bin/df").arg("-k").arg(d).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text.lines().nth(1)?;
    line.split_whitespace().nth(3)?.parse::<u64>().ok().map(|k| k * 1024)
}

/// Bytes already in `dir` (a partial download to resume). A `.part` downloaded in ranges has its full length from
/// the start (sparse), so a file counts the blocks written, if fewer than its length.
pub fn dir_bytes(dir: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let mut n = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                Ok(t) if t.is_file() => n += e.metadata().map(|m| m.len().min(m.blocks() * 512)).unwrap_or(0),
                _ => {}
            }
        }
    }
    n
}

/// The `micrinf` CLI: `$MICRINF_CLI`, next to this binary (the .app's Contents/MacOS, or target/release), or on
/// PATH (plus the usual Homebrew / cargo locations, which a Finder-launched app does not have on PATH).
pub fn find_cli() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("MICRINF_CLI").map(PathBuf::from).filter(|p| p.is_file()) {
        return Some(p);
    }
    if let Some(p) = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(CLI))).filter(|p| p.is_file())
    {
        return Some(p);
    }
    let mut dirs: Vec<PathBuf> =
        std::env::var_os("PATH").map(|p| std::env::split_paths(&p).collect()).unwrap_or_default();
    dirs.extend([
        PathBuf::from("/opt/homebrew/bin"),
        PathBuf::from("/usr/local/bin"),
        home().join(".cargo/bin"),
        home().join(".local/bin"),
    ]);
    dirs.into_iter().map(|d| d.join(CLI)).find(|p| p.is_file())
}

/// A server that answers.
#[derive(Clone, Debug)]
pub struct Server {
    pub url: String,
    pub api_key: Option<String>,
}

/// GET /engine/v1/status, if the server answers and is ours.
pub fn probe(s: &Server) -> Option<Value> {
    let (code, v) =
        http::json(&s.url, "GET", "/engine/v1/status", s.api_key.as_deref(), None, Duration::from_secs(3)).ok()?;
    (code == 200 && v.get("server").and_then(|x| x.as_str()) == Some(SERVER_ID)).then_some(v)
}

/// Requests the server answers at once (`sequences` of the status: one per request slot); `None` for a server
/// without it (before v0.2).
pub fn concurrency(st: &Value) -> Option<u16> {
    st.get("sequences").and_then(|q| q.as_array()).filter(|q| !q.is_empty()).and_then(|q| u16::try_from(q.len()).ok())
}

/// A request the server is working on (a busy entry of the status' `sequences`), for Settings and the menu bar.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Request {
    pub req_id: u64,
    /// "prefill" (reading the prompt), "decode" (answering) or "waiting" (for memory)
    pub state: &'static str,
    /// "app" (this app's chat), "claude-code", "zed", "terminal" (the `micrinf` chat) or "other"
    pub client: &'static str,
    /// interactive | main | side (`x-micrinf-priority`)
    pub priority: String,
    pub prompt_tokens: u64,
    /// prompt tokens read so far, those reused from the cache included
    pub read_tokens: u64,
    pub gen_tokens: u64,
    /// answer tokens per second since the previous status (`None` before a second look while answering)
    pub tok_s: Option<f64>,
}

/// Answer tokens of each request at an earlier status (request id -> tokens, seconds, answering), for
/// [`Request::tok_s`].
#[derive(Default, Debug)]
pub struct Rates(std::collections::HashMap<u64, (u64, f64, bool)>);

/// The busy entries of the status' `sequences`, in slot order. `own_job` is this app's running reply (its
/// `x-micrinf-job`), `now` a clock in seconds.
pub fn active_requests(st: &Value, own_job: Option<u64>, rates: &mut Rates, now: f64) -> Vec<Request> {
    let seqs = st.get("sequences").and_then(|q| q.as_array()).map(Vec::as_slice).unwrap_or_default();
    let mut out = vec![];
    for q in seqs {
        let n = |k: &str| q.get(k).and_then(|v| v.as_u64()).unwrap_or(0);
        let state = match q.get("state").and_then(|v| v.as_str()) {
            Some("prefill") => "prefill",
            Some("decode") => "decode",
            Some("blocked") => "waiting",
            _ => continue, // idle
        };
        let Some(req_id) = q.get("req_id").and_then(|v| v.as_u64()) else { continue };
        let label = q.get("label").and_then(|v| v.as_str()).unwrap_or("");
        let gen_tokens = n("gen_tokens");
        // the rate between two looks while answering (a look during the prompt would count its reading time)
        let decode = state == "decode";
        let prev = rates.0.get(&req_id).copied();
        let tok_s = match prev {
            Some((g, t, true)) if decode && now - t >= 0.5 => Some(gen_tokens.saturating_sub(g) as f64 / (now - t)),
            _ => None,
        };
        if tok_s.is_some() || prev.is_none_or(|p| !p.2 || !decode) {
            rates.0.insert(req_id, (gen_tokens, now, decode));
        }
        out.push(Request {
            req_id,
            state,
            client: client(label, Some(req_id) == own_job),
            priority: q.get("priority").and_then(|v| v.as_str()).unwrap_or("").to_string(),
            prompt_tokens: n("prompt_tokens"),
            read_tokens: (n("reused_tokens") + n("prefilled_tokens")).min(n("prompt_tokens")),
            gen_tokens,
            tok_s,
        });
    }
    rates.0.retain(|id, _| out.iter().any(|r| r.req_id == *id));
    out
}

/// Who sent a request, from its label in the status (the server names the client from its User-Agent: `app`,
/// `zed`, `claude-code[/class]`; the `micrinf` chat sends `chat` / `compact`).
fn client(label: &str, own: bool) -> &'static str {
    if own {
        return "app";
    }
    match label.split('/').next().unwrap_or("") {
        "app" => "app",
        "claude-code" => "claude-code",
        "zed" => "zed",
        "chat" | "compact" => "terminal",
        _ => "other",
    }
}

/// The answer to a live context change (`POST /engine/v1/context`).
#[derive(Debug, PartialEq)]
pub enum ContextChange {
    /// done: the size now, the size before, the tokens of the live conversation kept, how long it took
    Changed {
        max_context: usize,
        previous: Option<usize>,
        kept_tokens: Option<usize>,
        seconds: Option<f64>,
    },
    /// refused for memory; the size stays (`max_context_fits`: the largest that fits)
    Memory {
        message: String,
        max_context_fits: Option<usize>,
    },
    /// an answer is being generated: try again after it
    Busy,
    /// an invalid size (400)
    Invalid(String),
    /// an older server without the endpoint (404 / 405): restart it with the size instead
    Unsupported,
    Failed(String),
}

/// Change the running server's context without restarting it (the model stays loaded).
pub fn set_context(s: &Server, max_context: usize) -> ContextChange {
    let body = json!({"max_context": max_context});
    // reallocating the KV cache (and keeping the live tokens) takes a moment; never minutes
    match http::json(&s.url, "POST", "/engine/v1/context", s.api_key.as_deref(), Some(&body), Duration::from_secs(300))
    {
        Ok((code, v)) => context_change(code, &v),
        Err(e) => ContextChange::Failed(format!("cannot reach the server: {e}")),
    }
}

/// The running server's memory figures of the context sizes (`GET /engine/v1/context/plan`, with `n` added), if it
/// has the endpoint.
pub fn context_plan(s: &Server, n: Option<usize>) -> Option<Value> {
    let path = match n {
        Some(n) => format!("/engine/v1/context/plan?n={n}"),
        None => "/engine/v1/context/plan".to_string(),
    };
    let (code, v) = http::json(&s.url, "GET", &path, s.api_key.as_deref(), None, Duration::from_secs(3)).ok()?;
    (code == 200 && v["candidates"].is_array()).then_some(v)
}

fn context_change(code: u16, v: &Value) -> ContextChange {
    let n = |k: &str| v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize);
    let err = v.get("error").filter(|e| e.is_object()).unwrap_or(v);
    let message = || {
        err.get("message").and_then(|m| m.as_str()).map(str::to_string).unwrap_or_else(|| match v {
            Value::String(t) => t.clone(),
            _ => v.to_string(),
        })
    };
    match code {
        200 => match n("max_context") {
            Some(max_context) => ContextChange::Changed {
                max_context,
                previous: n("previous"),
                kept_tokens: n("kept_tokens"),
                seconds: v.get("seconds").and_then(|x| x.as_f64()),
            },
            None => ContextChange::Failed(format!("unexpected answer: {v}")),
        },
        404 | 405 => ContextChange::Unsupported,
        409 if err.get("type").and_then(|t| t.as_str()) == Some("busy") => ContextChange::Busy,
        409 => ContextChange::Memory {
            message: message(),
            max_context_fits: err.get("max_context_fits").and_then(|x| x.as_u64()).map(|x| x as usize),
        },
        400 | 422 => ContextChange::Invalid(message()),
        _ => ContextChange::Failed(format!("HTTP {code}: {}", message())),
    }
}

/// The server in the state file, if it answers.
pub fn find_running() -> Option<(Server, Value)> {
    let text = std::fs::read_to_string(state_dir().join("server.json")).ok()?;
    let f: Value = serde_json::from_str(&text).ok()?;
    let s = Server {
        url: f.get("url")?.as_str()?.to_string(),
        api_key: f.get("api_key").and_then(|k| k.as_str()).map(str::to_string),
    };
    let st = probe(&s)?;
    (st.get("pid").and_then(|p| p.as_u64()) == f.get("pid").and_then(|p| p.as_u64())).then_some((s, st))
}

/// A failed start: the CLI's message shortened to its last `Error: ...` block (the server's own; the start-up
/// checks print one friendly list there), and the whole output for the log box.
pub struct StartError {
    pub text: String,
    pub raw: String,
}

fn short_error(raw: &str) -> String {
    let lines: Vec<&str> = raw.lines().collect();
    match lines.iter().rposition(|l| l.trim_start().starts_with("Error:")) {
        Some(i) => {
            let indent = lines[i].len() - lines[i].trim_start().len();
            let body: Vec<&str> = lines[i..].iter().map(|l| l.get(indent..).unwrap_or(l.trim_start())).collect();
            body.join("\n").trim_start_matches("Error:").trim().to_string()
        }
        None => raw.trim_start_matches("Error:").trim().to_string(),
    }
}

/// `micrinf start -- --model <dir> <args> ...`: returns once the server listens (the model then loads in the
/// background). `args` come from the settings. The error is the CLI's own
/// message (start-up check failures included).
pub fn start(cli: &Path, model: &Path, args: &[String]) -> Result<(), StartError> {
    let mut cmd = Command::new(cli);
    cmd.arg("start").arg("--").arg("--model").arg(model).args(args);
    // this app is the menu bar item already (an older CLI ignores the variable; a newer one also sees our lock)
    cmd.env("MICRINF_NO_MENUBAR", "1");
    cmd.stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped());
    let out = cmd.output().map_err(|e| {
        let text = format!("could not run {}: {e}", cli.display());
        StartError { raw: text.clone(), text }
    })?;
    if out.status.success() {
        return Ok(());
    }
    let mut msg = String::from_utf8_lossy(&out.stderr).trim().to_string();
    let so = String::from_utf8_lossy(&out.stdout).trim().to_string();
    if !so.is_empty() {
        msg = format!("{so}\n{msg}");
    }
    Err(StartError { text: short_error(&msg), raw: msg })
}

/// `micrinf stop` (asks the server to shut down, then SIGTERM / SIGKILL, and returns once it exited and its memory
/// was released: a server started before that could not lock its own memory); without the CLI, POST
/// /engine/v1/shutdown and wait until the server no longer answers.
pub fn stop(cli: Option<&Path>, server: &Server) -> String {
    if let Some(cli) = cli {
        if let Ok(out) = Command::new(cli).arg("stop").stdin(Stdio::null()).output() {
            return String::from_utf8_lossy(&out.stdout).trim().to_string();
        }
    }
    match http::json(
        &server.url,
        "POST",
        "/engine/v1/shutdown",
        server.api_key.as_deref(),
        Some(&json!({})),
        Duration::from_secs(5),
    ) {
        Ok(_) => {
            let t0 = std::time::Instant::now();
            while probe(server).is_some() && t0.elapsed() < Duration::from_secs(35) {
                std::thread::sleep(Duration::from_millis(200));
            }
            "asked the server to shut down".into()
        }
        Err(e) => format!("shutdown failed: {e}"),
    }
}

/// The lock this app holds while it runs: `<state dir>/app.lock` (see crates/micrinf `src/menubar.rs`: `micrinf
/// start` opens the app as a menu bar item only when nobody holds it). `WouldBlock` when another instance holds it.
pub fn lock_app() -> std::io::Result<std::fs::File> {
    let dir = state_dir();
    std::fs::create_dir_all(&dir)?;
    let f = std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(dir.join("app.lock"))?;
    match f.try_lock() {
        Ok(()) => Ok(f),
        Err(std::fs::TryLockError::WouldBlock) => Err(std::io::ErrorKind::WouldBlock.into()),
        Err(std::fs::TryLockError::Error(e)) => Err(e),
    }
}

/// Size of `server.log` now (lines written after this offset belong to a server started now).
pub fn log_len() -> u64 {
    std::fs::metadata(state_dir().join("server.log")).map(|m| m.len()).unwrap_or(0)
}

/// Last `n` non-empty lines of `server.log` written after byte `since` (shown while the model loads).
pub fn log_tail(n: usize, since: u64) -> Vec<String> {
    let Ok(mut f) = std::fs::File::open(state_dir().join("server.log")) else { return vec![] };
    let len = f.metadata().map(|m| m.len()).unwrap_or(0);
    let since = if since > len { 0 } else { since }; // rotated
    let _ = f.seek(SeekFrom::Start(len.saturating_sub(16 * 1024).max(since)));
    let mut bytes = vec![];
    let _ = f.read_to_end(&mut bytes);
    let s = String::from_utf8_lossy(&bytes);
    let lines: Vec<String> = s.lines().map(strip_ansi).filter(|l| !l.trim().is_empty()).collect();
    lines[lines.len().saturating_sub(n)..].to_vec()
}

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\u{1b}' {
            if it.peek() == Some(&'[') {
                it.next();
                for d in it.by_ref() {
                    if d.is_ascii_alphabetic() {
                        break;
                    }
                }
            }
            continue;
        }
        out.push(c);
    }
    out
}

/// One progress line of `micrinf download --json` (read leniently: the CLI's format is still being settled).
#[derive(Debug, Default, PartialEq)]
pub struct Progress {
    pub done: Option<u64>,
    pub total: Option<u64>,
    pub file: Option<String>,
    pub message: Option<String>,
    pub error: Option<String>,
}

pub fn parse_progress(line: &str) -> Option<Progress> {
    let v: Value = serde_json::from_str(line.trim()).ok()?;
    let num = |keys: &[&str]| keys.iter().find_map(|k| v.get(*k).and_then(|x| x.as_u64()));
    let text = |keys: &[&str]| keys.iter().find_map(|k| v.get(*k).and_then(|x| x.as_str()).map(String::from));
    let kind = text(&["event", "type", "status", "state"]).unwrap_or_default();
    let mut p = Progress {
        // `micrinf download --json`: {"event": "start" | "file" | "progress" | "retry" | "error" | "done", ...}
        done: num(&["done", "downloaded", "downloaded_bytes", "bytes", "completed"]),
        total: num(&["total", "total_bytes", "size"]),
        file: text(&["file", "path", "name"]),
        message: text(&["message", "msg"]),
        error: text(&["error"]),
    };
    if (kind == "error" || kind == "failed") && p.error.is_none() {
        p.error = p.message.take().or(Some("download failed".into()));
    }
    Some(p)
}

/// The download command: `micrinf download --json --repo <repo> --dir <dest>`.
pub fn download_command(cli: Option<&Path>, repo: &str, dest: &Path) -> Option<Command> {
    let mut cmd = Command::new(cli?);
    cmd.arg("download").arg("--json").arg("--repo").arg(repo).arg("--dir").arg(dest);
    Some(cmd)
}

/// Ask macOS for a folder (AppleScript `choose folder`; no dialog crate needed).
pub fn choose_folder(prompt: &str) -> Option<PathBuf> {
    let script = format!("POSIX path of (choose folder with prompt \"{}\")", prompt.replace('"', "'"));
    let out = Command::new("/usr/bin/osascript").arg("-e").arg(script).output().ok()?;
    let p = String::from_utf8_lossy(&out.stdout).trim().trim_end_matches('/').to_string();
    (out.status.success() && !p.is_empty()).then(|| PathBuf::from(p))
}

#[cfg(test)]
mod tests {
    #[test]
    fn shortens_start_errors() {
        let raw = "Error: the server exited during start-up; /x/server.log:\n  2026 WARN optional mtp\n  Error: start-up checks failed:\n    - this Mac has an M4\n  (pass --skip-checks to start anyway)";
        assert_eq!(
            super::short_error(raw),
            "start-up checks failed:\n  - this Mac has an M4\n(pass --skip-checks to start anyway)"
        );
        assert_eq!(super::short_error("Error: boom"), "boom");
    }

    #[test]
    fn reads_download_progress() {
        // the CLI's own lines (crates/micrinf src/download.rs)
        let p = super::parse_progress(r#"{"event":"progress","done":5000000000,"total":42000000000,"bytes_per_s":90000000,"files_done":3,"files":40}"#).unwrap();
        assert_eq!((p.done, p.total), (Some(5_000_000_000), Some(42_000_000_000)));
        let f = super::parse_progress(r#"{"event":"file","path":"d4p-rows4/experts.bin","size":18274793984}"#).unwrap();
        assert_eq!(f.file.as_deref(), Some("d4p-rows4/experts.bin"));
        let e = super::parse_progress(r#"{"event":"error","message":"401 Unauthorized"}"#).unwrap();
        assert_eq!(e.error.as_deref(), Some("401 Unauthorized"));
        let p =
            super::parse_progress(r#"{"event":"progress","file":"d4p-rows4/experts.bin","downloaded":10,"total":100}"#)
                .unwrap();
        assert_eq!((p.done, p.total, p.file.as_deref()), (Some(10), Some(100), Some("d4p-rows4/experts.bin")));
        let e = super::parse_progress(r#"{"type":"error","message":"disk full"}"#).unwrap();
        assert_eq!(e.error.as_deref(), Some("disk full"));
        assert!(super::parse_progress("not json").is_none());
        assert!(super::free_bytes(std::path::Path::new("/nonexistent/dir/x")).is_some_and(|b| b > 0));
    }

    #[test]
    fn model_choice() {
        use std::path::Path;
        let four = Path::new("/somewhere/Qwen4-35B-A3B-Trellis-4bit-Mac");
        assert_eq!(super::known_model(four).map(|m| m.label), Some("4-bit"));
        assert!(super::known_model(Path::new("/x/my-model")).is_none());
        assert_eq!(super::MODELS[0].dir(), super::default_model_dir());
        assert_eq!(super::model_label(Some("/m/Qwen4-35B-A3B-Trellis-3.8bit-Mac")).as_deref(), Some("3.8-bit"));
        assert_eq!(super::model_label(Some("/x/my-model")).as_deref(), Some("my-model"));
        // the chosen folder is shown where it is; the other model where the download would put it
        let c = super::model_choices(Some(four));
        assert_eq!((c[0]["selected"].as_bool(), c[1]["selected"].as_bool()), (Some(false), Some(true)));
        assert_eq!(c[1]["dir"].as_str(), Some("/somewhere/Qwen4-35B-A3B-Trellis-4bit-Mac"));
        assert_eq!(c[1]["downloaded"].as_bool(), Some(false));
        // a model folder: complete only without .part files
        let d = std::env::temp_dir().join(format!("micrinf-app-model-{}", std::process::id()));
        for f in ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"] {
            std::fs::create_dir_all(d.join(f).parent().unwrap()).unwrap();
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(super::has_model(&d));
        std::fs::write(d.join("tokenizer/vocab.json.part"), b"x").unwrap();
        assert!(!super::has_model(&d));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// `/engine/v1/status` `sequences` (micrinf-server `engine::SeqStatus`) -> the active requests shown in
    /// Settings and the menu bar.
    #[test]
    fn reads_active_requests() {
        use super::{active_requests, concurrency, Rates};
        use serde_json::json;
        let seq = |i: u64, state: &str, req: Option<u64>, label: &str, prio: &str, gen: u64| {
            json!({"seq": i, "state": state, "req_id": req, "label": label, "priority": prio, "prompt_tokens": 1000,
                   "reused_tokens": 200, "prefilled_tokens": 300, "gen_tokens": gen, "live_tokens": 0, "kv_tokens": 0,
                   "queue_s": 0.0, "elapsed_s": 1.0})
        };
        let status = |gen: u64| {
            json!({"busy": true, "queued": 1, "sequences": [
                seq(0, "decode", Some(7), "openai", "interactive", gen),
                seq(1, "prefill", Some(8), "claude-code", "main", 0),
                json!({"seq": 2, "state": "idle", "req_id": null, "label": null, "priority": null, "gen_tokens": 0}),
                seq(3, "blocked", Some(9), "zed", "main", 0),
            ]})
        };
        let mut rates = Rates::default();
        // this app's reply is job 7 (its label is "openai" on an older server)
        let r = active_requests(&status(10), Some(7), &mut rates, 100.0);
        assert_eq!(r.len(), 3, "the idle slot is left out");
        assert_eq!((r[0].req_id, r[0].state, r[0].client, r[0].priority.as_str()), (7, "decode", "app", "interactive"));
        assert_eq!(r[0].tok_s, None, "no rate at the first look");
        assert_eq!(
            (r[1].state, r[1].client, r[1].read_tokens, r[1].prompt_tokens),
            ("prefill", "claude-code", 500, 1000)
        );
        assert_eq!((r[2].state, r[2].client), ("waiting", "zed"));
        // 2 s later: 50 more tokens
        let r = active_requests(&status(60), None, &mut rates, 102.0);
        assert_eq!(r[0].tok_s, Some(25.0));
        assert_eq!(r[0].client, "other", "not this app's job: by its label");
        // too soon for a new rate: none, and the baseline stays
        assert_eq!(active_requests(&status(62), None, &mut rates, 102.2)[0].tok_s, None);
        assert_eq!(active_requests(&status(110), None, &mut rates, 104.0)[0].tok_s, Some(25.0));
        // a request that was reading its prompt at the last look has no rate yet
        let mut s = status(0);
        s["sequences"][1]["state"] = json!("decode");
        s["sequences"][1]["gen_tokens"] = json!(30);
        assert_eq!(active_requests(&s, None, &mut rates, 106.0)[1].tok_s, None);
        // finished requests are forgotten
        let idle = json!({"sequences": [{"seq": 0, "state": "idle"}]});
        assert!(active_requests(&idle, None, &mut rates, 108.0).is_empty());
        assert!(rates.0.is_empty());
        // labels: the server names the client from its User-Agent; the micrinf chat sends chat / compact
        for (label, client) in [
            ("app", "app"),
            ("claude-code/main", "claude-code"),
            ("chat", "terminal"),
            ("compact", "terminal"),
            ("-", "other"),
            ("engine", "other"),
        ] {
            assert_eq!(super::client(label, false), client, "{label}");
        }
        // request slots: one per sequence; an older server has none
        assert_eq!(concurrency(&status(0)), Some(4));
        assert_eq!(concurrency(&json!({"state": "ready"})), None);
        assert_eq!(concurrency(&json!({"sequences": []})), None);
        assert!(active_requests(&json!({"state": "ready"}), None, &mut rates, 0.0).is_empty());
    }

    /// The answers of `POST /engine/v1/context` (the server's contract).
    #[test]
    fn reads_context_change_answers() {
        use super::{context_change, ContextChange::*};
        use serde_json::json;
        assert_eq!(
            context_change(
                200,
                &json!({"max_context": 262144, "previous": 131072, "kept_tokens": 5000, "seconds": 0.8})
            ),
            Changed { max_context: 262144, previous: Some(131072), kept_tokens: Some(5000), seconds: Some(0.8) }
        );
        let mem = json!({"error": {"type": "memory", "message": "needs 27.1 GB, 25.3 GB available",
                                   "needed_bytes": 27_100_000_000u64, "available_bytes": 25_300_000_000u64,
                                   "max_context_fits": 253952}});
        assert_eq!(
            context_change(409, &mem),
            Memory { message: "needs 27.1 GB, 25.3 GB available".into(), max_context_fits: Some(253952) }
        );
        assert_eq!(context_change(409, &json!({"type": "busy"})), Busy);
        assert_eq!(context_change(409, &json!({"error": {"type": "busy", "message": "generating"}})), Busy);
        assert_eq!(
            context_change(400, &json!({"error": {"message": "max_context must be at least 4096"}})),
            Invalid("max_context must be at least 4096".into())
        );
        assert_eq!(context_change(404, &json!("Not Found")), Unsupported);
        assert_eq!(context_change(405, &json!("")), Unsupported);
        assert!(matches!(context_change(500, &json!("boom")), Failed(m) if m.contains("boom")));
    }

    #[test]
    fn strips_ansi() {
        assert_eq!(super::strip_ansi("\u{1b}[2mINFO\u{1b}[0m ready"), "INFO ready");
    }
}
