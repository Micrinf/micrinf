//! `micrinf download`: a model's Hugging Face repository into `<home>/models/<name>` over plain HTTPS. `--repo`
//! takes one of the published models (`micrinf_models::MODELS`), the default model if not given; one that is not
//! public yet (coming soon) is refused with a message.
//!
//! The file list comes from the Hugging Face API (`<endpoint>/api/models/<repo>/tree/main?recursive=1`, following
//! `Link: rel="next"` pages); each file from `<endpoint>/<repo>/resolve/main/<path>`. Files are written to
//! `<path>.part` and renamed when complete, so an interrupted download resumes with a Range request. Files over
//! 256 MB are fetched in 64 MB ranges written at their offsets of a preallocated `.part`, the finished ranges listed
//! in `<path>.part.ranges` for resuming; the `--jobs` connections are shared by these ranges and the smaller files
//! (one request each). A file already here with the listed size is kept only when it is the same file: for LFS files
//! its SHA-256 matches the API's (computed once and remembered by size and modification time in
//! `.micrinf-verified.json`), small non-LFS files are fetched again. A new download is checked against the size and,
//! for LFS files, the SHA-256. Free disk space is checked first. A token comes from `HF_TOKEN` or
//! `$HF_HOME/token` (`~/.cache/huggingface/token`, what `hf auth login` writes); `HF_ENDPOINT` overrides
//! `https://huggingface.co`.
//! `--json` prints progress as JSON lines on stdout (for the Mac app). `--vision` fetches only `vision/` (what lets the
//! model read images) into a model downloaded earlier: it reads nothing else, deletes nothing and leaves the folder's
//! download marker alone, so a stop cannot make the model incomplete (`micrinf_models::vision_state`).
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use futures_util::StreamExt;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use tokio::io::AsyncWriteExt;
use tokio::sync::Semaphore;

use micrinf_server::run::brand;

#[derive(clap::Args, Debug, Clone)]
pub struct DownloadArgs {
    /// The model: one of the published models
    #[arg(long, default_value = brand::MODEL_REPO, value_parser = known_repos())]
    pub repo: String,
    /// Target directory [default: ~/.micrinf/models/<repo name>, or $MICRINF_HOME/models/<repo name>]
    #[cfg_attr(not(target_os = "macos"), doc = " (Linux: $MICRINF_MODELS_DIR/<repo name> when set)")]
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Connections at the same time: whole files, and 64 MB ranges of files over 256 MB
    #[arg(long, default_value_t = 8)]
    pub jobs: usize,
    /// Range size in bytes; files over 4 ranges are fetched in ranges (for tests)
    #[arg(long, default_value_t = 64 << 20, value_parser = clap::value_parser!(u64).range(1..), hide = true)]
    pub range_size: u64,
    /// Only these files (an exact path, or a directory prefix ending in /); repeatable
    #[arg(long)]
    pub include: Vec<String>,
    /// Only the vision part (`vision/`, what lets the model read images) of a model downloaded earlier; nothing else
    /// is read, checked or deleted
    #[arg(long, conflicts_with = "include")]
    pub vision: bool,
    /// Progress as JSON lines on stdout
    #[arg(long)]
    pub json: bool,
}

impl DownloadArgs {
    /// The defaults of the command line, for `repo`.
    pub fn new(repo: &str) -> Self {
        Self {
            repo: repo.into(),
            dir: None,
            jobs: 8,
            range_size: 64 << 20,
            include: vec![],
            vision: false,
            json: false,
        }
    }
}

fn known_repos() -> clap::builder::PossibleValuesParser {
    clap::builder::PossibleValuesParser::new(
        micrinf_models::by_bits()
            .into_iter()
            .map(|m| clap::builder::PossibleValue::new(m.repo).help(m.about()))
            .chain([clap::builder::PossibleValue::new(micrinf_models::ocr::REPO)
                .help("the models of `micrinf ocr` (PaddleOCR-VL and the layout model); not a chat model")]),
    )
}

/// A published model that is not public yet: the message instead of a download.
fn not_published(repo: &str) -> Option<String> {
    let m = micrinf_models::by_repo(repo).filter(|m| !m.available)?;
    let now: Vec<&str> = micrinf_models::by_bits().into_iter().filter(|m| m.available).map(|m| m.repo).collect();
    Some(format!(
        "{} ({repo}) is not available for this version yet (coming soon). Available now: {}",
        m.display_name(),
        now.join(", ")
    ))
}

/// `<home>/models/<repo name>`
fn default_dir(repo: &str) -> PathBuf {
    micrinf_server::run::daemon::models_dir().join(repo.rsplit('/').next().unwrap_or(repo))
}

#[derive(Clone)]
struct RemoteFile {
    path: String,
    size: u64,
    /// LFS files: the SHA-256 of the content
    sha256: Option<String>,
}

fn endpoint() -> String {
    std::env::var("HF_ENDPOINT").ok().filter(|e| !e.is_empty()).unwrap_or_else(|| "https://huggingface.co".into())
}

/// `HF_TOKEN`, else the token file of the Hugging Face CLI.
fn token() -> Option<String> {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.trim().is_empty());
    env("HF_TOKEN").or_else(|| {
        let hf_home = env("HF_HOME")
            .map(PathBuf::from)
            .or_else(|| env("HOME").map(|h| PathBuf::from(h).join(".cache/huggingface")))?;
        std::fs::read_to_string(hf_home.join("token")).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
    })
}

/// Percent-encodes a repository path for a URL (keeps `/`).
fn url_path(p: &str) -> String {
    p.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => (b as char).to_string(),
            _ => format!("%{b:02X}"),
        })
        .collect()
}

struct Hf {
    client: reqwest::Client,
    base: String,
    token: Option<String>,
    repo: String,
}

impl Hf {
    fn get(&self, url: &str) -> reqwest::RequestBuilder {
        let r = self.client.get(url);
        match &self.token {
            Some(t) => r.bearer_auth(t),
            None => r,
        }
    }

    async fn list(&self) -> Result<Vec<RemoteFile>> {
        let mut url = format!("{}/api/models/{}/tree/main?recursive=1", self.base, self.repo);
        let mut files = vec![];
        loop {
            let r = self.get(&url).send().await.with_context(|| format!("listing {}", self.repo))?;
            match r.status().as_u16() {
                200 => {}
                401 | 403 | 404 => {
                    return Err(NotAccessible { repo: self.repo.clone(), status: r.status().as_u16() }.into())
                }
                _ => bail!("listing {}: {}", self.repo, r.status()),
            }
            let next = r.headers().get("link").and_then(|l| l.to_str().ok()).and_then(next_link);
            let page: Vec<Value> = r.json().await.context("the file list")?;
            for e in page.iter().filter(|e| e["type"] == "file") {
                let path = e["path"].as_str().ok_or_else(|| anyhow!("file without a path"))?.to_string();
                let size = e["size"].as_u64().ok_or_else(|| anyhow!("{path}: no size"))?;
                files.push(RemoteFile { path, size, sha256: e["lfs"]["oid"].as_str().map(str::to_string) });
            }
            match next {
                Some(n) => url = n,
                None => return Ok(files),
            }
        }
    }
}

/// The `rel="next"` URL of a Link header.
fn next_link(h: &str) -> Option<String> {
    h.split(',').find(|p| p.contains("rel=\"next\"")).and_then(|p| Some(p[p.find('<')? + 1..p.find('>')?].to_string()))
}

/// Free bytes on the file system of `dir` (or of its nearest existing ancestor).
/// Free bytes on the volume of `dir` (or its nearest existing parent).
pub fn free_bytes(dir: &Path) -> Option<u64> {
    let p = dir.ancestors().find(|p| p.exists())?;
    let c = std::ffi::CString::new(p.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs is a plain C struct of integers: all-zero is a valid value
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    // SAFETY: statvfs fills `s` for a NUL-terminated path; the result is checked
    (unsafe { libc::statvfs(c.as_ptr(), &mut s) } == 0).then(|| s.f_bavail as u64 * s.f_frsize)
}

fn part_path(dest: &Path) -> PathBuf {
    let mut p = dest.as_os_str().to_owned();
    p.push(".part");
    PathBuf::from(p)
}

fn len(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

/// The SHA-256 of a file (hex).
fn sha256_file(p: &Path) -> Result<String> {
    let mut h = Sha256::new();
    std::io::copy(&mut std::fs::File::open(p)?, &mut h)?;
    Ok(format!("{:x}", h.finalize()))
}

/// `.micrinf-verified.json` of a model directory: path -> [size, modification time (ns), SHA-256] of files whose hash
/// was computed, so a file that has not changed since is not hashed again.
const VERIFIED: &str = ".micrinf-verified.json";

fn file_key(p: &Path) -> Option<(u64, u128)> {
    let m = std::fs::metadata(p).ok()?;
    Some((m.len(), m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_nanos()))
}

fn read_verified(dir: &Path) -> serde_json::Map<String, Value> {
    std::fs::read(dir.join(VERIFIED))
        .ok()
        .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

fn remember_verified(dir: &Path, path: &str, sha: &str) {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let Some((size, mtime)) = file_key(&dir.join(path)) else { return };
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut m = read_verified(dir);
    m.insert(path.to_string(), json!([size, mtime.to_string(), sha]));
    let _ = std::fs::write(dir.join(VERIFIED), Value::Object(m).to_string());
}

/// Whether the file at `f.path` in `dir` is the listed one: same size and, for an LFS file, the same SHA-256 (from
/// the remembered hashes while the file is unchanged, else computed). A non-LFS file (small) is never taken as is.
fn same_file(dir: &Path, f: &RemoteFile, verified: &serde_json::Map<String, Value>) -> Result<bool> {
    let dest = dir.join(&f.path);
    let (Some(want), Some((size, mtime))) = (&f.sha256, file_key(&dest)) else { return Ok(false) };
    if size != f.size || !dest.is_file() {
        return Ok(false);
    }
    let known = verified.get(&f.path).and_then(|v| v.as_array()).and_then(|v| {
        let (s, t, h) = (v.first()?.as_u64()?, v.get(1)?.as_str()?, v.get(2)?.as_str()?);
        (s == size && t == mtime.to_string()).then(|| h.to_string())
    });
    let sha = match known {
        Some(h) => h,
        None => {
            let h = sha256_file(&dest)?;
            remember_verified(dir, &f.path, &h);
            h
        }
    };
    Ok(&sha == want)
}

/// `<file>.part.ranges`: the finished ranges of a ranged `.part`, a header line, then one range index per line.
fn ranges_path(part: &Path) -> PathBuf {
    let mut p = part.as_os_str().to_owned();
    p.push(".ranges");
    PathBuf::from(p)
}

fn ranges_header(size: u64, step: u64) -> String {
    format!("micrinf-ranges {size} {step}")
}

/// Whether a file is fetched in ranges of `step` bytes.
fn ranged(size: u64, step: u64) -> bool {
    size > 4 * step
}

/// Bytes `start..end` of range `i`.
fn span(i: usize, size: u64, step: u64) -> (u64, u64) {
    (i as u64 * step, ((i as u64 + 1) * step).min(size))
}

/// The finished ranges of a ranged `.part`: those its `.ranges` list gives, or, without a list (a `.part` of a
/// single-stream download, contiguous from 0), those its length covers. A list for another size or range size
/// counts nothing as done.
fn done_ranges(part: &Path, size: u64, step: u64) -> Vec<bool> {
    let (n, have) = (size.div_ceil(step) as usize, len(part));
    let fits = |i: usize| span(i, size, step).1 <= have;
    let mut done = vec![false; n];
    match std::fs::read_to_string(ranges_path(part)) {
        Ok(list) => {
            // whole lines only (an append cut short is not a range)
            let mut lines = list.split_inclusive('\n').filter_map(|l| l.strip_suffix('\n'));
            if lines.next() == Some(ranges_header(size, step).as_str()) {
                for i in lines.filter_map(|l| l.parse::<usize>().ok()).filter(|&i| i < n && fits(i)) {
                    done[i] = true;
                }
            }
        }
        Err(_) => done.iter_mut().enumerate().for_each(|(i, d)| *d = fits(i)),
    }
    done
}

/// Bytes of a file already downloaded into its `.part`.
fn have_bytes(part: &Path, size: u64, step: u64) -> u64 {
    if !ranged(size, step) {
        return len(part).min(size);
    }
    let done = done_ranges(part, size, step);
    (0..done.len()).filter(|&i| done[i]).map(|i| span(i, size, step)).map(|(a, b)| b - a).sum()
}

struct Progress {
    done: AtomicU64,
    files_done: AtomicUsize,
    json: bool,
}

impl Progress {
    fn event(&self, v: Value) {
        if self.json {
            println!("{v}");
        }
    }
}

/// The repository cannot be read: 401 / 403 (not signed in, or not allowed) or 404 (private, or not published yet).
#[derive(Debug)]
struct NotAccessible {
    repo: String,
    status: u16,
}

impl std::fmt::Display for NotAccessible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let status = reqwest::StatusCode::from_u16(self.status).map(|s| s.to_string()).unwrap_or_default();
        write!(
            f,
            "{} is not accessible ({status}): if it is private, set HF_TOKEN or log in with `hf auth login`",
            self.repo
        )
    }
}

impl std::error::Error for NotAccessible {}

/// An HTTP status of a file download.
#[derive(Debug)]
struct HttpStatus(u16);

impl std::fmt::Display for HttpStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "HTTP {}", self.0)
    }
}

impl std::error::Error for HttpStatus {}

/// A response body that ended before the requested range did.
#[derive(Debug)]
struct ShortBody;

impl std::fmt::Display for ShortBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "the response ended early")
    }
}

impl std::error::Error for ShortBody {}

/// Network errors, bodies that end early and HTTP 429 / 5xx are worth another attempt.
fn retryable(e: &anyhow::Error) -> bool {
    e.downcast_ref::<reqwest::Error>().is_some()
        || e.downcast_ref::<ShortBody>().is_some()
        || e.downcast_ref::<HttpStatus>().is_some_and(|s| s.0 == 429 || s.0 >= 500)
}

/// After a failed request: waits 2, 4, then 6 s if the error is worth retrying, else (or after 3 retries) returns it.
async fn backoff(e: anyhow::Error, attempt: &mut u64, path: &str, prog: &Progress) -> Result<()> {
    if *attempt >= 3 || !retryable(&e) {
        return Err(e);
    }
    *attempt += 1;
    prog.event(json!({"event": "retry", "path": path, "error": format!("{e:#}")}));
    tokio::time::sleep(Duration::from_secs(2 * *attempt)).await;
    Ok(())
}

/// Downloads one file (resuming its `.part`), checks it, renames it into place. Each request takes one of the
/// `pool`'s connections; network errors and HTTP 429 / 5xx are retried.
async fn fetch(hf: &Hf, dir: &Path, f: &RemoteFile, step: u64, pool: &Semaphore, prog: &Progress) -> Result<()> {
    let dest = dir.join(&f.path);
    let part = part_path(&dest);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
    }
    let url = format!("{}/{}/resolve/main/{}", hf.base, hf.repo, url_path(&f.path));
    if ranged(f.size, step) {
        fetch_ranges(hf, &url, f, &part, step, pool, prog).await.with_context(|| f.path.clone())?;
    } else {
        let mut attempt = 0;
        loop {
            let r = {
                let _conn = pool.acquire().await?;
                fetch_rest(hf, &url, &part, len(&part).min(f.size), f.size, prog).await
            };
            match r {
                Ok(()) => break,
                Err(e) => backoff(e, &mut attempt, &f.path, prog).await.with_context(|| f.path.clone())?,
            }
        }
    }
    let got = len(&part);
    if got != f.size {
        bail!("{}: {got} bytes, expected {}", f.path, f.size);
    }
    if let Some(want) = &f.sha256 {
        let p = part.clone();
        let sum = tokio::task::spawn_blocking(move || sha256_file(&p)).await??;
        if &sum != want {
            let _ = std::fs::remove_file(&part);
            let _ = std::fs::remove_file(ranges_path(&part));
            bail!("{}: SHA-256 mismatch (got {sum}, expected {want}); the partial file was removed, run again", f.path);
        }
    }
    // the list goes first: a full-length .part without one counts as complete, and is checked again
    let _ = std::fs::remove_file(ranges_path(&part));
    std::fs::rename(&part, &dest).with_context(|| format!("renaming {}", part.display()))?;
    if let Some(sha) = &f.sha256 {
        remember_verified(dir, &f.path, sha);
    }
    prog.files_done.fetch_add(1, Ordering::Relaxed);
    prog.event(json!({"event": "file", "path": f.path, "size": f.size}));
    Ok(())
}

/// Fetches the missing ranges of a large file at their offsets of its preallocated `.part`, each finished range
/// added to the `.ranges` list. A range is retried (from where its last attempt stopped); one that keeps failing fails
/// the file.
async fn fetch_ranges(
    hf: &Hf,
    url: &str,
    f: &RemoteFile,
    part: &Path,
    step: u64,
    pool: &Semaphore,
    prog: &Progress,
) -> Result<()> {
    let done = done_ranges(part, f.size, step);
    // the list before the full length: a full-length .part without a list would count as complete
    let list_path = ranges_path(part);
    let mut list = ranges_header(f.size, step) + "\n";
    for i in (0..done.len()).filter(|&i| done[i]) {
        list += &format!("{i}\n");
    }
    std::fs::write(&list_path, list).with_context(|| format!("writing {}", list_path.display()))?;
    let out = std::fs::OpenOptions::new().create(true).write(true).truncate(false).open(part)?;
    out.set_len(f.size)?;
    let list = std::fs::OpenOptions::new().append(true).open(&list_path)?;
    let (out, list) = (&out, &list);
    let todo = (0..done.len()).filter(|&i| !done[i]).map(|i| async move {
        let (start, end) = span(i, f.size, step);
        let (mut at, mut attempt) = (start, 0);
        loop {
            let from = at;
            let r = {
                let _conn = pool.acquire().await?;
                get_range(hf, url, out, &mut at, end, prog).await
            };
            match r {
                Ok(()) => break,
                Err(e) => {
                    if at > from {
                        attempt = 0; // it got somewhere: a fresh set of retries
                    }
                    let e = e.context(format!("bytes {start}-{}", end - 1));
                    backoff(e, &mut attempt, &f.path, prog).await?;
                }
            }
        }
        // one short append per range (O_APPEND: lines of concurrent ranges do not mix)
        let mut list = list;
        list.write_all(format!("{i}\n").as_bytes())?;
        anyhow::Ok(())
    });
    futures_util::future::try_join_all(todo).await?;
    Ok(())
}

/// Writes bytes `*at..end` of `url` at their offsets in `out`, advancing `*at`. Redirects (to the CDN) are followed
/// with the Range header kept.
async fn get_range(hf: &Hf, url: &str, out: &std::fs::File, at: &mut u64, end: u64, prog: &Progress) -> Result<()> {
    let r = hf.get(url).header("range", format!("bytes={}-{}", *at, end - 1)).send().await?;
    match r.status().as_u16() {
        206 => {}
        200 => bail!("the server ignored the Range request"),
        s => return Err(HttpStatus(s).into()),
    }
    let mut body = r.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        if *at + chunk.len() as u64 > end {
            bail!("the server sent more than the requested range");
        }
        // a positional write into the page cache: short enough to do on the runtime's thread
        out.write_all_at(&chunk, *at)?;
        *at += chunk.len() as u64;
        prog.done.fetch_add(chunk.len() as u64, Ordering::Relaxed);
    }
    if *at < end {
        return Err(ShortBody.into());
    }
    Ok(())
}

/// Appends bytes `have..size` of `url` to `part` (from 0 if the server ignores the range).
async fn fetch_rest(hf: &Hf, url: &str, part: &Path, have: u64, size: u64, prog: &Progress) -> Result<()> {
    if have == size {
        return Ok(());
    }
    let mut req = hf.get(url);
    if have > 0 {
        req = req.header("range", format!("bytes={have}-"));
    }
    let r = req.send().await?;
    let append = match r.status().as_u16() {
        206 => true,
        200 => false,
        s => return Err(HttpStatus(s).into()),
    };
    let mut out =
        tokio::fs::OpenOptions::new().create(true).write(true).append(append).truncate(!append).open(part).await?;
    if !append {
        // the server sent the whole file: count the bytes of the old .part as not done
        prog.done.fetch_sub(have, Ordering::Relaxed);
    }
    let mut body = r.bytes_stream();
    while let Some(chunk) = body.next().await {
        let chunk = chunk?;
        out.write_all(&chunk).await?;
        prog.done.fetch_add(chunk.len() as u64, Ordering::Relaxed);
    }
    out.flush().await?;
    Ok(())
}

pub fn run(a: DownloadArgs) -> Result<()> {
    tokio::runtime::Runtime::new()?.block_on(download(a))
}

async fn download(mut a: DownloadArgs) -> Result<()> {
    if a.vision {
        a.include = vec![format!("{}/", micrinf_models::VISION_DIR)];
    }
    let dir = a.dir.clone().unwrap_or_else(|| default_dir(&a.repo));
    let hf = Hf {
        client: reqwest::Client::builder().connect_timeout(Duration::from_secs(30)).build()?,
        base: endpoint(),
        token: token(),
        repo: a.repo.clone(),
    };
    let prog = Arc::new(Progress { done: AtomicU64::new(0), files_done: AtomicUsize::new(0), json: a.json });
    let r = match not_published(&a.repo) {
        Some(msg) => Err(anyhow!(msg)),
        None => download_into(&hf, &dir, &a, &prog).await,
    };
    if let Err(e) = &r {
        // `status`: the HTTP status of a repository that cannot be read (401 / 403 / 404), for a caller that words it
        let status = e.downcast_ref::<NotAccessible>().map(|n| n.status);
        prog.event(json!({"event": "error", "message": format!("{e:#}"), "status": status}));
    }
    r
}

/// The first file of the current edition of a published model that its repository's listing lacks.
fn missing_edition_file(repo: &str, listing: &[RemoteFile]) -> Option<&'static str> {
    let m = micrinf_models::by_repo(repo)?;
    let listed = |path: &str| listing.iter().any(|f| f.path == path && f.size > 0);
    if let Some(path) = micrinf_models::edition_files(m).iter().copied().find(|path| !listed(path)) {
        return Some(path);
    }
    // (a slim Muse edition: its pack, in either folder)
    let packs = micrinf_models::family::MUSE_PACK_DIRS;
    let pack = packs.iter().any(|d| listed(&format!("{d}/manifest.json")));
    let first = if cfg!(target_os = "macos") { "pack/manifest.json" } else { "cuda/manifest.json" };
    (micrinf_models::ships_pack(m) && !pack).then_some(first)
}

async fn download_into(hf: &Hf, dir: &Path, a: &DownloadArgs, prog: &Arc<Progress>) -> Result<()> {
    let wanted = |p: &str| {
        a.include.is_empty() || a.include.iter().any(|i| p == i || (i.ends_with('/') && p.starts_with(i.as_str())))
    };
    let listing = hf.list().await?;
    if let Some(path) = missing_edition_file(&a.repo, &listing) {
        bail!("{} is missing {path}. This repository does not yet contain the current edition.", a.repo);
    }
    let files: Vec<RemoteFile> = listing.into_iter().filter(|f| wanted(&f.path)).collect();
    let todo_paths: Vec<String> = files.iter().map(|f| f.path.clone()).collect();
    if files.is_empty() && a.vision {
        bail!("{} has no vision files (vision/), so this model cannot read images yet", a.repo);
    }
    if files.is_empty() {
        bail!("no files to download");
    }
    let total: u64 = files.iter().map(|f| f.size).sum();
    // files already here with the listed size: the same file (by hash, see same_file), or fetched again
    let candidates: Vec<usize> =
        (0..files.len()).filter(|&i| f_here(dir, &files[i]) && files[i].sha256.is_some()).collect();
    if !candidates.is_empty() && !prog.json {
        println!("checking {} files already in {}", candidates.len(), dir.display());
    }
    let same: Vec<bool> = {
        let verified = Arc::new(read_verified(dir));
        let checks = candidates.iter().map(|&i| {
            let (dir, f, verified) = (dir.to_path_buf(), files[i].clone(), verified.clone());
            tokio::task::spawn_blocking(move || same_file(&dir, &f, &verified))
        });
        let mut same = vec![false; files.len()];
        for (&i, r) in candidates.iter().zip(futures_util::future::join_all(checks).await) {
            same[i] = r??;
        }
        same
    };
    // bytes already here: the same files, and the .part of the others
    let (mut have, mut todo) = (0u64, vec![]);
    for (i, f) in files.into_iter().enumerate() {
        let dest = dir.join(&f.path);
        if same[i] {
            have += f.size;
        } else {
            have += have_bytes(&part_path(&dest), f.size, a.range_size);
            todo.push(f);
        }
    }
    let need = total - have;
    if let Some(free) = free_bytes(dir) {
        let margin = 1 << 30;
        if free < need + margin {
            bail!(
                "not enough disk space in {}: {:.1} GB needed (+1 GB margin), {:.1} GB free",
                dir.display(),
                gb(need),
                gb(free)
            );
        }
    }
    // Never let the app auto-start a folder half way through a full upgrade.
    let marker = dir.join(micrinf_models::INSTALL_PENDING);
    let managed = a.include.is_empty() && micrinf_models::known(dir).is_some();
    if managed && !todo.is_empty() && !marker.is_file() {
        std::fs::create_dir_all(dir)?;
        std::fs::File::create_new(&marker)?;
    }
    let n_files = todo.len();
    prog.done.store(have, Ordering::Relaxed);
    prog.event(json!({"event": "start", "dir": dir, "files": n_files, "total": total, "have": have}));
    if !prog.json {
        println!("{} -> {}", hf.repo, dir.display());
        println!("{n_files} files to download, {:.1} GB ({:.1} GB already here)", gb(need), gb(have));
    }
    let ticker = {
        let prog = prog.clone();
        tokio::spawn(async move {
            let (t0, start) = (Instant::now(), prog.done.load(Ordering::Relaxed));
            let every = Duration::from_secs(if prog.json { 1 } else { 5 });
            loop {
                tokio::time::sleep(every).await;
                let done = prog.done.load(Ordering::Relaxed);
                let rate = (done.saturating_sub(start)) as f64 / t0.elapsed().as_secs_f64();
                let files_done = prog.files_done.load(Ordering::Relaxed);
                prog.event(json!({"event": "progress", "done": done, "total": total, "bytes_per_s": rate as u64, "files_done": files_done, "files": n_files}));
                if !prog.json {
                    let eta = if rate > 0.0 {
                        format!(" · {:.0} min left", (total - done.min(total)) as f64 / rate / 60.0)
                    } else {
                        String::new()
                    };
                    println!(
                        "  {:.1} / {:.1} GB · {:.0} MB/s · {files_done}/{n_files} files{eta}",
                        gb(done),
                        gb(total),
                        rate / 1e6
                    );
                }
            }
        })
    };
    // every file at once, each request waiting for one of the --jobs connections (in order: fair semaphore)
    let pool = Semaphore::new(a.jobs.max(1));
    let results =
        futures_util::future::join_all(todo.iter().map(|f| fetch(hf, dir, f, a.range_size, &pool, prog))).await;
    ticker.abort();
    if let Some(e) = results.into_iter().find_map(|r| r.err()) {
        return Err(e);
    }

    if a.include.is_empty() {
        let listed: std::collections::HashSet<&str> = todo_paths.iter().map(String::as_str).collect();
        let (mut extra, mut bytes) = extra_files(dir, &listed);
        // files of the earlier edition, removed below once the new ones are checked
        let old = if managed { micrinf_models::obsolete_files(dir, &listed) } else { vec![] };
        extra.retain(|p| !old.contains(p));
        bytes -= old.iter().map(|p| len(&dir.join(p))).sum::<u64>().min(bytes);
        if !extra.is_empty() && !prog.json {
            println!(
                "{} files here are not part of {} (from an older version?), {:.1} GB; they can be deleted:",
                extra.len(),
                hf.repo,
                gb(bytes)
            );
            for p in extra.iter().take(20) {
                println!("  {}", dir.join(p).display());
            }
            if extra.len() > 20 {
                println!("  ... and {} more", extra.len() - 20);
            }
        }
        // (the OCR models are not a chat model: they have their own check)
        let report = if a.repo == micrinf_models::ocr::REPO {
            let errors: Vec<String> = micrinf_models::ocr::check(dir)
                .err()
                .map(|m| m.iter().map(|f| format!("{f} is missing")).collect())
                .unwrap_or_default();
            micrinf_server::run::model::Report { errors, ..Default::default() }
        } else {
            micrinf_server::run::model::check_model(dir)
        };
        for w in &report.warnings {
            eprintln!("warning: {w}");
        }
        if !report.errors.is_empty() {
            bail!("the downloaded model does not pass the checks:\n  {}", report.errors.join("\n  "));
        }
        if managed && marker.symlink_metadata().is_ok_and(|m| m.is_file() && m.len() == 0) {
            std::fs::remove_file(marker)?;
        }
        // an updated edition: the earlier layout's files are not used any more (the new files are verified above)
        if !old.is_empty() {
            let freed: u64 = old.iter().map(|p| len(&dir.join(p))).sum();
            for p in &old {
                std::fs::remove_file(dir.join(p))?;
            }
            for d in ["ngram-trellis", "ngram-fp8", "ngram-tiers"] {
                let _ = std::fs::remove_dir(dir.join(d)); // only when empty
            }
            if !prog.json {
                println!("removed {} files of the earlier edition ({:.1} GB)", old.len(), gb(freed));
            }
        }
    }
    prog.event(json!({"event": "done", "dir": dir, "total": total}));
    if !prog.json {
        println!("done: {} ({:.1} GB)", dir.display(), gb(total));
    }
    Ok(())
}

fn gb(b: u64) -> f64 {
    b as f64 / 1e9
}

/// Files under `dir` that are not in `listed` (relative paths, sorted) and their total size; download leftovers
/// (`.part`, `.part.ranges`) and the hash list are not counted.
fn extra_files(dir: &Path, listed: &std::collections::HashSet<&str>) -> (Vec<String>, u64) {
    let (mut out, mut bytes, mut stack) = (vec![], 0u64, vec![dir.to_path_buf()]);
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(p);
                continue;
            }
            let Some(rel) = p.strip_prefix(dir).ok().and_then(|r| r.to_str()).map(str::to_string) else { continue };
            if rel == micrinf_models::INSTALL_PENDING
                || rel == VERIFIED
                || rel.ends_with(".part")
                || rel.ends_with(".part.ranges")
                || rel.ends_with(".DS_Store")
            {
                continue;
            }
            if !listed.contains(rel.as_str()) {
                bytes += len(&p);
                out.push(rel);
            }
        }
    }
    out.sort();
    (out, bytes)
}

/// A file with the listed size is here.
fn f_here(dir: &Path, f: &RemoteFile) -> bool {
    let dest = dir.join(&f.path);
    len(&dest) == f.size && dest.is_file()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The published Muse repository's listing (the file names of the folder on this Mac) has what its edition needs;
    /// the file list of Qwen4's 2.5-bit edition, which has the same label, is not asked of it.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_muse_repository_is_checked_by_its_own_files() {
        let file = |p: &str| RemoteFile { path: p.into(), size: 10, sha256: None };
        let names = [
            "config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "head.safetensors",
            "embed.safetensors",
            "norms.safetensors",
            "L00.safetensors",
            "dflash2/config.json",
            "dflash2/fc.safetensors",
        ];
        let listing: Vec<RemoteFile> = names.iter().map(|n| file(n)).collect();
        let repo = "Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac";
        assert_eq!(missing_edition_file(repo, &listing), None);
        let without: Vec<RemoteFile> =
            listing.iter().filter(|f| f.path != "head.safetensors").map(|f| file(&f.path)).collect();
        assert_eq!(missing_edition_file(repo, &without), Some("head.safetensors"));
        // Qwen4's 2.5-bit repository still needs its own files
        assert_eq!(
            missing_edition_file("Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac", &listing),
            Some("ngram-c8b/format.json")
        );
        // the slim editions need their pack (the Mac's 2.5-bit one has the layers' files of 0.6 as well)
        for bits in ["2.8", "3.1"] {
            let repo = format!("Micrinf/Muse-Glimmer-1.5-30B-Trellis-{bits}bit-Mac");
            assert_eq!(missing_edition_file(&repo, &listing), Some("pack/manifest.json"), "{bits}");
            let mut with = listing.iter().map(|f| file(&f.path)).collect::<Vec<_>>();
            with.push(file("pack/manifest.json"));
            assert_eq!(missing_edition_file(&repo, &with), None, "{bits}");
        }
    }

    /// With `MICRINF_TEST_MUSE=<the Muse model folder>`: its own file list is the repository's listing, and the check
    /// finds nothing missing.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_muse_folder_on_disk_passes_the_check() {
        let Some(dir) = std::env::var_os("MICRINF_TEST_MUSE").map(std::path::PathBuf::from) else {
            println!("skipped: MICRINF_TEST_MUSE is not set");
            return;
        };
        let mut listing = vec![];
        let mut stack = vec![dir.clone()];
        while let Some(d) = stack.pop() {
            for e in std::fs::read_dir(&d).unwrap().flatten() {
                let (p, md) = (e.path(), e.metadata().unwrap());
                if md.is_dir() {
                    stack.push(p);
                } else {
                    let path = p.strip_prefix(&dir).unwrap().to_string_lossy().into_owned();
                    listing.push(RemoteFile { path, size: md.len(), sha256: None });
                }
            }
        }
        assert_eq!(missing_edition_file("Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac", &listing), None);
        assert!(micrinf_models::is_complete(&dir));
    }

    #[test]
    fn helpers() {
        assert_eq!(url_path("d4p-rows4/experts.bin"), "d4p-rows4/experts.bin");
        assert_eq!(url_path("a b/ü.txt"), "a%20b/%C3%BC.txt");
        let h = "<https://hf.co/api/x?cursor=abc>; rel=\"next\", <https://hf.co/api/x?p=0>; rel=\"prev\"";
        assert_eq!(next_link(h).as_deref(), Some("https://hf.co/api/x?cursor=abc"));
        assert_eq!(next_link("<https://x>; rel=\"prev\""), None);
        assert_eq!(part_path(Path::new("/a/b.bin")), PathBuf::from("/a/b.bin.part"));
        assert!(free_bytes(Path::new("/tmp/does/not/exist")).unwrap() > 0);
        // what is worth another attempt: 429 and 5xx, a body that ends early; not the other statuses
        let status = |c| anyhow::Error::new(HttpStatus(c));
        assert!([429, 500, 503].into_iter().all(|c| retryable(&status(c))));
        assert!([400, 403, 404].into_iter().all(|c| !retryable(&status(c))));
        assert!(retryable(&anyhow::Error::new(ShortBody)));
    }

    /// 401 / 403 / 404 of the file list are told apart from other failures (the app words them), with the text of
    /// before; the OCR models are a repository `download` accepts, in a folder named after it.
    #[test]
    fn a_repository_that_cannot_be_read_is_a_typed_error() {
        for status in [401, 403, 404] {
            let e = anyhow::Error::new(NotAccessible { repo: "Micrinf/x".into(), status });
            assert_eq!(e.downcast_ref::<NotAccessible>().map(|n| n.status), Some(status));
            let text = format!("{e:#}");
            assert!(text.starts_with("Micrinf/x is not accessible (") && text.contains(&status.to_string()), "{text}");
            assert!(!retryable(&e));
        }
        assert!(anyhow::anyhow!("boom").downcast_ref::<NotAccessible>().is_none());
        assert_eq!(default_dir(micrinf_models::ocr::REPO).file_name().unwrap(), micrinf_models::ocr::FOLDER);
        assert_eq!(
            format!("/{}/resolve/main/{}", micrinf_models::ocr::REPO, url_path(micrinf_models::ocr::FILES[0])),
            "/Micrinf/PaddleOCR-VL-1.8-Mac/resolve/main/vl/model.safetensors"
        );
    }

    /// A file with the listed size counts as here only with the listed SHA-256 (remembered while unchanged); a
    /// non-LFS file is fetched again; files not in the repository are listed.
    #[test]
    fn same_size_files_are_checked_by_hash() {
        let dir = std::env::temp_dir().join(format!("micrinf-same-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("d4p-rows4")).unwrap();
        std::fs::write(dir.join("d4p-rows4/index.npy"), b"old index").unwrap();
        let sha = |b: &[u8]| format!("{:x}", Sha256::digest(b));
        let f = |p: &str, b: &[u8], lfs: bool| RemoteFile {
            path: p.into(),
            size: b.len() as u64,
            sha256: lfs.then(|| sha(b)),
        };
        let none = serde_json::Map::new();
        // same size, other content: not the same file
        assert!(!same_file(&dir, &f("d4p-rows4/index.npy", b"new index", true), &none).unwrap());
        assert!(same_file(&dir, &f("d4p-rows4/index.npy", b"old index", true), &none).unwrap());
        // remembered: the stored hash is used while the file is unchanged
        let v = read_verified(&dir);
        assert_eq!(v["d4p-rows4/index.npy"][2].as_str(), Some(sha(b"old index").as_str()));
        assert!(same_file(&dir, &f("d4p-rows4/index.npy", b"old index", true), &v).unwrap());
        // non-LFS: fetched again; another size: not the same
        assert!(!same_file(&dir, &f("d4p-rows4/index.npy", b"old index", false), &none).unwrap());
        assert!(!same_file(&dir, &f("d4p-rows4/index.npy", b"other size!", true), &none).unwrap());
        // leftovers of an older version are listed (not the hash list)
        std::fs::create_dir_all(dir.join("ngram-fp8")).unwrap();
        std::fs::write(dir.join("ngram-fp8/a.safetensors"), b"12345").unwrap();
        let listed: std::collections::HashSet<&str> = ["d4p-rows4/index.npy"].into_iter().collect();
        assert_eq!(extra_files(&dir, &listed), (vec!["ngram-fp8/a.safetensors".to_string()], 5));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The finished ranges of a `.part`: from its list, else (a single-stream `.part`) from its length, rounded down
    /// to a range boundary.
    #[test]
    fn ranges() {
        let dir = std::env::temp_dir().join(format!("micrinf-ranges-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let part = dir.join("x.bin.part");
        assert_eq!(ranges_path(&part), dir.join("x.bin.part.ranges"));
        assert!(!ranged(400, 100) && ranged(401, 100));
        assert_eq!(span(4, 450, 100), (400, 450));
        assert_eq!(done_ranges(&part, 450, 100), [false; 5]);
        std::fs::write(&part, vec![0u8; 250]).unwrap();
        assert_eq!(done_ranges(&part, 450, 100), [true, true, false, false, false]);
        assert_eq!(have_bytes(&part, 450, 100), 200);
        assert_eq!(have_bytes(&part, 400, 100), 250); // not ranged: the length
        std::fs::write(&part, vec![0u8; 450]).unwrap();
        assert_eq!(done_ranges(&part, 450, 100), [true; 5]);
        // a list: its ranges (an unfinished last line is ignored), none for another size or range size
        std::fs::write(ranges_path(&part), format!("{}\n1\n4\n3\n2", ranges_header(450, 100))).unwrap();
        assert_eq!(done_ranges(&part, 450, 100), [false, true, false, true, true]);
        assert_eq!(have_bytes(&part, 450, 100), 250);
        assert_eq!(done_ranges(&part, 450, 90), [false; 5]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// `--repo` takes the published models only; the default folder is named after the repository.
    #[test]
    fn repo_choice() {
        use clap::Parser;
        #[derive(clap::Parser)]
        struct T {
            #[command(flatten)]
            a: DownloadArgs,
        }
        assert_eq!(T::parse_from(["t"]).a.repo, brand::MODEL_REPO);
        assert!(T::try_parse_from(["t", "--repo", "someone/other-model"]).is_err());
        assert_eq!(not_published(brand::MODEL_REPO), None);
        assert_eq!(default_dir(brand::MODEL_REPO), micrinf_server::run::model::default_dir());
        #[cfg(target_os = "macos")]
        {
            assert!(T::try_parse_from(["t", "--repo", "Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac"]).is_err());
            assert!(T::try_parse_from(["t", "--repo", "Micrinf/Qwen4-35B-A3B-Trellis-6bit-Mac"]).is_err());
            // All known names parse. Only released sizes can be downloaded.
            for r in [
                "Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Mac",
                "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac",
                "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac",
            ] {
                assert_eq!(T::parse_from(["t", "--repo", r]).a.repo, r);
                assert_eq!(not_published(r), None);
            }
        }
    }
}
