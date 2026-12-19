//! The documents read by `micrinf ocr`, as the app shows them: `$MICRINF_HOME/ocr` (default `~/.micrinf/ocr`), a folder the
//! CLI writes and the app only reads (and deletes from). The format is the "OCR document folder, version 1":
//!
//! - `index.json`: `{version, docs: [entry]}`, rewritten atomically by whoever changes it, under `index.lock`;
//! - `docs/<id>/`: `document.md`, `document.json` (pages with their regions), `pages/p0001.jpg`, `imgs/`.
//!
//! The page asks for a document by its id and for a file in it by a relative path; nothing else of the disk is read.
//! An id is 12 hex characters and a file is `pages/*` or `imgs/*` inside `docs/<id>` (checked again after symbolic links
//! are resolved), so a damaged index or document can send the app nowhere else.
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

pub mod models;
pub mod queue;
pub mod run;
#[cfg(test)]
mod tests;

/// The only version of `index.json` and `document.json` this app reads.
const VERSION: u32 = 1;
/// A picture sent to the page is at most this large (a page is a JPEG of at most 2000 px).
const MAX_IMAGE_BYTES: u64 = 24 << 20;
/// `document.json` and `document.md` are read up to this size.
const MAX_TEXT_BYTES: u64 = 64 << 20;
/// How long a delete waits for the CLI to let go of `index.lock`.
const LOCK_WAIT: Duration = Duration::from_secs(10);

/// `$MICRINF_HOME/ocr`.
pub fn home() -> PathBuf {
    micrinf_models::home().join("ocr")
}

/// An id is the first 12 hex characters of the source file's sha256.
pub fn valid_id(id: &str) -> bool {
    id.len() == 12 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Running,
    Done,
    /// also what a status this app does not know is read as: nothing can be opened from it
    #[default]
    #[serde(other)]
    Failed,
}

/// The pages of a running read that are done, out of all it was asked to read.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Progress {
    pub done: u32,
    pub total: u32,
}

/// One line of `index.json` (a missing or odd field takes its default; fields the app does not show are dropped).
#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Entry {
    pub id: String,
    pub name: String,
    pub path: String,
    pub pages: u32,
    pub bytes: u64,
    /// ISO 8601 UTC, e.g. `2026-12-18T12:00:00Z`
    pub created: String,
    pub updated: String,
    pub status: Status,
    pub error: Option<String>,
    /// the id of the entry that took the place of this one (the same path read again with new content)
    pub replaced_by: Option<String>,
    /// while the status is `running`: pages read so far of the pages to read (entries of older versions have none)
    pub progress: Option<Progress>,
    /// `"markdown"` for a Markdown file kept as it is (no pages); none for a converted document
    pub kind: Option<String>,
    /// while the status is `running`: the file in the OCR home that the converting CLI keeps locked ([`stopped`])
    #[serde(skip_serializing)]
    pub run: Option<String>,
}

/// The runs of `entries` that are over although their documents are still `running` (the CLI was killed): nothing holds
/// the lock of the file named in `run`. `micrinf ocr --recover` ends their documents.
pub fn stopped(home: &Path, entries: &[Entry]) -> Vec<String> {
    let mut runs: Vec<String> =
        entries.iter().filter(|e| e.status == Status::Running).filter_map(|e| e.run.clone()).collect();
    runs.sort();
    runs.dedup();
    runs.retain(|r| {
        if !(r.starts_with(".run-") && r.ends_with(".lock") && !r.contains('/')) {
            return true;
        }
        // (when it cannot be found out, the run counts as going on)
        match std::fs::File::open(home.join(r)) {
            Ok(f) => f.try_lock().is_ok(),
            Err(e) => e.kind() == std::io::ErrorKind::NotFound,
        }
    });
    runs
}

#[derive(Deserialize, Default)]
#[serde(default)]
struct Index {
    version: u32,
    docs: Vec<Entry>,
}

/// The index, newest first (by `created`, then id). A missing file is an empty list; a damaged one, a version this app
/// does not know and an entry with an invalid id are not shown (the first two with their reason).
pub fn list(home: &Path) -> Result<Vec<Entry>, String> {
    let mut docs = read_index(home)?;
    docs.sort_by(|a, b| b.created.cmp(&a.created).then_with(|| b.id.cmp(&a.id)));
    Ok(docs)
}

fn read_index(home: &Path) -> Result<Vec<Entry>, String> {
    let p = home.join("index.json");
    let text = match read_text(&p) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
        Err(e) => return Err(format!("cannot read {}: {e}", p.display())),
    };
    parse_index(&text)
}

fn parse_index(text: &str) -> Result<Vec<Entry>, String> {
    let i: Index = serde_json::from_str(text).map_err(|e| format!("index.json is damaged: {e}"))?;
    if i.version != VERSION {
        return Err(format!("index.json has version {}, this app reads version {VERSION}", i.version));
    }
    Ok(i.docs.into_iter().filter(|d| valid_id(&d.id)).collect())
}

fn read_text(p: &Path) -> std::io::Result<String> {
    use std::io::Read;
    let f = std::fs::File::open(p)?;
    let mut s = String::new();
    f.take(MAX_TEXT_BYTES).read_to_string(&mut s)?;
    Ok(s)
}

/// `docs/<id>` of a valid id.
fn doc_dir(home: &Path, id: &str) -> Result<PathBuf, String> {
    if !valid_id(id) {
        return Err(format!("invalid document id {id:?}"));
    }
    Ok(home.join("docs").join(id))
}

/// The folder of a document, for Reveal in Finder (it must exist).
pub fn folder(home: &Path, id: &str) -> Result<PathBuf, String> {
    let d = doc_dir(home, id)?;
    d.is_dir().then_some(d).ok_or_else(|| "the document's folder is gone".to_string())
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Region {
    pub id: u32,
    /// text, title, table, formula, picture, … (the page draws any other label as "other")
    pub label: String,
    pub score: f64,
    /// `[x1, y1, x2, y2]` in pixels of the original page
    pub bbox: [f64; 4],
    /// reading order, 1-based; null for regions left out of the Markdown (header, footer, number, …)
    pub order: Option<u32>,
    pub group_id: Option<u32>,
    pub text: String,
    /// what the region contributes to `document.md`
    pub markdown: Option<String>,
    /// a picture kept as such: a path in `imgs/`
    pub image: Option<String>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Page {
    pub page: u32,
    /// size of the ORIGINAL page, which the regions' coordinates are in (`pages/*.jpg` may be smaller)
    pub width: f64,
    pub height: f64,
    pub image: String,
    pub regions: Vec<Region>,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default, PartialEq)]
#[serde(default)]
pub struct Document {
    pub version: u32,
    pub pages: Vec<Page>,
}

pub fn parse_document(text: &str) -> Result<Document, String> {
    let d: Document = serde_json::from_str(text).map_err(|e| format!("document.json is damaged: {e}"))?;
    if d.version != VERSION {
        return Err(format!("document.json has version {}, this app reads version {VERSION}", d.version));
    }
    if d.pages.iter().any(|p| !(p.width > 0.0 && p.height > 0.0)) {
        return Err("document.json has a page without a size".into());
    }
    Ok(d)
}

/// What the review needs: the regions and the whole Markdown (to copy).
pub fn load(home: &Path, id: &str) -> Result<(Document, String), String> {
    let dir = doc_dir(home, id)?;
    let doc = read_text(&dir.join("document.json")).map_err(|e| format!("cannot read the document: {e}"))?;
    let md = read_text(&dir.join("document.md")).unwrap_or_default();
    Ok((parse_document(&doc)?, md))
}

/// A file of the document (`pages/p0001.jpg`, `imgs/…`) as a `data:` URL for the page, which has no other way to see
/// the disk. Only `pages/` and `imgs/`, one name each, a picture's extension, and the real file must be inside
/// `docs/<id>` (a symbolic link leading out is refused).
pub fn image_url(home: &Path, id: &str, rel: &str) -> Result<String, String> {
    let dir = doc_dir(home, id)?;
    let parts: Vec<&str> = rel.split('/').collect();
    let ok = parts.len() == 2
        && matches!(parts[0], "pages" | "imgs")
        && parts.iter().all(|p| !p.is_empty() && !p.starts_with('.') && Path::new(p).components().count() == 1)
        && Path::new(rel).components().all(|c| matches!(c, Component::Normal(_)));
    let mime = match Path::new(rel).extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase).as_deref() {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("png") => "image/png",
        _ => "",
    };
    if !ok || mime.is_empty() {
        return Err(format!("not a file of the document: {rel:?}"));
    }
    let root = dir.canonicalize().map_err(|e| format!("cannot open the document: {e}"))?;
    let file = root.join(rel).canonicalize().map_err(|e| format!("cannot read {rel}: {e}"))?;
    if !file.starts_with(&root) {
        return Err(format!("not a file of the document: {rel:?}"));
    }
    let len = std::fs::metadata(&file).map_err(|e| e.to_string())?.len();
    if len > MAX_IMAGE_BYTES {
        return Err(format!("{rel} is too large to show"));
    }
    let bytes = std::fs::read(&file).map_err(|e| format!("cannot read {rel}: {e}"))?;
    Ok(format!("data:{mime};base64,{}", crate::base64(&bytes)))
}

/// Delete a document: its entry leaves `index.json` (written atomically, under `index.lock`, which the CLI takes too),
/// then its folder. A running one is refused; an entry that named it as its successor forgets that.
pub fn delete(home: &Path, id: &str) -> Result<(), String> {
    let dir = doc_dir(home, id)?;
    let _lock = lock(home)?;
    let docs = read_index(home)?;
    match docs.iter().find(|d| d.id == id) {
        Some(d) if d.status == Status::Running => return Err("the document is still being converted".into()),
        Some(_) => {}
        None if !dir.exists() => return Err("there is no such document".into()),
        None => {}
    }
    // (the index is edited as JSON, not re-made from `Entry`: fields the app does not know stay as the CLI wrote them)
    write_index_without(home, id)?;
    if dir.exists() {
        std::fs::remove_dir_all(&dir).map_err(|e| format!("cannot remove {}: {e}", dir.display()))?;
    }
    Ok(())
}

/// `index.json` again, without the entry `id`, and without the `replaced_by` that pointed at it. The rest of the file
/// (fields this app does not know) is kept as it was.
fn write_index_without(home: &Path, id: &str) -> Result<(), String> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let p = home.join("index.json");
    let mut v: serde_json::Value = match read_text(&p) {
        Ok(t) => serde_json::from_str(&t).map_err(|e| format!("index.json is damaged: {e}"))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(format!("cannot read {}: {e}", p.display())),
    };
    if let Some(docs) = v["docs"].as_array_mut() {
        docs.retain(|d| d["id"].as_str() != Some(id));
        for d in docs.iter_mut().filter(|d| d["replaced_by"].as_str() == Some(id)) {
            d["replaced_by"] = serde_json::Value::Null;
        }
    }
    let text = serde_json::to_string_pretty(&v).map_err(|e| e.to_string())?;
    let tmp = home.join(format!(".index.{}.tmp", std::process::id()));
    let write = || -> std::io::Result<()> {
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        std::fs::rename(&tmp, &p)
    };
    write().map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("cannot write {}: {e}", p.display())
    })
}

/// `index.lock`, held until the returned file is dropped.
fn lock(home: &Path) -> Result<std::fs::File, String> {
    std::fs::create_dir_all(home).map_err(|e| format!("cannot create {}: {e}", home.display()))?;
    let f = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(home.join("index.lock"))
        .map_err(|e| format!("cannot open index.lock: {e}"))?;
    let t0 = Instant::now();
    loop {
        match f.try_lock() {
            Ok(()) => return Ok(f),
            Err(std::fs::TryLockError::WouldBlock) if t0.elapsed() < LOCK_WAIT => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(std::fs::TryLockError::WouldBlock) => return Err("the index is busy; try again".into()),
            Err(std::fs::TryLockError::Error(e)) => return Err(format!("cannot lock the index: {e}")),
        }
    }
}
