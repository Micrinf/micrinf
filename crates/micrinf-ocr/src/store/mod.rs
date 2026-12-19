//! Saved documents: a read page becomes a folder `docs/<id>/` under the OCR home, listed in `index.json` (the format
//! is `docs/ocr-documents.md`; the CLI writes it, the app reads it).
//!
//! The index entry is written first (`running`), so the app can show a document that is being read; the folder is
//! written next to its place (`docs/.tmp-<id>-<run>`) and renamed at the end, so a reader never sees a half-written
//! folder; the entry turns `done` or `failed`. Updates of the index take `index.lock` (an advisory file lock, which
//! the app takes too when it deletes a document) and replace the file atomically.
mod jpeg;
pub mod markdown;
pub mod running;
#[cfg(test)]
mod tests;

use crate::document::Document;
use crate::image::Rgb;
use crate::page::PagePlan;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// The version of the index and document formats.
pub const FORMAT_VERSION: u64 = 1;
/// Pages of a document are separated like this in `document.md` (as in the CLI's output).
pub const PAGE_SEPARATOR: &str = "\n\n---\n\n";
/// How long an update of the index waits for the lock.
const LOCK_WAIT: Duration = Duration::from_secs(60);

/// The options that are kept with a document.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Options {
    pub lm_int8: bool,
    pub chart: bool,
    pub seal: bool,
}

impl Options {
    fn to_json(self) -> Value {
        json!({ "lm_int8": self.lm_int8, "chart": self.chart, "seal": self.seal })
    }
}

/// The input file of a document.
#[derive(Debug, Clone)]
pub struct Source {
    pub name: String,
    pub path: String,
    pub bytes: u64,
    pub sha256: String,
    pub pages: usize,
}

impl Source {
    /// The file `path` whose content is `bytes`, read as a document of `pages` pages.
    pub fn new(path: &Path, bytes: &[u8], pages: usize) -> Source {
        let abs = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
        let hex: String = Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect();
        Source {
            name: path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
            path: abs.to_string_lossy().into_owned(),
            bytes: bytes.len() as u64,
            sha256: hex,
            pages,
        }
    }

    /// The first 12 hex digits of the content's SHA-256: the name of the document's folder.
    pub fn id(&self) -> String {
        self.sha256[..12].to_string()
    }
}

/// One page of a document to save: the page as read, its plan (the picture crops) and the assembled result.
pub struct PageSave<'a> {
    pub page: &'a Rgb,
    pub plan: &'a PagePlan,
    pub document: &'a Document,
}

/// What a finished document needs besides its pages.
pub struct DocSave<'a> {
    pub pages: Vec<PageSave<'a>>,
    /// Names, versions and formats of the models (`meta.json`).
    pub models: Value,
    pub micrinf_version: String,
    /// Milliseconds per stage (`meta.json`).
    pub timings: Value,
}

/// The OCR home (`$MICRINF_HOME/ocr`, or the folder of `--out-dir`).
pub struct Store {
    root: PathBuf,
    /// held from the first [`Store::begin`] on, see [`running`]
    run: OnceLock<running::Run>,
}

/// UTC time as `2026-12-18T12:00:00Z`.
fn iso_now() -> String {
    let secs = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rem) = ((secs / 86400) as i64, secs % 86400);
    // civil date of a day count (Howard Hinnant's algorithm)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// `path` replaced by `bytes`, through a temporary file in the same folder.
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension(format!("tmp-{}", std::process::id()));
    fs::write(&tmp, bytes).with_context(|| tmp.display().to_string())?;
    fs::rename(&tmp, path).with_context(|| path.display().to_string())
}

fn entry(src: &Source, opts: Options, created: &str, status: &str, error: Option<&str>, replaced_by: &Value) -> Value {
    json!({
        "id": src.id(),
        "name": src.name,
        "path": src.path,
        "sha256": src.sha256,
        "pages": src.pages,
        "bytes": src.bytes,
        "created": created,
        "updated": iso_now(),
        "status": status,
        "error": error,
        "replaced_by": replaced_by,
        "options": opts.to_json(),
        // pages read so far of the pages to read, while the document is being read
        "progress": if status == "running" { json!({ "done": 0, "total": src.pages }) } else { Value::Null },
    })
}

/// `src` is now the document of its path: the entries of other contents there name it as their successor.
fn replace_at_path(docs: &mut [Value], src: &Source) {
    let id = src.id();
    for d in docs.iter_mut() {
        if d["path"] == src.path && d["id"] != id && d["replaced_by"].is_null() {
            d["replaced_by"] = json!(id);
        }
    }
}

impl Store {
    /// The home at `root` (created with `docs/` when missing).
    pub fn open(root: &Path) -> Result<Store> {
        fs::create_dir_all(root.join("docs")).with_context(|| root.display().to_string())?;
        Ok(Store { root: root.to_path_buf(), run: OnceLock::new() })
    }

    pub fn doc_dir(&self, id: &str) -> PathBuf {
        self.root.join("docs").join(id)
    }

    /// `index.lock`, held until the returned file is dropped.
    fn lock(&self) -> Result<File> {
        let file = fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(self.root.join("index.lock"))
            .context("index.lock")?;
        let start = Instant::now();
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(file),
                Err(fs::TryLockError::WouldBlock) if start.elapsed() < LOCK_WAIT => {
                    std::thread::sleep(Duration::from_millis(50));
                }
                Err(fs::TryLockError::WouldBlock) => bail!("index.lock: another program holds it"),
                Err(fs::TryLockError::Error(e)) => return Err(anyhow!("index.lock: {e}")),
            }
        }
    }

    /// The run of this store, started when there is none yet (under `index.lock`).
    fn run(&self, _lock: &File) -> Result<&running::Run> {
        if self.run.get().is_none() {
            let _ = self.run.set(running::Run::start(&self.root)?);
        }
        self.run.get().ok_or_else(|| anyhow!("no run"))
    }

    fn index_path(&self) -> PathBuf {
        self.root.join("index.json")
    }

    /// The documents of the index. A missing file is an empty list, and so is a damaged one, which is kept as
    /// `index.json.bad`. A file that cannot be read or that another version wrote is an error: writing a new index
    /// in its place would lose its documents.
    fn read_docs(&self) -> Result<Vec<Value>> {
        let path = self.index_path();
        let bytes = match fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(e).with_context(|| path.display().to_string()),
        };
        let index = serde_json::from_slice::<Value>(&bytes).unwrap_or_default();
        if let Some(v) = index["version"].as_u64().filter(|&v| v != FORMAT_VERSION) {
            bail!("{} has version {v}, this micrinf writes version {FORMAT_VERSION}", path.display());
        }
        match index["docs"].as_array() {
            Some(docs) => Ok(docs.clone()),
            None => {
                let bad = self.root.join("index.json.bad");
                fs::rename(&path, &bad).with_context(|| bad.display().to_string())?;
                Ok(Vec::new())
            }
        }
    }

    fn write_docs(&self, docs: Vec<Value>) -> Result<()> {
        let text = serde_json::to_string_pretty(&json!({ "version": FORMAT_VERSION, "docs": docs }))?;
        write_atomic(&self.index_path(), text.as_bytes())
    }

    /// The documents of the index, as the app lists them.
    pub fn docs(&self) -> Result<Vec<Value>> {
        let _lock = self.lock()?;
        self.read_docs()
    }

    /// Enters the document of `src` in the index as `running` and returns its id. The same content again takes the same
    /// entry, which keeps a finished document as `previous` until the new one is done; another content at the same path
    /// leaves its entry as it was with `replaced_by` set to the new id.
    pub fn begin(&self, src: &Source, opts: Options) -> Result<String> {
        let id = src.id();
        let lock = self.lock()?;
        let run = self.run(&lock)?.name.clone();
        let mut docs = self.read_docs()?;
        self.recover_in(&mut docs);
        let created = docs
            .iter()
            .find(|d| d["id"] == id)
            .and_then(|d| d["created"].as_str().map(str::to_string))
            .unwrap_or_else(iso_now);
        replace_at_path(&mut docs, src);
        let mut new = entry(src, opts, &created, "running", None, &Value::Null);
        new["run"] = json!(run);
        if let Some(d) = docs.iter().find(|d| d["id"] == id) {
            let previous = if d["status"] == "done" { d } else { &d["previous"] };
            if previous.is_object() {
                new["previous"] = previous.clone();
            }
        }
        match docs.iter_mut().find(|d| d["id"] == id) {
            Some(d) => *d = new,
            None => docs.push(new),
        }
        self.write_docs(docs)?;
        Ok(id)
    }

    /// Ends the document `id` that this store is converting with an error; a document that was there before comes back.
    pub fn fail(&self, id: &str, error: &str) -> Result<()> {
        let Some(run) = self.run.get() else { return Ok(()) };
        let _lock = self.lock()?;
        let mut docs = self.read_docs()?;
        // a document that is done stays done (one run can finish some documents before another fails)
        if running::end_failed(&mut docs, id, &run.name, error) {
            self.write_docs(docs)?;
        }
        Ok(())
    }

    /// Records that `done` pages of the document `id` that this store is converting are read.
    pub fn progress(&self, id: &str, done: usize) -> Result<()> {
        let Some(run) = self.run.get() else { return Ok(()) };
        let _lock = self.lock()?;
        let mut docs = self.read_docs()?;
        if let Some(d) = docs.iter_mut().find(|d| d["id"] == id && d["run"] == run.name) {
            let total = d["progress"]["total"].clone();
            d["progress"] = json!({ "done": done, "total": total });
            d["updated"] = json!(iso_now());
            self.write_docs(docs)?;
        }
        Ok(())
    }

    /// The writer of the folder of the document of `src`: pages are added one by one, so that a long document never
    /// holds all its page images.
    pub fn writer(&self, src: &Source) -> Result<DocWriter> {
        let run = match self.run.get() {
            Some(r) => r,
            None => self.run(&self.lock()?)?,
        };
        let dir = self.root.join("docs").join(format!(".tmp-{}-{}", src.id(), run.token()));
        if dir.exists() {
            fs::remove_dir_all(&dir).with_context(|| dir.display().to_string())?;
        }
        fs::create_dir_all(dir.join("pages"))?;
        fs::create_dir_all(dir.join("imgs"))?;
        Ok(DocWriter { dir, run: run.token().to_string(), pages: Vec::new(), markdown: Vec::new(), finished: false })
    }

    /// Writes the folder of the document `id` (entered with [`Store::begin`]) and marks it `done`; returns the folder.
    pub fn finish(&self, src: &Source, opts: Options, save: &DocSave) -> Result<PathBuf> {
        let mut writer = self.writer(src)?;
        for p in &save.pages {
            writer.add_page(p.page, p.plan, p.document)?;
        }
        self.finish_writer(src, opts, writer, &save.models, &save.micrinf_version, &save.timings)
    }

    /// Completes the folder of `writer` (its pages are the document's pages) and marks the document `done`; returns the
    /// folder.
    pub fn finish_writer(
        &self,
        src: &Source,
        opts: Options,
        mut writer: DocWriter,
        models: &Value,
        micrinf_version: &str,
        timings: &Value,
    ) -> Result<PathBuf> {
        let id = src.id();
        // (the entry as it is now: another CLI may have set `replaced_by` since the beginning)
        let now = || -> Result<(String, Value)> {
            let docs = self.read_docs()?;
            let d = docs.iter().find(|d| d["id"] == id);
            Ok((
                d.and_then(|d| d["created"].as_str().map(str::to_string)).unwrap_or_else(iso_now),
                d.map_or(Value::Null, |d| d["replaced_by"].clone()),
            ))
        };
        let (created, replaced_by) = {
            let _lock = self.lock()?;
            now()?
        };
        let src = Source { pages: writer.pages.len(), ..src.clone() };
        let mut done = entry(&src, opts, &created, "done", None, &replaced_by);
        let docs_dir = self.root.join("docs");
        let tmp = writer.dir.clone();
        writer.write_rest(&done, models, micrinf_version, timings)?;
        // the folder and the entry change together, under the lock
        let lock = self.lock()?;
        done["replaced_by"] = now()?.1;
        let mut docs = self.read_docs()?;
        // a folder cannot be renamed over a non-empty one: the old one steps aside first
        let dir = self.doc_dir(&id);
        let old = docs_dir.join(format!(".old-{id}-{}", writer.run));
        let had_old = dir.exists();
        if had_old {
            fs::rename(&dir, &old).with_context(|| dir.display().to_string())?;
        }
        if let Err(e) = fs::rename(&tmp, &dir) {
            if had_old {
                let _ = fs::rename(&old, &dir);
            }
            return Err(anyhow!("{}: {e}", dir.display()));
        }
        writer.finished = true;
        match docs.iter_mut().find(|d| d["id"] == id) {
            Some(d) => *d = done,
            None => docs.push(done),
        }
        self.write_docs(docs)?;
        drop(lock);
        if had_old {
            let _ = fs::remove_dir_all(&old);
        }
        Ok(dir)
    }
}

/// The folder of a document being written (`docs/.tmp-<id>-<run>`); dropped before [`Store::finish_writer`] completes it,
/// the folder is removed.
pub struct DocWriter {
    dir: PathBuf,
    /// the run's part of the folder's name
    run: String,
    pages: Vec<Value>,
    markdown: Vec<String>,
    finished: bool,
}

impl DocWriter {
    /// Writes the next page: its image, its picture crops; keeps its JSON and Markdown for the document's files.
    pub fn add_page(&mut self, page: &Rgb, plan: &PagePlan, document: &Document) -> Result<()> {
        let n = self.pages.len() + 1;
        let image = format!("pages/p{n:04}.jpg");
        let small = jpeg::fit(page, jpeg::PAGE_MAX_SIDE);
        fs::write(self.dir.join(&image), jpeg::encode(&small, jpeg::PAGE_QUALITY)?)?;
        for pic in &plan.pictures {
            let path = self.dir.join(&pic.path);
            if !path.starts_with(self.dir.join("imgs")) || pic.path.contains("..") {
                bail!("picture path {}: not under imgs/", pic.path);
            }
            fs::write(path, jpeg::encode(&pic.image, jpeg::CROP_QUALITY)?)?;
        }
        self.pages.push(document.page_json(n, &image));
        self.markdown.push(document.to_markdown());
        Ok(())
    }

    /// The files that need all pages.
    fn write_rest(&self, entry: &Value, models: &Value, micrinf_version: &str, timings: &Value) -> Result<()> {
        fs::write(self.dir.join("document.md"), format!("{}\n", self.markdown.join(PAGE_SEPARATOR)))?;
        let doc = json!({ "version": FORMAT_VERSION, "pages": self.pages });
        fs::write(self.dir.join("document.json"), serde_json::to_string_pretty(&doc)?)?;
        let mut meta = entry.clone();
        meta["models"] = models.clone();
        meta["micrinf_version"] = json!(micrinf_version);
        meta["timings"] = timings.clone();
        fs::write(self.dir.join("meta.json"), serde_json::to_string_pretty(&meta)?)?;
        Ok(())
    }
}

impl Drop for DocWriter {
    fn drop(&mut self) {
        if !self.finished {
            let _ = fs::remove_dir_all(&self.dir);
        }
    }
}
