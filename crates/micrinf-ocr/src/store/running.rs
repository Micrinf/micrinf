//! Documents whose conversion stopped without a word (the CLI was killed, ran out of memory, the Mac went down).
//!
//! A CLI that enters documents as `running` holds an advisory lock on a file of its own in the OCR home
//! (`.run-<time>-<pid>-<n>.lock`, named in the entry's `run`) until it ends; the system lets go of the lock however the
//! process ends. So an entry whose file is gone or not locked belongs to a run that is over: [`Store::recover`] turns it
//! `failed`, or back into the document that was there before (the entry's `previous`), and clears the folders the run
//! left (`docs/.tmp-<id>-<run>`, `docs/.old-<id>-<run>`).
use super::{iso_now, Store};
use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

/// The error of a document whose conversion ended without one.
pub const STOPPED: &str = "the conversion stopped before it was finished";

/// The lock a CLI holds while its documents are `running`.
pub(super) struct Run {
    pub name: String,
    path: PathBuf,
    _file: File,
}

/// A name no other run has or had: digits and `-` (a process id alone comes back after a while).
pub(super) fn unique() -> String {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let time = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_micros());
    format!("{time}-{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed))
}

impl Run {
    /// Made under `index.lock`, so that no other program sees the file before it is locked.
    pub fn start(root: &Path) -> Result<Run> {
        let name = format!(".run-{}.lock", unique());
        let path = root.join(&name);
        let file = File::create_new(&path).with_context(|| path.display().to_string())?;
        file.try_lock().with_context(|| path.display().to_string())?;
        Ok(Run { name, path, _file: file })
    }

    /// The part of the name that the run's folders have too.
    pub fn token(&self) -> &str {
        token(&self.name).unwrap_or_default()
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// What [`unique`] made in the lock file's name `name` (the index may be damaged: no other file is opened or removed).
fn token(name: &str) -> Option<&str> {
    name.strip_prefix(".run-")?.strip_suffix(".lock").filter(|t| is_token(t))
}

fn is_token(t: &str) -> bool {
    !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit() || b == b'-')
}

/// Whether the run with the lock file `name` is over: nothing holds its lock. When that cannot be found out (no more
/// open files, no permission) it counts as going on, so that a living run never loses its documents.
pub fn is_over(root: &Path, name: &str) -> bool {
    if token(name).is_none() {
        return true;
    }
    match File::open(root.join(name)) {
        Ok(f) => f.try_lock().is_ok(),
        Err(e) => e.kind() == std::io::ErrorKind::NotFound,
    }
}

/// Ends the document `id`, which the run `run` is converting, with `error`: the document that was there before comes back (its `error` says that
/// the new conversion failed), else the entry is `failed`. What the conversion had replaced is current again.
/// An entry that another run has taken over since stays as it is.
pub(super) fn end_failed(docs: &mut [Value], id: &str, run: &str, error: &str) -> bool {
    let Some(d) = docs.iter_mut().find(|d| d["id"] == id && d["status"] == "running" && d["run"] == run) else {
        return false;
    };
    let mut previous = d["previous"].take();
    let successor = previous["replaced_by"].clone();
    let restored = previous.is_object();
    if restored {
        previous["error"] = json!(error);
        *d = previous;
    } else {
        d["status"] = json!("failed");
        d["error"] = json!(error);
        d["updated"] = json!(iso_now());
        if let Some(o) = d.as_object_mut() {
            o.remove("previous");
            o.remove("run");
        }
    }
    for other in docs.iter_mut().filter(|o| o["replaced_by"] == id) {
        if !restored || other["id"] == successor {
            other["replaced_by"] = Value::Null;
        }
    }
    true
}

impl Store {
    /// Ends the documents whose run is over ([`STOPPED`]); returns how many. Entries without a `run` are left alone.
    pub fn recover(&self) -> Result<usize> {
        let _lock = self.lock()?;
        let mut docs = self.read_docs()?;
        let ended = self.recover_in(&mut docs);
        if ended > 0 {
            self.write_docs(docs)?;
        }
        Ok(ended)
    }

    pub(super) fn recover_in(&self, docs: &mut [Value]) -> usize {
        let over: Vec<(String, String)> = docs
            .iter()
            .filter(|d| d["status"] == "running")
            .filter_map(|d| Some((d["id"].as_str()?.to_string(), d["run"].as_str()?.to_string())))
            .filter(|(_, run)| is_over(&self.root, run))
            .collect();
        for (id, run) in &over {
            end_failed(docs, id, run, STOPPED);
        }
        self.sweep();
        over.len()
    }

    /// Removes what runs that are over left: their folders and lock files. A document whose folder had stepped aside
    /// for a new one that never came gets it back. Under `index.lock`; what cannot be removed now stays for the next time.
    fn sweep(&self) {
        let names = |dir: &Path| -> Vec<String> {
            let Ok(entries) = fs::read_dir(dir) else { return Vec::new() };
            entries.filter_map(|e| e.ok()?.file_name().into_string().ok()).collect()
        };
        let docs = self.root.join("docs");
        for name in names(&docs) {
            let Some((kind, rest)) = name.strip_prefix('.').and_then(|n| n.split_once('-')) else { continue };
            let Some((id, run)) = rest.split_once('-') else { continue };
            let ours = matches!(kind, "tmp" | "old")
                && id.len() == 12
                && id.bytes().all(|b| b.is_ascii_hexdigit())
                && is_token(run);
            if !ours || !is_over(&self.root, &format!(".run-{run}.lock")) {
                continue;
            }
            let (left, dir) = (docs.join(&name), docs.join(id));
            if kind == "tmp" || dir.exists() || fs::rename(&left, &dir).is_err() {
                let _ = fs::remove_dir_all(&left);
            }
        }
        for name in names(&self.root) {
            if token(&name).is_some() && is_over(&self.root, &name) {
                let _ = fs::remove_file(self.root.join(&name));
            }
        }
    }
}
