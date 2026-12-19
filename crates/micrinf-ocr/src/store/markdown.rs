//! A Markdown file kept as a document: it is not converted, only stored. Its id is the first 12 hex digits of the sha256
//! of its bytes like any document's; the entry is `done` with `kind: "markdown"` and no pages, the folder holds
//! `document.md` (the file as it is), an empty `document.json` (`pages: []`) and `meta.json`. It needs no models.
//! The pictures a file refers to are not copied.
use super::running::unique;
use super::{entry, iso_now, replace_at_path, write_atomic, Options, Source, Store, FORMAT_VERSION};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::fs;
use std::path::Path;

/// The largest Markdown file that is kept.
pub const MAX_BYTES: usize = 8 << 20;

/// What storing a Markdown file did.
#[derive(Debug, PartialEq, Eq)]
pub enum Kept {
    /// stored now, under this id
    Saved(String),
    /// the same content was stored before; nothing was written
    Same(String),
}

/// Whether `path` names a Markdown file (`.md` or `.markdown`, any case).
pub fn is_markdown(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| ["md", "markdown"].iter().any(|m| e.eq_ignore_ascii_case(m)))
}

impl Store {
    /// Keeps the Markdown file `path` whose content is `bytes` (UTF-8, at most [`MAX_BYTES`]). The same content again
    /// is not stored twice (the entry stays as it is). Another content at the same path marks the earlier entry
    /// `replaced_by`. The index is changed under `index.lock`, atomically, and the folder is written next to its place
    /// and renamed, as for a converted document.
    pub fn keep_markdown(&self, path: &Path, bytes: &[u8]) -> Result<Kept> {
        if bytes.len() > MAX_BYTES {
            bail!("{} is too large ({} MB; at most {} MB)", path.display(), bytes.len() >> 20, MAX_BYTES >> 20);
        }
        let text = std::str::from_utf8(bytes).map_err(|_| anyhow!("{} is not UTF-8 text", path.display()))?;
        let src = Source::new(path, bytes, 0);
        let id = src.id();
        let _lock = self.lock()?;
        let mut docs = self.read_docs()?;
        let here = docs.iter().position(|d| d["id"] == id && d["status"] == "done");
        if let Some(i) = here.filter(|_| self.doc_dir(&id).join("document.md").is_file()) {
            // (a file changed back to an earlier content: that document is the current one again)
            if docs[i]["path"] == src.path && !docs[i]["replaced_by"].is_null() {
                docs[i]["replaced_by"] = Value::Null;
                replace_at_path(&mut docs, &src);
                self.write_docs(docs)?;
            }
            return Ok(Kept::Same(id));
        }
        let tmp = self.root.join("docs").join(format!(".tmp-{id}-{}", unique()));
        fs::create_dir_all(&tmp).with_context(|| tmp.display().to_string())?;
        let mut done = entry(&src, Options::default(), &iso_now(), "done", None, &Value::Null);
        done["kind"] = json!("markdown");
        let written = (|| -> Result<()> {
            write_atomic(&tmp.join("document.md"), text.as_bytes())?;
            write_atomic(
                &tmp.join("document.json"),
                serde_json::to_string_pretty(&json!({ "version": FORMAT_VERSION, "pages": [] }))?.as_bytes(),
            )?;
            write_atomic(&tmp.join("meta.json"), serde_json::to_string_pretty(&done)?.as_bytes())?;
            Ok(())
        })();
        if let Err(e) = written {
            let _ = fs::remove_dir_all(&tmp);
            return Err(e);
        }
        let dir = self.doc_dir(&id);
        if dir.exists() {
            // (a failed or older entry of the same content: its folder is replaced)
            fs::remove_dir_all(&dir).with_context(|| dir.display().to_string())?;
        }
        if let Err(e) = fs::rename(&tmp, &dir) {
            let _ = fs::remove_dir_all(&tmp);
            return Err(anyhow!("{}: {e}", dir.display()));
        }
        replace_at_path(&mut docs, &src);
        match docs.iter_mut().find(|d| d["id"] == id) {
            Some(d) => *d = done,
            None => docs.push(done),
        }
        self.write_docs(docs)?;
        Ok(Kept::Saved(id))
    }
}
