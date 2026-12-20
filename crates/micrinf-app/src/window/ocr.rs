//! Documents (OCR), the app's side: the page asks for the list, a document, its pictures and a delete; pictures or PDFs
//! dropped on the Documents view or chosen with File › Add Document… wait in a queue, and when the reader is free ALL
//! waiting files are read by one `micrinf ocr a b c …` call in the background. What the CLI saved is read from
//! `$MICRINF_HOME/ocr` by [`crate::ocr`]; the page shows each file's own entry (running with its progress, done, or
//! failed with its error), the waiting files from the queue, and for a file that failed before the CLI wrote an entry
//! the reason from what the CLI wrote to stderr.
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use super::App;
use crate::ocr::queue::{self, Queue};
use crate::ocr::{self, models, run};

#[derive(Default)]
pub struct State {
    /// the files waiting and the ones the running call reads
    queue: Mutex<Queue>,
    /// the width of the Documents panel in points (0: it is closed) and whether a document is in review: a file dropped
    /// there is converted instead of attached to the chat ([`takes_drop`])
    panel: AtomicU32,
    review: AtomicBool,
    /// the files of the last call that failed without an entry of their own `{state: failed, file, error}`, until the
    /// next call starts (the page may be opened after it)
    last: Mutex<Value>,
    /// the stopped runs whose documents were ended last ([`App::ocr_recover`]: not tried twice)
    recovered: Mutex<Vec<String>>,
    /// the running `micrinf download` of the OCR models (window/ocr_model.rs)
    pub(super) download: Mutex<Option<(&'static str, std::process::Child)>>,
}

impl App {
    /// Documents that stay `running` although their conversion was killed: the CLI ends them, then the list comes again.
    fn ocr_recover(self: &Arc<Self>, docs: &[ocr::Entry]) {
        let runs = ocr::stopped(&ocr::home(), docs);
        let Some(cli) = self.cli.clone().filter(|_| !runs.is_empty()) else { return };
        if std::mem::replace(&mut *self.ocr.recovered.lock().unwrap(), runs.clone()) == runs {
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || {
            let _ = run::recover_command(&cli).status();
            me.emit_ocr_list();
        });
    }

    fn emit_ocr_list(self: &Arc<Self>) {
        let (docs, error) = match ocr::list(&ocr::home()) {
            Ok(d) => (d, None),
            Err(e) => (vec![], Some(e)),
        };
        self.ocr_recover(&docs);
        // each finished document that is not replaced carries its chat switch (`chat_on`); the others have none
        let on = ocr::switch::on_ids(&ocr::home(), &docs).unwrap_or_default();
        let docs: Vec<Value> = docs
            .iter()
            .map(|d| {
                let mut v = serde_json::to_value(d).unwrap_or(Value::Null);
                v["chat_on"] = if ocr::switch::eligible(d) { json!(on.contains(&d.id)) } else { Value::Null };
                v
            })
            .collect();
        let run = self.ocr.last.lock().unwrap().clone();
        let names = |v: &[PathBuf]| v.iter().map(|p| queue::name(p)).collect::<Vec<_>>();
        let (waiting, running) = {
            let q = self.ocr.queue.lock().unwrap();
            (names(q.waiting()), names(q.running()))
        };
        // (null: the models can be used)
        let models = models::current().err();
        self.emit(json!({"ev": "ocr_list", "docs": docs, "error": error, "run": run, "enabled": enabled(),
                         "queue": {"waiting": waiting, "running": running}, "models": models}));
    }

    fn refuse(&self, name: &str, why: &str) {
        self.emit(json!({"ev": "ocr_run", "state": "refused", "file": name, "error": why}));
    }

    /// Queue `files` for reading (a picture or a PDF each) and start a call when the reader is free.
    pub(super) fn ocr_enqueue(self: &Arc<Self>, files: Vec<PathBuf>) {
        if files.is_empty() {
            return;
        }
        let name = |f: &Path| queue::name(f);
        if self.cli.is_none() {
            return self.refuse("", "the micrinf command-line tool was not found (it comes with the app)");
        }
        // Markdown files are only stored: that needs no models and works with the OCR switch off
        let (md, files): (Vec<PathBuf>, Vec<PathBuf>) = files.into_iter().partition(|f| run::is_markdown(f));
        if !md.is_empty() {
            self.ocr_keep(md);
        }
        if files.is_empty() {
            return;
        }
        // without the models nothing is queued: the Documents panel says so, with a button (switched off, files wait)
        if models::current().is_err() {
            return self.emit_ocr_list();
        }
        let (ok, other): (Vec<PathBuf>, Vec<PathBuf>) =
            files.into_iter().partition(|f| run::is_readable(f) && f.is_file());
        if !other.is_empty() {
            let names: Vec<String> = other.iter().map(|f| name(f)).collect();
            self.refuse(&names.join(", "), "not a PDF, PNG, JPEG or Markdown file");
        }
        // (the CLI records the absolute path: the queue and the entries are matched by it)
        let ok: Vec<PathBuf> = ok.into_iter().map(|f| std::path::absolute(&f).unwrap_or(f)).collect();
        let added = self.ocr.queue.lock().unwrap().add(ok);
        if added.queued == 0 && added.duplicates > 0 {
            self.refuse("", "already waiting or being converted");
        }
        self.emit_ocr_list();
        self.ocr_pump();
    }

    /// Store Markdown files as documents (`micrinf ocr --keep`, a few milliseconds); the list is sent when it is done.
    fn ocr_keep(self: &Arc<Self>, files: Vec<PathBuf>) {
        let Some(cli) = self.cli.clone() else { return };
        let me = self.clone();
        std::thread::spawn(move || {
            let files: Vec<PathBuf> = files.into_iter().map(|f| std::path::absolute(&f).unwrap_or(f)).collect();
            let out = run::keep_command(&cli, &files).output();
            match out {
                Ok(o) => {
                    for (file, why) in run::kept_failures(&String::from_utf8_lossy(&o.stdout)) {
                        me.refuse(&queue::name(Path::new(&file)), &why);
                    }
                    if o.stdout.is_empty() {
                        me.refuse("", "the Markdown file could not be stored");
                    }
                }
                Err(e) => me.refuse("", &format!("cannot run micrinf ocr: {e}")),
            }
            me.emit_ocr_list();
        });
    }

    /// When no call runs and files wait: one `micrinf ocr` call for all of them, in the background; when it is over,
    /// the next call for what waited meanwhile.
    fn ocr_pump(self: &Arc<Self>) {
        let Some(cli) = self.cli.clone() else { return };
        // switched off: what runs finishes, what waits stays waiting
        if !enabled() {
            return;
        }
        let Some(batch) = self.ocr.queue.lock().unwrap().next_batch() else { return };
        let me = self.clone();
        std::thread::spawn(move || {
            *me.ocr.last.lock().unwrap() = Value::Null;
            me.emit_ocr_list();
            let result = match models::current() {
                Ok(m) => run::command(&cli, &batch, m.as_ref())
                    .spawn()
                    .and_then(|c| c.wait_with_output())
                    .map_err(|e| format!("cannot run micrinf ocr: {e}")),
                Err(_) => Err("the OCR model folder is not usable".to_string()),
            };
            let error = match result {
                Ok(out) if out.status.success() => None,
                Ok(out) => Some(run::failure(&String::from_utf8_lossy(&out.stderr), &out.status)),
                Err(e) => Some(e),
            };
            if let Some(error) = error {
                // (killed: its documents are ended first, so that the list below is the final one)
                if !ocr::stopped(&ocr::home(), &ocr::list(&ocr::home()).unwrap_or_default()).is_empty() {
                    let _ = run::recover_command(&cli).status();
                }
                // a file with a failed entry shows its own error in the list; one without is shown with this one
                let entries = ocr::list(&ocr::home()).unwrap_or_default();
                let lost: Vec<String> = queue::without_entry(&batch, &entries).iter().map(|f| queue::name(f)).collect();
                if !lost.is_empty() {
                    *me.ocr.last.lock().unwrap() =
                        json!({"ev": "ocr_run", "state": "failed", "file": lost.join(", "), "error": error});
                }
            }
            me.ocr.queue.lock().unwrap().finish();
            me.emit_ocr_list();
            me.ocr_pump();
        });
    }

    /// Is a conversion reading the models now?
    pub(super) fn ocr_converting(&self) -> bool {
        !self.ocr.queue.lock().unwrap().running().is_empty()
    }

    /// The OCR switch (Settings › OCR models): saved on its own. Off: a running conversion finishes, nothing new
    /// starts and the waiting files wait. On: the waiting files go on.
    fn ocr_enable(self: &Arc<Self>, on: bool) {
        crate::settings::update(|s| s.ocr_enabled = on);
        self.emit(json!({"ev": "ocr_models", "rows": self.ocr_model_rows()}));
        self.emit_ocr_list();
        if on {
            self.ocr_pump();
        }
    }

    /// Files dropped on the window: queued for conversion when they land on the Documents panel or on a document in
    /// review (true: the drop is taken), else the chat gets them as before.
    pub(super) fn ocr_drop(self: &Arc<Self>, e: wry::DragDropEvent) -> bool {
        let wry::DragDropEvent::Drop { paths, position } = e else { return false };
        if !takes_drop(self.ocr.review.load(Ordering::SeqCst), self.ocr.panel.load(Ordering::SeqCst), position.0) {
            return false;
        }
        self.emit(json!({"ev": "ocr_dropped"}));
        self.ocr_enqueue(paths);
        true
    }

    pub(super) fn ocr_ipc(self: &Arc<Self>, cmd: &str, v: &Value) -> bool {
        let me = self.clone();
        let id = v["id"].as_str().unwrap_or("").to_string();
        let cmd_is_all = cmd == "ocr_chat_all";
        match cmd {
            "ocr_view" => {
                let panel = v["panel"].as_u64().unwrap_or(0).min(4000) as u32;
                self.ocr.panel.store(panel, Ordering::SeqCst);
                self.ocr.review.store(v["review"].as_bool() == Some(true), Ordering::SeqCst);
                if panel > 0 {
                    self.emit_ocr_list();
                }
            }
            "ocr_models" => self.emit(json!({"ev": "ocr_models", "rows": self.ocr_model_rows()})),
            "ocr_list" => self.emit_ocr_list(),
            "ocr_chat_switch" | "ocr_chat_all" => {
                let on = v["on"].as_bool() == Some(true);
                std::thread::spawn(move || {
                    let home = ocr::home();
                    if let Ok(entries) = ocr::list(&home) {
                        let ids: Vec<String> =
                            if cmd_is_all { entries.iter().map(|e| e.id.clone()).collect() } else { vec![id] };
                        let _ = ocr::switch::set(&home, &entries, &ids, on);
                    }
                    me.emit_ocr_list();
                });
            }
            "ocr_enable" => self.ocr_enable(v["on"].as_bool() != Some(false)),
            "ocr_model_download" => self.ocr_model_download(v["id"].as_str().unwrap_or("")),
            "ocr_model_remove" => self.ocr_model_remove(v["id"].as_str().unwrap_or("")),
            "ocr_open" => {
                std::thread::spawn(move || {
                    let r = ocr::load(&ocr::home(), &id);
                    me.emit(match r {
                        Ok((doc, markdown)) => json!({"ev": "ocr_doc", "id": id, "doc": doc, "markdown": markdown}),
                        Err(e) => json!({"ev": "ocr_doc", "id": id, "error": e}),
                    });
                });
            }
            "ocr_image" => {
                let rel = v["path"].as_str().unwrap_or("").to_string();
                std::thread::spawn(move || {
                    let r = ocr::image_url(&ocr::home(), &id, &rel);
                    me.emit(match r {
                        Ok(url) => json!({"ev": "ocr_image", "id": id, "path": rel, "url": url}),
                        Err(e) => json!({"ev": "ocr_image", "id": id, "path": rel, "error": e}),
                    });
                });
            }
            "ocr_delete" => {
                std::thread::spawn(move || {
                    let r = ocr::delete(&ocr::home(), &id);
                    me.emit(json!({"ev": "ocr_deleted", "id": id, "error": r.err()}));
                    me.emit_ocr_list();
                });
            }
            "ocr_reveal" => {
                if let Ok(dir) = ocr::folder(&ocr::home(), &id) {
                    reveal(&dir);
                }
            }
            "ocr_pick" => {
                // (a Markdown file needs no models: what cannot be converted is said after the choice)
                std::thread::spawn(move || me.ocr_enqueue(run::choose_files()));
            }
            _ => return false,
        }
        true
    }
}

/// Whether documents may be converted (the OCR switch; on unless turned off).
fn enabled() -> bool {
    crate::settings::load().ocr_enabled
}

/// Is a file dropped at `x` (points from the left of the window) taken for conversion? On a document in review
/// (the whole window), or on the Documents panel (the left `panel` points); elsewhere it is the chat's.
fn takes_drop(review: bool, panel: u32, x: i32) -> bool {
    review || (panel > 0 && x < panel as i32)
}

/// Show the document's own folder in Finder (its `document.md`, `imgs` and pages), not its parent with it selected.
fn reveal(p: &Path) {
    let _ = reveal_command(p).spawn();
}

/// `open <dir>`: Finder shows what is in the folder (`-R` would show its parent).
fn reveal_command(p: &Path) -> std::process::Command {
    let mut c = std::process::Command::new("/usr/bin/open");
    c.arg(p);
    c
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_drop_on_the_panel_or_the_review_converts_and_on_the_chat_attaches() {
        // nothing open: the chat
        assert!(!takes_drop(false, 0, 10));
        // the panel is 340 wide: left of its edge converts, right of it (the chat beside it) attaches
        assert!(takes_drop(false, 340, 339));
        assert!(!takes_drop(false, 340, 340));
        assert!(!takes_drop(false, 340, 900));
        // a document in review covers the window
        assert!(takes_drop(true, 0, 900) && takes_drop(true, 340, 900));
    }

    #[test]
    fn show_in_finder_opens_the_documents_own_folder() {
        let c = reveal_command(Path::new("/h/ocr/docs/abc"));
        assert_eq!(c.get_args().collect::<Vec<_>>(), ["/h/ocr/docs/abc"]);
    }
}
