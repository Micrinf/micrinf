//! The OCR models in the models directory (`<models>/PaddleOCR-VL-1.8-Mac`, see `micrinf_models::ocr`), as Settings
//! offers them: an on/off "Download the OCR model". On downloads the repository with `micrinf download` (progress,
//! resume and the hash check are the CLI's); off asks first, then removes ONLY that folder (a link is removed alone:
//! the files it points to stay). The models are loaded by `micrinf ocr` only while it reads and freed when it exits:
//! nothing of them stays in memory.
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};

use micrinf_models::ocr::OcrModel;

use super::App;
use crate::server::daemon;

/// What a failed download tells the page: the HTTP status of a repository that cannot be read.
pub fn failure_code(status: Option<u64>) -> &'static str {
    match status {
        // not signed in, or not allowed
        Some(401 | 403) => "login",
        // not published yet (a private repository also answers 404 to those not signed in)
        Some(404) => "unavailable",
        _ => "other",
    }
}

/// How the folder `dir` is: `none`, `partial` (something is there, e.g. a stopped download), or `complete`; whether
/// it is a link (to files elsewhere); `bytes`: about the download size, `disk`: what is on disk now (null: nothing).
pub fn status(dir: &Path) -> Value {
    let meta = dir.symlink_metadata().ok();
    let link = meta.as_ref().is_some_and(|m| m.file_type().is_symlink());
    let state = if meta.is_none() {
        "none"
    } else if micrinf_models::ocr::check(dir).is_ok() {
        "complete"
    } else {
        "partial"
    };
    let disk = (state != "none").then(|| micrinf_models::dir_bytes(dir));
    json!({"dir": dir, "state": state, "link": link, "bytes": micrinf_models::ocr::BYTES, "disk": disk})
}

/// The page's row of an OCR model: its names and its [`status`].
pub fn row(model: &OcrModel) -> Value {
    let mut v = status(&model.dir());
    v["id"] = json!(model.id);
    v["name"] = json!(model.name);
    v["secondary"] = json!(model.secondary);
    v["bytes"] = json!(model.bytes);
    v["memory"] = json!(model.memory_bytes);
    v
}

/// [`row`] with the OCR switch of the settings (`enabled`), as the page gets it.
pub fn page_row(model: &OcrModel) -> Value {
    let mut v = row(model);
    v["enabled"] = json!(crate::settings::load().ocr_enabled);
    v
}

#[derive(Debug, PartialEq)]
pub enum Removed {
    Nothing,
    /// the folder and what is in it
    Folder,
    /// only the link; the files it points to are untouched
    Link,
}

/// Remove the OCR model folder `dir` (only a folder of that name), or only its link.
pub fn remove(dir: &Path) -> Result<Removed, String> {
    if !micrinf_models::ocr::is_folder(dir) {
        return Err(format!("{} is not the OCR model folder", dir.display()));
    }
    let Ok(meta) = dir.symlink_metadata() else { return Ok(Removed::Nothing) };
    let err = |e: std::io::Error| format!("cannot remove {}: {e}", dir.display());
    if meta.file_type().is_symlink() {
        std::fs::remove_file(dir).map_err(err)?;
        Ok(Removed::Link)
    } else if meta.is_dir() {
        std::fs::remove_dir_all(dir).map_err(err)?;
        Ok(Removed::Folder)
    } else {
        Err(format!("{} is not a folder", dir.display()))
    }
}

/// Takes the value out of `slot` if it is the caller's own.
fn take_own<T>(slot: &mut Option<T>, own: impl Fn(&T) -> bool) -> Option<T> {
    if slot.as_ref().is_some_and(own) {
        slot.take()
    } else {
        None
    }
}

/// One line of `micrinf download --json`: what the page needs.
#[derive(Debug, Default, PartialEq)]
pub struct Line {
    pub done: Option<u64>,
    pub total: Option<u64>,
    pub error: Option<String>,
    pub status: Option<u64>,
}

pub fn parse_line(line: &str) -> Option<Line> {
    let v: Value = serde_json::from_str(line).ok()?;
    let event = v["event"].as_str()?;
    let mut l =
        Line { done: v["done"].as_u64().or_else(|| v["have"].as_u64()), total: v["total"].as_u64(), ..Line::default() };
    if event == "error" {
        l.error = Some(v["message"].as_str().unwrap_or("download failed").to_string());
        l.status = v["status"].as_u64();
    }
    Some(l)
}

impl App {
    fn ocr_model_event(&self, model: &OcrModel, state: &str, extra: Value) {
        // (`what`: running, done, removed or error; `state` is the folder's own: none, partial or complete)
        let mut v = json!({"ev": "ocr_model", "what": state});
        if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
            o.extend(e);
        }
        if let (Some(o), Value::Object(s)) = (v.as_object_mut(), page_row(model)) {
            o.extend(s);
        }
        self.emit(v);
    }

    /// The OCR model rows for the settings page.
    pub(super) fn ocr_model_rows(&self) -> Value {
        let running = self.ocr.download.lock().unwrap().as_ref().map(|(id, _)| *id);
        Value::Array(
            micrinf_models::ocr::MODELS
                .iter()
                .map(|m| {
                    let mut r = page_row(m);
                    r["downloading"] = json!(running == Some(m.id));
                    // (for the confirm of a download; not in every progress event)
                    r["free_bytes"] = json!(if r["state"] == "complete" {
                        None
                    } else {
                        crate::server::daemon::free_bytes(&m.dir())
                    });
                    r
                })
                .collect(),
        )
    }

    /// `micrinf download --repo <repo>` into the models directory, in the background (one download at a time).
    pub(super) fn ocr_model_download(self: &Arc<Self>, id: &str) {
        let Some(model) = micrinf_models::ocr::by_id(id) else { return };
        let dir = model.dir();
        if self.ocr.download.lock().unwrap().is_some() {
            return;
        }
        // (a link goes to files that are not ours to change)
        if dir.symlink_metadata().is_ok_and(|m| m.file_type().is_symlink()) {
            return self.ocr_model_event(model, "error", json!({"code": "link", "msg": "the folder is a link"}));
        }
        let Some(mut cmd) = daemon::download_command(self.cli.as_deref(), model.repo, &dir, false) else {
            return self.ocr_model_event(
                model,
                "error",
                json!({"code": "other", "msg": "the micrinf command-line tool was not found (it comes with the app)"}),
            );
        };
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                return self.ocr_model_event(
                    model,
                    "error",
                    json!({"code": "other", "msg": format!("cannot run the download: {e}")}),
                )
            }
        };
        let (stdout, stderr, pid) = (child.stdout.take(), child.stderr.take(), child.id());
        *self.ocr.download.lock().unwrap() = Some((model.id, child));
        let me = self.clone();
        std::thread::spawn(move || {
            use std::io::BufRead;
            let tail = Arc::new(std::sync::Mutex::new(String::new()));
            let t = tail.clone();
            let err_reader = stderr.map(|e| {
                std::thread::spawn(move || {
                    for l in std::io::BufReader::new(e).lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
                        *t.lock().unwrap() = l;
                    }
                })
            });
            let (mut total, mut error, mut status) = (model.bytes, None, None);
            // (stdout ends when the process does; a cancel kills it)
            if let Some(out) = stdout {
                let mut last = std::time::Instant::now() - Duration::from_secs(1);
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    let Some(l) = parse_line(&line) else { continue };
                    total = l.total.unwrap_or(total);
                    if l.error.is_some() {
                        (error, status) = (l.error, l.status);
                    }
                    if let (Some(done), true) = (l.done, last.elapsed() >= Duration::from_millis(500)) {
                        last = std::time::Instant::now();
                        me.ocr_model_event(model, "running", json!({"done": done, "total": total}));
                    }
                }
            }
            if let Some(r) = err_reader {
                let _ = r.join();
            }
            // (removed by the page meanwhile, or another download runs by now: that one is not ours, nothing to say)
            let child = take_own(&mut me.ocr.download.lock().unwrap(), |(_, c)| c.id() == pid);
            let Some((_, mut child)) = child else { return };
            match child.wait().ok() {
                Some(s) if s.success() => me.ocr_model_event(model, "done", json!({})),
                // killed: nothing to say
                Some(s) if std::os::unix::process::ExitStatusExt::signal(&s).is_some() => {}
                _ => {
                    let msg = error.unwrap_or_else(|| tail.lock().unwrap().clone());
                    me.ocr_model_event(model, "error", json!({"code": failure_code(status), "msg": msg}));
                }
            }
        });
    }

    /// Remove an OCR model: stop its running download, then remove the folder (or only the link).
    pub(super) fn ocr_model_remove(self: &Arc<Self>, id: &str) {
        let Some(model) = micrinf_models::ocr::by_id(id) else { return };
        // (the page does not offer it then, but what it knows may be a moment old)
        if self.ocr_converting() {
            return self.ocr_model_event(
                model,
                "error",
                json!({"code": "busy", "msg": "a document is being converted with these files"}),
            );
        }
        {
            let mut d = self.ocr.download.lock().unwrap();
            if d.as_ref().is_some_and(|(i, _)| *i == model.id) {
                if let Some((_, mut c)) = d.take() {
                    let _ = c.kill();
                    let _ = c.wait();
                }
            }
        }
        match remove(&model.dir()) {
            Ok(r) => self.ocr_model_event(model, "removed", json!({"link": r == Removed::Link})),
            Err(e) => self.ocr_model_event(model, "error", json!({"code": "other", "msg": e})),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-ocr-model-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn a_download_takes_only_its_own_process() {
        let mut slot = Some(("ocr", 7));
        assert_eq!(take_own(&mut slot, |s| s.1 == 6), None);
        assert_eq!(slot, Some(("ocr", 7)), "another download stays");
        assert_eq!(take_own(&mut slot, |s| s.1 == 7), Some(("ocr", 7)));
        assert_eq!(take_own(&mut slot, |s| s.1 == 7), None, "removed by the page");
    }

    #[test]
    fn http_statuses_become_codes_for_the_page() {
        assert_eq!(failure_code(Some(401)), "login");
        assert_eq!(failure_code(Some(403)), "login");
        assert_eq!(failure_code(Some(404)), "unavailable");
        assert_eq!(failure_code(Some(500)), "other");
        assert_eq!(failure_code(None), "other");
    }

    #[test]
    fn the_download_json_lines_are_read() {
        let l = parse_line(r#"{"event":"progress","done":10,"total":100,"files_done":1}"#).unwrap();
        assert_eq!((l.done, l.total, l.error), (Some(10), Some(100), None));
        let l =
            parse_line(r#"{"event":"error","message":"x is not accessible (404 Not Found)","status":404}"#).unwrap();
        assert_eq!((l.status, l.error.as_deref()), (Some(404), Some("x is not accessible (404 Not Found)")));
        let l = parse_line(r#"{"event":"error","message":"boom","status":null}"#).unwrap();
        assert_eq!(l.status, None);
        assert!(parse_line("not json").is_none());
    }

    #[test]
    fn remove_takes_only_the_ocr_folder_and_a_link_alone() {
        let models = temp("remove");
        let dir = models.join(micrinf_models::ocr::FOLDER);
        // a folder: gone with its files
        std::fs::create_dir_all(dir.join("vl")).unwrap();
        std::fs::write(dir.join("vl/model.safetensors"), b"x").unwrap();
        assert_eq!(status(&dir)["state"], "partial");
        assert_eq!(remove(&dir), Ok(Removed::Folder));
        assert!(!dir.exists());
        assert_eq!(remove(&dir), Ok(Removed::Nothing));
        // a link: the link goes, the files stay
        let target = temp("remove-target");
        std::fs::write(target.join("keep.txt"), b"x").unwrap();
        std::os::unix::fs::symlink(&target, &dir).unwrap();
        assert_eq!(status(&dir)["link"], true);
        assert_eq!(remove(&dir), Ok(Removed::Link));
        assert!(!dir.exists() && target.join("keep.txt").is_file());
        // any other folder is refused
        assert!(remove(&models.join("Qwen4-35B-A3B-Trellis-3.8bit-Mac")).is_err());
        assert!(remove(&target).is_err() && target.exists());
    }

    #[test]
    fn the_status_says_complete_when_the_models_are_there() {
        let models = temp("status");
        let dir = models.join(micrinf_models::ocr::FOLDER);
        assert_eq!(status(&dir)["state"], "none");
        for f in micrinf_models::ocr::FILES {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::write(dir.join(f), b"x").unwrap();
        }
        assert_eq!(status(&dir)["state"], "complete");
    }

    #[test]
    fn a_row_has_the_names_and_the_size_on_disk() {
        let m = &micrinf_models::ocr::MODELS[0];
        let r = row(m);
        assert_eq!(
            (r["id"].as_str(), r["name"].as_str(), r["secondary"].as_str()),
            (Some("paddleocr-vl"), Some("PaddleOCR-VL-1.8"), Some(""))
        );
        // the layout model is not named in the row; about 3 GB of memory while converting
        assert!(!r.to_string().contains("DocLayout"));
        assert_eq!(r["memory"].as_u64(), Some(3_000_000_000));
        let models = temp("row");
        let dir = models.join(m.folder);
        std::fs::create_dir_all(dir.join("vl")).unwrap();
        std::fs::write(dir.join("vl/model.safetensors"), vec![0u8; 4096]).unwrap();
        let s = status(&dir);
        assert_eq!((s["state"].as_str(), s["disk"].as_u64().is_some_and(|d| d >= 4096)), (Some("partial"), true));
        assert!(status(&models.join("nothing"))["disk"].is_null());
    }
}
