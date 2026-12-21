//! Settings, models and Connect as the page sees them, and the model download.
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use super::server::{current_model, local_context_plan};
use super::{App, State, UserEvent};
use crate::connect;
use crate::quick::{self, hotkey};
use crate::server::{apply, daemon, http};
use crate::settings::{self, Settings};

impl App {
    /// Everything the settings page shows.
    pub(super) fn send_settings(&self) {
        let mut s = settings::load();
        // the attached server's port, unless the settings file holds a chosen one (an unset port, or the old
        // default 8080, would otherwise show a port the server does not use)
        let server_port =
            self.state.lock().unwrap().server.as_ref().and_then(|x| http::host_port(&x.url).ok()).map(|(_, p)| p);
        if let (Some(p), None) = (server_port, settings::explicit_port()) {
            s.port = p;
        }
        let model = current_model(&s);
        let snippets = self.snippets(); // before taking the state lock (snippets() takes it too)
        let plan = local_context_plan(&s, model.as_deref());
        let st = self.state.lock().unwrap();
        let restart = st.applied.as_ref().map(|a| a.differs(&s)).unwrap_or_default();
        self.emit(json!({
            "ev": "settings_data",
            "settings": s,
            "model_dir_effective": model,
            "ocr_models": self.ocr_model_rows(),
            "models_dir_effective": settings::models_dir(&s),
            "models_dir_default": micrinf_models::default_models_dir(),
            // the speculative decoding a server started now gets (auto: DFlash2 when the model has a draft)
            "has_draft": model.as_deref().and_then(micrinf_models::draft_in).is_some(),
            "spec_effective": settings::effective_speculate(&s, model.as_deref()),
            "models": daemon::model_choices(model.as_deref()),
            // the language modes the model in use offers (korean; global too with both output heads)
            "model_modes": model.as_deref().map(|m| micrinf_models::modes_in(m).iter().map(|x| x.as_str()).collect::<Vec<_>>()),
            "estimate": settings::estimate(&s, model.as_deref()),
            "quick_buttons": quick::catalog(quick::Kind::Selection),
            "capture_buttons": quick::catalog(quick::Kind::Capture),
            "plan": plan,
            "restart_fields": settings::RESTART_FIELDS,
            "restart_pending": restart,
            "connect": snippets,
            "can_restart": self.can_restart(&st),
            "started_by_app": st.started_by_app,
            "server_port": server_port,
        }));
    }

    /// The server other clients should use: the attached one (or the one the settings would start).
    pub(super) fn target(&self) -> connect::Target {
        let s = settings::load();
        let server = self.state.lock().unwrap().server.clone();
        let st = self.last_status.lock().unwrap().clone();
        connect::Target {
            url: server.as_ref().map(|x| x.url.clone()).unwrap_or_else(|| format!("http://127.0.0.1:{}", s.port)),
            api_key: server.and_then(|x| x.api_key).or_else(|| Some(s.api_key.clone()).filter(|k| !k.is_empty())),
            model: st.get("model_id").and_then(|m| m.as_str()).unwrap_or("qwen4-35b-a3b").to_string(),
            context: st.get("max_context").and_then(|c| c.as_u64()).unwrap_or(s.context(None) as u64),
            max_output: (s.max_tokens as u64).min(32768),
            images: st.get("images").and_then(|i| i.as_bool()) == Some(true),
        }
    }

    /// Configuration snippets for other clients.
    pub(super) fn snippets(&self) -> Value {
        Value::Array(connect::snippets(&self.target()))
    }

    /// Connect > status of Zed's and Claude Code's files (`msg` after an apply / undo).
    pub(super) fn connect_status(&self, extra: Value) {
        let t = self.target();
        let p = apply::Paths::user();
        // Claude Code's file is Micrinf's own (~/.micrinf/claude-code.json, used only through
        // `claude --settings`), so keep it current without asking
        if apply::status(&p, apply::CLAUDE, &t)["state"] != "applied" {
            if let Err(e) = apply::apply(&p, apply::CLAUDE, &t, false) {
                eprintln!("claude-code.json: {e}");
            }
        }
        let undo = self.applied_files.lock().unwrap();
        let items: Vec<Value> = [apply::ZED, apply::CLAUDE]
            .iter()
            .map(|id| {
                let mut v = apply::status(&p, id, &t);
                v["can_undo"] = json!(undo.contains_key(*id));
                v["backup"] = json!(undo.get(*id).and_then(|a| a.backup.clone()));
                v
            })
            .collect();
        drop(undo);
        let mut ev = json!({"ev": "connect_status", "items": items, "url": t.url});
        if let (Some(o), Value::Object(e)) = (ev.as_object_mut(), extra) {
            o.extend(e);
        }
        self.emit(ev);
    }

    /// Settings > Model: use a downloaded model (saved in the settings; `restart`: restart the running server with it,
    /// after the page asked). `repo`: a published model, or "dir:<path>" for another model folder of the table.
    pub(super) fn select_model(self: &Arc<Self>, repo: &str, restart: bool) {
        let (dir, label, family) = match repo.strip_prefix("dir:") {
            Some(p) => {
                let d = PathBuf::from(p);
                let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                (d, name, None)
            }
            None => {
                let Some(m) = daemon::MODELS.iter().find(|m| m.repo == repo) else { return };
                (model_folder(m), m.label.to_string(), Some(m.family))
            }
        };
        if !daemon::has_model(&dir) {
            return self.emit(
                json!({"ev": "settings_saved", "ok": false, "errors": [["", format!("{label} is not downloaded")]]}),
            );
        }
        settings::update(|s| s.model_dir = Some(dir.display().to_string()));
        if restart {
            self.restart_server();
        } else {
            self.emit(json!({"ev": "model_selected", "model_dir": dir, "label": label, "family": family,
                             "has_draft": micrinf_models::draft_in(&dir).is_some(),
                             "models": daemon::model_choices(Some(&dir))}));
        }
    }

    /// The language mode (Settings, the model table): saved; `restart`: restart the running server with it, after the
    /// page asked (the conversation stays).
    pub(super) fn set_lang_mode(self: &Arc<Self>, mode: &str, restart: bool) {
        if !settings::LANG_MODES.contains(&mode) {
            return;
        }
        settings::update(|s| s.lang_mode = mode.to_string());
        let model = current_model(&settings::load());
        self.emit(
            json!({"ev": "lang_mode_saved", "lang_mode": mode, "models": daemon::model_choices(model.as_deref())}),
        );
        if restart {
            self.restart_server();
        }
    }

    pub(super) fn can_restart(&self, st: &State) -> bool {
        self.cli.is_some() && st.server.is_some()
    }

    pub(super) fn save_settings(self: &Arc<Self>, v: &Value) {
        let mut s: Settings =
            match serde_json::from_value(v["settings"].clone()) {
                Ok(s) => s,
                Err(e) => return self.emit(
                    json!({"ev": "settings_saved", "ok": false, "errors": [["", format!("invalid settings: {e}")]]}),
                ),
            };
        s.model_dir = s.model_dir.filter(|d| !d.trim().is_empty());
        s.models_dir = s.models_dir.map(|d| d.trim().trim_end_matches('/').to_string()).filter(|d| !d.is_empty());
        // the chat's last effort is kept (the form's copy may be older), unless the default changes: then it is the
        // new default
        let prev = settings::load();
        s.last_effort = if s.effort != prev.effort { s.effort.clone() } else { prev.last_effort.clone() };
        // the display language is set on its own (`set_ui_lang`, at once): the form's copy may be older
        s.ui_lang = prev.ui_lang.clone();
        s.theme = prev.theme.clone();
        // the language mode too (`set_lang_mode`, with its restart question): a save on its way must not undo it
        s.lang_mode = prev.lang_mode.clone();
        s.accessibility_version = prev.accessibility_version.clone();
        s.screen_recording_version = prev.screen_recording_version.clone();
        s.capture_used = prev.capture_used;
        s.capture_dir = prev.capture_dir.clone();
        // the OCR switch is set on its own (`ocr_enable`, at once): the form's copy may be older
        s.ocr_enabled = prev.ocr_enabled;
        let errors = settings::validate(&s);
        if !errors.is_empty() {
            return self.emit(json!({"ev": "settings_saved", "ok": false, "errors": errors}));
        }
        // the shortcut first: macOS may refuse it, and then the old one stays
        let msg = "macOS refused this shortcut; another app may be using it";
        for (slot, field, new, old) in [
            (hotkey::Slot::Quick, "quick_shortcut", &s.quick_shortcut, &prev.quick_shortcut),
            (hotkey::Slot::Capture, "capture_shortcut", &s.capture_shortcut, &prev.capture_shortcut),
        ] {
            if new != old && !hotkey::set(slot, new) {
                hotkey::set(slot, old);
                // (one that was changed before stays registered only if it is saved: back to the old ones)
                hotkey::set(hotkey::Slot::Quick, &prev.quick_shortcut);
                hotkey::set(hotkey::Slot::Capture, &prev.capture_shortcut);
                return self.emit(json!({"ev": "settings_saved", "ok": false, "errors": [[field, msg]]}));
            }
        }
        if !s.quick_shortcut.is_empty() {
            let _ = self.proxy.send_event(UserEvent::QuickPrepare);
        }
        // another models folder: the model of the same name there, else one installed there, else none yet (the next
        // start offers a download into it)
        let models = settings::models_dir(&s);
        if models != settings::models_dir(&prev) {
            s.model_dir = settings::model_in(&models, current_model(&s).as_deref()).map(|d| d.display().to_string());
        }
        if let Err(e) = settings::save(&s) {
            hotkey::set(hotkey::Slot::Quick, &prev.quick_shortcut);
            hotkey::set(hotkey::Slot::Capture, &prev.capture_shortcut);
            return self.emit(json!({"ev": "settings_saved", "ok": false, "errors": [["", format!("cannot write {}: {e}", settings::path().display())]]}));
        }
        let st = self.state.lock().unwrap();
        let restart = st.applied.as_ref().map(|a| a.differs(&s)).unwrap_or_default();
        let can = self.can_restart(&st);
        let ours = st.started_by_app;
        drop(st);
        self.emit(json!({"ev": "settings_saved", "ok": true, "settings": s, "restart": restart, "can_restart": can, "started_by_app": ours}));
        // "Check for updates" turned on or off
        let me = self.clone();
        std::thread::spawn(move || me.check_update());
    }
}

/// Where a published model is: the folder in use when it is this model (e.g. one picked by hand), else the models
/// folder.
fn model_folder(m: &daemon::Model) -> PathBuf {
    current_model(&settings::load())
        .filter(|c| daemon::known_model(c).is_some_and(|k| k.repo == m.repo))
        .unwrap_or_else(|| m.dir())
}

/// What the vision files add to a download that is not known yet (the listing then gives the figure).
const VISION_BYTES: u64 = 900_000_000;

/// "Choose existing folder…": a model folder (its parent becomes the models folder) or a models folder (the model
/// in it, as [`settings::model_in`]).
pub(super) fn adopt_folder(s: &mut Settings, dir: &std::path::Path) {
    if daemon::has_model(dir) {
        s.models_dir = dir.parent().map(|p| p.display().to_string());
        s.model_dir = Some(dir.display().to_string());
    } else {
        s.models_dir = Some(dir.display().to_string());
        s.model_dir = settings::model_in(dir, None).map(|d| d.display().to_string());
    }
}

impl App {
    /// Download a model into ~/.micrinf/models with `micrinf download --json --repo <repo>` (resumable: running it
    /// again continues), showing verified download progress (and the file names the CLI reports). On the first run
    /// (no model yet) it is the connection state and the server starts when it completes; a model chosen in Settings
    /// downloads beside the running server and is then selected (the page offers to restart the server with it).
    ///
    /// `vision`: only the vision part (`micrinf download --vision`) into the folder the model is in, which gives a
    /// model downloaded earlier the ability to read images; the events carry `vision: true`, nothing else changes
    /// (the model is neither selected nor restarted).
    pub(super) fn download(self: &Arc<Self>, model: &'static daemon::Model, vision: bool) {
        if self.download.lock().unwrap().is_some() {
            return;
        }
        let first_run = !vision && self.conn_state.lock().unwrap().as_str() == "setup";
        let dest = if vision { model_folder(model) } else { model.dir() };
        let _ = std::fs::create_dir_all(&dest);
        let ev = |state: &str, extra: Value| {
            let mut v = json!({"ev": "download", "state": state, "repo": model.repo, "family": model.family, "label": model.label,
                               "first_run": first_run, "vision": vision});
            if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
                o.extend(e);
            }
            v
        };
        let Some(mut cmd) = daemon::download_command(self.cli.as_deref(), model.repo, &dest, vision) else {
            return self.emit(ev(
                "error",
                json!({"msg": "the micrinf command-line tool was not found (it comes with the app)"}),
            ));
        };
        cmd.stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => return self.emit(ev("error", json!({"msg": format!("cannot run the download: {e}")}))),
        };
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        *self.download.lock().unwrap() = Some(child);
        if first_run {
            self.conn("downloading", json!({}));
        }
        let total = Arc::new(AtomicU64::new(if vision { VISION_BYTES } else { model.bytes }));
        let cli_done = Arc::new(AtomicU64::new(0));
        let file = Arc::new(Mutex::new(String::new()));
        let cli_error = Arc::new(Mutex::new(None::<String>));
        let err_tail = Arc::new(Mutex::new(Vec::<String>::new()));
        let mut readers = vec![];
        if let Some(out) = stdout {
            let (total, file, cli_error, cli_done) = (total.clone(), file.clone(), cli_error.clone(), cli_done.clone());
            readers.push(std::thread::spawn(move || {
                use std::io::BufRead;
                for line in std::io::BufReader::new(out).lines().map_while(Result::ok) {
                    let Some(p) = daemon::parse_progress(&line) else { continue };
                    if let Some(t) = p.total.filter(|t| vision || *t > 1_000_000_000) {
                        total.store(t, Ordering::SeqCst);
                    }
                    if let Some(d) = p.done {
                        cli_done.store(d, Ordering::SeqCst);
                    }
                    if let Some(f) = p.file {
                        *file.lock().unwrap() = f;
                    }
                    if p.error.is_some() {
                        *cli_error.lock().unwrap() = p.error;
                    }
                }
            }));
        }
        if let Some(err) = stderr {
            let tail = err_tail.clone();
            readers.push(std::thread::spawn(move || {
                use std::io::BufRead;
                for line in std::io::BufReader::new(err).lines().map_while(Result::ok) {
                    let mut t = tail.lock().unwrap();
                    t.push(line);
                    if t.len() > 20 {
                        t.remove(0);
                    }
                }
            }));
        }
        let status = loop {
            // The CLI verifies reusable files and ranges. Old model bytes do not count.
            let done = cli_done.load(Ordering::SeqCst);
            let t = total.load(Ordering::SeqCst).max(done);
            self.emit(ev(
                "running",
                json!({"done": done, "total": t, "file": *file.lock().unwrap(), "dest": dest,
                       "free_bytes": daemon::free_bytes(&dest)}),
            ));
            let finished = self.download.lock().unwrap().as_mut().map(|c| c.try_wait()).unwrap_or(Ok(None));
            match finished {
                Ok(Some(s)) => break Some(s),
                Ok(None) => std::thread::sleep(Duration::from_millis(500)),
                Err(_) => break None,
            }
        };
        for r in readers {
            let _ = r.join();
        }
        *self.download.lock().unwrap() = None;
        let done = cli_done.load(Ordering::SeqCst);
        match status {
            Some(s) if s.success() => {
                let done = total.load(Ordering::SeqCst);
                if !vision {
                    settings::update(|x| x.model_dir = Some(dest.display().to_string()));
                }
                self.emit(ev("done", json!({"done": done, "total": done})));
                if first_run {
                    let me = self.clone();
                    std::thread::spawn(move || me.connect(true));
                }
            }
            Some(s) => {
                let tail = err_tail.lock().unwrap().clone();
                let cancelled = s.signal().is_some();
                let mut msg =
                    cli_error.lock().unwrap().clone().unwrap_or_else(|| {
                        tail.iter().rev().find(|l| !l.trim().is_empty()).cloned().unwrap_or_default()
                    });
                if tail.iter().any(|l| l.contains("unrecognized subcommand") || l.contains("unexpected argument")) {
                    msg = format!(
                        "This micrinf has no download command yet. Download in a terminal with\n  hf download {} --local-dir {}\nthen choose that folder.",
                        model.repo,
                        dest.display()
                    );
                }
                let state = if cancelled { "paused" } else { "error" };
                self.emit(ev(
                    state,
                    json!({"msg": msg, "log": tail, "done": done, "total": total.load(Ordering::SeqCst)}),
                ));
                if first_run {
                    self.conn("setup", setup_info());
                }
            }
            None => {
                self.emit(ev("error", json!({"msg": "lost track of the download", "done": done})));
                if first_run {
                    self.conn("setup", setup_info());
                }
            }
        }
    }
}

/// The first-run panel: the model choice (sizes, free space, what is already there to resume) and the model offered
/// first (the recommended one, or a remembered one whose download is to resume). Nothing downloads before a click.
pub(super) fn setup_info() -> Value {
    let suggest = micrinf_models::suggested(micrinf_models::remembered().as_deref());
    json!({"models": daemon::model_choices(None), "suggest": suggest.repo})
}
