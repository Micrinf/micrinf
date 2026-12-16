//! Micrinf for macOS: one window with a WKWebView (wry + tao) showing a static page embedded in the binary.
//! The page holds the conversation and the queue; this process attaches to (or starts) the resident server and
//! streams replies from its OpenAI-compatible endpoint. Messages: page -> app through `window.ipc.postMessage`
//! (JSON `{cmd, ...}`), app -> page through `window.micrinf([events])`.
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
mod apply;
mod chat;
mod connect;
mod daemon;
mod history;
mod hotkey;
mod http;
mod jsonc;
mod menu;
mod panel;
mod quick;
mod selection;
mod settings;

use std::collections::HashMap;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tao::dpi::LogicalSize;
use tao::event::{Event, StartCause, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::window::WindowBuilder;
use wry::WebViewBuilder;

use daemon::Server;
use settings::{Applied, Settings};

const INDEX: &str = include_str!("ui/index.html");
const CSS: &str = include_str!("ui/style.css");
const JS: &str = include_str!("ui/app.js");
/// A menu-bar-only app quits this long after the server is gone.
const MENUBAR_QUIT_AFTER: Duration = Duration::from_secs(3);

enum UserEvent {
    /// events are waiting in the outbox
    Wake,
    Exit,
    /// a menu item (menu bar or status item)
    Menu(menu::Action),
    /// new state for the status item
    Tray(menu::Status),
    /// make the quick panel while the app is in front anyway: creating its web view brings the app forward (wry)
    QuickPrepare,
    /// the quick panel's global shortcut was pressed
    QuickToggle,
    /// selection capture finished on a background thread
    QuickCaptured(selection::Capture),
    /// events are waiting in `quick_outbox`
    QuickWake,
    /// quick panel content height changed
    QuickResize(f64),
    /// the quick panel's gear: close it and open its settings
    QuickSettings,
    /// dismiss the quick panel
    QuickClose,
}

#[derive(Default)]
struct State {
    server: Option<Server>,
    /// the app ran `micrinf start` (so it offers to stop the server on quit)
    started_by_app: bool,
    /// the quit question was answered (or no question was needed)
    quit_decided: bool,
    /// the last server attached to (kept when it goes away)
    last_url: Option<String>,
    /// what the attached server runs with, as far as known (to tell which settings need a restart)
    applied: Option<Applied>,
}

struct App {
    proxy: EventLoopProxy<UserEvent>,
    outbox: Mutex<Vec<Value>>,
    state: Mutex<State>,
    active: Mutex<chat::Active>,
    /// bumped on every (re)connect; the status poller of an older connection stops
    epoch: AtomicU64,
    /// show the server log from this offset (the start of a server this app started)
    log_from: AtomicU64,
    cli: Option<PathBuf>,
    /// tool calls waiting for the user's answer
    /// the last connection state sent to the page, and the last server status (for the status item)
    conn_state: Mutex<String>,
    last_status: Mutex<Value>,
    /// a reply of this app is being generated
    generating: AtomicBool,
    /// speed of the last reply in this app ("34.6 tok/s")
    last_rate: Mutex<String>,
    /// the running model download (to cancel it)
    download: Mutex<Option<std::process::Child>>,
    /// opened by `micrinf start` as a menu bar item only (`--menubar-only`): no window and no Dock icon until the
    /// user opens the window; never starts a server by itself and quits a few seconds after the server is gone
    menubar_only: AtomicBool,
    /// Connect > Apply: the last apply per app (for Undo)
    applied_files: Mutex<HashMap<String, apply::Applied>>,
    /// a newer release found by the update check and not dismissed (`micrinf update-check`'s answer)
    update: Mutex<Option<Value>>,
    /// a server restart runs (`restart_server`); asked again meanwhile: one more after it
    restarting: AtomicBool,
    restart_again: AtomicBool,
    quick_outbox: Mutex<Vec<Value>>,
    quick_active: Arc<Mutex<chat::Active>>,
    quick_seq: AtomicU64,
    /// the selection is being read: a second press of the shortcut meanwhile must not read (and copy) it too
    capturing: AtomicBool,
    /// the shortcut that macOS refused at start (the page asks when it has loaded)
    hotkey_failed: Mutex<Option<String>>,
}

impl App {
    fn emit(&self, v: Value) {
        let mut q = self.outbox.lock().unwrap();
        q.push(v);
        if q.len() == 1 {
            let _ = self.proxy.send_event(UserEvent::Wake);
        }
    }

    fn emit_quick(&self, v: Value) {
        let mut q = self.quick_outbox.lock().unwrap();
        q.push(v);
        if q.len() == 1 {
            let _ = self.proxy.send_event(UserEvent::QuickWake);
        }
    }

    fn conn(&self, state: &str, extra: Value) {
        *self.conn_state.lock().unwrap() = state.to_string();
        if let Some(st) = extra.get("status") {
            *self.last_status.lock().unwrap() = st.clone();
        }
        let title = extra.get("title").and_then(|t| t.as_str()).map(String::from);
        let mut v = json!({"ev": "conn", "state": state});
        if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
            o.extend(e);
        }
        self.emit(v);
        if let Some(t) = title {
            *self.last_status.lock().unwrap() = json!({"error_title": t});
        }
        self.update_tray();
    }

    /// The status item: state from the last connection event and status poll, plus this app's own reply.
    fn update_tray(&self) {
        let state = self.conn_state.lock().unwrap().clone();
        let st = self.last_status.lock().unwrap().clone();
        let generating = self.generating.load(Ordering::SeqCst);
        let rate = self.last_rate.lock().unwrap().clone();
        let connected = self.state.lock().unwrap().server.is_some();
        let mut model = st.get("model_id").and_then(|m| m.as_str()).unwrap_or("").to_string();
        if let Some(l) = daemon::model_label(st.get("model_dir").and_then(|m| m.as_str())) {
            model = format!("{model} {l}"); // which model is loaded: qwen4-35b-a3b 3.8-bit / 4-bit
        }
        if let Some(m) = daemon::mode_label(&st) {
            model = format!("{model} · {m}"); // korean / global, for a model with both
        }
        let fake = if st.get("engine").and_then(|e| e.as_str()) == Some("fake") { " (fake engine)" } else { "" };
        let gbs = |b: u64| format!("{:.1} GB", b as f64 / (1u64 << 30) as f64);
        // how warm the Mac is (macOS tells four levels), beside Ready
        let heat = match st["thermal_state"].as_str() {
            Some("nominal") => " · Cool",
            Some("fair") => " · Warm",
            Some("serious") => " · Hot",
            Some("critical") => " · Very Hot",
            _ => "",
        };
        let (kind, line1) = match state.as_str() {
            "ready" if generating || st.get("busy").and_then(|b| b.as_bool()) == Some(true) => {
                // several requests at once (--max-concurrency): how many
                let n = st.get("active").and_then(|a| a.as_array()).map_or(0, |a| a.len());
                let mut count = if n > 1 { format!(" · {n} requests") } else { String::new() };
                // a conversation beyond memory (SSD) makes the requests run one at a time for now
                if st.get("one_at_a_time").is_some_and(|o| o.is_object()) {
                    count += " · one at a time (SSD)";
                }
                ("busy", format!("● Generating{count}{heat} · {model}{fake}"))
            }
            "ready" if st["memory_paused"] == true => ("ready", format!("Ⅱ Paused · {model}{fake}")),
            "ready" => ("ready", format!("● Ready{heat} · {model}{fake}")),
            "loading" => ("loading", "◌ Loading the model…".to_string()),
            "starting" | "checking" => ("loading", "◌ Starting the server…".to_string()),
            "stopping" => ("loading", "◌ Stopping the server…".to_string()),
            "setup" => ("stopped", "○ No model yet · choose one to download".to_string()),
            "downloading" => ("loading", "◌ Downloading the model…".to_string()),
            "stopped" => ("stopped", "○ Server stopped".to_string()),
            _ => ("error", format!("✕ {}", st.get("error_title").and_then(|t| t.as_str()).unwrap_or("Error"))),
        };
        let mut bits = vec![];
        if state == "ready" {
            if let Some(c) = st.get("max_context").and_then(|c| c.as_u64()) {
                bits.push(format!("context {}K", c / 1024));
            }
            if let Some(m) = st.get("memory_bytes").and_then(|m| m.as_u64()) {
                bits.push(format!("memory {}", gbs(m)));
            }
            if let Some(q) = st.get("queued").and_then(|q| q.as_u64()).filter(|q| *q > 0) {
                bits.push(format!("{q} waiting"));
            }
            if !rate.is_empty() {
                bits.push(format!("last reply {rate}"));
            }
        }
        let update = self.update.lock().unwrap().as_ref().and_then(|u| u["latest"].as_str().map(String::from));
        let s = menu::Status {
            kind: kind.into(),
            line1,
            line2: bits.join(" · "),
            connected: connected && state != "stopped",
            update: update.map(|v| format!("Micrinf v{v} is available…")).unwrap_or_default(),
        };
        let _ = self.proxy.send_event(UserEvent::Tray(s));
    }

    /// The update check (`micrinf update-check`: a request at most once a day, see micrinf-models `update`): a newer
    /// release that was not dismissed goes to the page (a notice with the upgrade steps) and the status item.
    fn check_update(&self) {
        let found = self.cli.as_deref().filter(|_| micrinf_models::update::enabled()).and_then(|cli| {
            let out = std::process::Command::new(cli)
                .arg("update-check")
                .stdin(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .output()
                .ok()?;
            let v: Value = serde_json::from_slice(&out.stdout).ok()?;
            let dismissed = settings::load().update_dismissed;
            (v["newer"] == true && v["latest"].as_str() != Some(dismissed.as_str())).then_some(v)
        });
        *self.update.lock().unwrap() = found.clone();
        self.emit(json!({"ev": "update", "update": found}));
        self.update_tray();
    }

    fn stop_and_report(self: &Arc<Self>) {
        let me = self.clone();
        std::thread::spawn(move || {
            me.conn("stopping", json!({}));
            me.stop_server();
            me.conn("stopped", json!({}));
        });
    }

    fn fail(&self, title: &str, text: impl Into<String>, can_pick: bool) {
        let text: String = text.into();
        let users = text.contains("Insufficient Memory").then(daemon::memory_users);
        self.conn(
            "error",
            json!({"title": title, "text": text, "log": log_lines(self, 8), "can_pick": can_pick, "memory_users": users}),
        );
    }

    /// Attach to the running server or start one (unless `may_start` is false: then "stopped"), then wait until the
    /// model is ready, then keep polling.
    fn connect(self: &Arc<Self>, may_start: bool) {
        let epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.conn("checking", json!({"text": "looking for the Micrinf server…"}));
        let (server, started) = match daemon::find_running() {
            Some((s, _)) => (s, false),
            None if !may_start => return self.conn("stopped", json!({})),
            None => {
                let Some(cli) = self.cli.clone() else {
                    let text = format!(
                        "The `{}` command-line tool was not found next to the app or on PATH. Put it next to micrinf-app \
                         (the .app bundle includes it) or set MICRINF_CLI.",
                        daemon::CLI
                    );
                    return self.fail("micrinf not found", text, false);
                };
                let Some(model) = daemon::model_dir() else {
                    return self.conn("setup", setup_info());
                };
                self.log_from.store(daemon::log_len(), Ordering::SeqCst);
                let set = settings::load();
                self.conn("starting", json!({"model": model, "elapsed": 0.0, "log": []}));
                // `micrinf start` returns once the server listens; show the server log meanwhile
                let done = Arc::new(AtomicBool::new(false));
                let (me, done2, t0, shown) = (self.clone(), done.clone(), Instant::now(), model.clone());
                let watcher = std::thread::spawn(move || {
                    while !done2.load(Ordering::SeqCst) && me.epoch.load(Ordering::SeqCst) == epoch {
                        me.conn(
                            "starting",
                            json!({"model": shown, "elapsed": t0.elapsed().as_secs_f64(), "log": log_lines(&me, 6)}),
                        );
                        std::thread::sleep(Duration::from_millis(400));
                    }
                });
                let r = daemon::start(&cli, &model, &settings::serve_args(&set, &model));
                done.store(true, Ordering::SeqCst);
                let _ = watcher.join(); // no stale "starting" after the result
                if let Err(e) = r {
                    let log: Vec<&str> = e.raw.lines().collect();
                    return self.conn(
                        "error",
                        json!({"title": "The server could not start", "text": e.text, "log": log, "can_pick": true}),
                    );
                }
                let applied = Applied::from_settings(&set, &model);
                self.state.lock().unwrap().applied = Some(applied);
                match daemon::find_running() {
                    Some((s, _)) => (s, true),
                    None => {
                        return self.fail(
                            "The server could not start",
                            "`micrinf start` succeeded but the server does not answer.",
                            true,
                        )
                    }
                }
            }
        };
        {
            let mut st = self.state.lock().unwrap();
            // re-attaching to the server this app started keeps it "ours"
            let ours_before = st.started_by_app && st.last_url.as_deref() == Some(server.url.as_str());
            st.started_by_app = started || ours_before;
            if !st.started_by_app {
                st.applied = None; // learned from the status below
            }
            st.last_url = Some(server.url.clone());
            st.server = Some(server.clone());
        }
        let t0 = Instant::now();
        let mut misses = 0;
        let (mut ready, mut reading) = (false, false);
        let mut rates = daemon::Rates::default();
        let mut users: Option<(Instant, Vec<(String, u64)>)> = None;
        while self.epoch.load(Ordering::SeqCst) == epoch {
            match daemon::probe(&server) {
                Some(mut st) => {
                    misses = 0;
                    let label = daemon::model_label(st.get("model_dir").and_then(|m| m.as_str()));
                    match st.get("state").and_then(|s| s.as_str()).unwrap_or("") {
                        "failed" => {
                            let err = st.get("error").and_then(|e| e.as_str()).unwrap_or("unknown error").to_string();
                            return self.fail("The model failed to load", err, true);
                        }
                        "ready" => {
                            ready = true;
                            // the requests being answered (Settings, the menu bar item)
                            let own = self.active.lock().unwrap().job_id();
                            let reqs = daemon::active_requests(&st, own, &mut rates, t0.elapsed().as_secs_f64());
                            // this app's prompt is being read: its progress is shown as it comes
                            reading = self.generating.load(Ordering::SeqCst)
                                && reqs.iter().find(|r| Some(r.req_id) == own).is_none_or(|r| r.state == "prefill");
                            st["active"] = json!(reqs);
                            // this app's running request (the page's live figures read its entry)
                            st["own_job"] = json!(own);
                            {
                                let mut g = self.state.lock().unwrap();
                                if g.applied.is_none() {
                                    g.applied = Some(applied_from_status(&server, &st));
                                }
                            }
                            let by_app = self.state.lock().unwrap().started_by_app;
                            self.conn(
                                "ready",
                                json!({"status": st, "url": server.url, "started_by_app": by_app, "model_label": label}),
                            );
                        }
                        _ => {
                            // other apps are leaving memory for the model: name the large ones (looked up every 3 s)
                            if st.get("making_room").is_none() {
                                users = None;
                            } else if users.as_ref().is_none_or(|(at, _)| at.elapsed() > Duration::from_secs(3)) {
                                users = Some((Instant::now(), daemon::memory_users()));
                            }
                            self.conn(
                                "loading",
                                json!({"elapsed": t0.elapsed().as_secs_f64(), "status": st, "log": log_lines(self, 6),
                                       "model_label": label, "memory_users": users.as_ref().map(|u| &u.1)}),
                            )
                        }
                    }
                }
                None => {
                    misses += 1;
                    if misses >= 3 {
                        self.state.lock().unwrap().server = None;
                        let text =
                            format!("{} no longer answers. Retry attaches again (or starts a new server).", server.url);
                        return self.fail("The server stopped", text, false);
                    }
                }
            }
            // fast while loading and while a prompt of this app is read, slow otherwise (memory / context in the
            // status bar); a request that starts meanwhile is looked at soon
            let was = self.generating.load(Ordering::SeqCst);
            for _ in 0..if ready && !reading { 5 } else { 1 } {
                std::thread::sleep(Duration::from_millis(400));
                if !was && self.generating.load(Ordering::SeqCst) {
                    break;
                }
            }
        }
    }

    fn on_ipc(self: &Arc<Self>, msg: &str) {
        let Ok(v) = serde_json::from_str::<Value>(msg) else { return };
        let me = self.clone();
        match v["cmd"].as_str().unwrap_or("") {
            "init" => {
                let s = settings::load();
                let levels = json!({"notice": chat::NOTICE_AT, "compact": chat::COMPACT_AT});
                self.emit(json!({"ev": "settings", "effort": s.chat_effort(), "settings": s, "levels": levels}));
                let may_start = !self.menubar_only.load(Ordering::SeqCst);
                let update = self.update.lock().unwrap().clone();
                self.emit(json!({"ev": "update", "update": update}));
                if let Some(k) = self.hotkey_failed.lock().unwrap().take() {
                    self.emit(json!({"ev": "hotkey_failed", "shortcut": k}));
                }
                std::thread::spawn(move || me.connect(may_start));
            }
            "get_settings" => self.send_settings(),
            "estimate" => {
                if let Ok(s) = serde_json::from_value::<Settings>(v["settings"].clone()) {
                    let model = current_model(&s);
                    let custom = v["custom"].as_str().unwrap_or("").to_string();
                    std::thread::spawn(move || {
                        let plan = me.context_plan(&s, model.as_deref(), &custom);
                        me.emit(json!({"ev": "estimate", "estimate": settings::estimate(&s, model.as_deref()),
                                       "plan": plan}));
                    });
                }
            }
            "set_context" => {
                let text =
                    v["max_context"].as_str().map(str::to_string).unwrap_or_else(|| v["max_context"].to_string());
                match settings::parse_context(&text).filter(|n| (4096..=settings::MAX_CONTEXT_LIMIT).contains(n)) {
                    Some(n) => {
                        std::thread::spawn(move || me.change_context(n));
                    }
                    None => self.emit(json!({"ev": "ctx_changed", "ok": false, "kind": "invalid",
                                             "message": "4K – 1M (e.g. 300K, 1M, 200000)"})),
                }
            }
            "save_settings" => self.save_settings(&v),
            // the chat's effort and thinking display, remembered for the next chat and start
            "set_effort" => {
                if let Some(e) = v["effort"].as_str().filter(|e| settings::EFFORTS.contains(e)) {
                    settings::update(|s| s.last_effort = e.to_string());
                }
            }
            "set_thinking_view" => {
                if let Some(m) = v["view"].as_str().filter(|m| settings::THINKING_VIEWS.contains(m)) {
                    settings::update(|s| s.thinking_view = m.to_string());
                }
            }
            // the display language (Settings, top right): applies at once, no Save needed
            "set_ui_lang" => {
                if let Some(l) = v["lang"].as_str().filter(|l| settings::UI_LANGS.contains(l)) {
                    settings::update(|s| s.ui_lang = l.to_string());
                }
            }
            "restart_server" => me.restart_server(),
            "pick_folder" => {
                let field = v["field"].as_str().unwrap_or("").to_string();
                let prompt = v["prompt"].as_str().unwrap_or("Choose a folder").to_string();
                std::thread::spawn(move || {
                    if let Some(dir) = daemon::choose_folder(&prompt) {
                        me.emit(json!({"ev": "picked", "field": field, "path": dir}));
                    }
                });
            }
            "retry" | "start_server" => {
                std::thread::spawn(move || me.connect(true));
            }
            "stop_server" => self.stop_and_report(),
            "download" => {
                // only a model the user clicked, and only one that is published
                let m = micrinf_models::by_repo(v["repo"].as_str().unwrap_or("")).filter(|m| m.available);
                if let Some(m) = m {
                    std::thread::spawn(move || me.download(m));
                }
            }
            "select_model" => self.select_model(v["repo"].as_str().unwrap_or(""), v["restart"].as_bool() == Some(true)),
            "set_lang_mode" => {
                self.set_lang_mode(v["mode"].as_str().unwrap_or(""), v["restart"].as_bool() == Some(true))
            }
            "cancel_download" => {
                if let Some(c) = self.download.lock().unwrap().as_mut() {
                    let _ = c.kill();
                }
            }
            "connect_info" => self.emit(json!({"ev": "connect", "snippets": self.snippets()})),
            "connect_status" => self.connect_status(json!({})),
            "connect_apply" => {
                let id = v["id"].as_str().unwrap_or("").to_string();
                let make_default = v["make_default"].as_bool() == Some(true);
                std::thread::spawn(move || {
                    let r = apply::apply(&apply::Paths::user(), &id, &me.target(), make_default);
                    let msg = match r {
                        Ok(a) => {
                            let m = match &a.backup {
                                Some(b) => format!("Applied to {} (backup: {})", a.path.display(), b.display()),
                                None => format!("Created {}", a.path.display()),
                            };
                            me.applied_files.lock().unwrap().insert(id.clone(), a);
                            json!({"id": id, "ok": true, "msg": m})
                        }
                        Err(e) => json!({"id": id, "ok": false, "msg": e}),
                    };
                    me.connect_status(json!({"result": msg}));
                });
            }
            "connect_undo" => {
                let id = v["id"].as_str().unwrap_or("").to_string();
                let a = self.applied_files.lock().unwrap().get(&id).cloned();
                let msg = match a.map(|a| apply::undo(&a).map(|()| a)) {
                    Some(Ok(a)) => {
                        self.applied_files.lock().unwrap().remove(&id);
                        json!({"id": id, "ok": true, "msg": format!("Restored {}", a.path.display())})
                    }
                    Some(Err(e)) => json!({"id": id, "ok": false, "msg": e}),
                    None => json!({"id": id, "ok": false, "msg": "nothing to undo"}),
                };
                self.connect_status(json!({"result": msg}));
            }
            "copy" => {
                use std::io::Write;
                let text = v["text"].as_str().unwrap_or("").to_string();
                if let Ok(mut c) =
                    std::process::Command::new("/usr/bin/pbcopy").stdin(std::process::Stdio::piped()).spawn()
                {
                    if let Some(mut i) = c.stdin.take() {
                        let _ = i.write_all(text.as_bytes());
                    }
                    let _ = c.wait();
                }
            }
            "quit_app" => {
                let _ = self.proxy.send_event(UserEvent::Exit);
            }
            "last_reply" => {
                *self.last_rate.lock().unwrap() = v["rate"].as_str().unwrap_or("").to_string();
                self.update_tray();
            }
            "pick_model" => {
                std::thread::spawn(move || {
                    if let Some(dir) = daemon::choose_folder(&format!(
                        "Choose the Micrinf models folder, or a model folder ({})",
                        daemon::MODELS[0].name()
                    )) {
                        settings::update(|s| adopt_folder(s, &dir));
                        me.connect(true);
                    }
                });
            }
            "send" => {
                let Some(server) = self.state.lock().unwrap().server.clone() else {
                    return self.emit(json!({"ev": "error", "id": v["id"], "msg": "not connected to the server", "refused": true, "messages": []}));
                };
                let id = v["id"].as_u64().unwrap_or(0);
                let history: Vec<Value> = v["messages"].as_array().cloned().unwrap_or_default();
                let effort = v["effort"].as_str().unwrap_or("off").to_string();
                let set = settings::load();
                // auto-compact: the page summarizes first, then sends the message into the continued chat
                let used = v["ctx"].as_u64().unwrap_or(0) as usize;
                if set.auto_compact && chat::compact_due(&history, used, self.server_context()) {
                    return self.emit(json!({"ev": "auto_compact", "id": id}));
                }
                std::thread::spawn(move || {
                    let turn = chat::Turn { server, id, history, effort, settings: set };
                    me.generating.store(true, Ordering::SeqCst);
                    me.update_tray();
                    chat::turn(turn, &me.active, &|mut e| {
                        // the page's one-line notice (80 %), from the server's token count of this turn
                        if e["ev"] == "done" {
                            let n = |k: &str| e["usage"][k].as_u64().unwrap_or(0) as usize;
                            let used = n("prompt_tokens") + n("completion_tokens");
                            e["ctx_notice"] = json!(chat::context_notice(used, me.server_context()));
                        }
                        me.emit(e)
                    });
                    me.generating.store(false, Ordering::SeqCst);
                    me.update_tray();
                });
            }
            "compact" => {
                let Some(server) = self.state.lock().unwrap().server.clone() else {
                    return self
                        .emit(json!({"ev": "compacted", "id": v["id"], "error": "not connected to the server"}));
                };
                let max_context = self.server_context();
                let c = chat::Compact {
                    server,
                    id: v["id"].as_u64().unwrap_or(0),
                    history: v["messages"].as_array().cloned().unwrap_or_default(),
                    tokens: v["tokens"].as_u64().unwrap_or(0) as usize,
                    max_context,
                };
                std::thread::spawn(move || {
                    me.generating.store(true, Ordering::SeqCst);
                    me.update_tray();
                    chat::compact(c, &me.active, &|e| me.emit(e));
                    me.generating.store(false, Ordering::SeqCst);
                    me.update_tray();
                });
            }
            "stop" => chat::stop(&self.active),
            "chats" => self.emit(json!({"ev": "chats", "items": history::list(&history::dir())})),
            "save_chat" => {
                let r =
                    history::from_page(&v["chat"]).and_then(|mut c| history::save(&history::dir(), &mut c).map(|()| c));
                match r {
                    Ok(c) => self.emit(json!({"ev": "chat_saved", "id": c.id, "title": c.title, "created": c.created})),
                    Err(e) => self.emit(json!({"ev": "chat_saved", "id": v["chat"]["id"], "error": e})),
                }
            }
            "load_chat" => match history::load(&history::dir(), v["id"].as_str().unwrap_or("")) {
                Ok(c) => self.emit(json!({"ev": "chat", "chat": c})),
                Err(e) => self.emit(json!({"ev": "chat", "error": e})),
            },
            "delete_chat" => {
                let r = history::delete(&history::dir(), v["id"].as_str().unwrap_or(""));
                self.emit(json!({"ev": "chats", "items": history::list(&history::dir()), "error": r.err()}));
            }
            "open_log" => {
                let _ = std::process::Command::new("/usr/bin/open")
                    .arg("-t")
                    .arg(daemon::state_dir().join("server.log"))
                    .spawn();
            }
            "quit" => match v["action"].as_str().unwrap_or("") {
                a @ ("stop" | "keep") if v["remember"].as_bool() == Some(true) => {
                    let a = a.to_string();
                    settings::update(|s| s.on_quit = a);
                    self.on_ipc(&json!({"cmd": "quit", "action": v["action"]}).to_string());
                }
                "stop" => {
                    self.state.lock().unwrap().quit_decided = true;
                    self.emit(json!({"ev": "stopping"}));
                    std::thread::spawn(move || {
                        me.stop_server();
                        let _ = me.proxy.send_event(UserEvent::Exit);
                    });
                }
                "keep" => {
                    self.state.lock().unwrap().quit_decided = true;
                    let _ = self.proxy.send_event(UserEvent::Exit);
                }
                _ => {}
            },
            "open_url" => {
                let url = v["url"].as_str().unwrap_or("");
                if url.starts_with("https://") || url.starts_with("http://") {
                    let _ = std::process::Command::new("/usr/bin/open").arg(url).spawn();
                }
            }
            "dismiss_update" => {
                let version = v["version"].as_str().unwrap_or("").to_string();
                settings::update(|s| s.update_dismissed = version);
                *self.update.lock().unwrap() = None;
                self.emit(json!({"ev": "update", "update": null}));
                self.update_tray();
            }
            // a button (`index`) or a typed `request`, about the selected `text`, after earlier `turns` or none
            "quick_run" => {
                quick::cancel(&self.quick_active);
                let s = settings::load();
                let lang = if s.ui_lang == "en" { "en" } else { "ko" };
                let text = v["text"].as_str().unwrap_or("");
                let buttons = quick::buttons(&s.quick_actions, lang);
                let request = |v: &Value| match v["request"].as_str().map(str::trim).filter(|r| !r.is_empty()) {
                    Some(r) => Some(r.to_string()),
                    None => {
                        let (_, p) = buttons.get(v["index"].as_u64()? as usize)?;
                        Some(quick::button_request(p, text, lang))
                    }
                };
                // what was asked and answered before, if this request goes on from it
                let turns: Option<Vec<(String, String)>> = v["turns"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .map(|t| Some((request(t)?, t["answer"].as_str()?.to_string())))
                    .collect();
                let (Some(request), Some(turns)) = (request(&v), turns) else {
                    // (changed in Settings while the panel was open)
                    let msg = if lang == "en" {
                        "This button has changed. Open the panel again."
                    } else {
                        "버튼이 바뀌었습니다. 작은 창을 다시 열어 주세요."
                    };
                    return self.emit_quick(json!({"ev": "error", "msg": msg}));
                };
                let messages = quick::conversation(&turns, &request, text, lang);
                let id = self.quick_seq.fetch_add(1, Ordering::SeqCst) + 1;
                let stopped = chat::begin(&self.quick_active, id);
                self.emit_quick(json!({"ev": "run", "id": id}));
                std::thread::spawn(move || {
                    // (looking for a server may take seconds: not on the thread that draws the app)
                    let server = me.state.lock().unwrap().server.clone();
                    let Some(server) = server.or_else(|| daemon::find_running().map(|(s, _)| s)) else {
                        let msg = if lang == "en" {
                            "The model server is not running. Start it in the Micrinf app first."
                        } else {
                            "서버가 실행 중이지 않습니다. 먼저 Micrinf 앱에서 서버를 시작해 주세요."
                        };
                        return me.emit_quick(json!({"ev": "error", "id": id, "msg": msg}));
                    };
                    quick::run(&server, id, &stopped, messages, s.max_tokens, &me.quick_active, &|e| me.emit_quick(e));
                });
            }
            "quick_settings" => {
                let _ = self.proxy.send_event(UserEvent::QuickSettings);
            }
            "quick_stop" => quick::cancel(&self.quick_active),
            // Settings records new keys: the current shortcut must reach the page, not open the panel
            "quick_record" => {
                let s = if v["on"].as_bool() == Some(true) { String::new() } else { settings::load().quick_shortcut };
                hotkey::set(&s);
            }
            "quick_resize" => {
                if let Some(h) = v["height"].as_f64() {
                    let _ = self.proxy.send_event(UserEvent::QuickResize(h));
                }
            }
            "quick_close" => {
                let _ = self.proxy.send_event(UserEvent::QuickClose);
            }
            "quick_open_accessibility" => {
                let _ = self.proxy.send_event(UserEvent::QuickClose);
                std::thread::spawn(|| {
                    selection::prompt_accessibility();
                });
            }
            "log" => eprintln!("[page] {}", v["text"].as_str().unwrap_or("")),
            _ => {}
        }
    }

    /// The attached server's context size (else the setting).
    fn server_context(&self) -> usize {
        let st = self.last_status.lock().unwrap().clone();
        st.get("max_context")
            .and_then(|c| c.as_u64())
            .map(|c| c as usize)
            .unwrap_or_else(|| settings::load().max_context)
    }

    /// The context choices of Settings: the app's estimate, with the running server's own figures when it has the
    /// plan endpoint and the same KV format (older servers: the estimate alone).
    fn context_plan(&self, s: &Settings, model: Option<&std::path::Path>, custom: &str) -> Value {
        let mut plan = local_context_plan(s, model, Some(custom));
        let ready = self.conn_state.lock().unwrap().as_str() == "ready";
        let server = self.state.lock().unwrap().server.clone().filter(|_| ready);
        let n = settings::parse_context(custom).filter(|n| (4096..=settings::MAX_CONTEXT_LIMIT).contains(n));
        if let Some(sp) = server.and_then(|x| daemon::context_plan(&x, n)) {
            if sp["kv_cache"].as_str().is_none_or(|k| k == s.kv_cache) {
                settings::merge_server_plan(&mut plan, &sp);
            }
        }
        plan
    }

    /// Settings > Context size: live on a ready server (`POST /engine/v1/context`; the model stays loaded), saved as
    /// the setting for the next start. While an answer is generated the server says busy: the page holds its queue
    /// and this tries again until the answer ends. A server without the endpoint (older, 404) or none at all: the
    /// app's own memory check, then the setting is saved and the page offers the restart.
    fn change_context(self: &Arc<Self>, n: usize) {
        let ready = self.conn_state.lock().unwrap().as_str() == "ready";
        let server = self.state.lock().unwrap().server.clone().filter(|_| ready);
        let emit = |extra: Value| {
            let mut v = json!({"ev": "ctx_changed", "max_context": n});
            if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
                o.extend(e);
            }
            self.emit(v);
        };
        if let Some(server) = &server {
            self.emit(json!({"ev": "ctx_changing", "max_context": n}));
            let t0 = Instant::now();
            loop {
                match daemon::set_context(server, n) {
                    daemon::ContextChange::Changed { max_context, previous, kept_tokens, seconds } => {
                        settings::update(|s| s.max_context = max_context);
                        if let Some(a) = self.state.lock().unwrap().applied.as_mut() {
                            a.max_context = Some(max_context);
                        }
                        if let Some(st) = self.last_status.lock().unwrap().as_object_mut() {
                            st.insert("max_context".into(), json!(max_context));
                        }
                        return emit(json!({"ok": true, "max_context": max_context, "previous": previous,
                                           "kept_tokens": kept_tokens, "seconds": seconds}));
                    }
                    daemon::ContextChange::Busy if t0.elapsed() < Duration::from_secs(1800) => {
                        self.emit(json!({"ev": "ctx_changing", "max_context": n, "waiting": true}));
                        std::thread::sleep(Duration::from_millis(500));
                    }
                    daemon::ContextChange::Busy => {
                        return emit(json!({"ok": false, "kind": "error", "message": "the server stayed busy"}))
                    }
                    daemon::ContextChange::Memory { message, max_context_fits } => {
                        return emit(json!({"ok": false, "kind": "memory", "message": message,
                                           "max_context_fits": max_context_fits}))
                    }
                    daemon::ContextChange::Invalid(m) => {
                        return emit(json!({"ok": false, "kind": "invalid", "message": m}))
                    }
                    daemon::ContextChange::Failed(m) => {
                        return emit(json!({"ok": false, "kind": "error", "message": m}))
                    }
                    daemon::ContextChange::Unsupported => break,
                }
            }
        }
        let s = settings::load();
        let model = current_model(&s);
        let files = settings::Files::for_settings(&s, model.as_deref());
        if let Some((message, fits)) =
            settings::context_refusal_tier(n, &s.kv_cache, &files, settings::working_set(), s.kv_tier)
        {
            return emit(json!({"ok": false, "kind": "memory", "message": message, "max_context_fits": fits}));
        }
        settings::update(|s| s.max_context = n);
        let st = self.state.lock().unwrap();
        let (can, ours) = (self.can_restart(&st), st.started_by_app);
        drop(st);
        let kind = if server.is_some() { "restart" } else { "saved" };
        emit(json!({"ok": false, "kind": kind, "can_restart": can, "started_by_app": ours}));
    }

    /// Stops the server (the page shows "stopping" meanwhile) and connects again, starting it with the saved
    /// settings. One restart at a time: one asked for while another runs follows it (with the settings saved by then).
    fn restart_server(self: &Arc<Self>) {
        if self.restarting.swap(true, Ordering::SeqCst) {
            self.restart_again.store(true, Ordering::SeqCst);
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || loop {
            me.restart_again.store(false, Ordering::SeqCst);
            me.conn("stopping", json!({}));
            me.stop_server();
            me.state.lock().unwrap().applied = None;
            me.connect(true);
            me.restarting.store(false, Ordering::SeqCst);
            if !me.restart_again.load(Ordering::SeqCst) || me.restarting.swap(true, Ordering::SeqCst) {
                return;
            }
        });
    }

    fn stop_server(&self) {
        chat::stop(&self.active);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let server = self.state.lock().unwrap().server.take();
        if let Some(s) = server {
            eprintln!("{}", daemon::stop(self.cli.as_deref(), &s));
        }
    }

    /// Window close / Cmd+Q: ask first when quitting would leave a server this app started.
    fn may_close(self: &Arc<Self>) -> bool {
        let st = self.state.lock().unwrap();
        if !(st.started_by_app && st.server.is_some() && !st.quit_decided) {
            return true;
        }
        drop(st);
        match settings::load().on_quit.as_str() {
            "keep" => {
                self.state.lock().unwrap().quit_decided = true;
                true
            }
            "stop" => {
                self.on_ipc(r#"{"cmd": "quit", "action": "stop"}"#);
                false
            }
            _ => {
                self.emit(json!({"ev": "confirm_quit"}));
                false
            }
        }
    }

    /// Everything the settings page shows.
    fn send_settings(&self) {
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
        let plan = local_context_plan(&s, model.as_deref(), None);
        let st = self.state.lock().unwrap();
        let restart = st.applied.as_ref().map(|a| a.differs(&s)).unwrap_or_default();
        self.emit(json!({
            "ev": "settings_data",
            "settings": s,
            "model_dir_effective": model,
            "models_dir_effective": settings::models_dir(&s),
            "models_dir_default": micrinf_models::default_models_dir(),
            // the speculative decoding a server started now gets (auto: DFlash2 when the model has a draft)
            "has_draft": model.as_deref().and_then(micrinf_models::draft_in).is_some(),
            "spec_effective": settings::effective_speculate(&s, model.as_deref()),
            "models": daemon::model_choices(model.as_deref()),
            // the language modes the model in use offers (korean; global too with both output heads)
            "model_modes": model.as_deref().map(|m| micrinf_models::modes_in(m).iter().map(|x| x.as_str()).collect::<Vec<_>>()),
            "estimate": settings::estimate(&s, model.as_deref()),
            "quick_buttons": quick::catalog(),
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
    fn target(&self) -> connect::Target {
        let s = settings::load();
        let server = self.state.lock().unwrap().server.clone();
        let st = self.last_status.lock().unwrap().clone();
        connect::Target {
            url: server.as_ref().map(|x| x.url.clone()).unwrap_or_else(|| format!("http://127.0.0.1:{}", s.port)),
            api_key: server.and_then(|x| x.api_key).or_else(|| Some(s.api_key.clone()).filter(|k| !k.is_empty())),
            model: st.get("model_id").and_then(|m| m.as_str()).unwrap_or("qwen4-35b-a3b").to_string(),
            context: st.get("max_context").and_then(|c| c.as_u64()).unwrap_or(s.max_context as u64),
            max_output: (s.max_tokens as u64).min(32768),
        }
    }

    /// Configuration snippets for other clients.
    fn snippets(&self) -> Value {
        Value::Array(connect::snippets(&self.target()))
    }

    /// Connect > status of Zed's and Claude Code's files (`msg` after an apply / undo).
    fn connect_status(&self, extra: Value) {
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
    fn select_model(self: &Arc<Self>, repo: &str, restart: bool) {
        let (dir, label) = match repo.strip_prefix("dir:") {
            Some(p) => {
                let d = PathBuf::from(p);
                let name = d.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                (d, name)
            }
            None => {
                let Some(m) = daemon::MODELS.iter().find(|m| m.repo == repo) else { return };
                // where it is: the folder in use when it is this model (e.g. one picked by hand), else the models
                // folder
                let current = current_model(&settings::load());
                let dir = current
                    .filter(|c| daemon::known_model(c).is_some_and(|k| k.repo == m.repo))
                    .unwrap_or_else(|| m.dir());
                (dir, m.label.to_string())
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
            self.emit(json!({"ev": "model_selected", "model_dir": dir, "label": label,
                             "has_draft": micrinf_models::draft_in(&dir).is_some(),
                             "models": daemon::model_choices(Some(&dir))}));
        }
    }

    /// The language mode (Settings, the model table): saved; `restart`: restart the running server with it, after the
    /// page asked (the conversation stays).
    fn set_lang_mode(self: &Arc<Self>, mode: &str, restart: bool) {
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

    /// Download a model into ~/.micrinf/models with `micrinf download --json --repo <repo>` (resumable: running it
    /// again continues), showing verified download progress (and the file names the CLI reports). On the first run
    /// (no model yet) it is the connection state and the server starts when it completes; a model chosen in Settings
    /// downloads beside the running server and is then selected (the page offers to restart the server with it).
    fn download(self: &Arc<Self>, model: &'static daemon::Model) {
        if self.download.lock().unwrap().is_some() {
            return;
        }
        let first_run = self.conn_state.lock().unwrap().as_str() == "setup";
        let dest = model.dir();
        let _ = std::fs::create_dir_all(&dest);
        let ev = |state: &str, extra: Value| {
            let mut v = json!({"ev": "download", "state": state, "repo": model.repo, "label": model.label,
                               "first_run": first_run});
            if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
                o.extend(e);
            }
            v
        };
        let Some(mut cmd) = daemon::download_command(self.cli.as_deref(), model.repo, &dest) else {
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
        let total = Arc::new(AtomicU64::new(model.bytes));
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
                    if let Some(t) = p.total.filter(|t| *t > 1_000_000_000) {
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
                settings::update(|x| x.model_dir = Some(dest.display().to_string()));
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

    fn can_restart(&self, st: &State) -> bool {
        self.cli.is_some() && st.server.is_some()
    }

    fn save_settings(self: &Arc<Self>, v: &Value) {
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
        s.accessibility_version = prev.accessibility_version.clone();
        let errors = settings::validate(&s);
        if !errors.is_empty() {
            return self.emit(json!({"ev": "settings_saved", "ok": false, "errors": errors}));
        }
        // the shortcut first: macOS may refuse it, and then the old one stays
        if s.quick_shortcut != prev.quick_shortcut && !hotkey::set(&s.quick_shortcut) {
            hotkey::set(&prev.quick_shortcut);
            let msg = "macOS refused this shortcut; another app may be using it";
            return self.emit(json!({"ev": "settings_saved", "ok": false, "errors": [["quick_shortcut", msg]]}));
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
            if s.quick_shortcut != prev.quick_shortcut {
                hotkey::set(&prev.quick_shortcut);
            }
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

/// The model the server starts with: the settings' choice, else `$MICRINF_MODEL` / an installed model (micrinf-models
/// `start_dir`).
fn current_model(s: &Settings) -> Option<PathBuf> {
    s.model_dir.clone().filter(|m| !m.is_empty()).map(PathBuf::from).or_else(daemon::model_dir)
}

/// "Choose existing folder…": a model folder (its parent becomes the models folder) or a models folder (the model
/// in it, as [`settings::model_in`]).
fn adopt_folder(s: &mut Settings, dir: &std::path::Path) {
    if daemon::has_model(dir) {
        s.models_dir = dir.parent().map(|p| p.display().to_string());
        s.model_dir = Some(dir.display().to_string());
    } else {
        s.models_dir = Some(dir.display().to_string());
        s.model_dir = settings::model_in(dir, None).map(|d| d.display().to_string());
    }
}

/// The first-run panel: the model choice (sizes, free space, what is already there to resume) and the model offered
/// first (the recommended one, or a remembered one whose download is to resume). Nothing downloads before a click.
fn setup_info() -> Value {
    let suggest = micrinf_models::suggested(micrinf_models::remembered().as_deref());
    json!({"models": daemon::model_choices(None), "suggest": suggest.repo})
}

/// The context choices of Settings for these settings' KV format and model (and a custom size as typed), from the
/// app's estimate.
fn local_context_plan(s: &Settings, model: Option<&std::path::Path>, custom: Option<&str>) -> Value {
    settings::context_plan_tier(
        &s.kv_cache,
        s.max_concurrency,
        &settings::Files::for_settings(s, model),
        settings::Mac::this(),
        custom,
        s.kv_tier,
    )
}

/// What an attached server runs with: its status and URL (the KV format is not reported).
fn applied_from_status(server: &Server, st: &Value) -> Applied {
    Applied {
        model_dir: st.get("model_dir").and_then(|m| m.as_str()).map(String::from),
        max_context: st.get("max_context").and_then(|m| m.as_u64()).map(|m| m as usize),
        kv_cache: st.get("kv_cache").and_then(|m| m.as_str()).map(String::from),
        lang_mode: st.get("lang_mode").and_then(|m| m.as_str()).map(String::from),
        force_greedy: st.get("force_greedy").and_then(Value::as_bool),
        idle_unlock_minutes: st.get("idle_unlock_minutes").and_then(Value::as_u64).and_then(|m| u32::try_from(m).ok()),
        speculate: st.get("speculate").and_then(|m| m.as_str()).map(String::from),
        port: http::host_port(&server.url).ok().map(|(_, p)| p),
        api_key: Some(server.api_key.clone().unwrap_or_default()),
        max_concurrency: daemon::concurrency(st),
        kv_tier: st.get("kv_tier").and_then(|m| m.as_bool()),
    }
}

fn log_lines(app: &App, n: usize) -> Vec<String> {
    daemon::log_tail(n, app.log_from.load(Ordering::SeqCst))
}

/// `--menubar-only` and `--state-dir <dir>` (given by `micrinf start` when it opens the app as a menu bar item).
fn parse_args() -> (bool, Option<String>) {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let menubar_only = args.iter().any(|a| a == "--menubar-only");
    let state_dir = args.iter().enumerate().find_map(|(i, a)| match a.strip_prefix("--state-dir") {
        Some("") => args.get(i + 1).cloned(),
        Some(v) => v.strip_prefix('=').map(String::from),
        None => None,
    });
    (menubar_only, state_dir)
}

fn new_quick_panel(app: &Arc<App>, mtm: objc2::MainThreadMarker) -> panel::Panel {
    let (ipc, proxy) = (app.clone(), app.proxy.clone());
    let dismiss = move || {
        let _ = proxy.send_event(UserEvent::QuickClose);
    };
    panel::Panel::new(mtm, move |msg| ipc.on_ipc(msg), dismiss)
}

fn main() {
    let (menubar_only, state_dir) = parse_args();
    if let Some(d) = state_dir.filter(|d| !d.is_empty()) {
        // before any thread starts: the state file, the log and the CLI runs all follow it
        std::env::set_var("MICRINF_STATE_DIR", d);
    }
    // held while the app runs, so `micrinf start` does not open a second menu bar item
    let _app_lock = match daemon::lock_app() {
        Ok(f) => Some(f),
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && menubar_only => {
            return;
        }
        Err(_) => None,
    };
    let mut event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    if menubar_only {
        use tao::platform::macos::{ActivationPolicy, EventLoopExtMacOS};
        // LSUIElement-like: no Dock icon, no menu bar of its own, does not take the focus
        event_loop.set_activation_policy(ActivationPolicy::Accessory);
        event_loop.set_activate_ignoring_other_apps(false);
    }
    let app = Arc::new(App {
        proxy: event_loop.create_proxy(),
        outbox: Mutex::new(vec![]),
        state: Mutex::new(State::default()),
        active: Mutex::new(chat::Active::default()),
        epoch: AtomicU64::new(0),
        log_from: AtomicU64::new(0),
        cli: daemon::find_cli(),
        conn_state: Mutex::new(String::new()),
        last_status: Mutex::new(Value::Null),
        generating: AtomicBool::new(false),
        last_rate: Mutex::new(String::new()),
        download: Mutex::new(None),
        menubar_only: AtomicBool::new(menubar_only),
        applied_files: Mutex::new(HashMap::new()),
        update: Mutex::new(None),
        restarting: AtomicBool::new(false),
        restart_again: AtomicBool::new(false),
        quick_outbox: Mutex::new(vec![]),
        quick_active: Arc::new(Mutex::new(chat::Active::default())),
        quick_seq: AtomicU64::new(0),
        capturing: AtomicBool::new(false),
        hotkey_failed: Mutex::new(None),
    });
    let window = WindowBuilder::new()
        .with_title("Micrinf")
        .with_inner_size(LogicalSize::new(920.0, 800.0))
        .with_min_inner_size(LogicalSize::new(520.0, 420.0))
        .with_focused(!menubar_only)
        .with_visible(!menubar_only)
        .build(&event_loop)
        .expect("creating the window");
    let mark = format!("data:image/png;base64,{}", base64(include_bytes!("ui/mark.png")));
    let html = INDEX.replace("/*STYLE*/", CSS).replace("/*SCRIPT*/", JS).replace("/*MARK*/", &mark);
    let ipc_app = app.clone();
    let webview = WebViewBuilder::new()
        .with_html(html)
        .with_ipc_handler(move |req: wry::http::Request<String>| ipc_app.on_ipc(req.body()))
        .with_accept_first_mouse(true)
        .build(&window)
        .expect("creating the web view");

    // attach by itself when a server appears while none is attached (e.g. `micrinf start` in a terminal)
    let watcher = app.clone();
    std::thread::spawn(move || loop {
        std::thread::sleep(Duration::from_secs(3));
        let idle = matches!(watcher.conn_state.lock().unwrap().as_str(), "stopped" | "setup" | "error");
        if idle && watcher.state.lock().unwrap().server.is_none() {
            if let Some((_, st)) = daemon::find_running() {
                if matches!(st["state"].as_str(), Some("ready" | "loading")) {
                    let me = watcher.clone();
                    std::thread::spawn(move || me.connect(false));
                }
            }
        }
    });

    if selection::after_update(&settings::load().accessibility_version) {
        settings::update(|s| s.accessibility_version = env!("CARGO_PKG_VERSION").into());
    }

    // a newer release: checked now and every few hours (the CLI asks GitHub at most once a day)
    let checker = app.clone();
    std::thread::spawn(move || loop {
        checker.check_update();
        std::thread::sleep(Duration::from_secs(6 * 3600));
    });

    // menu bar only: quit a few seconds after the server is gone (unless the user opened the window meanwhile)
    if menubar_only {
        let me = app.clone();
        std::thread::spawn(move || {
            let mut idle_since: Option<Instant> = None;
            loop {
                std::thread::sleep(Duration::from_millis(500));
                if !me.menubar_only.load(Ordering::SeqCst) {
                    return;
                }
                let idle = matches!(me.conn_state.lock().unwrap().as_str(), "stopped" | "error" | "setup")
                    && me.state.lock().unwrap().server.is_none();
                if !idle {
                    idle_since = None;
                    continue;
                }
                let t = *idle_since.get_or_insert_with(Instant::now);
                if t.elapsed() >= MENUBAR_QUIT_AFTER {
                    // a server that appeared meanwhile: the watcher above attaches to it
                    if daemon::find_running().is_some() {
                        idle_since = None;
                        continue;
                    }
                    let _ = me.proxy.send_event(UserEvent::Exit);
                    return;
                }
            }
        });
    }

    let mut menus: Option<menu::Menus> = None;
    let mut quick_panel: Option<panel::Panel> = None;
    let menu_proxy = Mutex::new(app.proxy.clone());
    let mut menu_handler = Some(move |a: menu::Action| {
        let _ = menu_proxy.lock().unwrap().send_event(UserEvent::Menu(a));
    });
    // showing the window turns a menu-bar-only app into a normal one (Dock icon; it then stays when the server stops)
    let show_app = app.clone();
    let show = move |w: &tao::window::Window, target: &tao::event_loop::EventLoopWindowTarget<UserEvent>| {
        if show_app.menubar_only.swap(false, Ordering::SeqCst) {
            use tao::platform::macos::{ActivationPolicy, EventLoopWindowTargetExtMacOS};
            target.set_activation_policy_at_runtime(ActivationPolicy::Regular);
        }
        w.set_visible(true);
        w.set_minimized(false);
        w.set_focus();
    };
    event_loop.run(move |event, target, control_flow| {
        *control_flow = ControlFlow::Wait;
        match event {
            Event::NewEvents(StartCause::Init) => {
                if let Some(h) = menu_handler.take() {
                    menus = menu::install(h);
                }
                let hk_proxy = app.proxy.clone();
                let installed = hotkey::install(move || {
                    let _ = hk_proxy.send_event(UserEvent::QuickToggle);
                });
                let shortcut = settings::load().quick_shortcut;
                if !shortcut.is_empty() {
                    let _ = app.proxy.send_event(UserEvent::QuickPrepare);
                }
                if !(installed && hotkey::set(&shortcut)) {
                    *app.hotkey_failed.lock().unwrap() = Some(hotkey::label(&shortcut));
                }
                app.update_tray();
            }
            Event::UserEvent(UserEvent::QuickPrepare) => {
                if let Some(mtm) = objc2::MainThreadMarker::new() {
                    quick_panel.get_or_insert_with(|| new_quick_panel(&app, mtm));
                }
            }
            Event::UserEvent(UserEvent::QuickToggle) => {
                if quick_panel.as_ref().is_some_and(|p| p.is_visible()) {
                    quick::cancel(&app.quick_active);
                    if let Some(p) = quick_panel.as_mut() {
                        p.hide();
                    }
                } else if let Some(mtm) = objc2::MainThreadMarker::new() {
                    if app.capturing.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    let h = panel::primary_screen_height(mtm);
                    let proxy = app.proxy.clone();
                    std::thread::spawn(move || {
                        let cap = selection::capture(h);
                        let _ = proxy.send_event(UserEvent::QuickCaptured(cap));
                    });
                }
            }
            Event::UserEvent(UserEvent::QuickCaptured(cap)) => {
                app.capturing.store(false, Ordering::SeqCst);
                if let Some(mtm) = objc2::MainThreadMarker::new() {
                    let p = quick_panel.get_or_insert_with(|| new_quick_panel(&app, mtm));
                    let s = settings::load();
                    let lang = if s.ui_lang == "en" { "en" } else { "ko" };
                    p.show(mtm, cap.rect);
                    p.eval(&[json!({
                        "ev": "open",
                        "text": cap.text,
                        "needs_accessibility": cap.needs_accessibility,
                        "lang": lang,
                        "shortcut": hotkey::label(&s.quick_shortcut),
                        "buttons": quick::buttons(&s.quick_actions, lang).into_iter().map(|b| b.0).collect::<Vec<_>>(),
                    })]);
                }
            }
            Event::UserEvent(UserEvent::QuickWake) => {
                let batch: Vec<Value> = std::mem::take(&mut *app.quick_outbox.lock().unwrap());
                if let Some(p) = quick_panel.as_ref() {
                    p.eval(&batch);
                }
            }
            Event::UserEvent(UserEvent::QuickResize(h)) => {
                if let (Some(mtm), Some(p)) = (objc2::MainThreadMarker::new(), quick_panel.as_ref()) {
                    p.resize(mtm, h);
                }
            }
            Event::UserEvent(UserEvent::QuickSettings) => {
                quick::cancel(&app.quick_active);
                if let Some(p) = quick_panel.as_mut() {
                    p.hide();
                }
                show(&window, target);
                app.emit(json!({"ev": "open_settings", "section": "quick"}));
            }
            Event::UserEvent(UserEvent::QuickClose) => {
                quick::cancel(&app.quick_active);
                if let Some(p) = quick_panel.as_mut() {
                    p.hide();
                }
            }
            Event::UserEvent(UserEvent::Tray(s)) => {
                if let Some(m) = menus.as_mut() {
                    m.update(&s);
                }
            }
            Event::UserEvent(UserEvent::Menu(a)) => match a {
                menu::Action::OpenChat => show(&window, target),
                menu::Action::Settings => {
                    show(&window, target);
                    app.emit(json!({"ev": "open_settings"}));
                }
                menu::Action::Connect => {
                    show(&window, target);
                    app.emit(json!({"ev": "open_settings", "section": "connect"}));
                }
                menu::Action::Update => {
                    show(&window, target);
                    let update = app.update.lock().unwrap().clone();
                    app.emit(json!({"ev": "update", "update": update, "show": true}));
                }
                menu::Action::StartStop => {
                    if app.state.lock().unwrap().server.is_some() {
                        app.stop_and_report();
                    } else {
                        let me = app.clone();
                        std::thread::spawn(move || me.connect(true));
                    }
                }
                menu::Action::Quit => {
                    if app.may_close() {
                        *control_flow = ControlFlow::Exit;
                    } else {
                        show(&window, target); // the quit question (or the "stopping" note) is in the window
                    }
                }
            },
            // the Dock icon: bring the window back
            Event::Reopen { .. } => show(&window, target),
            Event::UserEvent(UserEvent::Wake) => {
                let batch: Vec<Value> = std::mem::take(&mut *app.outbox.lock().unwrap());
                if !batch.is_empty() {
                    let _ = webview.evaluate_script(&format!("window.micrinf({})", Value::Array(batch)));
                }
            }
            Event::UserEvent(UserEvent::Exit) => *control_flow = ControlFlow::Exit,
            // closing the window only hides it: the app stays in the menu bar (Quit is in its menu and Cmd+Q)
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => window.set_visible(false),
            Event::LoopDestroyed => {
                // quit without the question (e.g. from the Dock): do not leave our server holding ~23 GB, unless the
                // settings say to keep it
                let st = app.state.lock().unwrap();
                let keep = settings::load().on_quit == "keep";
                let stop = st.started_by_app && st.server.is_some() && !st.quit_decided && !keep;
                drop(st);
                if stop {
                    app.stop_server();
                }
            }
            _ => {}
        }
    });
}

/// Standard base64 (for the header mark's data: URL; no crate needed for 5 KB).
fn base64(b: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut s = String::with_capacity(b.len().div_ceil(3) * 4);
    for c in b.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for i in 0..4 {
            if i <= c.len() {
                s.push(T[(n >> (18 - 6 * i) & 63) as usize] as char);
            } else {
                s.push('=');
            }
        }
    }
    s
}

#[cfg(test)]
mod tests {
    #[test]
    fn base64_matches_the_standard() {
        assert_eq!(super::base64(b""), "");
        assert_eq!(super::base64(b"f"), "Zg==");
        assert_eq!(super::base64(b"fo"), "Zm8=");
        assert_eq!(super::base64(b"foobar"), "Zm9vYmFy");
    }
}
