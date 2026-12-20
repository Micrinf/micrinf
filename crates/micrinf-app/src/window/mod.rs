//! The window: the web view, its state, the start-up with the event loop, and the page it shows (`index.html` with the
//! style and the script put in). The script is one `<script>`: the files of `ui/js`, in the order listed below, joined at
//! compile time. They share one scope, so the order matters for the top-level `const` and `let`.
mod capture;
mod ipc;
mod models;
mod ocr;
mod ocr_model;
mod server;

use std::collections::HashMap;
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

use crate::quick::{self, hotkey, panel, selection};
use crate::server::apply;
use crate::server::daemon::{self, Server};
use crate::settings::{self, Applied};
use crate::{base64, chat, menu};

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
    QuickDrag(panel::Drag),
    /// the quick panel's gear: close it and open its settings
    QuickSettings,
    /// dismiss the quick panel
    QuickClose,
    /// show the capture panel with its first event (the picture, or why there is none)
    CaptureShow(Value),
    /// events are waiting in the capture outbox
    CaptureWake,
    CaptureResize(f64),
    CaptureDrag(panel::Drag),
    /// close the capture panel; the picture is gone
    CaptureClose,
    /// the save dialog for the picture
    CaptureSave,
    /// close the panel and show the main window, with this event for its page
    CaptureMain(Value),
    /// the capture shortcut was pressed
    CaptureToggle,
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
    /// macOS's Screen Recording request was shown in this run: allowing it then needs the app opened again
    screen_asked: Mutex<bool>,
    /// "Reopen Micrinf" was chosen: the app opens again once it has ended (not before the quit is decided: the quit
    /// question can be cancelled)
    relaunch: AtomicBool,
    outbox: Mutex<Vec<Value>>,
    state: Mutex<State>,
    active: Mutex<chat::Active>,
    /// the warm-up request of the chat documents (see chat/docs.rs `warm`), and what it was for
    warm_active: Mutex<chat::Active>,
    warm_key: Mutex<String>,
    /// bumped on every (re)connect; the status poller of an older connection stops
    epoch: AtomicU64,
    /// show the server log from this offset (the start of a server this app started)
    log_from: AtomicU64,
    cli: Option<PathBuf>,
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
    /// "Start anyway" was chosen although other programs lock too much memory: the next start does not ask
    low_memory_ok: AtomicBool,
    /// a server restart runs (`restart_server`); asked again meanwhile: one more after it
    restarts: Restarts,
    quick_outbox: Mutex<Vec<Value>>,
    quick_active: Arc<Mutex<chat::Active>>,
    quick_seq: AtomicU64,
    /// the selection is being read: a second press of the shortcut meanwhile must not read (and copy) it too
    capturing: AtomicBool,
    /// the capture panel: its picture, the requests about it, its events
    capture: capture::State,
    /// Documents (OCR): the read in progress and whether the view is in front
    ocr: ocr::State,
    /// `vision` of the last ready connection (the capture panel offers the vision files when the model has none)
    last_vision: Mutex<Value>,
    /// the shortcut that macOS refused at start (the page asks when it has loaded)
    hotkey_failed: Mutex<Vec<(&'static str, String)>>,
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
        *self.last_vision.lock().unwrap() = v.get("vision").cloned().unwrap_or(Value::Null);
        self.emit(v);
        self.capture_model_changed();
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
}

fn log_lines(app: &App, n: usize) -> Vec<String> {
    daemon::log_tail(n, app.log_from.load(Ordering::SeqCst))
}

pub(crate) fn run(menubar_only: bool) {
    let mut event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    if menubar_only {
        use tao::platform::macos::{ActivationPolicy, EventLoopExtMacOS};
        // LSUIElement-like: no Dock icon, no menu bar of its own, does not take the focus
        event_loop.set_activation_policy(ActivationPolicy::Accessory);
        event_loop.set_activate_ignoring_other_apps(false);
    }
    let app = Arc::new(App {
        proxy: event_loop.create_proxy(),
        screen_asked: Mutex::new(false),
        relaunch: AtomicBool::new(false),
        outbox: Mutex::new(vec![]),
        state: Mutex::new(State::default()),
        active: Mutex::new(chat::Active::default()),
        warm_active: Mutex::new(chat::Active::default()),
        warm_key: Mutex::new(String::new()),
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
        low_memory_ok: AtomicBool::new(false),
        restarts: Restarts::default(),
        quick_outbox: Mutex::new(vec![]),
        quick_active: Arc::new(Mutex::new(chat::Active::default())),
        quick_seq: AtomicU64::new(0),
        capturing: AtomicBool::new(false),
        capture: capture::State::default(),
        ocr: ocr::State::default(),
        last_vision: Mutex::new(Value::Null),
        hotkey_failed: Mutex::new(Vec::new()),
    });
    let window = WindowBuilder::new()
        .with_title("Micrinf")
        .with_inner_size(LogicalSize::new(920.0, 800.0))
        .with_min_inner_size(LogicalSize::new(520.0, 420.0))
        .with_focused(!menubar_only)
        .with_visible(!menubar_only)
        .build(&event_loop)
        .expect("creating the window");
    let mark = format!("data:image/png;base64,{}", base64(include_bytes!("../ui/mark.png")));
    let html = INDEX.replace("/*STYLE*/", CSS).replace("/*SCRIPT*/", JS).replace("/*MARK*/", &mark);
    let ipc_app = app.clone();
    let drop_app = app.clone();
    let webview = WebViewBuilder::new()
        .with_html(html)
        .with_ipc_handler(move |req: wry::http::Request<String>| ipc_app.on_ipc(req.body()))
        .with_drag_drop_handler(move |e| drop_app.ocr_drop(e))
        // the web view shows the app's own page and nothing else: no navigation to an address, no new window
        .with_navigation_handler(|url| allowed_navigation(&url))
        .with_new_window_req_handler(|_, _| wry::NewWindowResponse::Deny)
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

    let s = settings::load();
    crate::menu::set_appearance(&s.theme);
    if selection::after_update(&s.accessibility_version) {
        settings::update(|s| s.accessibility_version = env!("CARGO_PKG_VERSION").into());
    }
    if quick::capture::after_update(&s.screen_recording_version, s.capture_used) {
        settings::update(|s| s.screen_recording_version = env!("CARGO_PKG_VERSION").into());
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
    let mut capture_panel: Option<panel::Panel> = None;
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
                let installed = hotkey::install(move |slot| {
                    let _ = hk_proxy.send_event(match slot {
                        hotkey::Slot::Quick => UserEvent::QuickToggle,
                        hotkey::Slot::Capture => UserEvent::CaptureToggle,
                    });
                });
                let s = settings::load();
                if !s.quick_shortcut.is_empty() {
                    let _ = app.proxy.send_event(UserEvent::QuickPrepare);
                }
                // a shortcut another app holds: told once the page is there (the same message for both)
                for (slot, shortcut) in
                    [(hotkey::Slot::Quick, &s.quick_shortcut), (hotkey::Slot::Capture, &s.capture_shortcut)]
                {
                    if !(installed && hotkey::set(slot, shortcut)) {
                        app.hotkey_failed.lock().unwrap().push((slot.name(), hotkey::label(shortcut)));
                    }
                }
                app.update_tray();
            }
            Event::UserEvent(UserEvent::QuickPrepare) => {
                if let Some(mtm) = objc2::MainThreadMarker::new() {
                    quick_panel.get_or_insert_with(|| new_quick_panel(&app, mtm));
                }
            }
            Event::UserEvent(UserEvent::QuickToggle) => {
                if let Some(p) = capture_panel.as_mut().filter(|p| p.is_visible()) {
                    p.hide();
                    app.capture_closed();
                }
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
                        "buttons": quick::buttons(quick::Kind::Selection, &s.quick_actions, lang).into_iter().map(|b| b.0).collect::<Vec<_>>(),
                    })]);
                }
            }
            Event::UserEvent(UserEvent::CaptureToggle) => {
                // an open panel closes before the capture, so that it is not in the picture
                quick::cancel(&app.quick_active);
                if let Some(p) = quick_panel.as_mut() {
                    p.hide();
                }
                if let Some(p) = capture_panel.as_mut() {
                    p.hide();
                }
                app.capture_closed();
                app.capture_press();
            }
            Event::UserEvent(UserEvent::CaptureShow(ev)) => {
                if let Some(mtm) = objc2::MainThreadMarker::new() {
                    app.take_capture_events();
                    app.capture.open.store(true, Ordering::SeqCst);
                    let p = capture_panel.get_or_insert_with(|| new_capture_panel(&app, mtm));
                    p.show(mtm, None);
                    p.eval(&[ev]);
                }
            }
            Event::UserEvent(UserEvent::CaptureWake) => {
                let batch = app.take_capture_events();
                if let Some(p) = capture_panel.as_ref().filter(|p| p.is_visible()) {
                    p.eval(&batch);
                }
            }
            Event::UserEvent(UserEvent::CaptureResize(h)) => {
                if let (Some(mtm), Some(p)) = (objc2::MainThreadMarker::new(), capture_panel.as_ref()) {
                    p.resize(mtm, h);
                }
            }
            Event::UserEvent(UserEvent::CaptureClose) => {
                if let Some(p) = capture_panel.as_mut() {
                    p.hide();
                }
                app.capture_closed();
            }
            Event::UserEvent(UserEvent::CaptureSave) => {
                if let Some(mtm) = objc2::MainThreadMarker::new() {
                    app.capture_save(mtm);
                }
            }
            Event::UserEvent(UserEvent::CaptureMain(ev)) => {
                // a chat made from the capture closes the panel (the picture is in the chat now); the offer of the
                // vision files leaves it open, beside the main window that has the download
                if ev["ev"] == "chat" {
                    if let Some(p) = capture_panel.as_mut() {
                        p.hide();
                    }
                    app.capture_closed();
                }
                show(&window, target);
                app.emit(ev);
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
            Event::UserEvent(UserEvent::QuickDrag(d)) => {
                if let (Some(mtm), Some(p)) = (objc2::MainThreadMarker::new(), quick_panel.as_mut()) {
                    p.drag(mtm, d);
                }
            }
            Event::UserEvent(UserEvent::CaptureDrag(d)) => {
                if let (Some(mtm), Some(p)) = (objc2::MainThreadMarker::new(), capture_panel.as_mut()) {
                    p.drag(mtm, d);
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
                menu::Action::Capture => {
                    let _ = app.proxy.send_event(UserEvent::CaptureToggle);
                }
                menu::Action::Page(what) => {
                    // a panel in front has its own keys: ⌘N, ⌘Y, ⌘O, ⌘. of the menu do not act on the chat behind it
                    // (the permissions card is not a menu command: the capture asks for it)
                    let panel_open = [&quick_panel, &capture_panel].iter().any(|p| p.as_ref().is_some_and(|p| p.is_visible()));
                    if what == "permissions" || !panel_open {
                        show(&window, target);
                        app.emit(json!({"ev": "menu", "what": what}));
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
            Event::WindowEvent { event: WindowEvent::CloseRequested, .. } => {
                // a quit question left open behind the hidden window must not relaunch a later quit
                app.relaunch.store(false, Ordering::SeqCst);
                window.set_visible(false);
            }
            Event::LoopDestroyed => {
                if app.relaunch.load(Ordering::SeqCst) {
                    quick::permission::relaunch_after_exit();
                }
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

fn new_capture_panel(app: &Arc<App>, mtm: objc2::MainThreadMarker) -> panel::Panel {
    let (ipc, proxy) = (app.clone(), app.proxy.clone());
    let dismiss = move || {
        let _ = proxy.send_event(UserEvent::CaptureClose);
    };
    panel::Panel::new(
        mtm,
        &quick::capture_page(),
        capture::WIDTH,
        capture::MAX_HEIGHT,
        move |msg| ipc.on_ipc(msg),
        dismiss,
    )
    .keep_on_click_away()
}

fn new_quick_panel(app: &Arc<App>, mtm: objc2::MainThreadMarker) -> panel::Panel {
    let (ipc, proxy) = (app.clone(), app.proxy.clone());
    let dismiss = move || {
        let _ = proxy.send_event(UserEvent::QuickClose);
    };
    panel::Panel::new(
        mtm,
        &quick::quick_page(),
        quick::PANEL_WIDTH,
        quick::PANEL_MAX_HEIGHT,
        move |msg| ipc.on_ipc(msg),
        dismiss,
    )
}

/// One restart at a time: one asked for while another runs follows it, with the settings saved by then.
#[derive(Default)]
struct Restarts {
    running: AtomicBool,
    again: AtomicBool,
}

impl Restarts {
    /// Whether the caller is to [`Restarts::run`] (else the running one restarts again).
    fn ask(&self) -> bool {
        self.again.store(true, Ordering::SeqCst);
        !self.running.swap(true, Ordering::SeqCst)
    }

    /// Restarts until no one asked meanwhile. `restart` must return once the new server is there.
    fn run<T>(&self, restart: impl Fn() -> T) -> T {
        loop {
            self.again.store(false, Ordering::SeqCst);
            let result = restart();
            self.running.store(false, Ordering::SeqCst);
            if !self.again.load(Ordering::SeqCst) || self.running.swap(true, Ordering::SeqCst) {
                return result;
            }
        }
    }
}

const INDEX: &str = include_str!("../ui/index.html");
const CSS: &str = concat!(include_str!("../ui/style.css"), include_str!("../ui/docs.css"));
const JS: &str = concat!(
    include_str!("../ui/js/common.js"),
    include_str!("../ui/js/chat.js"),
    include_str!("../ui/js/settings.js"),
    include_str!("../ui/js/ocrmodels.js"),
    include_str!("../ui/js/actions.js"),
    include_str!("../ui/js/shortcuts.js"),
    include_str!("../ui/js/setup.js"),
    include_str!("../ui/js/encode.js"),
    include_str!("../ui/js/images.js"),
    include_str!("../ui/js/composer.js"),
    include_str!("../ui/js/docs.js"),
    include_str!("../ui/js/review.js"),
    include_str!("../ui/js/docchat.js"),
    include_str!("../ui/js/welcome.js"),
    include_str!("../ui/js/start.js"),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_restart_asked_for_happens() {
        let (r, done) = (Restarts::default(), std::cell::Cell::new(0));
        let restart = || done.set(done.get() + 1);
        for n in 1..=3 {
            assert!(r.ask());
            r.run(restart);
            assert_eq!(done.get(), n);
        }
        // asked for twice while one runs: one more follows
        assert!(r.ask());
        r.run(|| {
            restart();
            if done.get() == 4 {
                assert!(!r.ask() && !r.ask());
            }
        });
        assert_eq!(done.get(), 5);
        assert!(r.ask());
    }
}

/// The only addresses the web view may show: its own page (`about:blank` for HTML given to it, and `data:` / `blob:`
/// documents the page makes). Anything else (`http`, `https`, `file`, `mailto`, …) is not navigated to.
fn allowed_navigation(url: &str) -> bool {
    ["about:", "data:", "blob:"].iter().any(|p| url.starts_with(p))
}

#[cfg(test)]
mod navigation_tests {
    use super::allowed_navigation;

    #[test]
    fn only_the_apps_own_page_may_be_shown() {
        for ok in ["about:blank", "data:text/html,x", "blob:null/1"] {
            assert!(allowed_navigation(ok), "{ok}");
        }
        for bad in [
            "https://example.com/?data=secret",
            "http://127.0.0.1:8484/",
            "file:///etc/passwd",
            "mailto:a@b.c",
            "tel:1",
            "javascript:alert(1)",
            "itms-apps://x",
            "ABOUT:blank",
            "",
        ] {
            assert!(!allowed_navigation(bad), "{bad}");
        }
    }

    /// The page's content policy forbids remote images, fonts, frames, connections and form targets, and no script of the
    /// page makes a link, opens a window or sets an address.
    #[test]
    fn the_page_cannot_load_or_open_anything_remote() {
        let csp = super::INDEX
            .split("Content-Security-Policy\" content=\"")
            .nth(1)
            .and_then(|r| r.split('"').next())
            .unwrap();
        for need in ["default-src 'none'", "img-src data:", "form-action 'none'", "base-uri 'none'"] {
            assert!(csp.contains(need), "{need} is in {csp}");
        }
        for never in ["http", "connect-src", "frame-src", "font-src", "img-src *", "'unsafe-eval'"] {
            assert!(!csp.contains(never), "{never} is not in {csp}");
        }
        let js = super::JS;
        for never in [
            "<a href",
            "window.open",
            "location.href",
            "location.assign",
            "open_url",
            "createElement('a')",
            "createElement(\"a\")",
        ] {
            assert!(!js.contains(never), "the page's scripts contain {never}");
        }
        assert!(!super::INDEX.contains("<a ") && !super::INDEX.contains("<iframe") && !super::INDEX.contains("<form"));
    }
}
