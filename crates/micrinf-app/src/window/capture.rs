//! Capture and ask, the app's side: the shortcut starts the area picker, the picture is shown in a small panel
//! (`ui/capture.html`) beside it, and the panel's commands come here. The picture is held in memory.
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};

use super::{App, UserEvent};
use crate::chat::{self, history};
use crate::quick::capture_io::{self, Saved};
use crate::quick::{self, capture as cap};
use crate::server::daemon;
use crate::settings;

/// The panel's width and greatest height in points.
pub const WIDTH: f64 = 400.0;
pub const MAX_HEIGHT: f64 = 660.0;

/// The step of a drag a panel's page reports (`step`: `start`, or `to` with `dx`, `dy`); the same for both panels.
pub fn drag_of(v: &Value) -> Option<crate::quick::panel::Drag> {
    use crate::quick::panel::Drag;
    match v["step"].as_str()? {
        "start" => Some(Drag::Start),
        "to" => Some(Drag::To(v["dx"].as_f64()?, v["dy"].as_f64()?)),
        _ => None,
    }
}
/// The panel is closed before the picture is taken, and the window server needs a moment to draw without it.
const SETTLE: Duration = Duration::from_millis(180);

#[derive(Default)]
pub struct State {
    pub(super) outbox: Mutex<Vec<Value>>,
    active: Arc<Mutex<chat::Active>>,
    seq: AtomicU64,
    /// a capture is running (the area is being chosen)
    busy: cap::OneAtATime,
    /// the capture as the screen gave it: what Copy and Save use
    pub(super) png: Mutex<Option<Arc<Vec<u8>>>>,
    /// the capture as the model reads it (`{mime, data, w, h}`), from the page
    image: Mutex<Option<Value>>,
    /// the panel is open
    pub(super) open: AtomicBool,
}

fn lang() -> &'static str {
    if settings::load().ui_lang == "en" {
        "en"
    } else {
        "ko"
    }
}

impl App {
    pub(super) fn emit_capture(&self, v: Value) {
        let mut q = self.capture.outbox.lock().unwrap();
        q.push(v);
        if q.len() == 1 {
            let _ = self.proxy.send_event(UserEvent::CaptureWake);
        }
    }

    pub(super) fn take_capture_events(&self) -> Vec<Value> {
        std::mem::take(&mut *self.capture.outbox.lock().unwrap())
    }

    /// The model's state for the panel: whether the server is ready, whether the model reads images, and the vision
    /// files that could be added.
    fn capture_model(&self) -> Value {
        let ready = self.conn_state.lock().unwrap().as_str() == "ready";
        let images = ready && self.last_status.lock().unwrap()["images"] == true;
        json!({"ready": ready, "images": images, "vision": *self.last_vision.lock().unwrap()})
    }

    /// A change of the connection or the model while the panel is open (the vision files arrived, a restart).
    pub(super) fn capture_model_changed(&self) {
        if self.capture.open.load(Ordering::SeqCst) {
            let mut m = self.capture_model();
            m["ev"] = json!("model");
            self.emit_capture(m);
        }
    }

    fn capture_open_event(&self, extra: Value) -> Value {
        let lang = lang();
        // (name, request) of each button as Settings has them now; the page sends the request's text, not a number
        let buttons: Vec<Value> = quick::buttons(quick::Kind::Capture, &settings::load().capture_actions, lang)
            .into_iter()
            .map(|(name, request)| json!({"name": name, "request": request}))
            .collect();
        let mut v = json!({"ev": "open", "lang": lang, "buttons": buttons, "model": self.capture_model()});
        if let (Some(o), Value::Object(e)) = (v.as_object_mut(), extra) {
            o.extend(e);
        }
        v
    }

    /// The panel closed (Esc, the close button, a new capture): the picture is gone and its request stops.
    pub(super) fn capture_closed(&self) {
        chat::stop(&self.capture.active);
        self.capture.open.store(false, Ordering::SeqCst);
        *self.capture.png.lock().unwrap() = None;
        *self.capture.image.lock().unwrap() = None;
        self.capture.outbox.lock().unwrap().clear();
    }

    /// The shortcut was pressed (the panels are closed already). Asks for the permission at the first capture; without
    /// it the panel says what to do instead of showing a picture of the wallpaper.
    pub(super) fn capture_press(self: &Arc<Self>) {
        let Some(running) = self.capture.busy.start() else { return };
        if !cap::has_permission() {
            // no floating panel over macOS's request or System Settings: the chat window (an ordinary window) shows
            // the permissions, one at a time, and macOS's own request comes first
            drop(running);
            *self.screen_asked.lock().unwrap() = true;
            cap::request_permission();
            let _ = self.proxy.send_event(UserEvent::Menu(crate::menu::Action::Page("permissions")));
            return;
        }
        settings::update(|s| s.capture_used = true);
        let me = self.clone();
        std::thread::spawn(move || {
            std::thread::sleep(SETTLE);
            let taken = cap::private_dir()
                .map_err(|e| format!("cannot make the temporary folder: {e}"))
                .and_then(|dir| cap::take_picture(std::path::Path::new(cap::TOOL), &dir));
            drop(running); // (the file is gone already)
            let ev = match taken {
                Ok(cap::Taken::Cancelled) => return,
                Ok(cap::Taken::Picture(png)) => {
                    let (w, h) = cap::png_size(&png).unwrap_or((0, 0));
                    let url = cap::data_url(&png);
                    *me.capture.png.lock().unwrap() = Some(Arc::new(png));
                    *me.capture.image.lock().unwrap() = None;
                    me.capture_open_event(json!({"state": "picture", "picture": url, "w": w, "h": h}))
                }
                Err(msg) => me.capture_open_event(json!({"state": "error", "msg": msg})),
            };
            let _ = me.proxy.send_event(UserEvent::CaptureShow(ev));
        });
    }

    /// The commands of the capture panel; false when `cmd` is not one of them.
    pub(super) fn capture_ipc(self: &Arc<Self>, cmd: &str, v: &Value) -> bool {
        match cmd {
            "capture_image" => {
                let i = &v["image"];
                if chat::usable_images(&json!({"images": [i]})).len() == 1 {
                    *self.capture.image.lock().unwrap() = Some(i.clone());
                }
            }
            "capture_run" => self.capture_run(v),
            "capture_stop" => chat::stop(&self.capture.active),
            "capture_copy" => {
                let png = self.capture.png.lock().unwrap().clone();
                let ok = png.is_some_and(|p| capture_io::copy_png(&p));
                self.emit_capture(json!({"ev": "copied", "ok": ok}));
            }
            "capture_save" => {
                let _ = self.proxy.send_event(UserEvent::CaptureSave);
            }
            "capture_resize" => {
                if let Some(h) = v["height"].as_f64() {
                    let _ = self.proxy.send_event(UserEvent::CaptureResize(h));
                }
            }
            "capture_drag" => {
                if let Some(d) = drag_of(v) {
                    let _ = self.proxy.send_event(UserEvent::CaptureDrag(d));
                }
            }
            "capture_close" => {
                let _ = self.proxy.send_event(UserEvent::CaptureClose);
            }
            "capture_open_app" => {
                let _ = self.proxy.send_event(UserEvent::CaptureMain(json!({"ev": "noop"})));
            }
            // the vision files: the main window has the download, its progress and the restart
            "capture_vision" => {
                let _ = self.proxy.send_event(UserEvent::CaptureMain(json!({"ev": "offer_vision"})));
            }
            "capture_as_chat" => self.capture_as_chat(v),
            _ => return false,
        }
        true
    }

    /// A button or a typed request about the picture, after earlier `turns` or none.
    fn capture_run(self: &Arc<Self>, v: &Value) {
        chat::stop(&self.capture.active);
        let s = settings::load();
        let lang = if s.ui_lang == "en" { "en" } else { "ko" };
        let say = |msg: &str| self.emit_capture(json!({"ev": "error", "msg": msg}));
        let image = self.capture.image.lock().unwrap().clone();
        let Some(image) = image else {
            return say(if lang == "en" {
                "The picture is not ready for the model."
            } else {
                "그림을 아직 모델에 보낼 수 없습니다."
            });
        };
        let turns: Option<Vec<(String, String)>> = v["turns"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| Some((cap::request_of(t)?, t["answer"].as_str()?.to_string())))
            .collect();
        let (Some(request), Some(turns)) = (cap::request_of(v), turns) else {
            return say(if lang == "en" { "That request is empty." } else { "요청이 비어 있습니다." });
        };
        let messages = cap::messages(&turns, &request, &image, lang);
        let id = self.capture.seq.fetch_add(1, Ordering::SeqCst) + 1;
        let stopped = chat::begin(&self.capture.active, id);
        self.emit_capture(json!({"ev": "run", "id": id}));
        let me = self.clone();
        std::thread::spawn(move || {
            let server = me.state.lock().unwrap().server.clone();
            let Some(server) = server.or_else(|| daemon::find_running().map(|(s, _)| s)) else {
                let msg = if lang == "en" {
                    "The model server is not running. Start it in the Micrinf app first."
                } else {
                    "서버가 실행 중이지 않습니다. 먼저 Micrinf 앱에서 서버를 시작해 주세요."
                };
                return me.emit_capture(json!({"ev": "error", "id": id, "msg": msg}));
            };
            crate::quick::run(&server, id, &stopped, messages, s.max_tokens, &me.capture.active, &|e| {
                me.emit_capture(e)
            });
        });
    }

    /// "Open as chat": the picture and the turns become a saved chat, which the main window opens.
    fn capture_as_chat(self: &Arc<Self>, v: &Value) {
        let image = self.capture.image.lock().unwrap().clone();
        let turns: Option<Vec<(String, String)>> = v["turns"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|t| Some((cap::request_of(t)?, t["answer"].as_str()?.to_string())))
            .collect();
        let (Some(image), Some(turns)) = (image, turns.filter(|t| !t.is_empty())) else { return };
        let ev = match self.save_capture_chat(&turns, &image) {
            Ok(chat) => json!({"ev": "chat", "chat": chat}),
            Err(e) => json!({"ev": "chat", "error": e}),
        };
        let _ = self.proxy.send_event(UserEvent::CaptureMain(ev));
    }

    fn save_capture_chat(&self, turns: &[(String, String)], image: &Value) -> Result<history::Chat, String> {
        let id = format!("capture-{}", history::now_ms());
        let mut chat = history::Chat {
            id,
            effort: settings::load().chat_effort().into(),
            messages: cap::chat_messages(turns, image),
            ..Default::default()
        };
        history::save(&history::dir(), &mut chat)?;
        Ok(chat)
    }

    /// The save dialog (main thread). The folder is remembered; the page is told how it went.
    pub(super) fn capture_save(self: &Arc<Self>, mtm: objc2::MainThreadMarker) {
        let Some(png) = self.capture.png.lock().unwrap().clone() else { return };
        let s = settings::load();
        let home = std::env::var_os("HOME").map(std::path::PathBuf::from).unwrap_or_default();
        let dir = cap::start_dir(&s.capture_dir, &home);
        let name = cap::file_name(lang(), cap::local_time());
        let me = self.clone();
        capture_io::save_png(mtm, png, &name, &dir, move |saved| {
            let ev = match saved {
                Saved::Done(path) => {
                    if let Some(d) = path.parent() {
                        settings::update(|s| s.capture_dir = d.display().to_string());
                    }
                    json!({"ev": "saved", "ok": true, "name": path.file_name().map(|n| n.to_string_lossy().into_owned())})
                }
                Saved::Cancelled => json!({"ev": "saved", "cancelled": true}),
                Saved::Failed(msg) => json!({"ev": "saved", "ok": false, "msg": msg}),
            };
            me.emit_capture(ev);
        });
    }
}
