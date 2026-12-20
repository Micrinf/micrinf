//! Messages from the page: `window.ipc.postMessage` (JSON `{cmd, ...}`).
use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde_json::{json, Value};

use super::models::adopt_folder;
use super::server::current_model;
use super::{App, UserEvent};
use crate::chat::{self, history};
use crate::quick::{self, hotkey, selection};
use crate::server::apply;
use crate::server::daemon;
use crate::settings::{self, Settings};

impl App {
    fn emit_permissions(&self) {
        self.emit(json!({
            "ev": "permissions",
            "accessibility": selection::has_accessibility(),
            "screen": quick::capture::has_permission(),
            "screen_asked": *self.screen_asked.lock().unwrap(),
            "bundled": quick::permission::is_bundled_app(),
        }));
    }

    pub(super) fn on_ipc(self: &Arc<Self>, msg: &str) {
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
                for (which, k) in std::mem::take(&mut *self.hotkey_failed.lock().unwrap()) {
                    self.emit(json!({"ev": "hotkey_failed", "which": which, "shortcut": k}));
                }
                std::thread::spawn(move || me.connect(may_start));
            }
            "get_settings" => self.send_settings(),
            "estimate" => {
                if let Ok(s) = serde_json::from_value::<Settings>(v["settings"].clone()) {
                    let model = current_model(&s);
                    std::thread::spawn(move || {
                        let plan = me.context_plan(&s, model.as_deref());
                        me.emit(json!({"ev": "estimate", "estimate": settings::estimate(&s, model.as_deref()),
                                       "plan": plan}));
                    });
                }
            }
            "set_lock_experts" => {
                let share = v["share"].as_u64().map(|p| p.min(100) as u8);
                std::thread::spawn(move || me.change_lock_experts(share));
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
            // the appearance (Settings, top): applies at once, to every window of the app
            "set_theme" => {
                if let Some(t) = v["theme"].as_str().filter(|t| settings::THEMES.contains(t)) {
                    settings::update(|s| s.theme = t.to_string());
                    crate::menu::set_appearance(t);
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
            "start_anyway" => {
                self.low_memory_ok.store(true, Ordering::SeqCst);
                std::thread::spawn(move || me.connect(true));
            }
            "stop_other" => self.stop_other(),
            "stop_server" => self.stop_and_report(),
            "download" => {
                // only a model the user clicked, and only one that is published
                let m = micrinf_models::by_repo(v["repo"].as_str().unwrap_or("")).filter(|m| m.available);
                if let Some(m) = m {
                    let vision = v["vision"].as_bool() == Some(true);
                    std::thread::spawn(move || me.download(m, vision));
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
            // The page asks for the documents' list and rules to be read in advance: only when nothing runs anywhere.
            "docs_warm" => {
                let effort = v["effort"].as_str().unwrap_or("off").to_string();
                std::thread::spawn(move || me.docs_warm(&effort));
            }
            "send" => {
                // (a warm-up that is still running is cancelled: the user's message comes first)
                chat::stop(&self.warm_active);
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
                let vision = v["vision"].as_bool() == Some(true);
                let max_images = v["max_images"].as_u64().unwrap_or(32) as usize;
                std::thread::spawn(move || {
                    // the documents that are ON are loaded here, before the request (a tool call never opens a file)
                    let docs = match chat::docs::context(&history, vision, max_images) {
                        Ok(d) => d,
                        Err(why) => {
                            let msg = format!("The documents cannot be read, so nothing was sent: {why}. Turn the documents off in the Documents list and the chat goes on without them.");
                            return me.emit(json!({"ev": "error", "id": id, "status": 0, "msg": msg, "messages": [], "refused": true}));
                        }
                    };
                    let turn = chat::Turn { server, id, history, effort, settings: set, docs };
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
                // the question was cancelled: a "Reopen Micrinf" waiting for the end of the app is off
                "cancel" => self.relaunch.store(false, Ordering::SeqCst),
                _ => {}
            },
            // The page names a link; the address is the app's own. A document or an answer cannot name one:
            // the only link is the update's page, whose address came from the update check.
            "open_link" => {
                if let Some(url) = link_address(v["name"].as_str().unwrap_or(""), self.update.lock().unwrap().as_ref())
                {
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
                let buttons = quick::buttons(quick::Kind::Selection, &s.quick_actions, lang);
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
                let recording = v["on"].as_bool() == Some(true);
                let s = settings::load();
                // (both are released, so that none of them reaches the app)
                hotkey::set(hotkey::Slot::Quick, if recording { "" } else { &s.quick_shortcut });
                hotkey::set(hotkey::Slot::Capture, if recording { "" } else { &s.capture_shortcut });
            }
            "quick_resize" => {
                if let Some(h) = v["height"].as_f64() {
                    let _ = self.proxy.send_event(UserEvent::QuickResize(h));
                }
            }
            "quick_drag" => {
                if let Some(d) = super::capture::drag_of(&v) {
                    let _ = self.proxy.send_event(UserEvent::QuickDrag(d));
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
            // the permissions card of the chat window: their state (asked again while it is shown), macOS's request,
            // System Settings, and opening the app again (Screen Recording counts only from the next start)
            "permissions" => self.emit_permissions(),
            "perm_allow" => {
                match v["which"].as_str() {
                    Some("accessibility") => {
                        // a stale entry of an earlier version is forgotten first, so that the request lists this one;
                        // never an entry that works (the card can be a moment behind System Settings)
                        if !selection::has_accessibility() {
                            std::thread::spawn(selection::prompt_accessibility);
                        }
                    }
                    Some("screen") => {
                        let asked = std::mem::replace(&mut *self.screen_asked.lock().unwrap(), true);
                        // macOS shows its request once; after that (or from a development build) the settings page.
                        // Never forget an entry that works: that would take the permission away.
                        if !quick::capture::has_permission() {
                            if asked || !quick::permission::is_bundled_app() {
                                quick::capture::open_settings();
                            } else {
                                // (`tccutil` takes a moment: not on the thread of the page)
                                std::thread::spawn(|| {
                                    quick::permission::forget("ScreenCapture");
                                    quick::capture::request_permission();
                                });
                            }
                        }
                    }
                    _ => {}
                }
                self.emit_permissions();
            }
            "perm_settings" => match v["which"].as_str() {
                Some("accessibility") => quick::permission::open_settings(quick::permission::ACCESSIBILITY_URL),
                Some("screen") => {
                    // System Settings is where it gets allowed: from now on Allow… opens it again, never resets the entry
                    *self.screen_asked.lock().unwrap() = true;
                    quick::capture::open_settings();
                }
                _ => {}
            },
            "perm_relaunch" => {
                // (the app opens again when the loop ends, which the quit question may still cancel)
                if quick::permission::is_bundled_app() {
                    self.relaunch.store(true, Ordering::SeqCst);
                    let _ = self.proxy.send_event(UserEvent::Menu(crate::menu::Action::Quit));
                }
            }
            c if c.starts_with("capture_") && self.capture_ipc(c, &v) => {}
            c if c.starts_with("ocr_") && self.ocr_ipc(c, &v) => {}
            "log" => eprintln!("[page] {}", v["text"].as_str().unwrap_or("")),
            _ => {}
        }
    }
}

/// The addresses the app itself opens in the browser, by the name the page sends: `update_notes` (the release or download
/// page of a newer version, from the update check). Nothing else; a name the app does not know opens nothing.
pub(super) fn link_address(name: &str, update: Option<&Value>) -> Option<String> {
    match name {
        "update_notes" => {
            let url = update?["url"].as_str()?;
            url.starts_with("https://").then(|| url.to_string())
        }
        _ => None,
    }
}

impl App {
    /// Reads the constant start of a chat with documents (rules, tools, list) into the server's cache before the first
    /// chat, so that its first message is as quick as a later one. Only when documents are ON, this app is not
    /// generating and the server is idle with no conversation in memory (`live_tokens` 0: nothing is pushed out), once per
    /// server, documents and effort; a message of the user cancels it.
    pub(super) fn docs_warm(&self, effort: &str) {
        let Some(server) = self.state.lock().unwrap().server.clone() else { return };
        // (before anything that takes time: a message sent from now on stops it)
        let stopped = chat::begin(&self.warm_active, 0);
        if self.generating.load(Ordering::SeqCst) {
            return;
        }
        let Some(st) = daemon::probe(&server) else { return };
        let idle = st["state"] == "ready" && st["busy"] == false && st["queued"].as_u64() == Some(0);
        if !idle || st["live_tokens"].as_u64() != Some(0) {
            return;
        }
        let Ok(Some(ctx)) = chat::docs::context(&[], false, 0) else { return };
        let mut on: Vec<String> = (ctx.scope)().into_iter().collect();
        on.sort();
        let key = format!("{}|{}|{}|{effort}", server.url, st["pid"], on.join(","));
        {
            let mut k = self.warm_key.lock().unwrap();
            if *k == key {
                return;
            }
            *k = key;
        }
        if !self.generating.load(Ordering::SeqCst) {
            chat::docs::warm(&server, effort, &settings::load(), &ctx, &self.warm_active, &stopped);
        }
    }
}

#[cfg(test)]
mod link_tests {
    use super::link_address;
    use serde_json::json;

    #[test]
    fn only_the_apps_own_links_have_an_address() {
        let u = json!({"url": "https://github.com/x/y/releases/tag/v1", "latest": "1"});
        assert_eq!(link_address("update_notes", Some(&u)).as_deref(), Some("https://github.com/x/y/releases/tag/v1"));
        assert_eq!(link_address("update_notes", None), None);
        assert_eq!(link_address("update_notes", Some(&json!({"url": "file:///etc/passwd"}))), None);
        for name in ["", "https://evil.example/", "open_url", "../update_notes", "update_notes "] {
            assert_eq!(link_address(name, Some(&u)), None, "{name}");
        }
    }
}
