//! The server this app attaches to or starts: connecting, the context size, restart, stop and quit.
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use micrinf_models::one_model;
use serde_json::{json, Value};

use super::models::setup_info;
use super::{log_lines, App};
use crate::chat;
use crate::server::daemon::{self, Server};
use crate::server::http;
use crate::settings::{self, Applied, Settings};

impl App {
    /// Attach to the running server or start one (unless `may_start` is false: then "stopped"), then wait until the
    /// model is ready, then keep polling.
    pub(super) fn connect(self: &Arc<Self>, may_start: bool) {
        if let Some((server, epoch)) = self.attach(may_start) {
            self.watch(server, epoch);
        }
    }

    /// The running server, or one started now (`may_start`), with the epoch [`App::watch`] follows it in; None: there
    /// is none, and the page says why.
    fn attach(self: &Arc<Self>, may_start: bool) -> Option<(Server, u64)> {
        let epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        self.conn("checking", json!({"text": "looking for the Micrinf server…"}));
        let (server, started) = match daemon::find_running() {
            Some((s, _)) => (s, false),
            None if !may_start => {
                self.conn("stopped", json!({}));
                return None;
            }
            None => {
                let Some(cli) = self.cli.clone() else {
                    let text = format!(
                        "The `{}` command-line tool was not found next to the app or on PATH. Put it next to micrinf-app \
                         (the .app bundle includes it) or set MICRINF_CLI.",
                        daemon::CLI
                    );
                    self.fail("micrinf not found", text, false);
                    return None;
                };
                let Some(model) = daemon::model_dir() else {
                    self.conn("setup", setup_info());
                    return None;
                };
                self.log_from.store(daemon::log_len(), Ordering::SeqCst);
                let set = settings::load();
                if let Some(why) = self.no_room(&set, &model) {
                    self.conn("error", why);
                    return None;
                }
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
                    self.conn(
                        "error",
                        json!({"title": "The server could not start", "text": e.text, "log": log, "can_pick": true}),
                    );
                    return None;
                }
                let applied = Applied::from_settings(&set, &model);
                self.state.lock().unwrap().applied = Some(applied);
                match daemon::find_running() {
                    Some((s, _)) => (s, true),
                    None => {
                        self.fail(
                            "The server could not start",
                            "`micrinf start` succeeded but the server does not answer.",
                            true,
                        );
                        return None;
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
        Some((server, epoch))
    }

    /// Why no model should be loaded now, for the page: another one is in memory (one at a time, micrinf-models
    /// `one_model`; the page offers to stop it when it is a server), or other programs lock too much memory (the page
    /// asks whether to start anyway).
    fn no_room(&self, set: &Settings, model: &std::path::Path) -> Option<Value> {
        // (the "start anyway" counts for this start only, also when another model stops it)
        let asked = self.low_memory_ok.swap(false, Ordering::SeqCst);
        let est = settings::estimate(set, Some(model));
        let need = est["total_bytes"].as_u64().unwrap_or(0);
        let wired = daemon::wired().unwrap_or(0);
        let others = daemon::other_models();
        if let Some(h) = one_model::first_to_stop(&others) {
            if !one_model::fits(&others, need, wired, settings::working_set().unwrap_or(0)) {
                return Some(json!({"other": {"pid": h.pid, "url": h.url, "can_stop": h.state_dir.is_some()}}));
            }
        }
        let physical = est["physical_bytes"].as_u64().unwrap_or(0);
        (!asked && one_model::too_little(need, wired, physical)).then(|| {
            json!({"low_memory": {"wired": wired, "physical": physical, "need": need},
                   "memory_users": daemon::memory_users()})
        })
    }

    /// The page's "Stop it and start": stops the server that has the other model, then starts ours.
    pub(super) fn stop_other(self: &Arc<Self>) {
        let me = self.clone();
        std::thread::spawn(move || {
            me.conn("stopping", json!({}));
            if let Some(dir) = daemon::other_models().into_iter().find_map(|h| h.state_dir) {
                eprintln!("{}", daemon::stop_in(me.cli.as_deref(), &dir));
            }
            // (still there: the page says so again)
            me.connect(true);
        });
    }

    /// Polls the server's status for the page until another connection or a stop begins a new epoch.
    fn watch(self: &Arc<Self>, server: Server, epoch: u64) {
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
                    let family = daemon::model_family(st.get("model_dir").and_then(|m| m.as_str()));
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
                                json!({"status": st, "url": server.url, "started_by_app": by_app, "model_label": label, "model_family": family,
                                       "vision": daemon::vision_part(st.get("model_dir").and_then(|m| m.as_str()))}),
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
                                       "model_label": label, "model_family": family, "memory_users": users.as_ref().map(|u| &u.1)}),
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

impl App {
    /// The attached server's context size (else the setting).
    pub(super) fn server_context(&self) -> usize {
        let st = self.last_status.lock().unwrap().clone();
        st.get("max_context")
            .and_then(|c| c.as_u64())
            .map(|c| c as usize)
            .unwrap_or_else(|| settings::load().context(None))
    }

    /// The context slider of Settings: the app's estimate, up to what the running server can grow to when it has the
    /// plan endpoint and the same KV format.
    pub(super) fn context_plan(&self, s: &Settings, model: Option<&std::path::Path>) -> Value {
        let mut plan = local_context_plan(s, model);
        let ready = self.conn_state.lock().unwrap().as_str() == "ready";
        let server = self.state.lock().unwrap().server.clone().filter(|_| ready);
        if let Some(sp) = server.and_then(|x| daemon::context_plan(&x)) {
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
    pub(super) fn change_context(self: &Arc<Self>, n: usize) {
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
                        // (for the model that runs, which is not always the one chosen in the settings now)
                        let running = self.state.lock().unwrap().applied.as_ref().and_then(|a| a.model_dir.clone());
                        settings::update(|s| {
                            let model = running_or_current_model(running.as_deref(), s);
                            s.set_context(model.as_deref(), max_context)
                        });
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
        settings::update(|s| s.set_context(model.as_deref(), n));
        let st = self.state.lock().unwrap();
        let (can, ours) = (self.can_restart(&st), st.started_by_app);
        drop(st);
        let kind = if server.is_some() { "restart" } else { "saved" };
        emit(json!({"ok": false, "kind": kind, "can_restart": can, "started_by_app": ours}));
    }

    /// Settings > Context size > Advanced settings: the share of the routed experts to keep locked (None: by the Mac),
    /// saved and set on the running server. `live` false: there is none, or an older one that starts with it next time.
    pub(super) fn change_lock_experts(&self, share: Option<u8>) {
        settings::update(|s| s.lock_experts = share);
        let server = self.state.lock().unwrap().server.clone();
        let live = server.is_some_and(|s| daemon::set_lock_experts(&s, share));
        self.emit(json!({"ev": "lock_experts", "share": share, "live": live}));
    }

    /// Stops the server (the page shows "stopping" meanwhile) and connects again, starting it with the saved
    /// settings. One restart at a time: one asked for while another runs follows it (with the settings saved by then).
    pub(super) fn restart_server(self: &Arc<Self>) {
        if !self.restarts.ask() {
            return;
        }
        let me = self.clone();
        std::thread::spawn(move || {
            // (watching the new server is not part of the restart: it goes on until the next one)
            let attached = me.restarts.run(|| {
                me.conn("stopping", json!({}));
                me.stop_server();
                me.state.lock().unwrap().applied = None;
                me.attach(true)
            });
            if let Some((server, epoch)) = attached {
                me.watch(server, epoch);
            }
        });
    }

    pub(super) fn stop_server(&self) {
        chat::stop(&self.active);
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let server = self.state.lock().unwrap().server.take();
        if let Some(s) = server {
            eprintln!("{}", daemon::stop(self.cli.as_deref(), &s));
        }
    }

    /// Window close / Cmd+Q: ask first when quitting would leave a server this app started.
    pub(super) fn may_close(self: &Arc<Self>) -> bool {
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
}

/// The model the server starts with: the settings' choice, else `$MICRINF_MODEL` / an installed model (micrinf-models
/// `start_dir`).
pub(super) fn current_model(s: &Settings) -> Option<PathBuf> {
    s.model_dir.clone().filter(|m| !m.is_empty()).map(PathBuf::from).or_else(daemon::model_dir)
}

/// The model a live context change belongs to: the one the server runs, else the settings' choice.
pub(super) fn running_or_current_model(running: Option<&str>, s: &Settings) -> Option<PathBuf> {
    running.filter(|m| !m.is_empty()).map(PathBuf::from).or_else(|| current_model(s))
}

/// The context slider of Settings for these settings and the model, from the app's estimate.
pub(super) fn local_context_plan(s: &Settings, model: Option<&std::path::Path>) -> Value {
    let files = settings::Files::for_settings(s, model);
    settings::context_plan_of(s, &files, settings::Mac::this())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A live context change is kept for the family of the model that runs, not of the one chosen in the settings
    /// meanwhile.
    #[test]
    fn a_live_context_change_is_kept_for_the_running_model() {
        let d = std::env::temp_dir().join(format!("micrinf-live-context-{}", std::process::id()));
        let (muse, qwen) = (d.join("muse"), d.join("qwen"));
        std::fs::create_dir_all(&muse).unwrap();
        std::fs::create_dir_all(&qwen).unwrap();
        std::fs::write(muse.join("config.json"), r#"{"model_type": "muse_glimmer"}"#).unwrap();
        // the settings now choose the Qwen4 folder; the server still runs Muse
        let mut s = Settings::default();
        s.model_dir = Some(qwen.display().to_string());
        let before = s.max_context;
        let model = running_or_current_model(Some(muse.to_str().unwrap()), &s);
        s.set_context(model.as_deref(), 131_072);
        assert_eq!((s.contexts["muse_glimmer"], s.max_context), (131_072, before));
        // nothing running: the settings' choice
        let model = running_or_current_model(None, &s);
        s.set_context(model.as_deref(), 32_768);
        assert_eq!((s.contexts["muse_glimmer"], s.max_context), (131_072, 32_768));
        let _ = std::fs::remove_dir_all(&d);
    }
}
