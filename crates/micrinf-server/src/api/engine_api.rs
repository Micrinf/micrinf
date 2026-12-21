//! Engine endpoints for local clients (the chat TUI / one-shot attach through these). Token level,
//! so a client sees exactly what an in-process session sees and keeps the same live stats:
//!
//! * `GET  /engine/v1/status`   -> server / model / engine state, memory, thermal state and the figures of the
//!   last generation (JSON, see `status`)
//! * `POST /engine/v1/generate` {ids, max_new, sampling: {temperature, top_p, top_k, presence_penalty, script_penalty,
//!   ban, ban_once, dry_multiplier, dry_base, dry_allowed_length, loop_stop, seed}, label, think: {budget, effort},
//!   thinking} (`think`: the thinking budget of a response that starts in the reasoning, `crate::scheduler::ThinkBudget`;
//!   `thinking`: it starts there, for the thinking time of `end.timing`, `crate::scheduler::timing`)
//!   -> `application/x-ndjson`, one JSON object per line:
//!   `{"event":"queued","job":7}` first, then `started` {reused, base}, `progress` {done, total}, `token` {id},
//!   and finally `end` {reason: eos|length|cancelled|loop, n_prompt, n_gen, prefill_s, decode_s, context, timing} or
//!   `error` {message}. `ping` lines keep idle connections checked. Dropping the connection cancels the job.
//! * `POST /engine/v1/cancel` {job} -> the job ends with `end` reason `cancelled` (or is skipped while queued). A
//!   streamed OpenAI chat completion is a job too (its number is the `x-micrinf-job` response header): it then ends
//!   with all the text generated so far, so the client's partial answer is the text the live state holds.
//! * `POST /engine/v1/shutdown` -> the server stops (the model is unloaded with the process).
//! * `POST /engine/v1/context` {max_context} -> changes the KV capacity without reloading, keeping the conversation
//!   (`context`); `GET /engine/v1/context/plan[?n=N]` -> the memory figures of context sizes (`context_plan`).
//! * `GET  /engine/v1/stats` -> usage statistics (`crate::run::stats::Report`; the counters are saved first);
//!   `POST /engine/v1/stats/reset` drops them.
//!
//! The prompt is rendered and tokenized by the client (same template and tokenizer files as the server); the
//! server's prefix cache (live / snap / slots) is shared with the Anthropic and OpenAI endpoints.
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::api::server::{api_error, check_auth, AppState, JobGuard};
use crate::run::memory::{self, Estimate, Files};
use crate::scheduler::backend::{End, EndReason, Sampling};
use crate::scheduler::{CancelHandle, Job, LoadState, Priority, ResizeError, WorkerEvent};

const PING_EVERY: Duration = Duration::from_secs(2);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WireSampling {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    /// 0 = off (absent: 0)
    #[serde(default)]
    pub presence_penalty: f32,
    /// script-switch penalty, 0 = off (absent: 0)
    #[serde(default)]
    pub script_penalty: f32,
    /// foreign-script penalty, 0 = off (absent: 0), and the script groups it does not apply to (bit g: group g of
    /// micrinf-engine-common's `script::Group`; absent: none)
    #[serde(default)]
    pub foreign_penalty: f32,
    #[serde(default)]
    pub foreign_allow: u32,
    /// the amount of the allowed groups (absent: 0)
    #[serde(default)]
    pub foreign_weak: f32,
    /// token ids the response may not contain, and one allowed until generated (`backend::Ban`; absent: none)
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub ban: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ban_once: Option<u32>,
    /// repetition guard (`backend::Repeat`; absent: off)
    #[serde(default)]
    pub dry_multiplier: f32,
    #[serde(default = "dry_base")]
    pub dry_base: f32,
    #[serde(default = "dry_allowed_length")]
    pub dry_allowed_length: u32,
    #[serde(default)]
    pub loop_stop: u32,
    #[serde(default)]
    pub seed: Option<u64>,
}

fn dry_base() -> f32 {
    crate::scheduler::backend::Repeat::default().base
}

fn dry_allowed_length() -> u32 {
    crate::scheduler::backend::Repeat::default().allowed_len
}

impl From<&Sampling> for WireSampling {
    fn from(s: &Sampling) -> Self {
        Self {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            presence_penalty: s.presence_penalty,
            script_penalty: s.script_penalty,
            foreign_penalty: s.foreign.penalty,
            foreign_allow: s.foreign.allow,
            foreign_weak: s.foreign.weak,
            ban: s.ban.ids.clone(),
            ban_once: s.ban.once,
            dry_multiplier: s.repeat.multiplier,
            dry_base: s.repeat.base,
            dry_allowed_length: s.repeat.allowed_len,
            loop_stop: s.repeat.loop_stop,
            seed: s.seed,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateRequest {
    pub ids: Vec<u32>,
    pub max_new: u32,
    pub sampling: WireSampling,
    #[serde(default)]
    pub label: Option<String>,
    /// thinking budget (absent: unlimited)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub think: Option<WireThink>,
    /// the response starts in the reasoning (`</think>` ends the thinking time of `end.timing`; absent: false)
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub thinking: bool,
    /// the images of the prompt, as base64 files, in order: `ids` holds the one pad token the chat template writes for
    /// each, and the server expands it (see `crate::vision::prompt`); only for a model that takes images
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<String>,
}

/// The thinking budget of a generation (`crate::scheduler::ThinkBudget`; the server tokenizes the early-stop text).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WireThink {
    /// reasoning tokens (0: unlimited)
    pub budget: u32,
    /// for the log line
    #[serde(default)]
    pub effort: String,
}

/// One NDJSON line of /engine/v1/generate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum WireEvent {
    Queued {
        job: u64,
    },
    Started {
        reused: usize,
        base: String,
    },
    Progress {
        done: usize,
        total: usize,
    },
    Token {
        id: u32,
    },
    End {
        reason: String,
        n_prompt: usize,
        n_gen: usize,
        prefill_s: f64,
        decode_s: f64,
        context: usize,
        /// the server's speed figures (`crate::scheduler::timing`; absent from older servers)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        timing: Option<crate::scheduler::timing::Timing>,
    },
    Error {
        message: String,
    },
    Ping,
}

impl WireEvent {
    pub fn from_worker(ev: &WorkerEvent) -> Self {
        match ev {
            WorkerEvent::Started { reused, base } => WireEvent::Started { reused: *reused, base: base.clone() },
            WorkerEvent::Progress(d, n) => WireEvent::Progress { done: *d, total: *n },
            WorkerEvent::Token(id) => WireEvent::Token { id: *id },
            WorkerEvent::End(e) => WireEvent::End {
                reason: e.reason.as_str().to_string(),
                n_prompt: e.n_prompt,
                n_gen: e.n_gen,
                prefill_s: e.prefill_s,
                decode_s: e.decode_s,
                context: e.context,
                timing: e.timing.clone(),
            },
            WorkerEvent::Error(m) => WireEvent::Error { message: m.clone() },
        }
    }

    /// Back to a worker event (None for queued / ping).
    pub fn to_worker(&self) -> Option<WorkerEvent> {
        Some(match self {
            WireEvent::Started { reused, base } => WorkerEvent::Started { reused: *reused, base: base.clone() },
            WireEvent::Progress { done, total } => WorkerEvent::Progress(*done, *total),
            WireEvent::Token { id } => WorkerEvent::Token(*id),
            WireEvent::End { reason, n_prompt, n_gen, prefill_s, decode_s, context, timing } => WorkerEvent::End(End {
                reason: match reason.as_str() {
                    "eos" => EndReason::Eos,
                    "length" => EndReason::Length,
                    "loop" => EndReason::Loop,
                    _ => EndReason::Cancelled,
                },
                n_prompt: *n_prompt,
                n_gen: *n_gen,
                prefill_s: *prefill_s,
                decode_s: *decode_s,
                context: *context,
                timing: timing.clone(),
            }),
            WireEvent::Error { message } => WorkerEvent::Error(message.clone()),
            WireEvent::Queued { .. } | WireEvent::Ping => return None,
        })
    }

    fn line(&self) -> Bytes {
        let mut s = serde_json::to_string(self).unwrap_or_default();
        s.push('\n');
        Bytes::from(s)
    }
}

pub async fn status(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let es = st.engine.status();
    let (state, error) = match &es.state {
        LoadState::Loading => ("loading", None),
        LoadState::Ready => ("ready", None),
        LoadState::Failed(e) => ("failed", Some(e.clone())),
    };
    let pid = std::process::id();
    let mem = crate::run::model::process_memory(pid);
    #[cfg_attr(target_os = "macos", allow(unused_mut))]
    let mut v = json!({
        "server": crate::run::brand::SERVER_ID,
        "version": env!("CARGO_PKG_VERSION"),
        "pid": pid,
        "state": state,
        "error": error,
        "load_s": es.load_s,
        "uptime_s": st.started.elapsed().as_secs_f64(),
        "model_id": st.cfg.model_id,
        "model_dir": st.info.model_dir,
        "engine": crate::run::brand::engine_label(&st.info.engine),
        // korean (lm head a) or global (all tokens); lang_modes: what the model offers
        "lang_mode": st.info.lang_mode.map(|m| m.as_str()),
        "lang_modes": st.info.lang_modes.iter().map(|m| m.as_str()).collect::<Vec<_>>(),
        // the model takes images (its folder has a vision part and the engine reads them)
        "images": st.cfg.vision.is_some(),
        // images in one request (null without images)
        "max_images": st.cfg.vision.map(|v| v.max_images),
        // speculative decoding in use: dflash2 (draft model), mtp (the model's MTP head) or off
        "speculate": st.info.speculate,
        "force_greedy": st.cfg.force_sampling && st.cfg.sampling.temperature==Some(0.0),
        "max_context": st.max_context(),
        "slots": st.info.slots,
        "can_cancel": es.can_cancel,
        "busy": es.busy,
        "queued": es.queued,
        "jobs_done": es.jobs_done,
        "requests": st.counter.load(Ordering::Relaxed),
        "live_tokens": es.live_tokens,
        "memory_bytes": mem.map(|m| m.0),
        "resident_bytes": mem.map(|m| m.1),
        "memory_estimate_bytes": st.info.memory_estimate.map(|_| {
            let pool = es.kv_pool.map_or_else(|| pool_of(&st, st.max_context()), |p| p.0);
            context_estimate(&st, pool).total()
        }),
        "memory_locked_bytes": (st.info.engine == "metal").then(|| micrinf_engine::mlock::stats().total()),
        "thermal_state": crate::run::model::thermal_state(),
        "last": es.last,
        "sequences": es.sequences,
        "kv_pool": es.kv_pool.map(|(cap, used)| serde_json::json!({"capacity": cap, "reserved": used})),
        // a conversation beyond memory (SSD tier) makes the requests run one at a time for now
        "one_at_a_time": es.one_at_a_time.map(|o| serde_json::json!({"state": o, "reason": "ssd", "note": o.note()})),
    });
    v["efforts"] = json!(st.tpl.dialect().efforts());
    #[cfg(target_os = "macos")]
    if st.info.engine == "metal" {
        // a load that locks the model's memory while other apps leave it: bytes so far and in all
        if let Some((done, total)) = micrinf_engine::mlock::making_room() {
            v["making_room"] = json!({"done": done, "total": total});
        }
        v["memory_paused"] = json!(micrinf_engine::mlock::paused());
        v["idle_unlock_minutes"] = json!(micrinf_engine::mlock::idle_minutes());
        v["lock_experts"] = json!(micrinf_engine::mlock::expert_share());
        v["system_wired_bytes"] = json!(micrinf_engine::mlock::system_wired());
    }
    // Linux: the hardware detected and the CUDA engine's load plan
    #[cfg(not(target_os = "macos"))]
    {
        let info = (st.info.engine == "metal").then(micrinf_engine::hw::info);
        v["hardware"] = info.as_ref().map_or(Value::Null, |i| i["hardware"].clone());
        v["plan"] = info.as_ref().and_then(|i| i.get("plan").cloned()).unwrap_or(Value::Null);
    }
    Json(v).into_response()
}

/// The images of a generation request: their files decoded, the pads of `ids` expanded into their keys.
fn attach_images(st: &AppState, req: &mut GenerateRequest) -> Result<Vec<Arc<crate::vision::PromptImage>>, String> {
    if req.images.is_empty() {
        return Ok(Vec::new());
    }
    let cfg = st.cfg.vision.ok_or("this model takes no images")?;
    if req.images.len() > cfg.max_images {
        return Err(format!("a request may carry at most {} images", cfg.max_images));
    }
    let files = req
        .images
        .iter()
        .map(|b| crate::vision::request::base64_bytes(b, cfg.max_image_bytes))
        .collect::<Result<Vec<_>, _>>()?;
    let (ids, images) = crate::vision::prompt::attach_to(Some(&cfg), st.tpl.dialect(), files, &req.ids)?;
    req.ids = ids;
    Ok(images)
}

pub async fn generate(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let mut req: GenerateRequest = match serde_json::from_slice(&body) {
        Ok(r) => r,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid body: {e}")),
    };
    let images = match attach_images(&st, &mut req) {
        Ok(i) => i,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let n = req.ids.len();
    if n == 0 {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "ids: at least one token is required");
    }
    let max_context = st.max_context();
    if n >= max_context {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("prompt is too long: {n} tokens > {} maximum", max_context - 1),
        );
    }
    let max_new = req.max_new.max(1).min((max_context - n) as u32);
    let req_id = st.counter.fetch_add(1, Ordering::Relaxed) + 1;
    let s = &req.sampling;
    if let Err(e) = crate::text::sampling::check_presence_penalty(s.presence_penalty) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("sampling.{e}"));
    }
    for (name, v) in
        [("script_penalty", s.script_penalty), ("foreign_penalty", s.foreign_penalty), ("foreign_weak", s.foreign_weak)]
    {
        if let Err(e) = crate::text::sampling::check_script_penalty(&format!("sampling.{name}"), v) {
            return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", e);
        }
    }
    let repeat = crate::scheduler::backend::Repeat {
        multiplier: s.dry_multiplier,
        base: s.dry_base,
        allowed_len: s.dry_allowed_length,
        loop_stop: s.loop_stop,
    };
    if let Err(e) = crate::text::sampling::check_repeat(repeat) {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("sampling.{e}"));
    }
    let sampling = Sampling {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        presence_penalty: s.presence_penalty,
        script_penalty: s.script_penalty,
        foreign: micrinf_engine_common::script::Foreign {
            penalty: s.foreign_penalty,
            weak: s.foreign_weak,
            allow: s.foreign_allow,
        },
        ban: crate::scheduler::backend::Ban { ids: s.ban.clone(), once: s.ban_once },
        repeat,
        seed: s.seed,
    };
    let (tx, mut rx) = mpsc::unbounded_channel();
    let label = req.label.unwrap_or_else(|| "engine".into());
    let priority = crate::api::server::request_priority(&headers, Priority::Interactive);
    let job = Job {
        req_id,
        priority,
        label,
        ids: req.ids,
        images,
        max_new,
        sampling,
        mask: None,
        think: req.think.and_then(|t| {
            let b = crate::text::sampling::think_budget(t.budget, None, max_new)?;
            st.tpl.dialect().think_budget(&st.tok, b, &t.effort)
        }),
        reasoning_end: st.tpl.dialect().reasoning_end(&st.tok, req.thinking),
        mark: None,
        events: tx,
        enqueued: Instant::now(),
    };
    let cancel = match st.engine.submit(job) {
        Ok(c) => c,
        Err(e) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", e),
    };
    let registered = Registered::new(&st, req_id, cancel.clone());
    let mut guard = JobGuard::new(cancel);
    let s = async_stream::stream! {
        let _registered = registered;
        yield Ok::<Bytes, Infallible>(WireEvent::Queued { job: req_id }.line());
        loop {
            match tokio::time::timeout(PING_EVERY, rx.recv()).await {
                Err(_) => yield Ok(WireEvent::Ping.line()),
                Ok(None) => {
                    guard.done();
                    yield Ok(WireEvent::Error { message: "model worker stopped".into() }.line());
                    break;
                }
                Ok(Some(ev)) => {
                    let last = matches!(ev, WorkerEvent::End(_) | WorkerEvent::Error(_));
                    if last {
                        guard.done();
                    }
                    yield Ok(WireEvent::from_worker(&ev).line());
                    if last {
                        break;
                    }
                }
            }
        }
    };
    let mut resp = Response::new(Body::from_stream(s));
    resp.headers_mut().insert("content-type", "application/x-ndjson".parse().unwrap());
    resp.headers_mut().insert("cache-control", "no-cache".parse().unwrap());
    resp
}

/// A job in the cancel table (`/engine/v1/cancel`, `/engine/v1/shutdown`) until this is dropped (with the stream
/// that serves it, however that ends).
pub struct Registered(Arc<AppState>, pub u64);

impl Registered {
    pub fn new(st: &Arc<AppState>, job: u64, cancel: CancelHandle) -> Self {
        st.jobs.lock().unwrap().insert(job, cancel);
        Self(st.clone(), job)
    }
}

impl Drop for Registered {
    fn drop(&mut self) {
        self.0.jobs.lock().unwrap().remove(&self.1);
    }
}

pub async fn cancel(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let Some(job) = v.get("job").and_then(|j| j.as_u64()) else {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", "job: field required (integer)");
    };
    let handle = st.jobs.lock().unwrap().get(&job).cloned();
    if let Some(h) = &handle {
        h.cancel();
    }
    Json(json!({"job": job, "cancelled": handle.is_some()})).into_response()
}

pub async fn stats(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let dir = st.info.stats_dir.clone();
    let r = tokio::task::spawn_blocking(move || {
        crate::run::stats::flush(&dir).map(|a| crate::run::stats::Report::new(micrinf_engine::stats::on(), &dir, &a))
    })
    .await;
    match r {
        Ok(Ok(rep)) => Json(rep).into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    }
}

pub async fn stats_reset(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let dir = st.info.stats_dir.clone();
    match tokio::task::spawn_blocking(move || crate::run::stats::reset(&dir)).await {
        Ok(Ok(())) => Json(json!({"ok": true})).into_response(),
        Ok(Err(e)) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", format!("{e:#}")),
        Err(e) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()),
    }
}

pub async fn shutdown(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    tracing::info!("shutdown requested");
    // cancel whatever runs so the worker can stop quickly
    for h in st.jobs.lock().unwrap().values() {
        h.cancel();
    }
    st.shutdown.notify_one();
    Json(json!({"ok": true})).into_response()
}

/// The memory estimate of the running engine at `tokens` of context (`crate::run::memory`).
fn context_estimate(st: &AppState, tokens: usize) -> Estimate {
    memory::estimate(&context_files(st), tokens, st.info.kv_cache, st.info.mtp)
}

/// The KV pool for a per-request context of `tokens` ([`memory::pool_for`]; the fake engine: the context).
fn pool_of(st: &AppState, tokens: usize) -> usize {
    if st.info.engine != "metal" {
        return tokens.div_ceil(memory::CAP_STEP) * memory::CAP_STEP;
    }
    let (kv, mtp) = (st.info.kv_cache, st.info.mtp);
    memory::pool_for(&context_files(st), tokens, st.info.max_concurrency, kv, mtp, &crate::run::model::memory_limits())
}

fn context_files(st: &AppState) -> Files {
    st.info.model_dir.as_deref().map(Files::read).unwrap_or(Files::PUBLISHED)
}

/// The GPU memory a resize may use: the working set minus [`memory::GPU_MARGIN`] (None: unknown, not checked).
fn context_budget() -> Option<(u64, u64)> {
    let ws = crate::run::model::memory_limits().working_set;
    (ws > 0).then(|| (ws, ws.saturating_sub(memory::GPU_MARGIN)))
}

/// A context size from a request: 1..=`most` (the model family's largest).
fn context_arg(v: Option<u64>, what: &str, most: usize) -> Result<usize, Response> {
    match v {
        Some(n) if n >= 1 && n <= most as u64 => Ok(n as usize),
        Some(n) => Err(api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("{what} must be between 1 and {most} (this model's maximum), got {n}"),
        )),
        None => Err(api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("{what}: integer required"))),
    }
}

/// `POST /engine/v1/memory` {"lock_experts": P}: the share of the routed experts kept locked in memory, as
/// `--lock-experts` (0 to 100; null: the default of this Mac). Less is unlocked at once, more is locked while the GPU is
/// idle. 200 {lock_experts, memory_locked_bytes}; 400 for another value or an engine that does not lock its memory.
pub async fn memory_lock(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid body: {e}")),
    };
    let share = match v.get("lock_experts") {
        Some(p) if p.is_null() => None,
        Some(p) if p.as_u64().is_some_and(|p| p <= 100) => p.as_u64().map(|p| p as u8),
        _ => {
            let m = "lock_experts must be between 0 and 100 (percent), or null for the default";
            return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", m);
        }
    };
    set_lock_share(&st, share)
}

#[cfg(target_os = "macos")]
fn set_lock_share(st: &AppState, share: Option<u8>) -> Response {
    use micrinf_engine::mlock;
    if st.info.engine != "metal" {
        return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", NO_LOCKS);
    }
    mlock::set_expert_share(share);
    tracing::info!("routed experts to keep locked: {} %", mlock::expert_share());
    Json(json!({"lock_experts": mlock::expert_share(), "memory_locked_bytes": mlock::stats().total()})).into_response()
}

#[cfg(not(target_os = "macos"))]
fn set_lock_share(_: &AppState, _: Option<u8>) -> Response {
    api_error(StatusCode::BAD_REQUEST, "invalid_request_error", NO_LOCKS)
}

const NO_LOCKS: &str = "this engine does not lock its memory";

/// `POST /engine/v1/context` {"max_context": N}: changes the KV capacity to N tokens (rounded up to a multiple of
/// [`memory::CAP_STEP`]) without reloading the model; the conversation in live is kept (no prefill again), slots and
/// checkpoints that no longer fit are dropped. 200 {max_context, previous, kept_tokens, seconds}; 400 for N out of
/// range or below the live tokens; 409 `busy` while a generation runs or waits, 409 `memory` when the resize's peak
/// ([`memory::resize_peak`]) exceeds the GPU working set minus the margin (not with `--skip-checks`).
pub async fn context(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => return api_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid body: {e}")),
    };
    let n = match context_arg(v.get("max_context").and_then(|m| m.as_u64()), "max_context", context_files(&st).most) {
        Ok(n) => n,
        Err(r) => return r,
    };
    let es = st.engine.status();
    if es.state != LoadState::Ready || es.busy || es.queued > 0 {
        let why = if es.state != LoadState::Ready { "the model is not loaded" } else { "a generation is running" };
        return api_error(StatusCode::CONFLICT, "busy", format!("{why}; try again when it is done"));
    }
    if let Some(live) = es.live_tokens.filter(|&l| n < l) {
        return api_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("max_context {n} is below the {live} tokens of the current conversation"),
        );
    }
    let prev = st.max_context();
    let cap = n.div_ceil(memory::CAP_STEP) * memory::CAP_STEP;
    // the KV pool follows the per-request context (at least 128K with several requests at once)
    let (pool_prev, pool) = (es.kv_pool.map_or_else(|| pool_of(&st, prev), |p| p.0), pool_of(&st, cap));
    let files = context_files(&st);
    let allocates = pool > pool_prev || (files.token.is_some() && pool != pool_prev);
    if let (false, true, Some((_, budget))) = (st.info.skip_checks, allocates, context_budget()) {
        let (kv, mtp) = (st.info.kv_cache, st.info.mtp);
        let peak = memory::resize_peak(&files, pool_prev, pool, kv, mtp);
        if peak > budget {
            let fits = memory::max_resize_context(&files, pool_prev, kv, mtp, budget);
            let msg = format!(
                "{cap} tokens need {:.1} GB of GPU memory while resizing, {} has {:.1} GB for the engine (GPU \
                 working set minus {:.1} GB for other apps); the largest context that fits is {fits}",
                peak as f64 / memory::GB,
                crate::run::brand::THIS_MACHINE,
                budget as f64 / memory::GB,
                memory::GPU_MARGIN as f64 / memory::GB
            );
            let body = json!({"type": "error", "error": {"type": "memory", "message": msg, "needed_bytes": peak,
                              "available_bytes": budget, "max_context_fits": fits}});
            return (StatusCode::CONFLICT, Json(body)).into_response();
        }
    }
    let t0 = Instant::now();
    // requests validated meanwhile see the smaller of the two sizes
    st.set_max_context(prev.min(cap));
    match st.engine.resize(pool).await {
        Ok(r) => {
            let cap = cap.min(r.capacity);
            st.set_max_context(cap);
            if let Some(dir) = &st.info.state_dir {
                match crate::run::daemon::read_server_file(dir) {
                    Some(mut f) if f.pid == std::process::id() => {
                        f.max_context = cap;
                        if let Err(e) = crate::run::daemon::write_server_file(dir, &f) {
                            tracing::warn!("server file not updated: {e:#}");
                        }
                    }
                    _ => {}
                }
            }
            Json(json!({"max_context": cap, "kv_pool": r.capacity, "previous": prev, "kept_tokens": r.kept,
                        "seconds": t0.elapsed().as_secs_f64()}))
            .into_response()
        }
        Err(e) => {
            st.set_max_context(prev);
            match e {
                ResizeError::Invalid(m) => api_error(StatusCode::BAD_REQUEST, "invalid_request_error", m),
                ResizeError::Failed(m) => api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", m),
            }
        }
    }
}

/// Context sizes the plan always lists.
pub const PLAN_SIZES: [usize; 5] = [65536, 131072, 262144, 524288, 1048576];

/// `GET /engine/v1/context/plan[?n=N]`: memory figures of [`PLAN_SIZES`] and N (the server's KV format and MTP):
/// per size the estimate (total, GPU), the change from now, the peak of a live resize to it and whether that fits
/// this Mac; the largest size a live resize reaches, and the largest a restart reaches (the start-up check).
pub async fn context_plan(
    State(st): State<Arc<AppState>>,
    headers: HeaderMap,
    axum::extract::Query(q): axum::extract::Query<std::collections::HashMap<String, String>>,
) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let mut sizes = PLAN_SIZES.to_vec();
    if let Some(v) = q.get("n") {
        match context_arg(Some(v.trim().parse().unwrap_or(0)), "n", context_files(&st).most) {
            Ok(n) => sizes.push(n),
            Err(r) => return r,
        }
    }
    let files = context_files(&st);
    sizes.retain(|&n| n <= files.most);
    let (kv, mtp) = (st.info.kv_cache, st.info.mtp);
    let cur = st.max_context();
    let cur_pool = pool_of(&st, cur);
    let now = memory::estimate(&files, cur_pool, kv, mtp);
    let lim = context_budget();
    let budget = lim.map(|l| l.1);
    let candidates: Vec<Value> = sizes
        .iter()
        .map(|&n| {
            let cap = n.div_ceil(memory::CAP_STEP) * memory::CAP_STEP;
            let pool = pool_of(&st, cap);
            let e = memory::estimate(&files, pool, kv, mtp);
            let peak = memory::resize_peak(&files, cur_pool, pool, kv, mtp);
            json!({"max_context": cap, "kv_pool": pool, "total_bytes": e.total(), "gpu_bytes": e.gpu(),
                   "extra_bytes": e.total() as i64 - now.total() as i64, "peak_bytes": peak,
                   "fits": budget.is_none_or(|b| peak <= b), "current": cap == cur.div_ceil(memory::CAP_STEP) * memory::CAP_STEP})
        })
        .collect();
    Json(json!({
        "family":st.tpl.dialect().family().profile().key,
        "max_context": cur,
        "live_tokens": st.engine.status().live_tokens,
        "kv_cache": kv.to_string(),
        "mtp": mtp,
        "block": memory::CAP_STEP,
        "total_bytes": now.total(),
        "gpu_bytes": now.gpu(),
        "working_set_bytes": lim.map(|l| l.0),
        "available_bytes": budget,
        "max_context_fits": budget.map(|b| memory::max_resize_context(&files, cur_pool, kv, mtp, b)),
        "max_context_fits_restart": budget.map(|b| memory::max_fitting_context(&files, kv, mtp, b)),
        "candidates": candidates,
    }))
    .into_response()
}
