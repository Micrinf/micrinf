//! HTTP API over axum: Anthropic Messages (/v1/messages SSE + JSON, /v1/messages/count_tokens), OpenAI chat
//! completions (`crate::api::openai`) and text completions (`crate::api::completions`), /v1/models (both shapes in one), and
//! the engine endpoints the chat client attaches through (`crate::api::engine_api`).
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, Request, State};
use axum::http::{header, HeaderMap, StatusCode};
use axum::middleware::{self, Next};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::api::mapping::{map_request_vision, Mapped};
use crate::scheduler::backend::{End, EndReason, Sampling, TokenMask};
use crate::scheduler::{CancelHandle, Engine, Job, Priority, ThinkBudget, WorkerEvent};
use crate::text::dialect::ReplyParser;
use crate::text::parser::{random_id, BlockBuilder, ParseEvent, SseEvent};
use crate::text::reasoning::ReasoningCache;
use crate::text::structured::{requested_schema, Grammars};
use crate::text::template::ChatTemplate;
use crate::text::tokenizer::{IncrementalDecoder, Tok};

#[derive(Debug, Clone)]
pub struct Config {
    pub model_id: String,
    pub display_name: String,
    pub api_key: Option<String>,
    /// effort when the request has neither `thinking` nor `output_config.effort`
    pub default_effort: String,
    /// effort of every request, whatever it asks (`--force-effort`)
    pub force_effort: Option<String>,
    /// effort of every /v1/messages request (`--anthropic-effort`; None = the request's)
    pub anthropic_effort: Option<String>,
    /// sampling values set on the command line (others: the mode default of each request's effort, see
    /// `crate::text::sampling`)
    pub sampling: crate::text::sampling::Overrides,
    /// ignore the request's temperature / top_p / top_k / presence_penalty
    pub force_sampling: bool,
    /// script-switch penalty of chat requests (`--script-penalty`; no request field)
    pub script_penalty: f32,
    /// foreign-script penalty of chat requests (`--foreign-penalty` in the global mode; 0 = off)
    pub foreign_penalty: f32,
    /// repetition guard of chat requests (`--dry-multiplier` etc.; no request field)
    pub repeat: crate::scheduler::backend::Repeat,
    /// thinking budget per effort (`--think-budget`; a request's `thinking.budget_tokens` / `thinking_budget` wins)
    pub think_budgets: crate::text::sampling::ThinkBudgets,
    /// system messages added to chat requests (`crate::text::template::SYSTEM_HINTS` / `GLOBAL_HINTS` by mode; empty:
    /// `--no-system-hint`)
    pub system_hint: &'static [&'static str],
    /// KV capacity of the runner at start (`--max-context`); the current one is `AppState::max_context` (it changes
    /// with `POST /engine/v1/context`). Prompt + max_new must fit.
    pub max_context: usize,
    /// when the request has no max_tokens
    pub default_max_tokens: u32,
    /// usage.input_tokens = whole prompt (true) or the uncached part (false, Anthropic semantics)
    pub usage_full_input: bool,
    pub ping_interval: Duration,
    /// what images a request may carry; None: the model takes no images (they become "[image omitted]")
    pub vision: Option<crate::vision::VisionConfig>,
}

/// What the server runs (for the status endpoint).
#[derive(Debug, Clone, Default)]
pub struct ServerInfo {
    /// metal | fake
    pub engine: String,
    pub model_dir: Option<PathBuf>,
    /// prefix-cache slots
    pub slots: usize,
    /// memory estimate of the engine (bytes; metal only, `crate::run::memory`)
    pub memory_estimate: Option<u64>,
    /// usage statistics files (`crate::run::stats`)
    pub stats_dir: PathBuf,
    /// KV cache format and MTP (the memory estimate of a context size)
    pub kv_cache: micrinf_engine::kv::KvCache,
    pub mtp: bool,
    /// `--skip-checks`: context resizes are not refused for memory either
    pub skip_checks: bool,
    /// the state directory whose server.json this process wrote (its `max_context` follows a resize)
    pub state_dir: Option<PathBuf>,
    /// requests served at once (`--max-concurrency`): the KV pool is sized for them (`memory::pool_tokens`)
    pub max_concurrency: usize,
    /// the language mode (`--mode`, Mac) and the modes the model offers (`micrinf_models::modes_in`); None: the
    /// engine has no choice (Linux)
    pub lang_mode: Option<micrinf_models::LangMode>,
    pub lang_modes: &'static [micrinf_models::LangMode],
    /// the speculative decoding in use: `dflash2`, `mtp` or `off`
    pub speculate: &'static str,
}

pub struct AppState {
    pub cfg: Config,
    /// the current KV capacity (`cfg.max_context` at start; `POST /engine/v1/context` changes it)
    max_context: std::sync::atomic::AtomicUsize,
    pub tok: Arc<Tok>,
    pub tpl: Arc<ChatTemplate>,
    pub engine: Engine,
    pub counter: AtomicU64,
    pub info: ServerInfo,
    pub started: Instant,
    /// running / queued engine-API jobs by id (for /engine/v1/cancel)
    pub jobs: Mutex<HashMap<u64, CancelHandle>>,
    /// notified by /engine/v1/shutdown
    pub shutdown: tokio::sync::Notify,
    /// reasoning of the replies generated, for clients that do not send it back (`crate::text::reasoning`)
    pub reasoning: Mutex<ReasoningCache>,
    /// structured outputs (`crate::text::structured`), built on first use
    grammars: OnceLock<Result<Arc<Grammars>, String>>,
}

impl AppState {
    pub fn new(cfg: Config, tok: Arc<Tok>, tpl: Arc<ChatTemplate>, engine: Engine, info: ServerInfo) -> Self {
        Self {
            max_context: std::sync::atomic::AtomicUsize::new(cfg.max_context),
            cfg,
            tok,
            tpl,
            engine,
            counter: AtomicU64::new(0),
            info,
            started: Instant::now(),
            jobs: Mutex::new(HashMap::new()),
            shutdown: tokio::sync::Notify::new(),
            reasoning: Mutex::new(ReasoningCache::default()),
            grammars: OnceLock::new(),
        }
    }

    /// The current KV capacity in tokens: prompt + max_new must fit.
    pub fn max_context(&self) -> usize {
        self.max_context.load(Ordering::Relaxed)
    }

    pub fn set_max_context(&self, tokens: usize) {
        self.max_context.store(tokens, Ordering::Relaxed);
    }

    /// Remembers the reasoning of a generated reply (text + tool calls), see `crate::text::reasoning`.
    pub fn remember_reasoning<'a>(
        &self,
        text: &str,
        calls: impl IntoIterator<Item = (&'a str, &'a Value)>,
        reasoning: &str,
    ) {
        self.reasoning.lock().unwrap().put(crate::text::reasoning::key(text, calls), reasoning);
    }
}

/// The token mask of the request's structured output (`response_format` / `output_format`), if any. The first call
/// builds the grammar machinery (token trie of the tokenizer, ~0.5 s).
pub async fn structured_mask(
    st: &Arc<AppState>,
    body: &Value,
    in_thinking: bool,
) -> Result<Option<Box<dyn TokenMask>>, String> {
    let Some(schema) = requested_schema(body)? else { return Ok(None) };
    if !st.tpl.dialect().structured_output() {
        return Err("response_format / output_format: this model cannot be held to a JSON schema".into());
    }
    let st = st.clone();
    tokio::task::spawn_blocking(move || {
        let g = st
            .grammars
            .get_or_init(|| Grammars::new(&st.tok).map(Arc::new).map_err(|e| format!("structured outputs: {e:#}")));
        g.clone()?.json_mask(&schema, in_thinking).map(Some)
    })
    .await
    .map_err(|e| e.to_string())?
}

/// Where the server listens, for [`local_only`].
#[derive(Debug, Clone)]
pub struct Bound {
    /// `--host` and the address bound (lowercase, no brackets)
    names: Vec<String>,
    /// bound to every interface (`--host 0.0.0.0` / `::`): any `Host`
    any_host: bool,
}

impl Bound {
    pub fn new(host: &str, addr: SocketAddr) -> Self {
        Self {
            names: vec![host.trim_matches(['[', ']']).to_ascii_lowercase(), addr.ip().to_string()],
            any_host: addr.ip().is_unspecified(),
        }
    }

    /// `host` (lowercase, no port, no brackets) names this machine.
    fn local(&self, host: &str) -> bool {
        matches!(host, "127.0.0.1" | "localhost" | "::1") || self.names.iter().any(|n| n == host)
    }
}

/// `host[:port]` or `[v6][:port]` -> the host, lowercase, without brackets.
fn host_of(authority: &str) -> String {
    let h = match authority.strip_prefix('[') {
        Some(v6) => v6.split(']').next().unwrap_or_default(),
        None => authority.rsplit_once(':').map_or(authority, |(h, _)| h),
    };
    h.to_ascii_lowercase()
}

/// Refuses requests of web pages (403): a `Host` that does not name this machine (DNS rebinding; any `Host` is
/// accepted when bound to every interface), and an `Origin` that is not a page of this machine (any web page could
/// otherwise post to the API: shut the server down, cancel jobs, run generations). The app and the CLI send no
/// `Origin`.
async fn local_only(State(b): State<Arc<Bound>>, req: Request, next: Next) -> Response {
    match refuse(&b, req.headers()) {
        Some(why) => api_error(StatusCode::FORBIDDEN, "permission_error", why),
        None => next.run(req).await,
    }
}

/// Why [`local_only`] refuses a request with these headers.
fn refuse(b: &Bound, h: &HeaderMap) -> Option<&'static str> {
    let get = |k| h.get(k).map(|v| v.to_str().unwrap_or_default());
    if get(header::HOST).is_some_and(|host| !b.any_host && !b.local(&host_of(host))) {
        return Some("Host is not this machine");
    }
    let origin_ok = |o: &str| {
        let site = o.strip_prefix("http://").or_else(|| o.strip_prefix("https://"));
        site.is_some_and(|a| b.local(&host_of(a.split('/').next().unwrap_or_default())))
    };
    if get(header::ORIGIN).is_some_and(|o| !origin_ok(o)) {
        return Some("cross-origin requests are not allowed");
    }
    None
}

pub fn router(state: Arc<AppState>, bound: Bound) -> Router {
    Router::new()
        .route("/", get(hello).head(hello))
        .route("/api/hello", get(hello).head(hello))
        .route("/v1/messages", post(messages))
        .route("/v1/messages/count_tokens", post(count_tokens))
        .route("/v1/chat/completions", post(crate::api::openai::chat_completions))
        .route("/v1/completions", post(crate::api::completions::completions))
        .route("/v1/embeddings", post(crate::api::completions::embeddings))
        .route("/v1/models", get(models))
        .route("/v1/models/{id}", get(model))
        .route("/engine/v1/status", get(crate::api::engine_api::status))
        .route("/engine/v1/generate", post(crate::api::engine_api::generate))
        .route("/engine/v1/cancel", post(crate::api::engine_api::cancel))
        .route("/engine/v1/shutdown", post(crate::api::engine_api::shutdown))
        .route("/engine/v1/context", post(crate::api::engine_api::context))
        .route("/engine/v1/memory", post(crate::api::engine_api::memory_lock))
        .route("/engine/v1/context/plan", get(crate::api::engine_api::context_plan))
        .route("/engine/v1/stats", get(crate::api::engine_api::stats))
        .route("/engine/v1/stats/reset", post(crate::api::engine_api::stats_reset))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(MAX_BODY))
        .layer(middleware::from_fn_with_state(Arc::new(bound), local_only))
        .with_state(state)
}

/// Cancels its job when dropped before `done()`: the client went away (the response stream or future was
/// dropped) or the response ended early (stop sequence).
pub struct JobGuard {
    cancel: Option<CancelHandle>,
}

impl JobGuard {
    pub fn new(cancel: CancelHandle) -> Self {
        Self { cancel: Some(cancel) }
    }
    /// The job ended on its own.
    pub fn done(&mut self) {
        self.cancel = None;
    }
}

impl Drop for JobGuard {
    fn drop(&mut self) {
        if let Some(c) = self.cancel.take() {
            c.cancel();
        }
    }
}

/// Sampling of a request: its temperature / top_p / top_k fields and `presence_penalty` (OpenAI only: the
/// Anthropic API has no such field) over the server's command-line values over `defaults` (the mode defaults of the
/// effort, `crate::text::sampling`); `force_sampling` ignores the request's values.
pub fn sampling_from(
    cfg: &Config,
    v: &Value,
    defaults: crate::text::sampling::Params,
    presence_penalty: Option<f32>,
) -> Sampling {
    let f = |k: &str| if cfg.force_sampling { None } else { v.get(k).and_then(|x| x.as_f64()) };
    let req = crate::text::sampling::Overrides {
        temperature: f("temperature").map(|x| x as f32),
        top_p: f("top_p").map(|x| x as f32),
        top_k: f("top_k").map(|x| x as u32),
        presence_penalty: if cfg.force_sampling { None } else { presence_penalty },
    };
    let p = cfg.sampling.or(&req).resolve_with(defaults);
    let seed = v.get("seed").and_then(|s| s.as_u64());
    Sampling {
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        presence_penalty: p.presence_penalty,
        script_penalty: cfg.script_penalty,
        foreign: Default::default(),
        ban: Default::default(),
        repeat: cfg.repeat,
        seed: if p.temperature > 0.0 { Some(seed.unwrap_or_else(|| rand::random::<u32>() as u64)) } else { None },
    }
}

// ---- errors -------------------------------------------------------------------------------------------------

pub fn error_body(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

pub fn api_error(status: StatusCode, kind: &str, message: impl AsRef<str>) -> Response {
    let mut r = (status, Json(error_body(kind, message.as_ref()))).into_response();
    r.headers_mut().insert("request-id", format!("req_{}", random_id(24)).parse().unwrap());
    r
}

fn bad_request(message: impl AsRef<str>) -> Response {
    api_error(StatusCode::BAD_REQUEST, "invalid_request_error", message)
}

async fn not_found() -> Response {
    api_error(StatusCode::NOT_FOUND, "not_found_error", "Not found")
}

pub fn check_auth(cfg: &Config, headers: &HeaderMap) -> Result<(), Response> {
    let Some(key) = &cfg.api_key else { return Ok(()) };
    let x = headers.get("x-api-key").and_then(|v| v.to_str().ok());
    let bearer = headers.get("authorization").and_then(|v| v.to_str().ok()).and_then(|v| v.strip_prefix("Bearer "));
    if x == Some(key.as_str()) || bearer == Some(key.as_str()) {
        Ok(())
    } else {
        Err(api_error(StatusCode::UNAUTHORIZED, "authentication_error", "invalid x-api-key"))
    }
}

// ---- simple endpoints ---------------------------------------------------------------------------------------

async fn hello() -> &'static str {
    "ok"
}

/// The largest request body: a prompt of 1M tokens is under 10 MB of text, JSON escapes included a few times that; the
/// images of a conversation come with every request, as base64 (4/3 of their size; the app sends up to 64 MiB of them).
const MAX_BODY: usize = 96 << 20;

const CREATED_AT: &str = "2026-12-07T00:00:00Z";

/// One model in both shapes: Anthropic (`type`, `display_name`, `created_at`) and OpenAI (`object`, `created`,
/// `owned_by`). Clients ignore the fields they do not know.
fn model_json(cfg: &Config, id: &str) -> Value {
    json!({"type": "model", "id": id, "display_name": cfg.display_name, "created_at": CREATED_AT,
           "object": "model", "created": 1_796_601_600u64, "owned_by": "local"})
}

async fn models(State(st): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let id = &st.cfg.model_id;
    Json(json!({"object": "list", "data": [model_json(&st.cfg, id)], "has_more": false, "first_id": id, "last_id": id}))
        .into_response()
}

async fn model(State(st): State<Arc<AppState>>, headers: HeaderMap, Path(id): Path<String>) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    // any model id is served by the one local model
    Json(model_json(&st.cfg, &id)).into_response()
}

// ---- prompt preparation -------------------------------------------------------------------------------------

pub struct Prepared {
    pub mapped: Mapped,
    /// the prompt's token ids; an image's pads are its image keys (`crate::vision::prompt`)
    pub ids: Vec<u32>,
    /// the images of the prompt, in order
    pub images: Vec<Arc<crate::vision::PromptImage>>,
    /// the prompt ends inside an open <think>
    pub in_thinking: bool,
}

impl Prepared {
    /// The foreign-script penalty of the request (`crate::text::sampling::foreign_of`).
    pub fn foreign(&self, cfg: &Config) -> micrinf_engine_common::script::Foreign {
        crate::text::sampling::foreign_of(cfg.foreign_penalty, &self.mapped.messages, !self.images.is_empty())
    }
}

/// The priority of a request: the `x-micrinf-priority` header, else `guess` (from the endpoint and the request).
pub fn request_priority(headers: &HeaderMap, guess: Priority) -> Priority {
    headers
        .get(crate::scheduler::PRIORITY_HEADER)
        .and_then(|h| h.to_str().ok())
        .and_then(Priority::parse)
        .unwrap_or(guess)
}

/// The client of a request, from its User-Agent: `app` (the Mac app), `claude-code`, `zed`. It names the job
/// (`/engine/v1/status` `sequences[].label`, log lines), so clients can tell whose request is running.
pub fn client_name(headers: &HeaderMap) -> Option<&'static str> {
    let ua = headers.get(header::USER_AGENT)?.to_str().ok()?.to_ascii_lowercase();
    if ua.starts_with("micrinf-app") {
        Some("app")
    } else if ua.starts_with("claude-cli") || ua.starts_with("claude-code") {
        Some("claude-code")
    } else if ua.starts_with("zed") {
        Some("zed")
    } else {
        None
    }
}

/// Request header that pins the reasoning effort of one request (`x-micrinf-effort: low`), e.g. sent by Claude Code
/// through `ANTHROPIC_CUSTOM_HEADERS`.
pub const EFFORT_HEADER: &str = "x-micrinf-effort";

/// The efforts (thinking budget, `crate::text::sampling::ThinkBudgets`), most first; `off` = no thinking, `max` = xhigh
/// without a thinking budget (the template's effort is xhigh: `crate::text::template::ChatTemplate::render`).
pub const EFFORTS: [&str; 6] = ["max", "xhigh", "high", "medium", "low", "off"];

/// An effort name of the API (`off`/`none`/`disabled`, `low`, `medium`, `high`, `xhigh`, `max`) -> effort.
pub fn parse_effort(s: &str) -> Option<&'static str> {
    match s.trim().to_ascii_lowercase().as_str() {
        "off" | "none" | "disabled" => Some("off"),
        e => EFFORTS.into_iter().find(|&k| k == e),
    }
}

/// The effort that replaces the request's: `--force-effort`, else the `x-micrinf-effort` header, else (Anthropic
/// endpoint only) `--anthropic-effort`. The effort is the first line of the prompt, so a client that switches it
/// between turns loses the whole prefix cache; pinning it keeps the cache.
pub fn effort_override(cfg: &Config, headers: &HeaderMap, anthropic: bool) -> Result<Option<String>, String> {
    if let Some(e) = &cfg.force_effort {
        return Ok(Some(e.clone()));
    }
    if let Some(h) = headers.get(EFFORT_HEADER) {
        let v = h.to_str().unwrap_or("");
        return match parse_effort(v) {
            Some(e) => Ok(Some(e.to_string())),
            None => Err(format!("{EFFORT_HEADER}: expected off, low, medium, high, xhigh or max, got {v:?}")),
        };
    }
    Ok(if anthropic { cfg.anthropic_effort.clone() } else { None })
}

/// Applies an effort override (see `effort_override`); the request's own effort is kept in `requested_effort` (also
/// when it is the same: the pinned effort's thinking budget applies either way, `think_of`).
pub fn pin_effort(mapped: &mut Mapped, effort: Option<String>) {
    if let Some(e) = effort {
        mapped.requested_effort = Some(std::mem::replace(&mut mapped.effort, e));
    }
}

/// `effort` for the request log line: "low", "low (pinned)" or "low (pinned; request: high)".
pub fn effort_label(m: &Mapped) -> String {
    match &m.requested_effort {
        Some(r) if *r == m.effort => format!("{} (pinned)", m.effort),
        Some(r) => format!("{} (pinned; request: {r})", m.effort),
        None => m.effort.clone(),
    }
}

// Honor the existing repetition opt-out (including benchmark runs).
fn recovery_enabled(st: &AppState, key: &str) -> bool {
    st.cfg.repeat.on() && std::env::var(key).as_deref() != Ok("0")
}

/// Answer recovery is restricted to plain conversation.
pub(crate) fn answer_guard(
    st: &AppState,
    p: &Prepared,
    masked: bool,
    stops: bool,
) -> Option<Box<crate::text::answer_guard::AnswerGuard>> {
    if masked || stops || !p.mapped.tools.is_empty() || !recovery_enabled(st, "MICRINF_ANSWER_GUARD") {
        return None;
    }
    let user = p.mapped.messages.iter().rev().find(|m| m["role"] == "user")?["content"].as_str()?.to_lowercase();
    if [
        "repeat",
        "verbatim",
        " times",
        "twice",
        "thrice",
        "duplicate",
        "transcribe",
        "exactly",
        "copy",
        "code",
        "json",
        "markdown",
        "poem",
        "lyrics",
        "table",
        "반복",
        "그대로",
        "번 써",
        "번씩",
        "번 적",
        "회 작성",
        "여러 번",
        "코드",
        "복사",
        "출력",
        "가사",
        "표로",
        "`",
    ]
    .iter()
    .any(|x| user.contains(x))
    {
        return None;
    }
    st.tpl.dialect().answer_guard(st.tok.clone(), p.in_thinking)
}

/// The thinking budget of a chat request ([`ThinkBudget`]): the request's (`thinking.budget_tokens`,
/// `thinking_budget`), else its effort's (`--think-budget`), within max_new (`crate::text::sampling::think_budget`). An
/// effort the server pinned in place of the request's (`pin_effort`) brings its own budget: the request's thinking
/// settings are replaced as a whole. None: unlimited, no reasoning, or structured outputs (`masked`).
pub fn think_of(
    st: &AppState,
    v: &Value,
    p: &Prepared,
    max_new: u32,
    masked: bool,
) -> Result<Option<ThinkBudget>, String> {
    let requested = crate::text::sampling::requested_think_budget(v)?.filter(|_| p.mapped.requested_effort.is_none());
    if !p.in_thinking || masked {
        return Ok(None);
    }
    let effort = st.tpl.dialect().effort(&p.mapped.effort);
    let b = crate::text::sampling::think_budget(st.cfg.think_budgets.of(effort), requested, max_new);
    let mut think = b.and_then(|b| st.tpl.dialect().think_budget(&st.tok, b, effort));
    if let Some(t) = &mut think {
        // A reasoning prefill already supplied the header.
        if p.mapped.prefill.is_some() {
            t.recipient = None;
        }
        if recovery_enabled(st, "MICRINF_THINK_HINT")
            && v.get("tools").is_none_or(|x| x.as_array().is_some_and(Vec::is_empty))
        {
            t.hint = st.tpl.dialect().think_hint(st.tok.clone());
        }
    }
    Ok(think)
}

/// ` think_budget=N` for a request log line (empty: unlimited).
pub fn think_label(t: &Option<ThinkBudget>) -> String {
    t.as_ref().map(|t| format!(" think_budget={}", t.budget)).unwrap_or_default()
}

/// The tokens a reply may have: `max_tokens` within what the context leaves after the prompt. A conversation with
/// images stays in the KV pool (it cannot go to the SSD tier), so there the pool, not the (larger) context, is the
/// limit, and a prompt that does not fit it is refused with a clear text.
pub fn clamp_new(st: &AppState, n_prompt: usize, has_images: bool, max_tokens: u64) -> Result<u32, String> {
    let limit = st.max_context();
    if !has_images {
        return Ok(max_tokens.min((limit - n_prompt) as u64) as u32);
    }
    let pool = st.engine.status().kv_pool.filter(|p| p.0 > 0).map_or(limit, |p| p.0.min(limit));
    crate::vision::prompt::pool_clamp(n_prompt, pool, max_tokens)
}

/// Template inputs (reasoning re-inserted, `crate::text::reasoning`) -> rendered prompt -> token ids.
pub fn prepare(st: &AppState, mut mapped: Mapped) -> Result<Prepared, String> {
    crate::text::template::add_system_hint(&mut mapped.messages, st.cfg.system_hint);
    let n = st.reasoning.lock().unwrap().fill(&mut mapped.messages);
    if n > 0 {
        tracing::debug!("re-inserted the reasoning of {n} assistant message(s)");
    }
    let mut p = render_mapped(&st.tpl, &st.tok, mapped)?;
    if !p.mapped.images.is_empty() {
        let files = std::mem::take(&mut p.mapped.images);
        (p.ids, p.images) = crate::vision::prompt::attach_to(st.cfg.vision.as_ref(), st.tpl.dialect(), files, &p.ids)?;
    }
    Ok(p)
}

/// Template inputs -> rendered prompt -> token ids.
pub fn render_mapped(tpl: &ChatTemplate, tok: &Tok, mapped: Mapped) -> Result<Prepared, String> {
    if !mapped.skipped_tools.is_empty() {
        tracing::debug!("skipping tools without input_schema: {}", mapped.skipped_tools.join(", "));
    }
    let tools = Value::Array(mapped.tools.clone());
    let mut prompt = tpl
        .render(&Value::Array(mapped.messages.clone()), Some(&tools), Some(&mapped.effort), true)
        .map_err(|e| format!("{e:#}"))?;
    let dialect = tpl.dialect();
    let mut in_thinking = dialect.thinks(&mapped.effort);
    if let Some((reasoning, text)) = &mapped.prefill {
        // Anthropic prefill: the model continues the given assistant text
        in_thinking = dialect.prefill(&mut prompt, in_thinking, reasoning, text);
    }
    let ids = tok.encode(&prompt).map_err(|e| format!("{e:#}"))?;
    Ok(Prepared { mapped, ids, images: Vec::new(), in_thinking })
}

pub async fn parse_and_prepare(
    st: &Arc<AppState>,
    headers: &HeaderMap,
    body: &Bytes,
) -> Result<(Value, Prepared), Response> {
    let v: Value = serde_json::from_slice(body).map_err(|e| bad_request(format!("invalid JSON body: {e}")))?;
    if !v.is_object() {
        return Err(bad_request("request body must be a JSON object"));
    }
    let pinned = effort_override(&st.cfg, headers, true).map_err(bad_request)?;
    let st2 = st.clone();
    let v2 = v.clone();
    let prepared = tokio::task::spawn_blocking(move || {
        let mut m = map_request_vision(&v2, &st2.cfg.default_effort, st2.cfg.vision.as_ref()).map_err(|e| e.0)?;
        pin_effort(&mut m, pinned);
        prepare(&st2, m)
    })
    .await
    .map_err(|e| api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", e.to_string()))?
    .map_err(bad_request)?;
    Ok((v, prepared))
}

async fn count_tokens(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    match parse_and_prepare(&st, &headers, &body).await {
        Ok((_, p)) => Json(json!({"input_tokens": p.ids.len()})).into_response(),
        Err(r) => r,
    }
}

// ---- /v1/messages -------------------------------------------------------------------------------------------

/// Converts worker events into Anthropic events and the final message.
struct Responder {
    st: Arc<AppState>,
    tok: Arc<Tok>,
    decoder: IncrementalDecoder,
    parser: Box<dyn ReplyParser>,
    blocks: BlockBuilder,
    msg_id: String,
    model: String,
    n_prompt: usize,
    reused: usize,
    n_gen: usize,
    usage_full_input: bool,
    stop_sequence: Option<String>,
    finished: bool,
    /// the server's speed figures, once the generation ended (`usage.micrinf`)
    timing: Option<crate::scheduler::timing::Timing>,
}

impl Responder {
    fn usage(&self) -> Value {
        let input = if self.usage_full_input { self.n_prompt } else { self.n_prompt - self.reused };
        let mut u = json!({"input_tokens": input, "cache_creation_input_tokens": 0,
               "cache_read_input_tokens": self.reused, "output_tokens": self.n_gen});
        if let Some(t) = &self.timing {
            u["micrinf"] = json!(t.clone().reasoned(self.parser.reasoned() || self.blocks.reasoned()));
        }
        u
    }

    fn message_start(&self) -> SseEvent {
        let mut usage = self.usage();
        usage["output_tokens"] = json!(1);
        SseEvent::new(
            "message_start",
            json!({"type": "message_start", "message": {
                "id": self.msg_id, "type": "message", "role": "assistant", "model": self.model,
                "content": [], "stop_reason": null, "stop_sequence": null, "usage": usage}}),
        )
    }

    fn on_parse_events(&mut self, evs: Vec<ParseEvent>, out: &mut Vec<SseEvent>) {
        for e in evs {
            match &e {
                ParseEvent::StopSequence(s) => self.stop_sequence = Some(s.clone()),
                ParseEvent::IncompleteToolCall(raw) => {
                    tracing::warn!("{}: dropping incomplete tool call ({} chars)", self.msg_id, raw.len())
                }
                _ => {}
            }
            out.extend(self.blocks.on(&e));
        }
    }

    /// Returns the events to send; sets `finished` when a stop sequence ended the message early.
    fn on_token(&mut self, id: u32) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.n_gen += 1;
        if self.st.tpl.dialect().is_eos(id) {
            return out;
        }
        let text = self.decoder.push(&self.tok, id);
        if !text.is_empty() {
            let evs = self.parser.push(&text);
            self.on_parse_events(evs, &mut out);
        }
        if self.parser.is_done() {
            out.extend(self.finish(None));
        }
        out
    }

    fn stop_reason(&self, end: Option<&End>) -> &'static str {
        if self.stop_sequence.is_some() {
            "stop_sequence"
        } else if self.blocks.tool_calls > 0 {
            "tool_use"
        } else if matches!(end, Some(e) if e.reason == EndReason::Length) {
            "max_tokens"
        } else {
            "end_turn"
        }
    }

    fn finish(&mut self, end: Option<&End>) -> Vec<SseEvent> {
        let mut out = Vec::new();
        if self.finished {
            return out;
        }
        self.timing = end.and_then(|e| e.timing.clone());
        if !self.parser.is_done() {
            let tail = self.decoder.flush(&self.tok);
            let mut evs = self.parser.push(&tail);
            evs.extend(self.parser.finish());
            self.on_parse_events(evs, &mut out);
        }
        out.extend(self.blocks.finish());
        self.finished = true;
        let (mut text, mut thinking, mut calls) = (String::new(), String::new(), vec![]);
        for b in &self.blocks.content {
            match b["type"].as_str() {
                Some("thinking") => thinking.push_str(b["thinking"].as_str().unwrap_or("")),
                Some("text") => text.push_str(&format!(" {}", b["text"].as_str().unwrap_or(""))),
                Some("tool_use") => calls.push((b["name"].as_str().unwrap_or(""), &b["input"])),
                _ => {}
            }
        }
        self.st.remember_reasoning(&text, calls, &thinking);
        out.push(SseEvent::new(
            "message_delta",
            json!({"type": "message_delta",
                   "delta": {"stop_reason": self.stop_reason(end), "stop_sequence": self.stop_sequence},
                   "usage": self.usage()}),
        ));
        out.push(SseEvent::new("message_stop", json!({"type": "message_stop"})));
        out
    }

    fn message(&self, end: Option<&End>) -> Value {
        json!({"id": self.msg_id, "type": "message", "role": "assistant", "model": self.model,
               "content": self.blocks.content, "stop_reason": self.stop_reason(end),
               "stop_sequence": self.stop_sequence, "usage": self.usage()})
    }
}

fn to_event(e: &SseEvent) -> Event {
    Event::default().event(e.event).data(e.data.to_string())
}

fn ping() -> SseEvent {
    SseEvent::new("ping", json!({"type": "ping"}))
}

fn error_event(kind: &str, message: &str) -> SseEvent {
    SseEvent::new("error", error_body(kind, message))
}

async fn messages(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let req_id = st.counter.fetch_add(1, Ordering::Relaxed) + 1;
    let (v, prepared) = match parse_and_prepare(&st, &headers, &body).await {
        Ok(x) => x,
        Err(r) => return r,
    };
    let cfg = &st.cfg;
    let max_context = st.max_context();
    let n_prompt = prepared.ids.len();
    if n_prompt >= max_context {
        return bad_request(format!("prompt is too long: {n_prompt} tokens > {} maximum", max_context - 1));
    }
    let max_tokens = v.get("max_tokens").and_then(|m| m.as_u64()).unwrap_or(cfg.default_max_tokens as u64);
    if max_tokens == 0 {
        return bad_request("max_tokens: must be at least 1");
    }
    let max_new = match clamp_new(&st, n_prompt, !prepared.images.is_empty(), max_tokens) {
        Ok(n) => n,
        Err(e) => return bad_request(e),
    };
    let sampling = Sampling {
        ban: st.tpl.dialect().chat_ban(&st.tok, !prepared.mapped.tools.is_empty(), prepared.in_thinking),
        foreign: prepared.foreign(cfg),
        ..sampling_from(cfg, &v, st.tpl.dialect().sampling_defaults(&prepared.mapped.effort), None)
    };
    let mask = match structured_mask(&st, &v, prepared.in_thinking).await {
        Ok(m) => m,
        Err(e) => return bad_request(e),
    };
    let think = match think_of(&st, &v, &prepared, max_new, mask.is_some()) {
        Ok(t) => t,
        Err(e) => return bad_request(e),
    };
    let stop_sequences: Vec<String> = v
        .get("stop_sequences")
        .and_then(|s| s.as_array())
        .map(|a| a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default();
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let class = headers.get("x-claude-code-request-class").and_then(|h| h.to_str().ok());
    let label = match (client_name(&headers), class) {
        (Some(c), Some(k)) => format!("{c}/{k}"),
        (Some(c), None) => c.to_string(),
        (None, Some(k)) => k.to_string(),
        (None, None) => "-".into(),
    };
    tracing::info!(
        "req#{req_id} [{label}] model={} stream={stream} msgs={} tools={} effort={} prompt={n_prompt} max_new={max_new} temp={}{}",
        v.get("model").and_then(|m| m.as_str()).unwrap_or("?"),
        prepared.mapped.messages.len(),
        prepared.mapped.tools.len(),
        effort_label(&prepared.mapped),
        sampling.temperature,
        think_label(&think),
    );

    let (tx, rx) = mpsc::unbounded_channel();
    // Claude Code's main conversation carries its tools; its titles, summaries and quota checks do not; other
    // Anthropic-API clients without tools are interactive chats
    let guess = match (prepared.mapped.tools.is_empty(), label != "-") {
        (false, _) => Priority::Main,
        (true, true) => Priority::Side,
        (true, false) => Priority::Interactive,
    };
    let priority = request_priority(&headers, guess);
    let answer = answer_guard(&st, &prepared, mask.is_some(), !stop_sequences.is_empty());
    let job = Job {
        req_id,
        priority,
        label,
        ids: prepared.ids,
        images: prepared.images,
        max_new,
        sampling,
        mask,
        think,
        reasoning_end: st.tpl.dialect().reasoning_end(&st.tok, prepared.in_thinking),
        mark: None,
        events: tx,
        enqueued: Instant::now(),
    };
    let guard = match st.engine.submit_chat(job, answer) {
        Ok(c) => JobGuard::new(c),
        Err(e) => return api_error(StatusCode::SERVICE_UNAVAILABLE, "overloaded_error", e),
    };
    let responder = Responder {
        st: st.clone(),
        tok: st.tok.clone(),
        decoder: IncrementalDecoder::new(),
        parser: st.tpl.dialect().parser(
            prepared.in_thinking,
            prepared.mapped.prefill.is_some(),
            stop_sequences,
            prepared.mapped.tool_schemas,
        ),
        blocks: BlockBuilder::new(st.tpl.dialect().signature()),
        msg_id: format!("msg_{}", random_id(24)),
        model: v.get("model").and_then(|m| m.as_str()).unwrap_or(&cfg.model_id).to_string(),
        n_prompt,
        reused: 0,
        n_gen: 0,
        usage_full_input: cfg.usage_full_input,
        stop_sequence: None,
        finished: false,
        timing: None,
    };
    if stream {
        stream_response(responder, rx, cfg.ping_interval, guard)
    } else {
        collect_response(responder, rx, guard).await
    }
}

fn stream_response(
    mut r: Responder,
    mut rx: mpsc::UnboundedReceiver<WorkerEvent>,
    ping_every: Duration,
    mut guard: JobGuard,
) -> Response {
    let s = async_stream::stream! {
        loop {
            let ev = match tokio::time::timeout(ping_every, rx.recv()).await {
                Err(_) => {
                    // nothing for a while (queued, or prefilling a long prompt): keep the connection busy
                    yield Ok::<Event, Infallible>(to_event(&ping()));
                    continue;
                }
                Ok(None) => {
                    if !r.finished {
                        yield Ok(to_event(&error_event("api_error", "model worker stopped")));
                    }
                    break;
                }
                Ok(Some(ev)) => ev,
            };
            let out: Vec<SseEvent> = match ev {
                WorkerEvent::Started { reused, .. } => {
                    r.reused = reused;
                    vec![r.message_start(), ping()]
                }
                WorkerEvent::Progress(..) => vec![],
                WorkerEvent::Token(id) => r.on_token(id),
                WorkerEvent::End(end) => {
                    guard.done();
                    r.finish(Some(&end))
                }
                WorkerEvent::Error(msg) => {
                    guard.done();
                    yield Ok(to_event(&error_event("api_error", &msg)));
                    break;
                }
            };
            for e in &out {
                yield Ok(to_event(e));
            }
            if r.finished {
                // end, or a stop sequence (then dropping the guard cancels the rest of the generation)
                break;
            }
        }
    };
    let mut resp = Sse::new(s).into_response();
    let h = resp.headers_mut();
    h.insert("cache-control", "no-cache".parse().unwrap());
    h.insert("x-accel-buffering", "no".parse().unwrap());
    h.insert("request-id", format!("req_{}", random_id(24)).parse().unwrap());
    resp
}

async fn collect_response(
    mut r: Responder,
    mut rx: mpsc::UnboundedReceiver<WorkerEvent>,
    mut guard: JobGuard,
) -> Response {
    let mut last_end: Option<End> = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Started { reused, .. } => r.reused = reused,
            WorkerEvent::Progress(..) => {}
            WorkerEvent::Token(id) => {
                r.on_token(id);
            }
            WorkerEvent::End(end) => {
                guard.done();
                r.finish(Some(&end));
                last_end = Some(end);
                break;
            }
            WorkerEvent::Error(msg) => {
                guard.done();
                return api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", msg);
            }
        }
        if r.finished {
            break;
        }
    }
    if !r.finished {
        return api_error(StatusCode::INTERNAL_SERVER_ERROR, "api_error", "model worker stopped");
    }
    Json(r.message(last_end.as_ref())).into_response()
}

#[cfg(test)]
mod client_tests {
    use axum::http::{header, HeaderMap, HeaderValue};

    #[test]
    fn client_from_user_agent() {
        let name = |ua: &str| {
            let mut h = HeaderMap::new();
            h.insert(header::USER_AGENT, HeaderValue::from_str(ua).unwrap());
            super::client_name(&h)
        };
        assert_eq!(name("micrinf-app"), Some("app"));
        assert_eq!(name("claude-cli/2.1.3 (external, cli)"), Some("claude-code"));
        assert_eq!(name("Zed/0.190.5 (macos; aarch64)"), Some("zed"));
        assert_eq!(name("OpenAI/Python 1.40.0"), None);
        assert_eq!(super::client_name(&HeaderMap::new()), None);
    }
}
