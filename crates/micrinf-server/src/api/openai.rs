//! OpenAI-compatible `POST /v1/chat/completions` (streaming `chat.completion.chunk` SSE and non-streaming).
//!
//! Same pipeline as the Anthropic endpoint: request -> template (`mapping::map_openai`) -> tokens -> engine
//! worker (shared prefix cache, one generation at a time) -> streaming output parser. Thinking is returned as
//! `reasoning_content` (deltas and the final message); `<tool_call>` blocks become `tool_calls` (each call is sent
//! whole in one delta, with `arguments` as a JSON string). `finish_reason`: `tool_calls`, `length`, else `stop`.
//! Usage: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens` (reused
//! prefix); in streams only with `stream_options.include_usage` (a last chunk with empty `choices`).
//! `response_format` (json_object / json_schema) constrains the answer (`crate::text::structured`).
//! A stream's `x-micrinf-job` header is its job number: `POST /engine/v1/cancel` with it ends the reply with all
//! the text generated so far (closing the connection instead loses the tokens in flight, which live holds).
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};
use tokio::sync::mpsc;

use crate::api::engine_api::Registered;
use crate::api::mapping::map_openai_vision;
use crate::api::server::{check_auth, prepare, sampling_from, structured_mask, AppState, JobGuard, Prepared};
use crate::scheduler::backend::{End, EndReason};
use crate::scheduler::{Job, Priority, WorkerEvent};
use crate::text::dialect::ReplyParser;
use crate::text::parser::{random_id, ParseEvent};
use crate::text::tokenizer::{IncrementalDecoder, Tok};

fn oa_error(status: StatusCode, kind: &str, message: impl AsRef<str>) -> Response {
    (status, Json(json!({"error": {"message": message.as_ref(), "type": kind, "param": null, "code": null}})))
        .into_response()
}

/// Builds chunks / the final message from worker events.
struct Oa {
    st: Arc<AppState>,
    tok: Arc<Tok>,
    decoder: IncrementalDecoder,
    parser: Box<dyn ReplyParser>,
    id: String,
    model: String,
    created: u64,
    n_prompt: usize,
    reused: usize,
    n_gen: usize,
    content: String,
    reasoning: String,
    tool_calls: Vec<Value>,
    /// the last output was a tool call: the next text segment starts with a blank line
    after_tool: bool,
    stopped: bool,
    finished: bool,
    /// the server's speed figures, once the generation ended (`usage.micrinf`)
    timing: Option<crate::scheduler::timing::Timing>,
}

impl Oa {
    fn chunk(&self, delta: Value, finish: Option<&str>) -> Value {
        json!({"id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model,
               "system_fingerprint": null,
               "choices": [{"index": 0, "delta": delta, "logprobs": null, "finish_reason": finish}]})
    }

    fn usage(&self) -> Value {
        let mut u = json!({"prompt_tokens": self.n_prompt, "completion_tokens": self.n_gen,
               "total_tokens": self.n_prompt + self.n_gen, "prompt_tokens_details": {"cached_tokens": self.reused}});
        if let Some(t) = &self.timing {
            u["micrinf"] = json!(t.clone().reasoned(self.parser.reasoned() || !self.reasoning.is_empty()));
        }
        u
    }

    fn on_parse(&mut self, evs: Vec<ParseEvent>, out: &mut Vec<Value>) {
        for e in evs {
            match e {
                ParseEvent::Thinking(t) => {
                    self.reasoning.push_str(&t);
                    out.push(self.chunk(json!({"reasoning_content": t}), None));
                }
                ParseEvent::Text(mut t) => {
                    if self.after_tool && !self.content.is_empty() {
                        t.insert_str(0, "\n\n");
                    }
                    self.after_tool = false;
                    self.content.push_str(&t);
                    out.push(self.chunk(json!({"content": t}), None));
                }
                ParseEvent::ToolCall { name, input } => {
                    let call = json!({"id": format!("call_{}", random_id(24)), "type": "function",
                                      "function": {"name": name, "arguments": input.to_string()}});
                    let mut d = call.clone();
                    d["index"] = json!(self.tool_calls.len());
                    self.tool_calls.push(call);
                    self.after_tool = true;
                    out.push(self.chunk(json!({"tool_calls": [d]}), None));
                }
                ParseEvent::StopSequence(_) => self.stopped = true,
                ParseEvent::IncompleteToolCall(raw) => {
                    tracing::warn!("{}: dropping incomplete tool call ({} chars)", self.id, raw.len())
                }
            }
        }
    }

    fn on_token(&mut self, id: u32, out: &mut Vec<Value>) {
        if self.finished {
            return;
        }
        self.n_gen += 1;
        if self.st.tpl.dialect().is_eos(id) {
            return;
        }
        let text = self.decoder.push(&self.tok, id);
        if !text.is_empty() {
            let evs = self.parser.push(&text);
            self.on_parse(evs, out);
        }
    }

    fn finish_reason(&self, end: Option<&End>) -> &'static str {
        if !self.tool_calls.is_empty() && !self.stopped {
            "tool_calls"
        } else if !self.stopped && matches!(end, Some(e) if e.reason == EndReason::Length) {
            "length"
        } else {
            "stop"
        }
    }

    /// Flush the parser; returns the remaining chunks and the final (finish_reason) chunk.
    fn finish(&mut self, end: Option<&End>, out: &mut Vec<Value>) {
        if self.finished {
            return;
        }
        self.timing = end.and_then(|e| e.timing.clone());
        if !self.parser.is_done() {
            let tail = self.decoder.flush(&self.tok);
            let mut evs = self.parser.push(&tail);
            evs.extend(self.parser.finish());
            self.on_parse(evs, out);
        }
        self.finished = true;
        let args: Vec<Value> = self.tool_calls.iter().map(|c| c["function"]["arguments"].clone()).collect();
        let calls = self.tool_calls.iter().zip(&args).map(|(c, a)| (c["function"]["name"].as_str().unwrap_or(""), a));
        self.st.remember_reasoning(&self.content, calls, &self.reasoning);
        out.push(self.chunk(json!({}), Some(self.finish_reason(end))));
    }

    fn message(&self, end: Option<&End>) -> Value {
        let mut msg = json!({"role": "assistant",
                             "content": if self.content.is_empty() && !self.tool_calls.is_empty() { Value::Null } else { json!(self.content) }});
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.reasoning);
        }
        if !self.tool_calls.is_empty() {
            msg["tool_calls"] = json!(self.tool_calls);
        }
        json!({"id": self.id, "object": "chat.completion", "created": self.created, "model": self.model,
               "system_fingerprint": null,
               "choices": [{"index": 0, "message": msg, "logprobs": null, "finish_reason": self.finish_reason(end)}],
               "usage": self.usage()})
    }
}

pub async fn chat_completions(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let req_id = st.counter.fetch_add(1, Ordering::Relaxed) + 1;
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v @ Value::Object(_)) => v,
        Ok(_) => {
            return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", "request body must be a JSON object")
        }
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", format!("invalid JSON body: {e}")),
    };
    if v.get("n").and_then(|n| n.as_u64()).unwrap_or(1) != 1 {
        return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", "n: only 1 is supported");
    }
    let pinned = match crate::api::server::effort_override(&st.cfg, &headers, false) {
        Ok(p) => p,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let (st2, v2) = (st.clone(), v.clone());
    let prepared: Result<Prepared, String> = tokio::task::spawn_blocking(move || {
        let mut mapped = map_openai_vision(&v2, &st2.cfg.default_effort, st2.cfg.vision.as_ref()).map_err(|e| e.0)?;
        crate::api::server::pin_effort(&mut mapped, pinned);
        prepare(&st2, mapped)
    })
    .await
    .unwrap_or_else(|e| Err(e.to_string()));
    let prepared = match prepared {
        Ok(p) => p,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let cfg = &st.cfg;
    let max_context = st.max_context();
    let n_prompt = prepared.ids.len();
    if n_prompt >= max_context {
        return oa_error(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!(
                "This model's maximum context length is {} tokens. However, your messages resulted in {n_prompt} tokens.",
                max_context - 1
            ),
        );
    }
    // (a field sent as null counts as absent: {"max_completion_tokens": null, "max_tokens": 512} is 512)
    let max_tokens = v
        .get("max_completion_tokens")
        .and_then(|m| m.as_u64())
        .or_else(|| v.get("max_tokens").and_then(|m| m.as_u64()))
        .unwrap_or(cfg.default_max_tokens as u64);
    if max_tokens == 0 {
        return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", "max_tokens: must be at least 1");
    }
    let max_new = match crate::api::server::clamp_new(&st, n_prompt, !prepared.images.is_empty(), max_tokens) {
        Ok(n) => n,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let (presence, ignored) = match crate::text::sampling::openai_penalties(&v) {
        Ok(x) => x,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    for note in ignored {
        tracing::warn!("req#{req_id} [openai] {note}");
    }
    let sampling = crate::scheduler::backend::Sampling {
        ban: st.tpl.dialect().chat_ban(&st.tok, !prepared.mapped.tools.is_empty(), prepared.in_thinking),
        foreign: prepared.foreign(cfg),
        ..sampling_from(cfg, &v, st.tpl.dialect().sampling_defaults(&prepared.mapped.effort), presence)
    };
    let mask = match structured_mask(&st, &v, prepared.in_thinking).await {
        Ok(m) => m,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let think = match crate::api::server::think_of(&st, &v, &prepared, max_new, mask.is_some()) {
        Ok(t) => t,
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, "invalid_request_error", e),
    };
    let stop: Vec<String> = match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let include_usage =
        v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|u| u.as_bool()).unwrap_or(false);
    tracing::info!(
        "req#{req_id} [openai] model={} stream={stream} msgs={} tools={} effort={} prompt={n_prompt} max_new={max_new} temp={}{}",
        v.get("model").and_then(|m| m.as_str()).unwrap_or("?"),
        prepared.mapped.messages.len(),
        prepared.mapped.tools.len(),
        crate::api::server::effort_label(&prepared.mapped),
        sampling.temperature,
        crate::api::server::think_label(&think),
    );
    let mark =
        crate::api::cache_mark::find(&v).and_then(|m| crate::api::cache_mark::locate(&st.tpl, &st.tok, &prepared, &m));
    if let Some(p) = mark {
        tracing::info!("req#{req_id} [openai] cache_control mark at token {p}");
    }
    let (tx, rx) = mpsc::unbounded_channel();
    // the app's chat (and other chat clients) are interactive; agents send tools
    let guess = if prepared.mapped.tools.is_empty() { Priority::Interactive } else { Priority::Main };
    let answer = crate::api::server::answer_guard(&st, &prepared, mask.is_some(), !stop.is_empty());
    let job = Job {
        req_id,
        priority: crate::api::server::request_priority(&headers, guess),
        label: crate::api::server::client_name(&headers).unwrap_or("openai").into(),
        ids: prepared.ids,
        images: prepared.images,
        max_new,
        sampling,
        mask,
        think,
        reasoning_end: st.tpl.dialect().reasoning_end(&st.tok, prepared.in_thinking),
        mark,
        events: tx,
        enqueued: Instant::now(),
    };
    let cancel = match st.engine.submit_chat(job, answer) {
        Ok(c) => c,
        Err(e) => return oa_error(StatusCode::SERVICE_UNAVAILABLE, "server_error", e),
    };
    let guard = JobGuard::new(cancel.clone());
    let oa = Oa {
        st: st.clone(),
        tok: st.tok.clone(),
        decoder: IncrementalDecoder::new(),
        parser: st.tpl.dialect().parser(
            prepared.in_thinking,
            prepared.mapped.prefill.is_some(),
            stop,
            prepared.mapped.tool_schemas,
        ),
        id: format!("chatcmpl-{}", random_id(24)),
        model: v.get("model").and_then(|m| m.as_str()).unwrap_or(&cfg.model_id).to_string(),
        created: std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        n_prompt,
        reused: 0,
        n_gen: 0,
        content: String::new(),
        reasoning: String::new(),
        tool_calls: vec![],
        after_tool: false,
        stopped: false,
        finished: false,
        timing: None,
    };
    if stream {
        let registered = Registered::new(&st, req_id, cancel);
        stream_response(oa, rx, cfg.ping_interval, guard, registered, include_usage)
    } else {
        collect_response(oa, rx, guard).await
    }
}

fn data(v: &Value) -> Event {
    Event::default().data(v.to_string())
}

fn stream_response(
    mut oa: Oa,
    mut rx: mpsc::UnboundedReceiver<WorkerEvent>,
    ping_every: Duration,
    mut guard: JobGuard,
    registered: Registered,
    include_usage: bool,
) -> Response {
    let job = registered.1;
    let s = async_stream::stream! {
        let _registered = registered;
        yield Ok::<Event, Infallible>(data(&oa.chunk(json!({"role": "assistant", "content": ""}), None)));
        loop {
            let ev = match tokio::time::timeout(ping_every, rx.recv()).await {
                Err(_) => {
                    yield Ok(Event::default().comment("keep-alive"));
                    continue;
                }
                Ok(None) => {
                    if !oa.finished {
                        yield Ok(data(&json!({"error": {"message": "model worker stopped", "type": "server_error"}})));
                        yield Ok(Event::default().data("[DONE]"));
                    }
                    break;
                }
                Ok(Some(ev)) => ev,
            };
            let mut out = vec![];
            match ev {
                WorkerEvent::Started { reused, .. } => oa.reused = reused,
                WorkerEvent::Progress(..) => {}
                WorkerEvent::Token(id) => {
                    oa.on_token(id, &mut out);
                    if oa.parser.is_done() {
                        oa.finish(None, &mut out); // stop sequence
                    }
                }
                WorkerEvent::End(end) => {
                    guard.done();
                    oa.finish(Some(&end), &mut out);
                }
                WorkerEvent::Error(msg) => {
                    // an error object, then [DONE], so that clients waiting for either stop
                    guard.done();
                    yield Ok(data(&json!({"error": {"message": msg, "type": "server_error"}})));
                    yield Ok(Event::default().data("[DONE]"));
                    break;
                }
            }
            for c in &out {
                yield Ok(data(c));
            }
            if oa.finished {
                if include_usage {
                    let mut u = oa.chunk(json!({}), None);
                    u["choices"] = json!([]);
                    u["usage"] = oa.usage();
                    yield Ok(data(&u));
                }
                yield Ok(Event::default().data("[DONE]"));
                break;
            }
        }
    };
    let mut resp = Sse::new(s).into_response();
    resp.headers_mut().insert("cache-control", "no-cache".parse().unwrap());
    resp.headers_mut().insert("x-accel-buffering", "no".parse().unwrap());
    resp.headers_mut().insert("x-micrinf-job", job.into());
    resp
}

async fn collect_response(mut oa: Oa, mut rx: mpsc::UnboundedReceiver<WorkerEvent>, mut guard: JobGuard) -> Response {
    let mut sink = vec![];
    let mut last_end = None;
    while let Some(ev) = rx.recv().await {
        match ev {
            WorkerEvent::Started { reused, .. } => oa.reused = reused,
            WorkerEvent::Progress(..) => {}
            WorkerEvent::Token(id) => {
                oa.on_token(id, &mut sink);
                if oa.parser.is_done() {
                    oa.finish(None, &mut sink);
                    break;
                }
            }
            WorkerEvent::End(end) => {
                guard.done();
                oa.finish(Some(&end), &mut sink);
                last_end = Some(end);
                break;
            }
            WorkerEvent::Error(msg) => {
                guard.done();
                return oa_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", msg);
            }
        }
        sink.clear();
    }
    if !oa.finished {
        return oa_error(StatusCode::INTERNAL_SERVER_ERROR, "server_error", "model worker stopped");
    }
    Json(oa.message(last_end.as_ref())).into_response()
}
