//! OpenAI legacy text completions `POST /v1/completions`, for code completion in editors.
//!
//! The prompt is tokenized as is (no chat template, no thinking, no tool-call parsing); special-token text in it
//! (`<|fim_prefix|>`, ...) becomes the special tokens, so clients that apply their own FIM template work too. With
//! `suffix`, the prompt is the prefix of a fill-in-the-middle request in Qwen's layout
//! `<|fim_prefix|>{prompt}<|fim_suffix|>{suffix}<|fim_middle|>`. Generation stops at EOS, at a stop string, where
//! the model starts writing the suffix again (`suffix_echo`), or at a FIM / file special token (`<|fim_*|>`,
//! `<|repo_name|>`, `<|file_sep|>`, `<|im_start|>`), which never belongs in the completion. Same engine queue and
//! prefix cache as the chat endpoints. `/v1/embeddings` answers with an error: the model is not an embedding model.
use std::convert::Infallible;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value};

use crate::api::server::{check_auth, sampling_from, AppState, JobGuard};
use crate::scheduler::backend::{End, EndReason};
use crate::scheduler::{Job, Priority, WorkerEvent};
use crate::text::parser::{held_back, random_id};
use crate::text::tokenizer::{IncrementalDecoder, Tok};

/// `max_tokens` when the request has none.
const DEFAULT_MAX_TOKENS: u64 = 256;

/// Special tokens that end a completion.
const STOP_TOKENS: [&str; 7] = [
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|fim_pad|>",
    "<|repo_name|>",
    "<|file_sep|>",
    "<|im_start|>",
];

fn oa_error(status: StatusCode, message: impl AsRef<str>) -> Response {
    let kind = if status.is_client_error() { "invalid_request_error" } else { "server_error" };
    (status, Json(json!({"error": {"message": message.as_ref(), "type": kind, "param": null, "code": null}})))
        .into_response()
}

/// Emits text up to the first stop string, holding back a tail that may start one.
struct StopScan {
    stops: Vec<String>,
    buf: String,
}

impl StopScan {
    /// Returns the text that can be sent and whether a stop string was reached.
    fn push(&mut self, t: &str) -> (String, bool) {
        self.buf.push_str(t);
        if let Some(i) = self.stops.iter().filter_map(|s| self.buf.find(s.as_str())).min() {
            let out = self.buf[..i].to_string();
            self.buf.clear();
            return (out, true);
        }
        let markers: Vec<&str> = self.stops.iter().map(String::as_str).collect();
        let n = self.buf.len() - held_back(&self.buf, &markers);
        (self.buf.drain(..n).collect(), false)
    }

    /// End of the generation: the rest of the decoder, and whatever was held back (unless a stop string ends it).
    fn finish(&mut self, dec: &mut IncrementalDecoder, tok: &Tok) -> (String, bool) {
        let (mut out, stopped) = self.push(&dec.flush(tok));
        if !stopped {
            out.push_str(&std::mem::take(&mut self.buf));
        }
        (out, stopped)
    }
}

/// FIM: the start of the suffix (up to its second non-blank line, at least 8 non-blank characters). The model
/// sometimes writes the middle and then the suffix again instead of stopping; the completion ends where it does.
fn suffix_echo(suffix: &str) -> Option<String> {
    let rest = suffix.trim_start_matches(['\n', '\r']);
    let (mut pos, mut end, mut lines) = (0, 0, 0);
    for line in rest.split_inclusive('\n') {
        pos += line.len();
        if !line.trim().is_empty() {
            end = pos - (line.len() - line.trim_end_matches(['\n', '\r']).len());
            lines += 1;
            if lines == 2 {
                break;
            }
        }
    }
    let echo = &rest[..end];
    (echo.chars().filter(|c| !c.is_whitespace()).count() >= 8).then(|| echo.to_string())
}

pub async fn completions(State(st): State<Arc<AppState>>, headers: HeaderMap, body: Bytes) -> Response {
    if let Err(r) = check_auth(&st.cfg, &headers) {
        return r;
    }
    let req_id = st.counter.fetch_add(1, Ordering::Relaxed) + 1;
    let v: Value = match serde_json::from_slice(&body) {
        Ok(v @ Value::Object(_)) => v,
        Ok(_) => return oa_error(StatusCode::BAD_REQUEST, "request body must be a JSON object"),
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, format!("invalid JSON body: {e}")),
    };
    let one = |k: &str| v.get(k).and_then(|n| n.as_u64()).unwrap_or(1) == 1;
    if !one("n") || !one("best_of") {
        return oa_error(StatusCode::BAD_REQUEST, "n / best_of: only 1 is supported");
    }
    if v.get("echo").and_then(|e| e.as_bool()).unwrap_or(false) {
        return oa_error(StatusCode::BAD_REQUEST, "echo: not supported");
    }
    let prompt = match v.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(a)) if a.len() == 1 && a[0].is_string() => a[0].as_str().unwrap().to_string(),
        _ => return oa_error(StatusCode::BAD_REQUEST, "prompt: a string (or an array of one string) is required"),
    };
    let text = match v.get("suffix").and_then(|s| s.as_str()) {
        Some(suffix) => match st.tpl.dialect().fim(&prompt, suffix) {
            Some(text) => text,
            None => return oa_error(StatusCode::BAD_REQUEST, "suffix: this model has no fill-in-the-middle mode"),
        },
        None => prompt,
    };
    let st2 = st.clone();
    let ids = match tokio::task::spawn_blocking(move || st2.tok.encode(&text)).await {
        Ok(Ok(ids)) if !ids.is_empty() => ids,
        Ok(Ok(_)) => return oa_error(StatusCode::BAD_REQUEST, "prompt: must not be empty"),
        Ok(Err(e)) => return oa_error(StatusCode::BAD_REQUEST, format!("{e:#}")),
        Err(e) => return oa_error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let cfg = &st.cfg;
    let max_context = st.max_context();
    let n_prompt = ids.len();
    if n_prompt >= max_context {
        return oa_error(
            StatusCode::BAD_REQUEST,
            format!(
                "This model's maximum context length is {} tokens. However, your prompt resulted in {n_prompt} tokens.",
                max_context - 1
            ),
        );
    }
    let max_tokens = v.get("max_tokens").and_then(|m| m.as_u64()).unwrap_or(DEFAULT_MAX_TOKENS);
    if max_tokens == 0 {
        return oa_error(StatusCode::BAD_REQUEST, "max_tokens: must be at least 1");
    }
    let max_new = max_tokens.min((max_context - n_prompt) as u64) as u32;
    let presence = match crate::text::sampling::openai_penalties(&v) {
        Ok((p, ignored)) => {
            ignored.iter().for_each(|n| tracing::warn!("req#{req_id} [completions] {n}"));
            p
        }
        Err(e) => return oa_error(StatusCode::BAD_REQUEST, e),
    };
    // raw text (code completion): no script-switch penalty, no repetition guard (code repeats on purpose)
    let sampling = crate::scheduler::backend::Sampling {
        script_penalty: 0.0,
        foreign: Default::default(),
        repeat: Default::default(),
        ..sampling_from(cfg, &v, crate::text::sampling::COMPLETION, presence)
    };
    let mut stops: Vec<String> = match v.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    };
    stops.extend(v.get("suffix").and_then(|s| s.as_str()).and_then(suffix_echo));
    let stream = v.get("stream").and_then(|s| s.as_bool()).unwrap_or(false);
    let include_usage =
        v.get("stream_options").and_then(|o| o.get("include_usage")).and_then(|u| u.as_bool()).unwrap_or(false);
    tracing::info!(
        "req#{req_id} [completions] model={} stream={stream} fim={} prompt={n_prompt} max_new={max_new} temp={}",
        v.get("model").and_then(|m| m.as_str()).unwrap_or("?"),
        v.get("suffix").is_some(),
        sampling.temperature,
    );
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel();
    let job = Job {
        req_id,
        priority: crate::api::server::request_priority(&headers, Priority::Main),
        label: "completions".into(),
        ids,
        images: Vec::new(),
        max_new,
        sampling,
        mask: None,
        think: None,
        reasoning_end: None,
        mark: None,
        events: tx,
        enqueued: Instant::now(),
    };
    let mut guard = match st.engine.submit(job) {
        Ok(c) => JobGuard::new(c),
        Err(e) => return oa_error(StatusCode::SERVICE_UNAVAILABLE, e),
    };

    let id = format!("cmpl-{}", random_id(24));
    let model = v.get("model").and_then(|m| m.as_str()).unwrap_or(&cfg.model_id).to_string();
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let stop_ids: Vec<u32> = STOP_TOKENS.iter().filter_map(|t| st.tok.token_id(t)).collect();
    let tok = st.tok.clone();
    let ping_every = cfg.ping_interval;
    let chunk = move |text: &str, finish: Option<&str>| {
        json!({"id": id, "object": "text_completion", "created": created, "model": model,
               "choices": [{"text": text, "index": 0, "logprobs": null, "finish_reason": finish}]})
    };
    let usage = move |n_gen: usize, reused: usize| {
        json!({"prompt_tokens": n_prompt, "completion_tokens": n_gen, "total_tokens": n_prompt + n_gen,
               "prompt_tokens_details": {"cached_tokens": reused}})
    };
    // worker events -> (text, done: Some(finish_reason) | error)
    let s = async_stream::stream! {
        let (mut dec, mut scan) = (IncrementalDecoder::new(), StopScan { stops, buf: String::new() });
        let (mut n_gen, mut reused) = (0usize, 0usize);
        loop {
            let ev = match tokio::time::timeout(ping_every, rx.recv()).await {
                Err(_) => {
                    yield Err(None);
                    continue;
                }
                Ok(None) => {
                    yield Err(Some("model worker stopped".to_string()));
                    break;
                }
                Ok(Some(ev)) => ev,
            };
            match ev {
                WorkerEvent::Started { reused: r, .. } => reused = r,
                WorkerEvent::Progress(..) => {}
                WorkerEvent::Token(t) => {
                    n_gen += 1;
                    if stop_ids.contains(&t) {
                        // ends the response; dropping the guard cancels the rest of the generation
                        yield Ok((scan.finish(&mut dec, &tok).0, Some("stop"), n_gen, reused));
                        break;
                    }
                    if st.tpl.dialect().is_eos(t) {
                        continue;
                    }
                    let (out, stopped) = scan.push(&dec.push(&tok, t));
                    yield Ok((out, stopped.then_some("stop"), n_gen, reused));
                    if stopped {
                        break;
                    }
                }
                WorkerEvent::End(End { reason, .. }) => {
                    guard.done();
                    let (out, stopped) = scan.finish(&mut dec, &tok);
                    let finish = if !stopped && reason == EndReason::Length { "length" } else { "stop" };
                    yield Ok((out, Some(finish), n_gen, reused));
                    break;
                }
                WorkerEvent::Error(msg) => {
                    guard.done();
                    yield Err(Some(msg));
                    break;
                }
            }
        }
    };
    if stream {
        let s = async_stream::stream! {
            futures_util::pin_mut!(s);
            while let Some(item) = futures_util::StreamExt::next(&mut s).await {
                match item {
                    Err(None) => yield Ok::<Event, Infallible>(Event::default().comment("keep-alive")),
                    Err(Some(msg)) => {
                        yield Ok(Event::default().data(json!({"error": {"message": msg, "type": "server_error"}}).to_string()));
                        yield Ok(Event::default().data("[DONE]"));
                        break;
                    }
                    Ok((text, finish, n_gen, reused)) => {
                        if !text.is_empty() || finish.is_some() {
                            yield Ok(Event::default().data(chunk(&text, finish).to_string()));
                        }
                        if finish.is_some() {
                            if include_usage {
                                let mut u = chunk("", None);
                                u["choices"] = json!([]);
                                u["usage"] = usage(n_gen, reused);
                                yield Ok(Event::default().data(u.to_string()));
                            }
                            yield Ok(Event::default().data("[DONE]"));
                            break;
                        }
                    }
                }
            }
        };
        let mut resp = Sse::new(s).into_response();
        resp.headers_mut().insert("cache-control", "no-cache".parse().unwrap());
        resp.headers_mut().insert("x-accel-buffering", "no".parse().unwrap());
        return resp;
    }
    futures_util::pin_mut!(s);
    let mut text = String::new();
    while let Some(item) = futures_util::StreamExt::next(&mut s).await {
        match item {
            Err(None) => {}
            Err(Some(msg)) => return oa_error(StatusCode::INTERNAL_SERVER_ERROR, msg),
            Ok((t, finish, n_gen, reused)) => {
                text.push_str(&t);
                if let Some(f) = finish {
                    let mut r = chunk(&text, Some(f));
                    r["usage"] = usage(n_gen, reused);
                    return Json(r).into_response();
                }
            }
        }
    }
    oa_error(StatusCode::INTERNAL_SERVER_ERROR, "model worker stopped")
}

/// `/v1/embeddings`: not offered (Qwen4-35B-A3B is a generative model, not an embedding model).
pub async fn embeddings() -> Response {
    let msg = "embeddings are not supported: this server runs a generative chat model (Qwen4-35B-A3B), not an \
               embedding model; use a dedicated embedding model for /v1/embeddings";
    (StatusCode::NOT_IMPLEMENTED, Json(json!({"error": {"message": msg, "type": "invalid_request_error", "param": null, "code": "unsupported_endpoint"}})))
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suffix_echo_is_the_start_of_the_suffix() {
        assert_eq!(suffix_echo("\n  }\n  return out;\n}\n").as_deref(), Some("  }\n  return out;"));
        assert_eq!(suffix_echo("\n    a\n\n}\n").as_deref(), None); // too short to be distinctive
        assert_eq!(
            suffix_echo("\n\n    return True\n\n\nprint(x)\n").as_deref(),
            Some("    return True\n\n\nprint(x)")
        );
        let mut scan = StopScan { stops: vec![suffix_echo("\n  }\n  return out;\n}\n").unwrap()], buf: String::new() };
        let (out, stopped) = scan.push("    x();\n    }\n  }\n  return out;\n}\n// more");
        assert_eq!((out.as_str(), stopped), ("    x();\n    }\n", true));
    }
}
