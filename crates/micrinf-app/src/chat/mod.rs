//! The chat with the server: the running turn (`Active`, Stop), one streamed model call (POST /v1/chat/completions
//! with `"stream": true`, deltas forwarded to the page as small events), the messages sent (what is kept, when the
//! context fills up, how a too long conversation is cut), and a turn or a Compact built on that call.
//! Stopping asks the server to end the job (`x-micrinf-job`, POST /engine/v1/cancel) and reads the stream to its end, so
//! the partial answer kept is all the text the server generated: the next turn continues from the server's live state
//! instead of prefilling the answer again (closing the connection loses the tokens in flight, which live holds).
//! Closing is the fallback (no job number, no answer, or no end within `STOP_GRACE`).
pub mod docs;
pub(crate) mod history;
#[cfg(test)]
mod tests;

use std::io::BufRead;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::server::daemon::Server;
use crate::server::http;
use crate::settings::Settings;

/// The running turn (at most one; the page queues the rest).
#[derive(Default)]
pub struct Active {
    pub socket: Option<TcpStream>,
    pub id: u64,
    pub stopped: Arc<AtomicBool>,
    /// the stream's server job (`x-micrinf-job`), which Stop asks the server to end
    pub job: Option<ServerJob>,
}

impl Active {
    /// The server's number of the running reply (`x-micrinf-job`), once its stream is open.
    pub fn job_id(&self) -> Option<u64> {
        self.job.as_ref().map(|j| j.job)
    }
}

#[derive(Clone)]
pub struct ServerJob {
    server: Server,
    job: u64,
    /// the stream is still being read
    open: Arc<AtomicBool>,
}

/// The app's chat goes first when the server answers several requests at once (micrinf-server
/// `engine::PRIORITY_HEADER`: interactive | main | side).
pub const PRIORITY: (&str, &str) = ("x-micrinf-priority", "interactive");

/// How long Stop waits for the server to end the stream before it closes the connection.
const STOP_GRACE: Duration = Duration::from_secs(5);

/// Stop the running turn, if any: the server ends the job and the stream ends on its own (see the module doc).
pub fn stop(active: &Mutex<Active>) {
    let a = active.lock().unwrap();
    a.stopped.store(true, Ordering::SeqCst);
    let Some(s) = &a.socket else { return };
    let (Some(j), Ok(sock)) = (a.job.clone(), s.try_clone()) else {
        http::abort(s);
        return;
    };
    std::thread::spawn(move || {
        let body = json!({"job": j.job});
        let key = j.server.api_key.as_deref();
        let asked = http::json(&j.server.url, "POST", "/engine/v1/cancel", key, Some(&body), Duration::from_secs(2));
        if matches!(asked, Ok((200, _))) {
            let t0 = Instant::now();
            while j.open.load(Ordering::SeqCst) && t0.elapsed() < STOP_GRACE {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        if j.open.load(Ordering::SeqCst) {
            http::abort(&sock);
        }
    });
}

/// Register a new turn and return its stop flag.
pub fn begin(active: &Mutex<Active>, id: u64) -> Arc<AtomicBool> {
    let stopped = Arc::new(AtomicBool::new(false));
    *active.lock().unwrap() = Active { socket: None, id, stopped: stopped.clone(), job: None };
    stopped
}

pub fn reasoning_effort(effort: &str) -> &'static str {
    match effort {
        "off" => "none",
        "low" => "low",
        "medium" => "medium",
        "high" => "high",
        "xhigh" => "xhigh",
        "max" => "max",
        _ => "none",
    }
}

/// What one model call produced.
#[derive(Debug, Default)]
pub struct Streamed {
    pub content: String,
    pub reasoning: String,
    /// OpenAI tool calls `{id, type, function: {name, arguments}}`
    pub tool_calls: Vec<Value>,
    pub finish: Value,
    pub usage: Value,
    pub cancelled: bool,
    /// (HTTP status if refused, message)
    pub error: Option<(Option<u16>, String)>,
}

/// Run one streamed request on this thread. `emit` gets `{ev: start|think|text, id, ...}`.
pub fn stream(
    server: &Server,
    id: u64,
    body: &Value,
    active: &Mutex<Active>,
    stopped: &AtomicBool,
    emit: &dyn Fn(Value),
) -> Streamed {
    let mut out = Streamed::default();
    if stopped.load(Ordering::SeqCst) {
        out.cancelled = true;
        return out;
    }
    let opened = http::request(
        &server.url,
        "POST",
        "/v1/chat/completions",
        server.api_key.as_deref(),
        &[PRIORITY],
        Some(body),
        Duration::from_secs(5),
        None,
    );
    let (resp, sock) = match opened {
        Ok(x) => x,
        Err(e) => {
            out.error = Some((None, format!("cannot reach the server at {}: {e}", server.url)));
            return out;
        }
    };
    let open = Arc::new(AtomicBool::new(true));
    {
        let mut a = active.lock().unwrap();
        if stopped.load(Ordering::SeqCst) {
            http::abort(&sock); // Stop was pressed while connecting
        }
        if a.id == id {
            a.socket = Some(sock);
            a.job = resp.header("x-micrinf-job").and_then(|j| j.parse().ok()).map(|job| ServerJob {
                server: server.clone(),
                job,
                open: open.clone(),
            });
        }
    }
    let clear = || {
        open.store(false, Ordering::SeqCst);
        let mut a = active.lock().unwrap();
        if a.id == id {
            a.socket = None;
            a.job = None;
        }
    };
    if resp.status != 200 {
        let status = resp.status;
        let text = resp.read_all().unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| v.pointer("/error/message").and_then(|m| m.as_str()).map(str::to_string))
            .unwrap_or(text);
        clear();
        out.error = Some((Some(status), msg));
        return out;
    }
    emit(json!({"ev": "start", "id": id}));
    let mut body = resp.body;
    let mut line = String::new();
    let mut ended = false;
    loop {
        line.clear();
        match body.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                if !stopped.load(Ordering::SeqCst) {
                    out.error = Some((None, format!("the stream broke: {e}")));
                }
                break;
            }
        }
        let Some(data) = line.trim_end().strip_prefix("data:") else { continue };
        let data = data.trim();
        if data == "[DONE]" {
            ended = true;
            break;
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { continue };
        if let Some(e) = v.get("error") {
            out.error = Some((None, e.get("message").and_then(|m| m.as_str()).unwrap_or("server error").to_string()));
            break;
        }
        if let Some(u) = v.get("usage").filter(|u| !u.is_null()) {
            out.usage = u.clone();
        }
        let Some(c) = v.pointer("/choices/0") else { continue };
        if let Some(d) = c.get("delta") {
            if let Some(t) = d.get("reasoning_content").and_then(|t| t.as_str()).filter(|t| !t.is_empty()) {
                out.reasoning.push_str(t);
                emit(json!({"ev": "think", "id": id, "t": t}));
            }
            if let Some(t) = d.get("content").and_then(|t| t.as_str()).filter(|t| !t.is_empty()) {
                out.content.push_str(t);
                emit(json!({"ev": "text", "id": id, "t": t}));
            }
            for call in d.get("tool_calls").and_then(|t| t.as_array()).into_iter().flatten() {
                merge_tool_call(&mut out.tool_calls, call);
            }
        }
        if let Some(f) = c.get("finish_reason").filter(|f| !f.is_null()) {
            out.finish = f.clone();
        }
    }
    clear();
    out.cancelled = out.error.is_none() && (stopped.load(Ordering::SeqCst) || !ended);
    out
}

/// Tool-call deltas: the server sends each call whole, but OpenAI streams may split `arguments` by `index`.
fn merge_tool_call(calls: &mut Vec<Value>, d: &Value) {
    let index = d.get("index").and_then(|i| i.as_u64()).unwrap_or(calls.len() as u64) as usize;
    while calls.len() <= index {
        calls.push(json!({"id": "", "type": "function", "function": {"name": "", "arguments": ""}}));
    }
    let c = &mut calls[index];
    if let Some(id) = d.get("id").and_then(|i| i.as_str()) {
        c["id"] = json!(id);
    }
    if let Some(n) = d.pointer("/function/name").and_then(|n| n.as_str()) {
        let name = format!("{}{n}", c["function"]["name"].as_str().unwrap_or(""));
        c["function"]["name"] = json!(name);
    }
    if let Some(a) = d.pointer("/function/arguments").and_then(|a| a.as_str()) {
        let args = format!("{}{a}", c["function"]["arguments"].as_str().unwrap_or(""));
        c["function"]["arguments"] = json!(args);
    }
}

/// The messages as the server takes them: `role`, `content` and a non-empty `reasoning_content`; what the page
/// keeps for display (stats line, finish reason, the summary flag of a continued chat) is not sent.
pub fn api_messages(history: &[Value]) -> Vec<Value> {
    with_image_parts(plain_messages(history))
}

/// The messages as [`api_messages`] keeps them before the images become parts of the content: `content` stays text,
/// and a user message that has images keeps them in `images` (`[{mime, data (base64), w, h}]`), which is how the
/// page stores them. A chat without images is the same either way.
fn plain_messages(history: &[Value]) -> Vec<Value> {
    // whether documents are on at this point of the chat: from the notice that lists them to the one that says none is on
    let mut docs_on = false;
    let mut docs_read = false;
    history
        .iter()
        .filter(|m| {
            matches!(m["role"].as_str(), Some("system" | "user" | "assistant" | "tool")) && m["content"].is_string()
        })
        .flat_map(|m| {
            let mut o = Map::new();
            o.insert("role".into(), m["role"].clone());
            if let (true, Some(ids)) = (m["role"] == "user", m["docs_note"]["ids"].as_array()) {
                docs_on = !ids.is_empty();
            }
            // the reminder after the question while documents are on (always the same words, so the start of a chat
            // is the same bytes in every request, see docs::REMINDER)
            // (only after what the user wrote: not on the pictures of a read or on the app's request to answer now)
            let asked = m["role"] == "user" && m["doc_pictures"] != true && m["hidden"] != true;
            match (asked && docs_on, m["content"].as_str()) {
                (true, Some(text)) => {
                    let more = if docs_read { format!(" {}", docs::MORE) } else { String::new() };
                    o.insert("content".into(), json!(format!("{text}\n\n{}{more}", docs::reminder())))
                }
                _ => o.insert("content".into(), m["content"].clone()),
            };
            if m["role"] == "tool" {
                docs_read |= m["step"]["tool"] == "read" && m["step"]["error"].is_null();
                o.insert("tool_call_id".into(), m["tool_call_id"].clone());
            }
            if let (true, Some(calls)) =
                (m["role"] == "assistant", m["tool_calls"].as_array().filter(|c| !c.is_empty()))
            {
                o.insert("tool_calls".into(), Value::Array(calls.clone()));
            }
            if let Some(r) = m["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
                o.insert("reasoning_content".into(), json!(r));
            }
            let images = if m["role"] == "user" { usable_images(m) } else { vec![] };
            if !images.is_empty() {
                o.insert("images".into(), Value::Array(images));
            }
            // (the notice about the documents that came with this user message is a user message of its own right before
            // it, kept with it: so it is in the same place in every chat with the same documents, see chat/docs.rs)
            let note = m["docs_note"]["text"].as_str().filter(|_| m["role"] == "user");
            #[cfg(test)]
            if let (true, Some(n)) = (docs::LIST_IN_QUESTION.load(std::sync::atomic::Ordering::Relaxed), note) {
                // (the measurement of the layout before: the list after the question in the same message)
                o.insert("content".into(), json!(format!("{}\n\n{n}", m["content"].as_str().unwrap_or(""))));
                return vec![Value::Object(o)];
            }
            note.map(|n| json!({"role": "user", "content": n}))
                .into_iter()
                .chain([Value::Object(o)])
                .collect::<Vec<_>>()
        })
        .collect()
}

/// The media types the server takes (docs/api.md, Images).
const IMAGE_TYPES: [&str; 2] = ["image/png", "image/jpeg"];

/// The images of a message that the server can take: a PNG or JPEG with its data; anything else (a chat file edited
/// by hand) is left out rather than failing the request.
pub fn usable_images(m: &Value) -> Vec<Value> {
    let ok = |i: &&Value| {
        i["mime"].as_str().is_some_and(|t| IMAGE_TYPES.contains(&t))
            && i["data"].as_str().is_some_and(|d| !d.is_empty())
    };
    m["images"].as_array().into_iter().flatten().filter(ok).cloned().collect()
}

/// Messages with `images` become OpenAI content parts: the images (`image_url` with a base64 data URL), then the
/// text if there is any.
fn with_image_parts(msgs: Vec<Value>) -> Vec<Value> {
    msgs.into_iter()
        .map(|mut m| {
            let Some(images) = m.as_object_mut().and_then(|o| o.remove("images")) else { return m };
            let mut parts: Vec<Value> = images
                .as_array()
                .into_iter()
                .flatten()
                .map(|i| {
                    let url = format!(
                        "data:{};base64,{}",
                        i["mime"].as_str().unwrap_or(""),
                        i["data"].as_str().unwrap_or("")
                    );
                    json!({"type": "image_url", "image_url": {"url": url}})
                })
                .collect();
            if let Some(text) = m["content"].as_str().filter(|t| !t.is_empty()) {
                parts.push(json!({"type": "text", "text": text}));
            }
            m["content"] = Value::Array(parts);
            m
        })
        .collect()
}

/// The summary request of Compact: the same as the terminal chat's `/compact` (micrinf `chat::session`), which the
/// fake engine recognizes by its first words.
pub const COMPACT_PROMPT: &str = "Summarize the conversation so far, so that it can continue in a new session that \
has only your summary as context. Include the user's goals and requests, the key facts, decisions, code, file \
names and results, open questions, and what was being worked on most recently. Be complete but concise. Reply \
with the summary only.";

/// Starts the continued chat (sent to the model as a user message), as in the terminal chat.
pub const SUMMARY_INTRO: &str = "This conversation continues an earlier one, which was summarized to save context. \
Summary of the earlier conversation:\n\n";

/// Reply tokens kept free for the summary.
pub fn summary_budget(max_context: usize) -> usize {
    (max_context / 4).clamp(256, 4096)
}

/// Share of the context in use from which the page shows a one-line notice under the input ("80% used").
pub const NOTICE_AT: f64 = 0.8;
/// Share of the context a message may take the conversation to before it is compacted first (auto-compact).
pub const COMPACT_AT: f64 = 0.9;

/// The page's notice: `used` (the server's prompt + reply tokens of the last turn) is at least [`NOTICE_AT`] of
/// `max`.
pub fn context_notice(used: usize, max: usize) -> bool {
    max > 0 && used as f64 >= max as f64 * NOTICE_AT
}

/// Auto-compact: would sending `history` (ending with the new user message) take the conversation over
/// [`COMPACT_AT`] of the context? `used` is the server's token count after the last turn; the new message is
/// estimated with the conversation's tokens per character (else one per character, about Korean's), and its images at
/// their own tokens. Only a
/// conversation with a reply to summarize qualifies, so a continued chat (the summary alone) is never compacted
/// again: a message too long even then is refused by the server.
pub fn compact_due(history: &[Value], used: usize, max: usize) -> bool {
    let Some((new, before)) = history.split_last() else { return false };
    if max == 0 || !before.iter().any(|m| m["role"] == "assistant") {
        return false;
    }
    let chars_before: usize = before.iter().map(text_chars).sum();
    let text_tokens = used.saturating_sub(before.iter().map(image_tokens).sum());
    let ratio = if text_tokens > 0 && chars_before > 0 { text_tokens as f64 / chars_before as f64 } else { 1.0 };
    let incoming = text_chars(new) as f64 * ratio + image_tokens(new) as f64 + 16.0;
    used as f64 + incoming > max as f64 * COMPACT_AT
}

/// How a conversation was shortened to fit the summary request.
#[derive(Debug, Default, Clone, PartialEq, serde::Serialize)]
pub struct Fit {
    pub dropped_reasoning: bool,
    /// messages cut in the middle
    pub truncated: usize,
    /// oldest messages left out
    pub omitted: usize,
}

/// The length of a message in the unit of the estimates below ("characters"): its text and reasoning, and its images
/// at their prompt tokens (an image cannot be cut, so it counts as it is).
fn chars(m: &Value) -> usize {
    text_chars(m) + image_tokens(m)
}

fn text_chars(m: &Value) -> usize {
    let n = |k: &str| m[k].as_str().map(|s| s.chars().count()).unwrap_or(0);
    n("content") + n("reasoning_content")
}

/// Prompt tokens of a message's images: one per 32 x 32 pixels of the image as the server scales it (its area is
/// kept within 65,536 and 1,572,864 pixels, so 64 to 1,536 tokens); the largest when the size is not known.
fn image_tokens(m: &Value) -> usize {
    usable_images(m)
        .iter()
        .map(|i| match (i["w"].as_u64(), i["h"].as_u64()) {
            (Some(w), Some(h)) => w.saturating_mul(h).clamp(65_536, 1_572_864) as usize / 1024,
            _ => 1536,
        })
        .sum()
}

/// No message is cut to fewer characters than this; below it, the oldest messages are left out instead.
const MIN_KEEP: usize = 400;
/// the length of the omission marker
const MARK: usize = 40;

/// Cut `m`'s content to `keep` characters in the middle (its start and end stay) and drop its reasoning.
fn cut_middle(m: &mut Value, keep: usize) -> bool {
    m.as_object_mut().map(|o| o.remove("reasoning_content"));
    let text: Vec<char> = m["content"].as_str().unwrap_or("").chars().collect();
    if text.len() <= keep {
        return false;
    }
    let head = keep * 2 / 3;
    let tail = keep - head;
    let cut = text.len() - head - tail;
    let s: String = text[..head].iter().collect::<String>()
        + &format!("\n[… {cut} characters left out …]\n")
        + &text[text.len() - tail..].iter().collect::<String>();
    m["content"] = json!(s);
    true
}

/// Shorten `msgs` (API messages) to about `max_chars` characters for the summary request. When cutting the last
/// message alone is enough (typically the reply the full context cut off), only that one is cut, so everything
/// before it is still the prefix the server holds and is not read in again. Otherwise, in this order: drop the
/// reasoning, cut the longest messages in the middle (each keeps its start and end), leave out the oldest messages.
pub fn fit_messages(msgs: &[Value], max_chars: usize) -> (Vec<Value>, Fit) {
    let mut fit = Fit::default();
    let total = |v: &[Value]| v.iter().map(chars).sum::<usize>();
    if total(msgs) <= max_chars {
        return (msgs.to_vec(), fit);
    }
    let mut out: Vec<Value> = msgs.to_vec();
    if let Some((last, before)) = out.split_last_mut() {
        let room = max_chars.saturating_sub(total(before) + MARK + image_tokens(last));
        if room >= 5 * MIN_KEEP {
            fit.dropped_reasoning = last.get("reasoning_content").is_some();
            fit.truncated = cut_middle(last, room) as usize;
            return (out, fit);
        }
    }
    for m in out.iter_mut().filter(|m| m.get("reasoning_content").is_some()) {
        m.as_object_mut().map(|o| o.remove("reasoning_content"));
        fit.dropped_reasoning = true;
    }
    if total(&out) <= max_chars {
        return (out, fit);
    }
    let cost = |len: usize, cap: usize| if len > cap { cap + MARK } else { len };
    let need = |v: &[Value], cap: usize| v.iter().map(|m| image_tokens(m) + cost(text_chars(m), cap)).sum::<usize>();
    // leave out the oldest messages until the rest fits with every message cut to MIN_KEEP
    while out.len() > 1 && need(&out, MIN_KEEP) + 2 * MARK > max_chars {
        out.remove(0);
        fit.omitted += 1;
    }
    let budget = max_chars.saturating_sub(if fit.omitted > 0 { MARK * 2 } else { 0 });
    // the largest cap that fits (binary search)
    let (mut lo, mut hi) = (MIN_KEEP, out.iter().map(text_chars).max().unwrap_or(0).max(MIN_KEEP));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        if need(&out, mid) <= budget {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    for m in out.iter_mut() {
        fit.truncated += cut_middle(m, lo) as usize;
    }
    if fit.omitted > 0 {
        let note = format!("[The first {} messages of the conversation are left out here.]", fit.omitted);
        out.insert(0, json!({"role": "user", "content": note}));
    }
    (out, fit)
}

/// `N` of the server's "... your messages resulted in N tokens." refusal.
fn refused_tokens(msg: &str) -> Option<usize> {
    let rest = &msg[msg.find("resulted in ")? + "resulted in ".len()..];
    rest.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

/// Compact: the model summarizes the conversation. Events like a turn (`start` / `think` / `text`), then
/// `compacted` with `{summary, content (SUMMARY_INTRO + summary), finish, usage, cancelled, fit}` or `{error}`.
pub struct Compact {
    pub server: Server,
    pub id: u64,
    pub history: Vec<Value>,
    /// prompt + reply tokens of the last turn (0 = unknown)
    pub tokens: usize,
    pub max_context: usize,
}

pub fn compact(c: Compact, active: &Mutex<Active>, emit: &dyn Fn(Value)) {
    let id = c.id;
    let stopped = begin(active, id);
    let msgs = plain_messages(&c.history);
    let budget = summary_budget(c.max_context);
    // prompt tokens the request may have: the reply budget and the request's own words stay free
    let limit = c.max_context.saturating_sub(budget + 160);
    let all_chars: usize = msgs.iter().map(chars).sum::<usize>().max(1);
    // tokens per character, from the last turn (else a cautious guess: Korean is about one token per character)
    let mut ratio = if c.tokens > 0 { c.tokens as f64 / all_chars as f64 } else { 1.0 };
    let overhead = |n: usize| 8 * n + 120;
    let mut fitted = (msgs.clone(), Fit::default());
    if (all_chars as f64 * ratio) as usize + overhead(msgs.len()) > limit {
        let max_chars = ((limit.saturating_sub(overhead(msgs.len()))) as f64 * 0.95 / ratio) as usize;
        fitted = fit_messages(&msgs, max_chars);
    }
    for attempt in 0..4 {
        let (sent, fit) = &fitted;
        let mut messages = with_image_parts(sent.clone());
        messages.push(json!({"role": "user", "content": COMPACT_PROMPT}));
        let body = json!({
            "model": "micrinf",
            "messages": messages,
            "stream": true,
            "stream_options": {"include_usage": true},
            "reasoning_effort": "none",
            "max_tokens": budget,
        });
        let r = stream(&c.server, id, &body, active, &stopped, emit);
        if let Some((Some(400), msg)) = &r.error {
            if let Some(n) = refused_tokens(msg).filter(|_| attempt < 3) {
                // measure the ratio on what was sent and cut further
                let sent_chars: usize = sent.iter().map(chars).sum::<usize>().max(1);
                ratio = (n.saturating_sub(overhead(sent.len())).max(1) as f64 / sent_chars as f64).max(ratio * 1.05);
                let max_chars = (limit.saturating_sub(overhead(sent.len())) as f64 * 0.9 / ratio) as usize;
                emit(json!({"ev": "compact_note", "id": id, "tokens": n}));
                fitted = fit_messages(&msgs, max_chars);
                continue;
            }
        }
        let summary = r.content.trim().to_string();
        let mut ev = json!({"ev": "compacted", "id": id, "finish": r.finish, "usage": r.usage,
                            "cancelled": r.cancelled, "fit": fit});
        if let Some((_, msg)) = r.error {
            ev["error"] = json!(msg);
        } else if !r.cancelled && summary.is_empty() {
            ev["error"] = json!("the model returned an empty summary");
        } else {
            ev["content"] = json!(format!("{SUMMARY_INTRO}{summary}"));
            ev["summary"] = json!(summary);
        }
        return emit(ev);
    }
}

/// One chat turn.
pub struct Turn {
    pub server: Server,
    pub id: u64,
    /// the conversation so far, ending with the new user message
    pub history: Vec<Value>,
    pub effort: String,
    pub settings: Settings,
    /// the documents the chat may look into (none: the turn is as it was without documents)
    pub docs: Option<docs::DocCtx>,
}

/// The request of a chat call: the messages, the reply streamed, the effort and the settings' fields; `tools` only for a
/// chat with documents.
pub fn body_for(settings: &Settings, effort: &str, messages: Vec<Value>, tools: Option<Value>) -> Value {
    let mut body = Map::new();
    body.insert("model".into(), json!("micrinf"));
    body.insert("messages".into(), Value::Array(messages));
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({"include_usage": true}));
    body.insert("reasoning_effort".into(), json!(reasoning_effort(effort)));
    if let Some(t) = tools {
        body.insert("tools".into(), t);
    }
    body.extend(crate::settings::request_fields(settings));
    Value::Object(body)
}

/// Runs one chat turn: a single streamed reply. Events to the page (all with the turn `id`): `start` / `think` /
/// `text` (from [`stream`]), then `done` (`{finish, usage, cancelled, messages}`) or `error` (`{msg, messages,
/// refused}`). `messages` holds the assistant message this turn added; the page appends it to its history.
pub fn turn(t: Turn, active: &Mutex<Active>, emit: &dyn Fn(Value)) {
    if let Some(ctx) = &t.docs {
        return docs::turn_with(&t, ctx, active, emit);
    }
    let id = t.id;
    let stopped = begin(active, id);
    let body = body_for(&t.settings, &t.effort, api_messages(&t.history), None);
    let r = stream(&t.server, id, &body, active, &stopped, emit);
    let mut content = r.content.clone();
    // no tools are offered, but show a tool call the model writes anyway as text
    for c in &r.tool_calls {
        let f = &c["function"];
        let text = format!(
            "\n\n```tool_call\n{} {}\n```\n",
            f["name"].as_str().unwrap_or("?"),
            f["arguments"].as_str().unwrap_or("")
        );
        emit(json!({"ev": "text", "id": id, "t": text}));
        content.push_str(&text);
    }
    let had_output = !content.is_empty() || !r.reasoning.is_empty();
    let added: Vec<Value> = if had_output || r.error.is_none() {
        vec![json!({"role": "assistant", "content": content, "reasoning_content": r.reasoning})]
    } else {
        vec![]
    };
    match r.error {
        Some((status, msg)) => emit(
            json!({"ev": "error", "id": id, "status": status, "msg": msg, "messages": added, "refused": !had_output}),
        ),
        None => emit(json!({"ev": "done", "id": id, "finish": r.finish, "usage": r.usage, "cancelled": r.cancelled,
                            "messages": added})),
    }
}
