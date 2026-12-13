//! A chat turn: one streamed model call, POST /v1/chat/completions with `"stream": true`; deltas are forwarded to the page as
//! small events and collected into the assistant message. Stopping asks the server to end the job (`x-micrinf-job`,
//! POST /engine/v1/cancel) and reads the stream to its end, so the partial answer kept is all the text the server
//! generated: the next turn continues from the server's live state instead of prefilling the answer again (closing
//! the connection loses the tokens in flight, which live holds). Closing is the fallback (no job number, no answer,
//! or no end within `STOP_GRACE`).
use std::io::BufRead;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{json, Map, Value};

use crate::daemon::Server;
use crate::http;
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
        "medium" | "high" => "high",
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

#[cfg(test)]
mod tests {
    #[test]
    fn effort_is_always_explicit() {
        let m: Vec<&str> =
            ["off", "low", "high", "xhigh", "max", "medium", "?"].iter().map(|e| super::reasoning_effort(e)).collect();
        assert_eq!(m, ["none", "low", "high", "xhigh", "max", "high", "none"]);
    }

    #[test]
    fn only_what_the_server_needs_is_sent() {
        use serde_json::json;
        let h = vec![
            json!({"role": "user", "content": "S", "summary": true}),
            json!({"role": "assistant", "content": "a", "reasoning_content": "", "stats": "✓ 1s", "finish": "stop"}),
            json!({"role": "assistant", "content": "b", "reasoning_content": "r"}),
            json!({"role": "notice", "content": "x"}),
            json!({"role": "user"}),
        ];
        assert_eq!(
            super::api_messages(&h),
            [
                json!({"role": "user", "content": "S"}),
                json!({"role": "assistant", "content": "a"}),
                json!({"role": "assistant", "content": "b", "reasoning_content": "r"}),
            ]
        );
    }

    #[test]
    fn fitting_a_conversation_for_the_summary() {
        use super::{fit_messages, Fit};
        use serde_json::json;
        let msg = |role: &str, n: usize, r: usize| json!({"role": role, "content": "가".repeat(n), "reasoning_content": "r".repeat(r)});
        let total = |v: &[serde_json::Value]| v.iter().map(super::chars).sum::<usize>();
        let h = vec![
            msg("user", 1000, 0),
            msg("assistant", 2000, 3000),
            msg("user", 500, 0),
            msg("assistant", 30000, 5000),
        ];
        // fits: unchanged
        let (out, fit) = fit_messages(&h, 100_000);
        assert_eq!((out, fit), (h.clone(), Fit::default()));
        // cutting the long last reply is enough: everything before it stays as it was (the server's cached prefix)
        let (out, fit) = fit_messages(&h, 34_000);
        assert_eq!((fit.truncated, fit.omitted), (1, 0), "{fit:?}");
        assert!(total(&out) <= 34_000, "{}", total(&out));
        assert_eq!(out[..3], h[..3]);
        assert!(out[3]["content"].as_str().unwrap().contains("characters left out"));
        // the long last reply is cut in the middle; the short messages stay whole
        let (out, fit) = fit_messages(&h, 8000);
        assert_eq!((fit.truncated, fit.omitted), (1, 0), "{fit:?}");
        assert!(total(&out) <= 8000, "{}", total(&out));
        assert_eq!(out.len(), 4);
        assert_eq!(out[0]["content"], h[0]["content"]);
        assert!(out[3]["content"].as_str().unwrap().contains("characters left out"));
        // very small: the oldest messages are left out (with a note), the rest is cut
        let many: Vec<_> = (0..40).map(|i| msg(if i % 2 == 0 { "user" } else { "assistant" }, 3000, 100)).collect();
        let (out, fit) = fit_messages(&many, 5000);
        assert!(fit.omitted > 0, "{fit:?}");
        assert!(total(&out) <= 5000 + 200, "{}", total(&out));
        assert!(out[0]["content"].as_str().unwrap().contains(&format!("first {} messages", fit.omitted)));
        assert!(out.last().unwrap()["content"].as_str().unwrap().chars().count() <= 3000);
        assert_eq!(super::refused_tokens("However, your messages resulted in 4321 tokens."), Some(4321));
        assert_eq!(super::refused_tokens("prompt is too long"), None);
        assert!(super::COMPACT_PROMPT.starts_with("Summarize the conversation so far"));
    }

    #[test]
    fn context_thresholds() {
        use super::{compact_due, context_notice};
        use serde_json::json;
        // the notice from 80 %
        assert!(!context_notice(3276, 4096) && context_notice(3277, 4096));
        assert!(!context_notice(0, 0));
        assert!(!context_notice(104_857, 131_072) && context_notice(104_858, 131_072));
        // auto-compact when the next message takes the conversation over 90 %
        let conv = |reply: usize, next: usize| {
            vec![
                json!({"role": "user", "content": "q".repeat(100)}),
                json!({"role": "assistant", "content": "a".repeat(reply)}),
                json!({"role": "user", "content": "n".repeat(next)}),
            ]
        };
        // 1 token per character: 3000 used + a short message stays under 3686 (90 % of 4096)
        assert!(!compact_due(&conv(2900, 10), 3000, 4096));
        assert!(compact_due(&conv(2900, 700), 3000, 4096));
        // 85 % in use (over the notice, under auto-compact) and a short message: not yet
        assert!(context_notice(3482, 4096) && !compact_due(&conv(3382, 20), 3482, 4096));
        assert!(compact_due(&conv(3600, 100), 3700, 4096));
        // nothing to summarize (no reply yet, or a continued chat holding only its summary)
        let first = vec![json!({"role": "user", "content": "x".repeat(5000)})];
        assert!(!compact_due(&first, 0, 4096));
        let cont = vec![
            json!({"role": "user", "content": "summary", "summary": true}),
            json!({"role": "user", "content": "x".repeat(5000)}),
        ];
        assert!(!compact_due(&cont, 60, 4096));
        assert!(!compact_due(&[], 4000, 4096));
    }

    #[test]
    fn merges_split_tool_calls() {
        use serde_json::json;
        let mut calls = vec![];
        super::merge_tool_call(
            &mut calls,
            &json!({"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"pa"}}),
        );
        super::merge_tool_call(&mut calls, &json!({"index": 0, "function": {"arguments": "th\": \"a\"}"}}));
        super::merge_tool_call(
            &mut calls,
            &json!({"index": 1, "id": "call_2", "function": {"name": "list_dir", "arguments": "{}"}}),
        );
        assert_eq!(calls[0]["function"]["arguments"], "{\"path\": \"a\"}");
        assert_eq!(calls[1]["id"], "call_2");
    }
}

/// The messages as the server takes them: `role`, `content` and a non-empty `reasoning_content`; what the page
/// keeps for display (stats line, finish reason, the summary flag of a continued chat) is not sent.
pub fn api_messages(history: &[Value]) -> Vec<Value> {
    history
        .iter()
        .filter(|m| matches!(m["role"].as_str(), Some("system" | "user" | "assistant")) && m["content"].is_string())
        .map(|m| {
            let mut o = Map::new();
            o.insert("role".into(), m["role"].clone());
            o.insert("content".into(), m["content"].clone());
            if let Some(r) = m["reasoning_content"].as_str().filter(|r| !r.is_empty()) {
                o.insert("reasoning_content".into(), json!(r));
            }
            Value::Object(o)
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
/// estimated with the conversation's tokens per character (else one per character, about Korean's). Only a
/// conversation with a reply to summarize qualifies, so a continued chat (the summary alone) is never compacted
/// again: a message too long even then is refused by the server.
pub fn compact_due(history: &[Value], used: usize, max: usize) -> bool {
    let Some((new, before)) = history.split_last() else { return false };
    if max == 0 || !before.iter().any(|m| m["role"] == "assistant") {
        return false;
    }
    let chars_before: usize = before.iter().map(chars).sum();
    let ratio = if used > 0 && chars_before > 0 { used as f64 / chars_before as f64 } else { 1.0 };
    let incoming = chars(new) as f64 * ratio + 16.0;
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

fn chars(m: &Value) -> usize {
    let n = |k: &str| m[k].as_str().map(|s| s.chars().count()).unwrap_or(0);
    n("content") + n("reasoning_content")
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
        let room = max_chars.saturating_sub(total(before) + MARK);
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
    let need = |v: &[Value], cap: usize| v.iter().map(|m| cost(chars(m), cap)).sum::<usize>();
    // leave out the oldest messages until the rest fits with every message cut to MIN_KEEP
    while out.len() > 1 && need(&out, MIN_KEEP) + 2 * MARK > max_chars {
        out.remove(0);
        fit.omitted += 1;
    }
    let budget = max_chars.saturating_sub(if fit.omitted > 0 { MARK * 2 } else { 0 });
    // the largest cap that fits (binary search)
    let (mut lo, mut hi) = (MIN_KEEP, out.iter().map(chars).max().unwrap_or(0).max(MIN_KEEP));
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
    let msgs = api_messages(&c.history);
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
        let mut messages = sent.clone();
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
}

/// Runs one chat turn: a single streamed reply. Events to the page (all with the turn `id`): `start` / `think` /
/// `text` (from [`stream`]), then `done` (`{finish, usage, cancelled, messages}`) or `error` (`{msg, messages,
/// refused}`). `messages` holds the assistant message this turn added; the page appends it to its history.
pub fn turn(t: Turn, active: &Mutex<Active>, emit: &dyn Fn(Value)) {
    let id = t.id;
    let stopped = begin(active, id);
    let mut body = Map::new();
    body.insert("model".into(), json!("micrinf"));
    body.insert("messages".into(), Value::Array(api_messages(&t.history)));
    body.insert("stream".into(), json!(true));
    body.insert("stream_options".into(), json!({"include_usage": true}));
    body.insert("reasoning_effort".into(), json!(reasoning_effort(&t.effort)));
    body.extend(crate::settings::request_fields(&t.settings));
    let r = stream(&t.server, id, &Value::Object(body), active, &stopped, emit);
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

#[cfg(test)]
mod turn_tests {
    use std::path::{Path, PathBuf};
    use std::process::{Child, Command, Stdio};

    use super::*;

    /// A `micrinf-server --fake` on a free port, for as long as this lives.
    struct FakeServer {
        child: Child,
        url: String,
    }

    impl Drop for FakeServer {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn server_binary() -> Option<PathBuf> {
        if let Some(p) = std::env::var_os("MICRINF_TEST_SERVER") {
            return Some(PathBuf::from(p));
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let target = std::env::var_os("CARGO_TARGET_DIR").map(PathBuf::from).unwrap_or_else(|| root.join("target"));
        ["debug", "release"]
            .iter()
            .map(|p| target.join(p).join("micrinf-server"))
            .filter(|p| p.is_file())
            .max_by_key(|p| std::fs::metadata(p).and_then(|m| m.modified()).ok())
    }

    fn start_fake(tmp: &Path, extra: &[&str], env: &[(&str, &str)]) -> Option<FakeServer> {
        let Some(bin) = server_binary() else {
            eprintln!("skipped: no micrinf-server binary (cargo build -p micrinf-server, or set MICRINF_TEST_SERVER)");
            return None;
        };
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-server/tests/fixtures/model");
        let model = tmp.join("model");
        std::fs::create_dir_all(model.join("tokenizer")).unwrap();
        let tok = Command::new("/usr/bin/gunzip").arg("-c").arg(fixtures.join("tokenizer.json.gz")).output().unwrap();
        std::fs::write(model.join("tokenizer/tokenizer.json"), tok.stdout).unwrap();
        std::fs::copy(fixtures.join("chat_template.jinja"), model.join("tokenizer/chat_template.jinja")).unwrap();
        let mut child = Command::new(bin)
            .args(["--fake", "--port", "0", "--no-state-file"])
            .args(extra)
            .arg("--model")
            .arg(&model)
            .arg("--state-dir")
            .arg(tmp.join("state"))
            // memory checks as on a 64 GB Mac whatever runs the test (CI runners have a few GB); a test's own env wins
            .env("MICRINF_WORKING_SET", (48u64 << 30).to_string())
            .envs(env.iter().copied())
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        let stderr = child.stderr.take().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            use std::io::BufRead;
            for line in std::io::BufReader::new(stderr).lines().map_while(Result::ok) {
                if let Some(u) = line.split("listening on ").nth(1) {
                    let _ = tx.send(u.trim().to_string());
                }
            }
        });
        let url = rx.recv_timeout(std::time::Duration::from_secs(30)).expect("the fake server did not start");
        let s = FakeServer { child, url };
        let server = Server { url: s.url.clone(), api_key: None };
        for _ in 0..100 {
            if crate::daemon::probe(&server).is_some_and(|st| st["state"] == "ready") {
                return Some(s);
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        panic!("the fake server did not get ready");
    }

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-chat-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn chat_turn_against_the_fake_server() {
        let d = tmp("turn");
        let Some(server) = start_fake(&d, &[], &[]) else { return };
        let events = Mutex::new(vec![]);
        let active = Mutex::new(Active::default());
        let t = Turn {
            server: Server { url: server.url.clone(), api_key: None },
            id: 7,
            history: vec![json!({"role": "user", "content": "FAKE_REPLY<<think</think>Hello there.>>"})],
            effort: "high".into(),
            settings: crate::settings::Settings::default(),
        };
        turn(t, &active, &|e| events.lock().unwrap().push(e));
        let events = events.into_inner().unwrap();
        let done = events.iter().rev().find(|e| e["ev"] == "done" || e["ev"] == "error").expect("no done event");
        assert_eq!(done["ev"], "done", "{done}");
        assert_eq!(done["cancelled"], false);
        let msgs = done["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "assistant");
        assert_eq!(msgs[0]["content"], "Hello there.");
        assert_eq!(msgs[0]["reasoning_content"], "think");
        assert!(events.iter().any(|e| e["ev"] == "think"));
        assert!(events.iter().any(|e| e["ev"] == "text"));
    }

    /// Stop during the answer: the server ends the job, so the partial answer is all the text it generated and the
    /// next turn continues from live (only the new messages are prefilled).
    #[test]
    fn stopped_answer_continues_from_live() {
        let d = tmp("stop");
        let Some(fake) = start_fake(&d, &[], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]) else { return };
        let server = || Server { url: fake.url.clone(), api_key: None };
        let reply = "Here is a long~|~ish answer that keeps go~|~ing for a while, word after word, un~|~til the user \
                     stops it some~|~where in the mid~|~dle of it. "
            .repeat(3);
        let mut history = vec![json!({"role": "user", "content": format!("FAKE_REPLY<<{reply}>>")})];
        let events = Mutex::new(vec![]);
        let active = Mutex::new(Active::default());
        let t = Turn {
            server: server(),
            id: 1,
            history: history.clone(),
            effort: "off".into(),
            settings: Settings::default(),
        };
        turn(t, &active, &|e| {
            let n = events.lock().unwrap().iter().filter(|e: &&Value| e["ev"] == "text").count();
            if e["ev"] == "text" && n == 20 {
                stop(&active);
            }
            events.lock().unwrap().push(e);
        });
        let events = events.into_inner().unwrap();
        let done = events.iter().find(|e| e["ev"] == "done").expect("no done event");
        assert_eq!(done["cancelled"], true, "{done}");
        let content = done["messages"][0]["content"].as_str().unwrap().to_string();
        let full = reply.replace("~|~", "");
        assert!(full.starts_with(&content) && content.len() > 10 && content.len() < full.len() - 20, "{content:?}");
        // the server ended the stream (its usage chunk arrived)
        let answer = done["usage"]["completion_tokens"].as_u64().expect("no usage");
        assert!(answer >= 20, "{done}");

        history.extend(done["messages"].as_array().unwrap().iter().cloned());
        history.push(json!({"role": "user", "content": "go on"}));
        let ev = run(|a, emit| {
            turn(
                Turn { server: server(), id: 2, history, effort: "off".into(), settings: Settings::default() },
                a,
                emit,
            )
        });
        let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
        // closing the connection instead: live holds tokens the app never got, so the server continues from the
        // first prompt and prefills the whole partial answer again
        let u = &done["usage"];
        let prefilled =
            u["prompt_tokens"].as_u64().unwrap() - u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap();
        assert!(prefilled < answer, "only the new messages are prefilled: {u}");
    }

    /// Two requests at once (`--max-concurrency 2`): the status lists both; the app's reply is interactive (its
    /// header) and named as this app's, another request keeps the priority it asks for.
    #[test]
    fn active_requests_in_the_status() {
        use crate::daemon::{active_requests, probe, Rates};
        let d = tmp("conc");
        let Some(fake) = start_fake(&d, &["--max-concurrency", "2"], &[("MICRINF_FAKE_TOKEN_DELAY_MS", "30")]) else {
            return;
        };
        let server = Server { url: fake.url.clone(), api_key: None };
        let long = format!("FAKE_REPLY<<{}>>", "word after word, ".repeat(150));
        // another client's request, asking for the side priority
        let body = json!({"model": "m", "stream": true, "messages": [{"role": "user", "content": long}]});
        let (resp, other) = http::request(
            &server.url,
            "POST",
            "/v1/chat/completions",
            None,
            &[("x-micrinf-priority", "side")],
            Some(&body),
            Duration::from_secs(5),
            None,
        )
        .unwrap();
        let reader = std::thread::spawn(move || resp.read_all().unwrap_or_default());
        let active = Mutex::new(Active::default());
        let mut seen = vec![];
        std::thread::scope(|sc| {
            let t = Turn {
                server: server.clone(),
                id: 1,
                history: vec![json!({"role": "user", "content": long.clone()})],
                effort: "off".into(),
                settings: Settings::default(),
            };
            let a = &active;
            sc.spawn(move || turn(t, a, &|_| {}));
            let mut rates = Rates::default();
            let t0 = Instant::now();
            while t0.elapsed() < Duration::from_secs(15) {
                let own = active.lock().unwrap().job_id();
                let st = probe(&server).unwrap();
                seen = active_requests(&st, own, &mut rates, t0.elapsed().as_secs_f64());
                if own.is_some() && seen.len() == 2 && seen.iter().all(|r| r.state == "decode") {
                    break;
                }
                std::thread::sleep(Duration::from_millis(100));
            }
            stop(&active);
        });
        http::abort(&other);
        let _ = reader.join();
        assert_eq!(seen.len(), 2, "{seen:?}");
        let mine = seen.iter().find(|r| r.priority == "interactive").expect("no interactive request");
        assert_eq!(mine.client, "app");
        let side = seen.iter().find(|r| r.priority == "side").expect("no side request");
        assert_eq!(side.client, "app", "named by the server from the User-Agent");
        assert_ne!(mine.req_id, side.req_id);
    }

    fn run(f: impl FnOnce(&Mutex<Active>, &dyn Fn(Value))) -> Vec<Value> {
        let events = Mutex::new(vec![]);
        let active = Mutex::new(Active::default());
        f(&active, &|e| events.lock().unwrap().push(e));
        events.into_inner().unwrap()
    }

    /// The live context change against the fake server: a server with `POST /engine/v1/context` changes the size
    /// (the status then reports it); an older one answers 404 and the app falls back to restarting it.
    #[test]
    fn live_context_change_or_fallback() {
        use crate::daemon::{context_plan, probe, set_context, ContextChange};
        let d = tmp("ctx");
        let Some(fake) = start_fake(&d, &["--max-context", "4096"], &[]) else { return };
        let server = Server { url: fake.url.clone(), api_key: None };
        match set_context(&server, 8192) {
            ContextChange::Changed { max_context, previous, .. } => {
                assert_eq!((max_context, previous), (8192, Some(4096)));
                assert_eq!(probe(&server).unwrap()["max_context"], 8192);
                // the server's plan, with a custom size, merged into the Settings choices
                let sp = context_plan(&server, Some(307_200)).expect("no plan");
                let f = crate::settings::Files::read(None);
                let mac = crate::settings::Mac::this();
                let mut plan = crate::settings::context_plan("int8", 1, &f, mac, Some("300K"));
                crate::settings::merge_server_plan(&mut plan, &sp);
                assert_eq!(plan["source"], "server");
                assert_eq!(plan["options"].as_array().unwrap().len(), 5);
                assert_eq!(plan["custom"]["context"], 307_200);
                assert_eq!(plan["options"][0]["extra_bytes"], 0);
            }
            ContextChange::Unsupported => {
                assert_eq!(probe(&server).unwrap()["max_context"], 4096);
                assert!(context_plan(&server, None).is_none());
            }
            other => panic!("{other:?}"),
        }
        // out of range: the server's 400
        if !matches!(set_context(&server, 0), ContextChange::Unsupported) {
            assert!(matches!(set_context(&server, 0), ContextChange::Invalid(_)));
        }
    }

    /// A small context (4096) filled by one long reply: finish_reason=length at the full context, a refused
    /// follow-up, then Compact (shortening the conversation to fit) and the continued chat's first turn.
    #[test]
    fn full_context_and_compact_against_the_fake_server() {
        let d = tmp("compact");
        let Some(fake) = start_fake(&d, &["--max-context", "4096"], &[]) else { return };
        let server = || Server { url: fake.url.clone(), api_key: None };
        let words = "lorem ipsum dolor sit amet ".repeat(500);
        let first = format!("FAKE_REPLY<<{words}>>");
        let mut history = vec![json!({"role": "user", "content": first})];
        let ev = run(|a, emit| {
            turn(
                Turn {
                    server: server(),
                    id: 1,
                    history: history.clone(),
                    effort: "off".into(),
                    settings: Settings::default(),
                },
                a,
                emit,
            )
        });
        let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
        assert_eq!(done["finish"], "length", "{done}");
        let u = &done["usage"];
        let used = u["prompt_tokens"].as_u64().unwrap() + u["completion_tokens"].as_u64().unwrap();
        assert!(used >= 4094, "the reply should fill the context: {u}");
        history.extend(done["messages"].as_array().unwrap().iter().cloned());
        history.last_mut().unwrap()["stats"] = json!("✓ display only");
        // the page shows the 80 % notice; with auto-compact on (the default) the app summarizes before the next
        // message instead of sending it
        assert!(context_notice(used as usize, 4096));
        assert!(Settings::default().auto_compact);
        let mut next = history.clone();
        next.push(json!({"role": "user", "content": "and then?"}));
        assert!(compact_due(&next, used as usize, 4096));
        // an earlier, shorter state of the same chat: no notice, no compaction
        assert!(!context_notice(3000, 4096) && !compact_due(&next, 3000, 4096));

        // with auto-compact off the message is sent and does not fit: refused with the server's message (the page
        // shows one line with "summarize and continue" and "increase context")
        let ev = run(|a, emit| {
            turn(
                Turn { server: server(), id: 2, history: next, effort: "off".into(), settings: Settings::default() },
                a,
                emit,
            )
        });
        let err = ev.iter().find(|e| e["ev"] == "error").expect("no refusal");
        assert_eq!(err["refused"], true);
        assert_eq!(err["status"], 400);
        assert!(err["msg"].as_str().unwrap().contains("maximum context length"), "{err}");

        // Compact, with the context size known from the last turn: shortened up front, then summarized
        for (id, tokens) in [(3u64, used as usize), (4, 10)] {
            // tokens = 10: a wrong estimate, so the server refuses the first try and the app measures and cuts again
            let ev = run(|a, emit| {
                compact(Compact { server: server(), id, history: history.clone(), tokens, max_context: 4096 }, a, emit)
            });
            let c = ev.iter().find(|e| e["ev"] == "compacted").expect("no compacted event");
            assert!(c.get("error").is_none(), "{c}");
            assert_eq!(c["cancelled"], false);
            assert!(c["summary"].as_str().unwrap().starts_with("FAKE SUMMARY"), "{c}");
            assert!(c["content"].as_str().unwrap().starts_with(SUMMARY_INTRO));
            assert!(c["fit"]["truncated"].as_u64().unwrap() > 0, "{c}");
            assert_eq!(ev.iter().any(|e| e["ev"] == "compact_note"), tokens == 10, "{ev:?}");

            // the continued chat: the summary (a user message) and the next question
            let cont = vec![
                json!({"role": "user", "content": c["content"], "summary": true}),
                json!({"role": "user", "content": "FAKE_REPLY<<Continuing.>>"}),
            ];
            let ev = run(|a, emit| {
                turn(
                    Turn {
                        server: server(),
                        id: 9,
                        history: cont,
                        effort: "off".into(),
                        settings: Settings::default(),
                    },
                    a,
                    emit,
                )
            });
            let done = ev.iter().find(|e| e["ev"] == "done").expect("no done event");
            assert_eq!(done["messages"][0]["content"], "Continuing.");
            assert_eq!(done["finish"], "stop");
        }
    }
}
