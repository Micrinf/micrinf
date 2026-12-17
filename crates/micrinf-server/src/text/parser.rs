//! Streaming parser for the model's output text and the Anthropic content-block / SSE event builder.
//!
//! Generation starts right after the prompt's `<think>` (or after `<think></think>` with effort off):
//!   reasoning `</think>` text `<tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n</tool_call>` ...
//! Text that could be the start of a marker (`</think>`, `<tool_call>`, a stop sequence) is held back, so tool-call
//! markup never leaks into text blocks.
use std::collections::HashMap;

use serde_json::{json, Map, Value};

const THINK_END: &str = "</think>";
const CALL_START: &str = "<tool_call>";
const CALL_END: &str = "</tool_call>";

/// Placeholder signature for thinking blocks (Claude Code sends thinking blocks back with their signature).
pub const SIGNATURE: &str = "qwen4-local";

#[derive(Debug, Clone, PartialEq)]
pub enum ParseEvent {
    Thinking(String),
    Text(String),
    ToolCall {
        name: String,
        input: Value,
    },
    /// A stop sequence matched in the text; everything after it is ignored.
    StopSequence(String),
    /// Generation ended inside a `<tool_call>` (e.g. max_tokens): the partial call is dropped.
    IncompleteToolCall(String),
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Thinking,
    Text,
    ToolCall,
    Done,
}

pub struct OutputParser {
    state: State,
    buf: String,
    stop_sequences: Vec<String>,
    /// Whether the current text segment has emitted non-whitespace (leading whitespace is dropped).
    text_started: bool,
    /// Trailing whitespace held back until more text follows (dropped at segment end: the template trims content).
    pending_ws: String,
    tool_schemas: HashMap<String, Value>,
}

impl OutputParser {
    /// `in_thinking`: the prompt ends in an open `<think>`.
    pub fn new(in_thinking: bool, stop_sequences: Vec<String>, tool_schemas: HashMap<String, Value>) -> Self {
        Self {
            state: if in_thinking { State::Thinking } else { State::Text },
            buf: String::new(),
            stop_sequences: stop_sequences.into_iter().filter(|s| !s.is_empty()).collect(),
            text_started: false,
            pending_ws: String::new(),
            tool_schemas,
        }
    }

    pub fn is_done(&self) -> bool {
        self.state == State::Done
    }

    /// Still inside the reasoning part (before `</think>`).
    pub fn in_thinking(&self) -> bool {
        self.state == State::Thinking
    }

    pub fn push(&mut self, s: &str) -> Vec<ParseEvent> {
        let mut ev = Vec::new();
        if self.state == State::Done {
            return ev;
        }
        self.buf.push_str(s);
        loop {
            match self.state {
                State::Done => break,
                State::Thinking => {
                    if let Some(i) = self.buf.find(THINK_END) {
                        if i > 0 {
                            ev.push(ParseEvent::Thinking(self.buf[..i].to_string()));
                        }
                        self.buf.drain(..i + THINK_END.len());
                        self.state = State::Text;
                        self.text_started = false;
                        self.pending_ws.clear();
                        continue;
                    }
                    let keep = held_back(&self.buf, &[THINK_END]);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        ev.push(ParseEvent::Thinking(self.buf[..emit].to_string()));
                        self.buf.drain(..emit);
                    }
                    break;
                }
                State::Text => {
                    // earliest marker: tool call start or any stop sequence
                    let mut best: Option<(usize, Option<String>)> = self.buf.find(CALL_START).map(|i| (i, None));
                    for s in &self.stop_sequences {
                        if let Some(i) = self.buf.find(s.as_str()) {
                            if best.as_ref().map(|b| i < b.0).unwrap_or(true) {
                                best = Some((i, Some(s.clone())));
                            }
                        }
                    }
                    match best {
                        Some((i, None)) => {
                            let t = self.buf[..i].to_string();
                            self.emit_text(&t, &mut ev);
                            self.buf.drain(..i + CALL_START.len());
                            self.state = State::ToolCall;
                            self.text_started = false;
                            self.pending_ws.clear();
                        }
                        Some((i, Some(seq))) => {
                            let t = self.buf[..i].to_string();
                            self.emit_text(&t, &mut ev);
                            self.buf.clear();
                            ev.push(ParseEvent::StopSequence(seq));
                            self.state = State::Done;
                        }
                        None => {
                            let mut markers: Vec<&str> = vec![CALL_START];
                            markers.extend(self.stop_sequences.iter().map(|s| s.as_str()));
                            let keep = held_back(&self.buf, &markers);
                            let emit = self.buf.len() - keep;
                            if emit > 0 {
                                let t = self.buf[..emit].to_string();
                                self.emit_text(&t, &mut ev);
                                self.buf.drain(..emit);
                            }
                            break;
                        }
                    }
                }
                State::ToolCall => {
                    let Some(i) = self.buf.find(CALL_END) else { break };
                    let body = self.buf[..i].to_string();
                    self.buf.drain(..i + CALL_END.len());
                    match parse_tool_call(&body, &self.tool_schemas) {
                        Some((name, input)) => ev.push(ParseEvent::ToolCall { name, input }),
                        None => ev.push(ParseEvent::IncompleteToolCall(body)),
                    }
                    self.state = State::Text;
                }
            }
        }
        ev
    }

    /// End of generation: flush held-back text.
    pub fn finish(&mut self) -> Vec<ParseEvent> {
        let mut ev = Vec::new();
        let rest = std::mem::take(&mut self.buf);
        match self.state {
            State::Thinking if !rest.is_empty() => ev.push(ParseEvent::Thinking(rest)),
            State::Text => self.emit_text(&rest, &mut ev),
            State::ToolCall => ev.push(ParseEvent::IncompleteToolCall(rest)),
            _ => {}
        }
        self.pending_ws.clear();
        self.state = State::Done;
        ev
    }

    fn emit_text(&mut self, t: &str, ev: &mut Vec<ParseEvent>) {
        let mut combined = std::mem::take(&mut self.pending_ws);
        combined.push_str(t);
        let s = if self.text_started { combined.as_str() } else { combined.trim_start() };
        let body = s.trim_end();
        if body.is_empty() {
            if self.text_started {
                self.pending_ws = s.to_string();
            }
            return;
        }
        self.pending_ws = s[body.len()..].to_string();
        self.text_started = true;
        ev.push(ParseEvent::Text(body.to_string()));
    }
}

/// Length of the longest suffix of `buf` that is a proper prefix of one of `markers` (must be held back).
pub(crate) fn held_back(buf: &str, markers: &[&str]) -> usize {
    let mut keep = 0;
    for m in markers {
        let max = (m.len() - 1).min(buf.len());
        for k in (keep + 1..=max).rev() {
            if buf.is_char_boundary(buf.len() - k) && m.starts_with(&buf[buf.len() - k..]) {
                keep = k;
                break;
            }
        }
    }
    keep
}

/// `\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n...</function>\n` -> (NAME, {P: VALUE, ...}).
pub fn parse_tool_call(body: &str, schemas: &HashMap<String, Value>) -> Option<(String, Value)> {
    let f = body.find("<function=")?;
    let rest = &body[f + "<function=".len()..];
    let gt = rest.find('>')?;
    let name = rest[..gt].trim().to_string();
    if name.is_empty() {
        return None;
    }
    let mut rest = &rest[gt + 1..];
    let props = schemas.get(&name).and_then(|s| s.get("properties"));
    let mut input = Map::new();
    while let Some(p) = rest.find("<parameter=") {
        let after = &rest[p + "<parameter=".len()..];
        let Some(gt) = after.find('>') else { break };
        let key = after[..gt].trim().to_string();
        let after = &after[gt + 1..];
        let (raw, next) = match after.find("</parameter>") {
            Some(e) => (&after[..e], &after[e + "</parameter>".len()..]),
            None => {
                // unterminated parameter: take everything up to </function>
                let e = after.find("</function>").unwrap_or(after.len());
                (&after[..e], &after[e..])
            }
        };
        let mut v = raw;
        v = v.strip_prefix("\r\n").or_else(|| v.strip_prefix('\n')).unwrap_or(v);
        v = v.strip_suffix("\r\n").or_else(|| v.strip_suffix('\n')).unwrap_or(v);
        input.insert(key.clone(), coerce(v, props.and_then(|p| p.get(&key))));
        rest = next;
    }
    Some((name, Value::Object(input)))
}

/// JSON-schema type names declared for a property (`type`, or the types in anyOf/oneOf).
fn schema_types(schema: &Value) -> Vec<String> {
    let mut out = Vec::new();
    match schema.get("type") {
        Some(Value::String(s)) => out.push(s.clone()),
        Some(Value::Array(a)) => out.extend(a.iter().filter_map(|t| t.as_str().map(str::to_string))),
        _ => {}
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(alts)) = schema.get(key) {
            for a in alts {
                out.extend(schema_types(a));
            }
        }
    }
    if out.is_empty() {
        if let Some(Value::Array(e)) = schema.get("enum") {
            if e.iter().all(|x| x.is_string()) {
                out.push("string".into());
            }
        }
    }
    out
}

/// Parameter value -> JSON: string when the schema says string; parsed JSON when it says something else (or the
/// type is unknown and it parses); otherwise the raw string.
fn coerce(v: &str, schema: Option<&Value>) -> Value {
    let types = schema.map(schema_types).unwrap_or_default();
    if types.iter().any(|t| t == "string") {
        return Value::String(v.to_string());
    }
    if let Ok(parsed) = serde_json::from_str::<Value>(v.trim()) {
        return parsed;
    }
    if types.iter().any(|t| t == "boolean") {
        match v.trim() {
            "True" => return Value::Bool(true),
            "False" => return Value::Bool(false),
            _ => {}
        }
    }
    Value::String(v.to_string())
}

// ---------------------------------------------------------------------------------------------------------------

/// One server-sent event (`event: <name>\ndata: <json>`).
#[derive(Debug, Clone)]
pub struct SseEvent {
    pub event: &'static str,
    pub data: Value,
}

impl SseEvent {
    pub fn new(event: &'static str, data: Value) -> Self {
        Self { event, data }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Open {
    Thinking,
    Text,
}

/// Turns parse events into Anthropic content blocks: SSE events for streaming, and the assembled `content`
/// array for non-streaming responses.
#[derive(Default)]
pub struct BlockBuilder {
    pub content: Vec<Value>,
    open: Option<Open>,
    pub tool_calls: usize,
}

pub fn tool_use_id() -> String {
    format!("toolu_{}", random_id(24))
}

pub fn random_id(n: usize) -> String {
    use rand::RngExt;
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut rng = rand::rng();
    (0..n).map(|_| CHARS[rng.random_range(0..CHARS.len())] as char).collect()
}

impl BlockBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn index(&self) -> usize {
        self.content.len() - 1
    }

    fn close(&mut self, out: &mut Vec<SseEvent>) {
        let Some(open) = self.open.take() else { return };
        let index = self.index();
        if open == Open::Thinking {
            self.content[index]["signature"] = SIGNATURE.into();
            out.push(SseEvent::new(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": index,
                       "delta": {"type": "signature_delta", "signature": SIGNATURE}}),
            ));
        }
        out.push(SseEvent::new("content_block_stop", json!({"type": "content_block_stop", "index": index})));
    }

    fn open(&mut self, kind: Open, out: &mut Vec<SseEvent>) {
        if self.open == Some(kind) {
            return;
        }
        self.close(out);
        let block = match kind {
            Open::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
            Open::Text => json!({"type": "text", "text": ""}),
        };
        self.content.push(block.clone());
        self.open = Some(kind);
        out.push(SseEvent::new(
            "content_block_start",
            json!({"type": "content_block_start", "index": self.index(), "content_block": block}),
        ));
    }

    pub fn on(&mut self, ev: &ParseEvent) -> Vec<SseEvent> {
        let mut out = Vec::new();
        match ev {
            ParseEvent::Thinking(t) => {
                self.open(Open::Thinking, &mut out);
                let i = self.index();
                let cur = self.content[i]["thinking"].as_str().unwrap_or("").to_string();
                self.content[i]["thinking"] = Value::String(cur + t);
                out.push(SseEvent::new(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": t}}),
                ));
            }
            ParseEvent::Text(t) => {
                self.open(Open::Text, &mut out);
                let i = self.index();
                let cur = self.content[i]["text"].as_str().unwrap_or("").to_string();
                self.content[i]["text"] = Value::String(cur + t);
                out.push(SseEvent::new(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": t}}),
                ));
            }
            ParseEvent::ToolCall { name, input } => {
                self.close(&mut out);
                let id = tool_use_id();
                self.content.push(json!({"type": "tool_use", "id": id, "name": name, "input": input}));
                self.tool_calls += 1;
                let i = self.index();
                out.push(SseEvent::new(
                    "content_block_start",
                    json!({"type": "content_block_start", "index": i,
                           "content_block": {"type": "tool_use", "id": id, "name": name, "input": {}}}),
                ));
                out.push(SseEvent::new(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": i,
                           "delta": {"type": "input_json_delta", "partial_json": input.to_string()}}),
                ));
                out.push(SseEvent::new("content_block_stop", json!({"type": "content_block_stop", "index": i})));
            }
            ParseEvent::StopSequence(_) | ParseEvent::IncompleteToolCall(_) => {}
        }
        out
    }

    pub fn finish(&mut self) -> Vec<SseEvent> {
        let mut out = Vec::new();
        self.close(&mut out);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(chunks: &[&str], thinking: bool, stops: &[&str], schemas: HashMap<String, Value>) -> Vec<ParseEvent> {
        let mut p = OutputParser::new(thinking, stops.iter().map(|s| s.to_string()).collect(), schemas);
        let mut ev = vec![];
        for c in chunks {
            ev.extend(p.push(c));
        }
        ev.extend(p.finish());
        // merge consecutive deltas of the same kind for easier assertions
        let mut merged: Vec<ParseEvent> = vec![];
        for e in ev {
            match (merged.last_mut(), &e) {
                (Some(ParseEvent::Thinking(a)), ParseEvent::Thinking(b)) => a.push_str(b),
                (Some(ParseEvent::Text(a)), ParseEvent::Text(b)) => a.push_str(b),
                _ => merged.push(e),
            }
        }
        merged
    }

    fn chars(s: &str) -> Vec<String> {
        s.chars().map(|c| c.to_string()).collect()
    }

    #[test]
    fn thinking_text_split_per_char() {
        let s = "I think.</think>\n\nHello <b> world\n\n";
        let c = chars(s);
        let ev = run(&c.iter().map(|x| x.as_str()).collect::<Vec<_>>(), true, &[], HashMap::new());
        assert_eq!(ev, vec![ParseEvent::Thinking("I think.".into()), ParseEvent::Text("Hello <b> world".into())]);
    }

    #[test]
    fn tool_call_with_schema_types() {
        let schemas = HashMap::from([(
            "Bash".to_string(),
            json!({"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"},
                   "flag": {"type": "boolean"}, "list": {"type": "array"}}}),
        )]);
        let s = "plan</think>Running.\n\n<tool_call>\n<function=Bash>\n<parameter=command>\n123\n</parameter>\n<parameter=timeout>\n5000\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=list>\n[1, \"a\"]\n</parameter>\n<parameter=other>\n{\"x\": 1}\n</parameter>\n<parameter=word>\nhello\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=Bash>\n<parameter=command>\n\nmulti\nline\n\n</parameter>\n</function>\n</tool_call>";
        let c = chars(s);
        let ev = run(&c.iter().map(|x| x.as_str()).collect::<Vec<_>>(), true, &[], schemas);
        assert_eq!(
            ev,
            vec![
                ParseEvent::Thinking("plan".into()),
                ParseEvent::Text("Running.".into()),
                ParseEvent::ToolCall {
                    name: "Bash".into(),
                    input: json!({"command": "123", "timeout": 5000, "flag": true, "list": [1, "a"], "other": {"x": 1}, "word": "hello"})
                },
                ParseEvent::ToolCall { name: "Bash".into(), input: json!({"command": "\nmulti\nline\n"}) },
            ]
        );
    }

    #[test]
    fn stop_sequence_and_partial_markers() {
        let ev = run(&["</think>abc <tool", "_c", "x END", "D more"], true, &["ENDD"], HashMap::new());
        assert_eq!(ev, vec![ParseEvent::Text("abc <tool_cx".into()), ParseEvent::StopSequence("ENDD".into())]);
        // a held-back marker prefix at the very end is plain text
        let ev = run(&["hi <tool_ca"], false, &[], HashMap::new());
        assert_eq!(ev, vec![ParseEvent::Text("hi <tool_ca".into())]);
        // unterminated thinking (max_tokens) is all thinking; partial tool call reported
        let ev = run(&["still thinking </thi"], true, &[], HashMap::new());
        assert_eq!(ev, vec![ParseEvent::Thinking("still thinking </thi".into())]);
        let ev = run(&["x<tool_call>\n<function=f>\n<param"], false, &[], HashMap::new());
        assert_eq!(
            ev,
            vec![ParseEvent::Text("x".into()), ParseEvent::IncompleteToolCall("\n<function=f>\n<param".into())]
        );
    }

    #[test]
    fn block_builder_sequence() {
        let mut b = BlockBuilder::new();
        let mut names = vec![];
        for e in [
            ParseEvent::Thinking("a".into()),
            ParseEvent::Thinking("b".into()),
            ParseEvent::Text("t".into()),
            ParseEvent::ToolCall { name: "f".into(), input: json!({"k": 1}) },
        ] {
            names.extend(b.on(&e).into_iter().map(|e| e.event));
        }
        names.extend(b.finish().into_iter().map(|e| e.event));
        assert_eq!(
            names,
            vec![
                "content_block_start",
                "content_block_delta",
                "content_block_delta",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop",
                "content_block_start",
                "content_block_delta",
                "content_block_stop"
            ]
        );
        assert_eq!(b.content[0], json!({"type": "thinking", "thinking": "ab", "signature": SIGNATURE}));
        assert_eq!(b.content[1], json!({"type": "text", "text": "t"}));
        assert_eq!(b.content[2]["input"], json!({"k": 1}));
    }
}
