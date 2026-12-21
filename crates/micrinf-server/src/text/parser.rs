//! What the parsers of the models' output share: the events they produce, the holding back of marker prefixes, and the
//! Anthropic content-block / SSE event builder. Each model's own parser is in its dialect (`crate::text::dialect`).
use serde_json::{json, Value};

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
pub struct BlockBuilder {
    pub content: Vec<Value>,
    open: Option<Open>,
    pub tool_calls: usize,
    /// the dialect's signature of thinking blocks
    signature: &'static str,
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
    pub fn new(signature: &'static str) -> Self {
        Self { content: Vec::new(), open: None, tool_calls: 0, signature }
    }

    /// Whether a thinking block was written (a reply may have none).
    pub fn reasoned(&self) -> bool {
        self.content.iter().any(|b| b["type"] == "thinking")
    }

    fn index(&self) -> usize {
        self.content.len() - 1
    }

    fn close(&mut self, out: &mut Vec<SseEvent>) {
        let Some(open) = self.open.take() else { return };
        let index = self.index();
        if open == Open::Thinking {
            self.content[index]["signature"] = self.signature.into();
            out.push(SseEvent::new(
                "content_block_delta",
                json!({"type": "content_block_delta", "index": index,
                       "delta": {"type": "signature_delta", "signature": self.signature}}),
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
    const SIGNATURE: &str = "test-signature";

    #[test]
    fn block_builder_sequence() {
        let mut b = BlockBuilder::new(SIGNATURE);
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
