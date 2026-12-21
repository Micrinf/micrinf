//! Muse Glimmer's output: a sequence of messages `<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>`, the last
//! one ending in `<|eot|>` (the end token, which the server never feeds here). The prompt ends in
//! `<|start|>assistant`, so the text starts with ` to=RECIPIENT<|message|>`. Recipient `self` is the model's
//! reasoning, `commentary` and `user` are visible text, any other recipient is a tool: its body is an
//! `<atem:function_calls>` block.
use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::text::dialect::ReplyParser;
use crate::text::parser::{held_back, ParseEvent};

pub const MSG: &str = "<|message|>";
pub const EOM: &str = "<|eom|>";
pub const EOT: &str = "<|eot|>";
pub const START: &str = "<|start|>";

#[derive(Clone, Copy, PartialEq, Debug)]
enum To {
    Reasoning,
    Text,
    Tool,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    /// before `<|message|>` of a message: its header is collected
    Header,
    Body(To),
    Done,
}

/// Where the text of a reply starts.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Start {
    /// right after `<|start|>assistant`: a header comes first
    Fresh,
    /// inside the body of a reasoning message the prompt opened (an Anthropic prefill)
    Reasoning,
    /// inside the body of a message to the user the prompt opened
    Text,
}

pub struct Parser {
    state: State,
    buf: String,
    /// the tool call body being collected
    call: String,
    schemas: HashMap<String, Value>,
    stops: Vec<String>,
    text_started: bool,
    /// a reasoning message was opened
    opened: bool,
}

/// Finds the earliest user stop in `body` that does not overlap an internal `<|start|>` or `<|message|>` tag.
fn find_stop<'a>(body: &str, stops: &'a [String]) -> Option<(usize, &'a String)> {
    let mut ctrl = [START, MSG].iter().flat_map(|m| body.match_indices(m).map(|(i, _)| (i, i + m.len()))).peekable();
    let has_ctrl = ctrl.peek().is_some();
    let spans: Vec<(usize, usize)> = if has_ctrl { ctrl.collect() } else { Vec::new() };
    stops
        .iter()
        .filter_map(|s| {
            let mut from = 0;
            while let Some(rel) = body[from..].find(s.as_str()) {
                let i = from + rel;
                let j = i + s.len();
                if let Some(&(_, end)) = spans.iter().find(|&&(a, b)| i < b && j > a) {
                    from = end;
                } else {
                    return Some((i, s));
                }
            }
            None
        })
        .min_by_key(|(i, _)| *i)
}

impl Parser {
    pub fn new(start: Start, stops: Vec<String>, tool_schemas: HashMap<String, Value>) -> Parser {
        Parser {
            state: match start {
                Start::Fresh => State::Header,
                Start::Reasoning => State::Body(To::Reasoning),
                Start::Text => State::Body(To::Text),
            },
            buf: String::new(),
            call: String::new(),
            schemas: tool_schemas,
            stops: stops.into_iter().filter(|s| !s.is_empty()).collect(),
            text_started: false,
            opened: start == Start::Reasoning,
        }
    }

    fn recipient(header: &str) -> To {
        let to = header.split("to=").nth(1).map(|r| r.trim()).unwrap_or("user");
        match to {
            "self" => To::Reasoning,
            "commentary" | "user" | "" => To::Text,
            _ => To::Tool,
        }
    }

    /// Only an explicit reasoning header may be interrupted by a thinking budget.
    pub(crate) fn starts_reasoning(decoded: &str) -> Option<bool> {
        decoded.split_once(MSG).map(|(header, _)| Self::recipient(header) == To::Reasoning)
    }

    fn feed(&mut self, s: &str) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        if self.state == State::Done {
            return out;
        }
        self.buf.push_str(s);
        loop {
            match self.state {
                State::Done => {
                    self.buf.clear();
                    break;
                }
                State::Header => {
                    let Some(i) = self.buf.find(MSG) else { break };
                    let to = Self::recipient(&self.buf[..i]);
                    self.buf.drain(..i + MSG.len());
                    self.state = State::Body(to);
                    self.opened |= to == To::Reasoning;
                    self.text_started = false;
                }
                State::Body(to) => {
                    let end = [EOM, EOT].iter().filter_map(|m| self.buf.find(m).map(|i| (i, m.len()))).min();
                    // Search the whole current message before holding back partial stops, excluding any trailing prefix
                    // of an internal `<|...|>` control tag so a stop like `<|` cannot fire on a split tag.
                    // A complete stop can itself end in a proper prefix of a stop.
                    if to == To::Text && !self.stops.is_empty() {
                        let hold = if end.is_some() { 0 } else { held_back(&self.buf, &[EOM, EOT, START, MSG]) };
                        let body = &self.buf[..end.map_or(self.buf.len() - hold, |(i, _)| i)];
                        if let Some((i, stop)) = find_stop(body, &self.stops) {
                            let stop = stop.clone();
                            let text = body[..i].to_string();
                            self.push_text(&text, &mut out);
                            out.push(ParseEvent::StopSequence(stop));
                            self.state = State::Done;
                            continue;
                        }
                    }
                    if let Some((i, n)) = end {
                        let body = self.buf[..i].to_string();
                        let eot = self.buf[i..].starts_with(EOT);
                        self.buf.drain(..i + n);
                        self.emit(to, &body, true, &mut out);
                        self.state = if eot { State::Done } else { State::Header };
                        continue;
                    }
                    let mut markers = vec![EOM, EOT, START];
                    if to == To::Text && !self.stops.is_empty() {
                        markers.push(MSG);
                        markers.extend(self.stops.iter().map(String::as_str));
                    }
                    let keep = held_back(&self.buf, &markers);
                    let emit = self.buf.len() - keep;
                    if emit > 0 {
                        let t = self.buf[..emit].to_string();
                        self.buf.drain(..emit);
                        self.emit(to, &t, false, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    fn emit(&mut self, to: To, text: &str, end: bool, out: &mut Vec<ParseEvent>) {
        match to {
            To::Reasoning => {
                if !text.is_empty() {
                    out.push(ParseEvent::Thinking(text.to_string()));
                }
            }
            To::Text => self.push_text(text, out),
            To::Tool => {
                self.call.push_str(text);
                if end {
                    let body = std::mem::take(&mut self.call);
                    let calls = parse_calls(&body, &self.schemas);
                    if calls.is_empty() && !body.trim().is_empty() {
                        out.push(ParseEvent::IncompleteToolCall(body));
                    }
                    out.extend(calls);
                }
            }
        }
    }

    fn push_text(&mut self, text: &str, out: &mut Vec<ParseEvent>) {
        let t = if self.text_started { text } else { text.trim_start() };
        if !t.is_empty() {
            self.text_started = true;
            out.push(ParseEvent::Text(t.to_string()));
        }
    }
}

impl ReplyParser for Parser {
    fn push(&mut self, s: &str) -> Vec<ParseEvent> {
        self.feed(s)
    }

    /// The end of the generation: what is held back.
    fn finish(&mut self) -> Vec<ParseEvent> {
        let mut out = Vec::new();
        if let State::Body(to) = self.state {
            let rest = std::mem::take(&mut self.buf);
            self.emit(to, &rest, true, &mut out);
        }
        self.state = State::Done;
        out
    }

    fn is_done(&self) -> bool {
        self.state == State::Done
    }

    fn in_thinking(&self) -> bool {
        self.state == State::Body(To::Reasoning)
    }

    fn reasoned(&self) -> bool {
        self.opened
    }
}

/// The calls of an `<atem:function_calls>` block.
fn parse_calls(body: &str, schemas: &HashMap<String, Value>) -> Vec<ParseEvent> {
    let mut calls = Vec::new();
    let mut rest = body;
    while let Some(i) = rest.find("<atem:invoke name=\"") {
        let unfinished = &rest[i..];
        let incomplete = |mut calls: Vec<ParseEvent>| {
            calls.push(ParseEvent::IncompleteToolCall(unfinished.into()));
            calls
        };
        rest = &rest[i + 19..];
        let Some(q) = rest.find("\">") else { return incomplete(calls) };
        let name = rest[..q].to_string();
        rest = &rest[q + 2..];
        let Some(end) = rest.find("</atem:invoke>") else { return incomplete(calls) };
        let mut inner = &rest[..end];
        let mut args = Map::new();
        while let Some(j) = inner.find("<atem:parameter name=\"") {
            inner = &inner[j + 22..];
            let Some(q) = inner.find("\">") else { return incomplete(calls) };
            let key = inner[..q].to_string();
            inner = &inner[q + 2..];
            let Some(e) = inner.find("</atem:parameter>") else { return incomplete(calls) };
            let raw = &inner[..e];
            inner = &inner[e + "</atem:parameter>".len()..];
            let is_string = schemas
                .get(&name)
                .and_then(|s| s.get("properties"))
                .and_then(|p| p.get(&key))
                .and_then(|p| p.get("type"))
                .and_then(|t| t.as_str())
                == Some("string");
            let v = if is_string {
                Value::String(raw.to_string())
            } else {
                serde_json::from_str(raw).unwrap_or_else(|_| json!(raw))
            };
            args.insert(key, v);
        }
        calls.push(ParseEvent::ToolCall { name, input: Value::Object(args) });
        rest = &rest[end..];
    }
    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all_with(start: Start, stops: &[&str], schemas: HashMap<String, Value>, chunks: &[&str]) -> Vec<ParseEvent> {
        let mut p = Parser::new(start, stops.iter().map(|s| s.to_string()).collect(), schemas);
        let mut v = Vec::new();
        for c in chunks {
            v.extend(p.push(c));
        }
        v.extend(p.finish());
        v
    }

    fn all(chunks: &[&str]) -> Vec<ParseEvent> {
        all_with(Start::Fresh, &[], HashMap::new(), chunks)
    }

    fn merge(parts: Vec<ParseEvent>) -> (String, String) {
        let (mut think, mut text) = (String::new(), String::new());
        for p in parts {
            match p {
                ParseEvent::Thinking(t) => think += &t,
                ParseEvent::Text(t) => text += &t,
                _ => {}
            }
        }
        (think, text)
    }

    fn pieces(s: &str, size: usize) -> Vec<String> {
        s.chars().collect::<Vec<_>>().chunks(size).map(|c| c.iter().collect()).collect()
    }

    #[test]
    fn only_a_complete_self_header_starts_reasoning() {
        for to in ["user", "commentary", "lookup", "self_check", "self"] {
            let header = format!(" to={to}{MSG}");
            for i in 0..header.len() {
                assert_eq!(Parser::starts_reasoning(&header[..i]), None);
            }
            assert_eq!(Parser::starts_reasoning(&header), Some(to == "self"));
        }
    }

    #[test]
    fn stop_sequence_does_not_match_split_control_tags() {
        // `<|` split across chunks forming EOM, EOT, START or `<|message|>` must not fire stop `<|`.
        for (a, b) in [
            ("hi <|", "eom|><|start|>assistant to=user<|message|>next"),
            ("hi <|e", "om|><|start|>assistant to=user<|message|>next"),
            ("hi <|", "eot|>"),
            ("hi <|m", "essage|>after"),
            ("hi <|st", "art|>after"),
        ] {
            let v = all_with(Start::Text, &["<|"], HashMap::new(), &[a, b]);
            assert!(!v.iter().any(|e| matches!(e, ParseEvent::StopSequence(_))), "false stop on ({a:?}, {b:?}): {v:?}");
        }
        // A real `<|` that does not complete a control tag still fires the stop.
        let v = all_with(Start::Text, &["<|"], HashMap::new(), &["hi <|", "foo"]);
        assert_eq!(v, vec![ParseEvent::Text("hi ".into()), ParseEvent::StopSequence("<|".into())]);
        let v = all_with(Start::Text, &["<|"], HashMap::new(), &["hi <|e", "x"]);
        assert_eq!(v, vec![ParseEvent::Text("hi ".into()), ParseEvent::StopSequence("<|".into())]);
        // A complete `<|message|>` followed by a literal `<|` stops only on the literal `<|`.
        let v = all_with(Start::Text, &["<|"], HashMap::new(), &["a<|message|>b<|x"]);
        assert_eq!(v, vec![ParseEvent::Text("a<|message|>b".into()), ParseEvent::StopSequence("<|".into())]);
    }

    #[test]
    fn overlapping_stops_are_recognized_on_the_last_character() {
        for stop in ["\n\n", "---", "```"] {
            for i in 1..stop.len() {
                let mut p = Parser::new(Start::Text, vec![stop.into()], HashMap::new());
                assert_eq!(p.push(&format!("ok{}", &stop[..i])), vec![ParseEvent::Text("ok".into())]);
                assert_eq!(p.push(&stop[i..]), vec![ParseEvent::StopSequence(stop.into())]);
                assert!(p.push("after").is_empty());
            }
        }
    }

    #[test]
    fn truncated_invocations_are_incomplete() {
        for suffix in ["", "</atem:parameter>", "</atem:invoke>"] {
            let call = format!(r#"<atem:invoke name="f"><atem:parameter name="x">42{suffix}"#);
            assert_eq!(all(&[" to=f<|message|>", &call]), vec![ParseEvent::IncompleteToolCall(call)]);
        }
    }

    #[test]
    fn reasoning_then_answer() {
        let s = " to=self<|message|>Need a number.<|eom|><|start|>assistant to=user<|message|>It is 4.";
        for size in [1, 3, 1000] {
            let chunks = pieces(s, size);
            let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
            assert_eq!(merge(all(&refs)), ("Need a number.".to_string(), "It is 4.".to_string()), "chunk size {size}");
        }
    }

    #[test]
    fn tool_call() {
        let s = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Seoul</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        let mut schemas = HashMap::new();
        schemas.insert("get_weather".to_string(), json!({"properties": {"city": {"type": "string"}}}));
        let v = all_with(Start::Fresh, &[], schemas, &[s]);
        assert_eq!(
            v,
            vec![ParseEvent::ToolCall { name: "get_weather".into(), input: json!({"city": "Seoul", "days": 3}) }]
        );
    }

    #[test]
    fn a_stop_sequence_ends_the_text() {
        let s = " to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>one two END three";
        for size in [1, 4, 1000] {
            let chunks = pieces(s, size);
            let refs: Vec<&str> = chunks.iter().map(|c| c.as_str()).collect();
            let v = all_with(Start::Fresh, &["END"], HashMap::new(), &refs);
            assert_eq!(v.last(), Some(&ParseEvent::StopSequence("END".into())), "chunk size {size}");
            assert_eq!(merge(v), ("think".to_string(), "one two ".to_string()), "chunk size {size}");
        }
    }

    #[test]
    fn a_prefill_continues_inside_a_message() {
        let v = all_with(
            Start::Reasoning,
            &[],
            HashMap::new(),
            &[" more thought<|eom|><|start|>assistant to=user<|message|>Done."],
        );
        assert_eq!(merge(v), (" more thought".to_string(), "Done.".to_string()));
        let v = all_with(Start::Text, &[], HashMap::new(), &[" and more.<|eot|>"]);
        assert_eq!(merge(v), (String::new(), "and more.".to_string()));
    }

    #[test]
    fn the_reasoning_is_reported_and_an_unfinished_call_is_not_a_call() {
        let mut p = Parser::new(Start::Fresh, vec![], HashMap::new());
        p.push(" to=self<|message|>x");
        assert!(p.in_thinking());
        p.push("<|eom|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invo");
        assert!(!p.in_thinking());
        let v = p.finish();
        assert_eq!(v, vec![ParseEvent::IncompleteToolCall("<atem:function_calls>\n<atem:invo".into())]);
        assert!(p.is_done());
    }

    /// Only a reasoning message that was opened counts, also an empty one; a reply straight to the user has none.
    #[test]
    fn a_reasoning_message_that_was_opened_is_reported() {
        let mut p = Parser::new(Start::Fresh, vec![], HashMap::new());
        p.push(" to=user<|message|>Hello.");
        assert!(!p.reasoned());
        let mut p = Parser::new(Start::Fresh, vec![], HashMap::new());
        assert!(!p.reasoned());
        p.push(" to=self<|message|><|eom|><|start|>assistant to=user<|message|>Hello.");
        assert!(p.reasoned() && !p.in_thinking());
        assert!(Parser::new(Start::Reasoning, vec![], HashMap::new()).reasoned());
        assert!(!Parser::new(Start::Text, vec![], HashMap::new()).reasoned());
    }
}
