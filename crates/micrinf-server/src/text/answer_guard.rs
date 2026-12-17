//! Selective buffering for ordinary prose. No speculative output is retracted.
//! Wait for three identical sentences. Release all held tokens on any mismatch.
use crate::{
    scheduler::WorkerEvent,
    text::tokenizer::{IncrementalDecoder, Tok},
};
use std::sync::Arc;
use tokio::sync::mpsc::UnboundedSender;

const LIMIT: usize = 32;
const CONTINUE: &str = "<|im_end|>\n<|im_start|>user\nGive only the remaining new information in the same language. Skip repeated material. No preamble, greetings, offers of help, or follow-up questions. Stop immediately when done.<|im_end|>\n<|im_start|>assistant\n<think></think>";

pub(crate) struct AnswerGuard {
    tok: Arc<Tok>,
    decoder: IncrementalDecoder,
    close: Option<u32>,
    pub(crate) instruction: Vec<u32>,
    prose: Prose,
    held: Vec<u32>,
    complete: bool,
}

#[derive(Default)]
struct Prose {
    last: String,
    current: String,
    duplicate: bool,
    triggered: bool,
    disabled: bool,
}

#[derive(Debug, PartialEq)]
enum Action {
    Send,
    Hold,
    Recover,
}

impl Prose {
    fn feed(&mut self, delta: &str) -> Action {
        if self.disabled {
            return Action::Send;
        }
        // Never reinterpret markup, code, tool syntax, equations or tabular data.
        if delta.contains(['`', '~', '{', '}', '[', ']', '<', '>', '|', '$', '\\', '=', ';', '^', '"', '\t', '#', '*'])
        {
            self.disabled = true;
            return Action::Send;
        }
        if self.triggered {
            return Action::Recover;
        }
        self.current.push_str(delta);
        if self.current.len() > 2048 {
            self.disabled = true;
            return Action::Send;
        }
        let text = self.current.trim_start();
        if self.duplicate {
            if text.is_empty() {
                return Action::Hold;
            }
            if text.trim_end() == self.last {
                self.triggered = true;
                return Action::Recover;
            }
            if self.last.starts_with(text) {
                return Action::Hold;
            }
            self.duplicate = false;
        }
        let ends = delta.ends_with('\n') || delta.trim_end().ends_with(['.', '?', '!', '。', '？', '！']);
        if !ends {
            return if !self.last.is_empty() && self.last.starts_with(text) { Action::Hold } else { Action::Send };
        }
        let sentence = text.trim_end();
        if sentence.is_empty() {
            self.current.clear();
            return Action::Send;
        }
        self.duplicate = sentence == self.last;
        self.last = if sentence.chars().filter(|c| c.is_alphabetic()).count() >= 24
            && sentence.split_whitespace().count() >= 4
            && !sentence.starts_with(['-', '+'])
            && !sentence.chars().any(|c| c.is_numeric())
        {
            sentence.to_owned()
        } else {
            String::new()
        };
        self.current.clear();
        if self.duplicate {
            Action::Hold
        } else {
            Action::Send
        }
    }
}

impl AnswerGuard {
    pub(crate) fn new(tok: Arc<Tok>, thinking: bool) -> Option<Box<Self>> {
        let instruction = tok.encode(CONTINUE).ok()?;
        if instruction.is_empty() || tok.decode(&instruction) != CONTINUE {
            return None;
        }
        let close = if thinking { Some(tok.token_id("</think>")?) } else { None };
        Some(Box::new(Self {
            tok,
            decoder: IncrementalDecoder::new(),
            close,
            instruction,
            prose: Prose::default(),
            held: Vec::new(),
            complete: true,
        }))
    }
    pub(crate) fn flush(&mut self, ev: &UnboundedSender<WorkerEvent>) {
        for id in self.held.drain(..) {
            let _ = ev.send(WorkerEvent::Token(id));
        }
    }
    pub(crate) fn due(&self) -> bool {
        self.prose.triggered && self.complete && !self.prose.disabled
    }
    pub(crate) fn token(&mut self, t: u32, ev: &UnboundedSender<WorkerEvent>) {
        if let Some(close) = self.close {
            if close == t {
                self.close = None
            }
            let _ = ev.send(WorkerEvent::Token(t));
            return;
        }
        if self.prose.disabled || crate::text::tokenizer::is_eos(t) {
            self.flush(ev);
            let _ = ev.send(WorkerEvent::Token(t));
            return;
        }
        let delta = self.decoder.push(&self.tok, t);
        self.complete = !delta.is_empty();
        self.held.push(t);
        let action = self.prose.feed(&delta);
        if action == Action::Send || (action == Action::Hold && self.held.len() >= LIMIT) {
            if action == Action::Hold {
                self.prose.disabled = true;
            }
            self.flush(ev);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const A: &str = "The blue light scatters much more than the red light.";
    #[test]
    fn ordinary_text_and_false_prefix() {
        let mut p = Prose::default();
        assert_eq!(p.feed(A), Action::Send);
        assert_eq!(p.feed(" The blue"), Action::Hold);
        assert_eq!(p.feed(" ocean."), Action::Send);
        assert!(!p.triggered);
    }
    #[test]
    fn confirm_only_on_complete_third_sentence() {
        let mut p = Prose::default();
        assert_eq!(p.feed(A), Action::Send);
        assert_eq!(p.feed(A), Action::Hold);
        assert_eq!(p.feed(" The blue light"), Action::Hold);
        assert_eq!(p.feed(" scatters much more than the red light."), Action::Recover);
        assert_eq!(p.feed("```"), Action::Send);
    }
    #[test]
    fn leave_code_and_data_alone() {
        for marker in ["```", "~~~", "| value |", "{\"key\":", "x = ", "<tool_call>", "$x$"] {
            let mut p = Prose::default();
            p.feed(marker);
            for _ in 0..4 {
                assert_eq!(p.feed(A), Action::Send);
            }
        }
    }
}
