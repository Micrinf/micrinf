//! Conversation messages: roles, blocks and their text.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
    /// UI-only message (command output, errors); never sent to the model
    Notice,
    Error,
    /// the summary that starts the context after a compaction (sent to the model as a user message)
    Summary,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Block {
    Text(String),
    ToolCall {
        name: String,
        input: Value,
    },
    /// generation ended inside a `<tool_call>` (raw markup)
    IncompleteToolCall(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatMessage {
    pub role: Role,
    /// user / notice text; for the assistant see `blocks`
    pub text: String,
    pub reasoning: String,
    pub thinking_tokens: usize,
    /// thinking decode time (as far as shown)
    pub thinking_s: f64,
    pub blocks: Vec<Block>,
    /// Ctrl+C during the turn: shown output was frozen there (and the history keeps only that part)
    pub interrupted: bool,
    /// (seconds since the prompt was sent, tokens generated) when Ctrl+C was pressed
    pub interrupted_at: Option<(f64, usize)>,
    /// ended because of max tokens
    pub truncated: bool,
    /// part of the model's conversation (false for notices, for turns that failed with an error, and for
    /// everything before a compaction)
    pub in_history: bool,
    pub stats: Option<TurnStats>,
    /// the summary request of a compaction, or its reply
    pub compact: bool,
    /// Summary: prompt tokens of the conversation before / after the compaction
    pub compacted: Option<(usize, usize)>,
}

impl ChatMessage {
    pub(super) fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            reasoning: String::new(),
            thinking_tokens: 0,
            thinking_s: 0.0,
            blocks: vec![],
            interrupted: false,
            interrupted_at: None,
            truncated: false,
            in_history: matches!(role, Role::User | Role::Assistant | Role::Summary),
            stats: None,
            compact: false,
            compacted: None,
        }
    }

    /// The answer text (text blocks joined by a blank line).
    pub fn content(&self) -> String {
        self.blocks
            .iter()
            .filter_map(|b| match b {
                Block::Text(t) => Some(t.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    pub fn tool_calls(&self) -> Vec<(&str, &Value)> {
        self.blocks
            .iter()
            .filter_map(|b| match b {
                Block::ToolCall { name, input } => Some((name.as_str(), input)),
                _ => None,
            })
            .collect()
    }

    pub(super) fn push_text(&mut self, t: &str) {
        if let Some(Block::Text(last)) = self.blocks.last_mut() {
            last.push_str(t);
        } else {
            self.blocks.push(Block::Text(t.to_string()));
        }
    }
}
