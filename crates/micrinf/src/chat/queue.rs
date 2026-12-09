//! The input queue: messages and commands entered while a reply is being generated. They run in order, each as
//! soon as the previous turn has ended (a queued message is a new user turn that sees every earlier answer).
//! The TUI decides when to pop the next item.
use std::collections::VecDeque;

use unicode_width::UnicodeWidthChar;

#[derive(Debug, Default, Clone)]
pub struct InputQueue {
    items: VecDeque<String>,
    /// stopped after an error (TUI: Enter resumes); nothing is popped while paused
    pub paused: bool,
}

impl InputQueue {
    pub fn new() -> Self {
        Self::default()
    }

    /// Append an entry (blank ones are ignored).
    pub fn push(&mut self, text: impl Into<String>) {
        let t = text.into();
        if !t.trim().is_empty() {
            self.items.push_back(t);
        }
    }

    /// Put an entry back at the front (it runs next).
    pub fn push_front(&mut self, text: impl Into<String>) {
        let t = text.into();
        if !t.trim().is_empty() {
            self.items.push_front(t);
        }
    }

    pub fn pop_front(&mut self) -> Option<String> {
        self.items.pop_front()
    }

    /// Remove the last entry.
    pub fn pop_back(&mut self) -> Option<String> {
        let r = self.items.pop_back();
        if self.items.is_empty() {
            self.paused = false;
        }
        r
    }

    /// Drop everything; returns how many entries were dropped.
    pub fn clear(&mut self) -> usize {
        let n = self.items.len();
        self.items.clear();
        self.paused = false;
        n
    }

    pub fn len(&self) -> usize {
        self.items.len()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = &String> {
        self.items.iter()
    }
}

/// A one-line preview of a queued entry, at most `width` columns: the first line, whitespace collapsed, cut with
/// `…` (also when more lines follow).
pub fn preview(text: &str, width: usize) -> String {
    let mut lines = text.trim().lines();
    let first: String = lines.next().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
    let more = lines.next().is_some();
    let mut out = String::new();
    let mut w = 0;
    for c in first.chars().filter(|c| !c.is_control()) {
        let cw = UnicodeWidthChar::width(c).unwrap_or(0);
        if w + cw + 1 > width {
            out.push('…');
            return out;
        }
        out.push(c);
        w += cw;
    }
    if more && w < width {
        out.push('…');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_order_and_preview() {
        let mut q = InputQueue::new();
        q.push("first");
        q.push("  ");
        q.push("second");
        q.push("third");
        assert_eq!(q.len(), 3);
        assert_eq!(q.pop_back().as_deref(), Some("third"));
        q.push_front("zero");
        assert_eq!(q.iter().cloned().collect::<Vec<_>>(), vec!["zero", "first", "second"]);
        assert_eq!(q.pop_front().as_deref(), Some("zero"));
        q.paused = true;
        assert_eq!(q.clear(), 2);
        assert!(q.is_empty() && !q.paused);

        assert_eq!(preview("hello   world", 40), "hello world");
        assert_eq!(preview("line one\nline two", 40), "line one…");
        assert_eq!(preview("abcdefghij", 6), "abcde…");
        // Hangul is two columns wide
        assert_eq!(preview("안녕하세요 반갑습니다", 9), "안녕하세…");
    }
}
