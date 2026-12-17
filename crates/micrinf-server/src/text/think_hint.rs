//! Single intervention in budgeted chat reasoning. Never inspect prompt history.
use crate::text::tokenizer::{IncrementalDecoder, Tok};
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

const TEXT: &str = "\n\nI should move on from repeated checks. If I cannot reliably recall a detail, I should acknowledge the uncertainty rather than invent it. I can continue with what I know.\n\n";

/// The tokenizer is shared. Decoder and detection state belong to each run.
#[derive(Clone)]
pub(crate) struct Source(pub Arc<Tok>);

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("HintSource")
    }
}
impl PartialEq for Source {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

pub(crate) struct Hint {
    tok: Arc<Tok>,
    decoder: IncrementalDecoder,
    pub ids: Vec<u32>,
    detector: Detector,
    pending: bool,
    complete_utf8: bool,
}

impl Hint {
    pub fn new(tok: Arc<Tok>) -> Option<Self> {
        let ids = tok.encode(TEXT).ok()?;
        if ids.is_empty() || tok.decode(&ids) != TEXT {
            return None;
        }
        Some(Self {
            tok,
            ids,
            decoder: IncrementalDecoder::new(),
            detector: Detector::default(),
            pending: false,
            complete_utf8: true,
        })
    }
    pub fn due(&mut self, new: &[u32]) -> bool {
        for &t in new {
            let delta = self.decoder.push(&self.tok, t);
            // A speculative cycle can emit several tokens before the worker
            // yields. Latch the signal, but never split a multi-byte character.
            self.complete_utf8 = !delta.is_empty();
            self.pending |= self.detector.push(&delta);
        }
        self.pending && self.complete_utf8 && !self.detector.blocked
    }
}

#[derive(Default)]
struct Detector {
    recent: VecDeque<String>,
    current: String,
    blocked: bool,
    chars: usize,
}

impl Detector {
    fn push(&mut self, text: &str) -> bool {
        if self.blocked || text.is_empty() {
            return false;
        }
        let mut hit = false;
        for c in text.chars() {
            self.chars += 1;
            // Conservative opt-out for code, structured data, tables and math.
            if "`{}[]<>|$\\Σ∑∫".contains(c) {
                self.blocked = true;
                return false;
            }
            if c == '\n' || ".?!。！？".contains(c) {
                let unit = std::mem::take(&mut self.current);
                let unit = unit.trim();
                if unit.chars().filter(|c| c.is_alphabetic()).count() < 5 || unit.contains(['=', ';', '^']) {
                    continue;
                }
                let mut normalized = unit.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase();
                if matches!(c, '?' | '？') {
                    normalized.push('?');
                }
                self.recent.push_back(normalized);
                if self.recent.len() > 30 {
                    self.recent.pop_front();
                }
                hit |= self.chars >= 1500 && self.stalled();
            } else {
                self.current.push(c);
            }
        }
        hit
    }

    fn stalled(&self) -> bool {
        let n = self.recent.len();
        // Require an entire repeated passage, not a single recurring heading.
        if n >= 9 {
            let tail = &self.recent;
            let same = |i: usize| (0..3).all(|j| tail[i + j] == tail[n - 3 + j] && tail[i + j].chars().count() >= 24);
            if (0..=n - 6).filter(|&i| same(i)).count() >= 2 {
                return true;
            }
        }
        if n < 30 {
            return false;
        }
        // Many short questions AND repeated subject words, excluding changing numbers.
        let mut words = HashMap::<&str, usize>::new();
        let mut questions = 0;
        for line in &self.recent {
            if !line.ends_with('?') || line.chars().count() > 60 {
                continue;
            }
            questions += 1;
            let mut seen = std::collections::HashSet::new();
            for word in line.split(|c: char| !c.is_alphanumeric()) {
                let min = if word.is_ascii() { 6 } else { 2 };
                if word.chars().count() >= min && word.chars().any(char::is_alphabetic) && seen.insert(word) {
                    *words.entry(word).or_default() += 1;
                }
            }
        }
        questions >= 15 && words.values().any(|&count| count >= 5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guard() {
        let passage="The same historical detail is still uncertain. I need to recall the actual names again. Maybe I should verify the earlier assumption. ";
        assert!(Detector::default().push(&passage.repeat(15)));
        assert!(!Detector::default().push(passage));
        assert!(Detector::default().push(&(passage.repeat(15) + "Next")));
        assert!(!Detector::default().push(&(passage.repeat(15) + "```")));
        assert!(!Detector::default().push(&(passage.repeat(15) + "</think>")));
        assert!(!Detector::default().push(&format!("```rust\n{}", passage.repeat(15))));
        let guesses = (0..70).map(|i| format!("Was the historical location named town {i}?\n")).collect::<String>();
        assert!(Detector::default().push(&guesses));
        assert!(!Detector::default().push(&guesses.replace('?', ".")));
        assert!(!Detector::default().push(&guesses.replace("town", "x = ")));
    }
}
