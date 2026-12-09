//! Repetition guard, host side: the DRY penalty ("don't repeat yourself", as llama.cpp / koboldcpp) and the loop
//! stop (engine/penalty.rs applies the penalty on the GPU, backend.rs ends a generation at a loop).
//!
//! In about 1-2 % of answers the model falls into a loop ("Beijing Beijing ...", "** ** ...", "mod-1mod-1...", mostly
//! where it wants to write Hanja, which vocabulary A cannot output) and repeats it to the token limit.
//!
//! **DRY penalty.** Before each step: for every earlier position j of the response whose token equals the last one,
//! n = the length of the longest common suffix of the response up to j and the whole response (j's token included);
//! the token after j would extend a repeat of n tokens. Only a loop counts: the repeat must reach back to j's
//! occurrence (n >= the distance from j to the last token, at most [`MAX_DRY_PERIOD`]), so the text is periodic.
//! Copying earlier text once ("assert f('abc') == 'abc'", restating a name) is free; "X Y X Y X" is not. If
//! n >= `allowed_len`, that token gets
//! `multiplier * base^(n - allowed_len)` (at most [`MAX_PENALTY`]; the largest n per token counts) subtracted from its
//! logit. A one-token loop "X X X" is penalized from its fourth X on (allowed_len 2), longer patterns once they repeat
//! for more than 2 tokens. At most [`MAX_ENTRIES`] tokens per row (the largest penalties) go to the GPU.
//! - **Breakers**: a match never crosses a token containing a newline or a table pipe `|`, or a chat special token
//!   (`<|...|>`, `<think>`, `<tool_call>`, ...). Lists and headings repeat their line structure, table rows their cell
//!   structure ("| 약 2시간 | 약 4시간 |"), on purpose; a loop within a line or cell is what this targets. Unlike
//!   llama.cpp's default breakers (`\n`, `:`, `"`, `*`), `:`, `"` and `*` are not breakers: the observed loops are
//!   made of markdown emphasis and punctuation ("** **", "**big** --- **big**", "ldb; ldb;"), and with `*` as a
//!   breaker they would never match.
//! - **Exempt** (never penalized): breaker tokens, whitespace-only tokens, table-rule tokens (only `|`, `-`, `:`
//!   and whitespace: "|---", " --- |"), literal tokens (only digits, `()[]{},.'"+-` and whitespace: data such as
//!   "[(4, 1), (4, 1)]" or "[0, 0, 0]" repeats on purpose), and every token while the text is inside a fenced or inline code span
//!   (engine/script.rs's code state) or a tool call (`<tool_call>` .. `</tool_call>`): code and tool arguments repeat
//!   on purpose.
//! - **Response only**: the history starts empty for every response and again after `</think>` (the answer restates
//!   the reasoning's conclusions). Off in constrained generations.
//!
//! **Loop stop.** The generation ends (end reason "loop") when the response ends in a pattern of 1..=16 tokens
//! repeated `loop_stop` times in a row (4x inside code or a tool call: lookup tables), whose text has at least 4
//! non-whitespace characters and is not a table rule or a run of one punctuation character ("====="); a pattern of
//! literal tokens only needs 4x as many repeats, as in code. Off in
//! constrained generations (a JSON array such as `[true, true, ...]` repeats on purpose).
//!
//! MTP: verify row m is conditioned on the drafts d1..dm; its list is computed from the history plus those drafts
//! ([`History::penalties`]), as plain decoding would, so speculative sampling stays exact (backend.rs tests).
use std::collections::HashMap;

use super::script::Script;

/// Repetition guard of a generation (`backend::Sampling::repeat`). Default: off.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Repeat {
    /// DRY multiplier (0 = off)
    pub multiplier: f32,
    /// DRY base (>= 1): the penalty grows by this factor per repeated token past `allowed_len`
    pub base: f32,
    /// repeats of up to this many tokens are free (>= 1)
    pub allowed_len: u32,
    /// end the generation when a pattern repeats this many times in a row (0 = off)
    pub loop_stop: u32,
}

impl Default for Repeat {
    fn default() -> Self {
        Repeat { multiplier: 0.0, base: 1.75, allowed_len: 2, loop_stop: 0 }
    }
}

impl Repeat {
    /// The DRY penalty is on.
    pub fn dry(&self) -> bool {
        self.multiplier > 0.0 && self.multiplier.is_finite() && self.base >= 1.0 && self.base.is_finite()
    }

    /// Anything on.
    pub fn on(&self) -> bool {
        self.dry() || self.loop_stop > 0
    }

    /// The penalty of a repeat of n >= allowed_len tokens.
    pub fn penalty(&self, n: u32) -> f32 {
        let e = n.saturating_sub(self.allowed_len.max(1)).min(64) as i32;
        (self.multiplier * self.base.powi(e)).min(MAX_PENALTY)
    }

    /// Match lengths past this one give the same (clamped) penalty: the match search stops there.
    fn cap(&self) -> usize {
        let mut n = self.allowed_len.max(1);
        while n < self.allowed_len.max(1).saturating_add(64) && self.penalty(n) < MAX_PENALTY && self.base > 1.0 {
            n += 1;
        }
        n as usize
    }
}

/// Largest DRY penalty subtracted from a logit.
pub const MAX_PENALTY: f32 = 30.0;
/// DRY entries per row written to the GPU (the largest penalties).
pub const MAX_ENTRIES: usize = 16;
/// Longest loop-stop period in tokens.
pub const MAX_PERIOD: usize = 16;
/// Longest DRY loop period in tokens: an earlier occurrence further back is not a loop.
pub const MAX_DRY_PERIOD: usize = 64;

/// What the guard needs of a token's text.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(crate) struct Class {
    /// a DRY match never crosses it (newline, table pipe, chat special token)
    brk: bool,
    /// never penalized (whitespace only, table rule)
    exempt: bool,
    /// only `|`, `-`, `:` and whitespace (or whitespace only)
    rule: bool,
    /// only digits, `()[]{},.'"+-` and whitespace (or whitespace only)
    literal: bool,
    /// non-whitespace characters (UTF-8 lead bytes)
    chars: u32,
    /// the text is one ASCII punctuation character repeated (no whitespace)
    run: Option<u8>,
}

impl Class {
    pub(crate) fn of(b: &[u8]) -> Class {
        let special = (b.starts_with(b"<|") && b.ends_with(b"|>"))
            || matches!(
                b,
                b"<think>" | b"</think>" | b"<tool_call>" | b"</tool_call>" | b"<tool_response>" | b"</tool_response>"
            );
        let ws = |c: &u8| c.is_ascii_whitespace();
        let rule = b.iter().all(|c| ws(c) || matches!(c, b'|' | b'-' | b':'));
        let literal = b.iter().all(|c| ws(c) || c.is_ascii_digit() || b"()[]{},.'\"+-".contains(c));
        let run = match b.first() {
            Some(&c) if c.is_ascii_punctuation() && b.iter().all(|&x| x == c) => Some(c),
            _ => None,
        };
        Class {
            brk: special || b.contains(&b'\n') || b.contains(&b'|'),
            exempt: rule || literal,
            rule,
            literal,
            chars: b.iter().filter(|c| !ws(c) && !(0x80..0xC0).contains(*c)).count() as u32,
            run,
        }
    }
}

/// The tokens of the response so far (since its start or `</think>`), indexed for the DRY match, and the text state
/// that exempts code and tool calls.
#[derive(Debug, Clone, Default)]
pub struct History {
    toks: Vec<u32>,
    cls: Vec<Class>,
    /// token -> its positions in `toks`
    occ: HashMap<u32, Vec<u32>>,
    /// tokens up to and including the last breaker
    brk: usize,
    text: Text,
}

/// Code / tool-call state of the text.
#[derive(Debug, Clone, Default)]
struct Text {
    code: Script,
    tool: bool,
}

impl Text {
    fn push(&mut self, b: &[u8]) {
        match b {
            b"<tool_call>" => self.tool = true,
            b"</tool_call>" => self.tool = false,
            _ => self.code.push(b),
        }
    }

    /// inside code or a tool call: exempt from the DRY penalty
    fn exempt(&self) -> bool {
        self.tool || self.code.code()
    }
}

impl History {
    /// Appends an emitted token with its text.
    pub fn push(&mut self, token: u32, bytes: &[u8]) {
        if bytes == b"</think>" {
            *self = History::default();
            return;
        }
        let c = Class::of(bytes);
        let i = self.toks.len();
        self.toks.push(token);
        self.cls.push(c);
        self.occ.entry(token).or_default().push(i as u32);
        if c.brk {
            self.brk = i + 1;
        }
        self.text.push(bytes);
    }

    pub fn len(&self) -> usize {
        self.toks.len()
    }

    pub fn is_empty(&self) -> bool {
        self.toks.is_empty()
    }

    /// DRY penalties (token, amount) of the next token after the response plus `drafts` (token, text): at most
    /// [`MAX_ENTRIES`], largest first (ties: lower token first). Empty when the DRY penalty is off.
    pub fn penalties(&self, r: &Repeat, drafts: &[(u32, &[u8])]) -> Vec<(u32, f32)> {
        if !r.dry() {
            return Vec::new();
        }
        let h = self.toks.len();
        let mut text = None;
        let mut brk = self.brk;
        let mut dcls = Vec::with_capacity(drafts.len());
        for (k, &(_, b)) in drafts.iter().enumerate() {
            if b == b"</think>" {
                // the answer starts: a fresh history after the drafts
                let mut fresh = History::default();
                drafts[k + 1..].iter().for_each(|&(t, b)| fresh.push(t, b));
                return fresh.penalties(r, &[]);
            }
            let c = Class::of(b);
            if c.brk {
                brk = h + k + 1;
            }
            dcls.push(c);
            text.get_or_insert_with(|| self.text.clone()).push(b);
        }
        if text.as_ref().unwrap_or(&self.text).exempt() {
            return Vec::new();
        }
        let n = h + drafts.len();
        if n == 0 || brk == n {
            return Vec::new();
        }
        let at = |i: usize| if i < h { self.toks[i] } else { drafts[i - h].0 };
        let cls = |i: usize| if i < h { self.cls[i] } else { dcls[i - h] };
        let last = at(n - 1);
        // longest match first: the suffix after the last breaker, and no longer than the clamped penalty needs
        let cap = r.cap();
        let allowed = r.allowed_len.max(1) as usize;
        let mut best: Vec<(u32, usize)> = Vec::new();
        let earlier = self.occ.get(&last).map(|v| &v[..]).unwrap_or(&[]).iter().map(|&j| j as usize);
        let in_drafts = (h..n).filter(|&j| at(j) == last);
        for j in earlier.chain(in_drafts).filter(|&j| j + 1 < n && n - 1 - j <= MAX_DRY_PERIOD) {
            // a loop: the match covers the distance d back to j (the text repeats with period d)
            let d = n - 1 - j;
            let lim = cap.max(d).min(n - brk);
            let mut len = 1;
            while len < lim && len <= j && at(j - len) == at(n - 1 - len) {
                len += 1;
            }
            let c = cls(j + 1);
            if len < d || len < allowed || c.exempt || c.brk {
                continue;
            }
            let t = at(j + 1);
            match best.iter_mut().find(|b| b.0 == t) {
                Some(b) => b.1 = b.1.max(len),
                None => best.push((t, len)),
            }
        }
        let mut out: Vec<(u32, f32)> = best.into_iter().map(|(t, len)| (t, r.penalty(len as u32))).collect();
        out.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        out.truncate(MAX_ENTRIES);
        out
    }

    /// The loop stop: the period of the pattern the response ends in, repeated `reps` times in a row (4x inside code
    /// or a tool call) with at least 4 non-whitespace characters and not a table rule or a punctuation run; None:
    /// no loop (or `reps` 0).
    pub fn looped(&self, reps: u32) -> Option<usize> {
        if reps == 0 {
            return None;
        }
        let reps = reps as usize * if self.text.exempt() { 4 } else { 1 };
        let n = self.toks.len();
        'p: for p in 1..=MAX_PERIOD {
            // data ("[0, 0, 0, ...]"): 4x as many
            let lit = n >= p && self.cls[n - p..].iter().all(|c| c.literal);
            let reps = if lit && !self.text.exempt() { reps * 4 } else { reps };
            if n < p * reps {
                continue;
            }
            for i in n - p * (reps - 1)..n {
                if self.toks[i] != self.toks[i - p] {
                    continue 'p;
                }
            }
            let pat = &self.cls[n - p..];
            let chars: u32 = pat.iter().map(|c| c.chars).sum();
            let rule = pat.iter().all(|c| c.rule);
            let run = pat[0].run.is_some() && pat.iter().all(|c| c.run == pat[0].run);
            if chars >= 4 && !rule && !run {
                return Some(p);
            }
        }
        None
    }

    /// The last `n` tokens.
    pub fn tail(&self, n: usize) -> &[u32] {
        &self.toks[self.toks.len().saturating_sub(n)..]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ON: Repeat = Repeat { multiplier: 0.8, base: 1.75, allowed_len: 2, loop_stop: 8 };

    /// a history over word "tokens" (token id = index of the word in `vocab`, text = the word)
    struct W {
        vocab: Vec<String>,
        h: History,
    }

    impl W {
        fn new() -> W {
            W { vocab: Vec::new(), h: History::default() }
        }
        fn id(&mut self, w: &str) -> u32 {
            match self.vocab.iter().position(|v| v == w) {
                Some(i) => i as u32,
                None => {
                    self.vocab.push(w.to_string());
                    self.vocab.len() as u32 - 1
                }
            }
        }
        fn push(&mut self, words: &[&str]) -> &mut Self {
            for w in words {
                let t = self.id(w);
                self.h.push(t, w.as_bytes());
            }
            self
        }
        /// penalties by word
        fn pen(&self, r: &Repeat) -> Vec<(String, f32)> {
            self.h.penalties(r, &[]).into_iter().map(|(t, p)| (self.vocab[t as usize].clone(), p)).collect()
        }
        fn pen_of(&self, w: &str) -> f32 {
            self.pen(&ON).iter().find(|x| x.0 == w).map_or(0.0, |x| x.1)
        }
    }

    #[test]
    fn one_token_repeats() {
        let mut w = W::new();
        w.push(&["北京", "은", " Beijing"]);
        assert!(w.pen(&ON).is_empty());
        w.push(&[" Beijing"]);
        assert!(w.pen(&ON).is_empty(), "a repeat of one token is free");
        w.push(&[" Beijing"]);
        // "Beijing Beijing" repeated: the third would extend a 2-token repeat
        assert_eq!(w.pen(&ON), vec![(" Beijing".to_string(), 0.8)]);
        w.push(&[" Beijing"]);
        assert!((w.pen_of(" Beijing") - 0.8 * 1.75).abs() < 1e-6);
        for _ in 0..20 {
            w.push(&[" Beijing"]);
        }
        assert_eq!(w.pen_of(" Beijing"), MAX_PENALTY, "clamped");
    }

    #[test]
    fn multi_token_patterns() {
        let mut w = W::new();
        w.push(&["mod", "_x", "ab", "mod", "_x"]);
        assert!(w.pen(&ON).is_empty(), "\"mod _x\" again, not yet a loop (2 tokens back to a period of 3)");
        w.push(&["ab", "mod", "_x"]);
        // "mod _x ab mod _x ab mod _x": the suffix "mod _x ab mod _x" (n = 5) repeats with period 3
        assert!((w.pen_of("ab") - 0.8 * 1.75f32.powi(3)).abs() < 1e-5);
        let mut w = W::new();
        w.push(&["**", "big", "**", " ---", " **", "big", "**", " ---", " **", "big"]);
        assert!(w.pen_of("**") > 1.0);
        // repeats that are not loops are free: "a b" again after other text
        let mut w = W::new();
        w.push(&["a", "b", "c", "x", "a", "b", "d", "a", "b"]);
        assert!(w.pen(&ON).is_empty());
        let mut w = W::new();
        w.push(&["a", "b", "a", "b", "a"]);
        assert_eq!(w.pen(&ON), vec![("b".to_string(), 0.8 * 1.75)]);
    }

    #[test]
    fn breakers_reset_the_match() {
        let mut w = W::new();
        w.push(&["- ", "**", "이름", "**", ":\n", "- ", "**"]);
        // "- **" again on the next line: the structure of a list, not a loop
        assert!(w.pen(&ON).is_empty());
        let mut w = W::new();
        w.push(&["a", "b", "c", "\n", "c"]);
        // only "c" since the newline: 1 token, free
        assert!(w.pen(&ON).is_empty());
        w.push(&["<|im_end|>"]);
        assert!(w.pen(&ON).is_empty(), "special token: a breaker");
        // table cells repeat their structure: no match across a pipe (only the 2 tokens of this cell count)
        let mut w = W::new();
        w.push(&["|", " 약", " 2", "시간", " |", " 약", " 2", "시간", " |", " 약", " 2"]);
        assert!(w.pen(&ON).is_empty(), "table cells");
        let mut w = W::new();
        w.push(&["|", " 약", " 약", " 약", " 약"]);
        assert_eq!(w.pen(&ON), vec![(" 약".to_string(), 0.8 * 1.75)], "a loop inside a cell");
        let mut w = W::new();
        w.push(&["x", "y", "\n", "x", "y"]);
        assert!(w.pen(&ON).is_empty(), "a newline is never penalized");
        // a colon, quote and '*' are not breakers
        let mut w = W::new();
        w.push(&["ldb", ";", " ldb", ";", " ldb"]);
        assert_eq!(w.pen(&ON), vec![(";".to_string(), 0.8)]);
    }

    #[test]
    fn exempt_tokens_and_code() {
        let mut w = W::new();
        w.push(&["|", "---", "|", "---", "|", "---"]);
        assert!(w.pen(&ON).is_empty(), "table rules");
        let mut w = W::new();
        w.push(&["a", " ", "a", " ", "a"]);
        assert!(w.pen(&ON).is_empty(), "whitespace only");
        let mut w = W::new();
        w.push(&["[(", "4", ",", " 1", "),", " (", "4", ",", " 1", "),", " (", "4"]);
        assert!(w.pen(&ON).is_empty(), "literal data");
        let mut w = W::new();
        w.push(&["assert", " f", "('", "abc", "')", " ==", " '", "abc"]);
        assert!(w.pen(&ON).is_empty(), "a copy");
        let mut w = W::new();
        w.push(&["The", " name", " is", " Kim", ".", " The", " name", " is"]);
        assert!(w.pen(&ON).is_empty(), "a restated phrase");
        let mut w = W::new();
        w.push(&["```", "rust", "\n", "x", "=", "x", "=", "x"]);
        assert!(w.pen(&ON).is_empty(), "fenced code");
        w.push(&["\n", "```", "\n", "x", "=", "x", "=", "x"]);
        assert_eq!(w.pen(&ON), vec![("=".to_string(), 0.8 * 1.75)], "after the fence");
        let mut w = W::new();
        w.push(&["`", "a", ".", "a", ".", "a", "."]);
        assert!(w.pen(&ON).is_empty(), "inline code");
        let mut w = W::new();
        w.push(&["<tool_call>", "<", "parameter", "=", "x", "<", "parameter", "="]);
        assert!(w.pen(&ON).is_empty(), "tool call");
        w.push(&["</tool_call>", " ab", " ab", " ab"]);
        assert!(!w.pen(&ON).is_empty(), "after the tool call");
    }

    #[test]
    fn think_end_starts_fresh_and_off_is_empty() {
        let mut w = W::new();
        w.push(&["a", "b", "a", "b", "a"]);
        assert!(!w.pen(&ON).is_empty());
        assert!(w.pen(&Repeat { multiplier: 0.0, ..ON }).is_empty());
        w.push(&["</think>", "a", "b"]);
        assert!(w.pen(&ON).is_empty(), "the answer does not see the reasoning");
        assert_eq!(w.h.len(), 2);
    }

    #[test]
    fn drafts_equal_pushing_them() {
        let words = ["a", "b", "c", "\n", "a", "b", "c", "a", "`", "b", "a", "b", "</think>", "a", "b", "a", "b"];
        let mut w = W::new();
        let ids: Vec<u32> = words.iter().map(|x| w.id(x)).collect();
        for cut in 0..words.len() {
            for k in 0..=(words.len() - cut).min(7) {
                let mut base = History::default();
                (0..cut).for_each(|i| base.push(ids[i], words[i].as_bytes()));
                let drafts: Vec<(u32, &[u8])> = (cut..cut + k).map(|i| (ids[i], words[i].as_bytes())).collect();
                let mut full = base.clone();
                drafts.iter().for_each(|&(t, b)| full.push(t, b));
                let r = Repeat { allowed_len: 1, ..ON };
                assert_eq!(base.penalties(&r, &drafts), full.penalties(&r, &[]), "cut {cut} k {k}");
                assert_eq!(base.penalties(&ON, &drafts), full.penalties(&ON, &[]), "cut {cut} k {k}");
            }
        }
    }

    #[test]
    fn far_occurrences_are_not_loops() {
        let mut w = W::new();
        // "p q" followed by 30 different tokens, then "p q": no loop
        for i in 0..30 {
            let x = format!("t{i}");
            w.push(&["p", "q", &x]);
        }
        w.push(&["p", "q"]);
        assert!(w.pen(&ON).is_empty());
        // a period longer than MAX_DRY_PERIOD: not a loop
        let words: Vec<String> = (0..MAX_DRY_PERIOD + 1).map(|i| format!("w{i}")).collect();
        let ws: Vec<&str> = words.iter().map(|x| x.as_str()).collect();
        let mut w = W::new();
        w.push(&ws).push(&ws).push(&ws[..3]);
        assert!(w.pen(&ON).is_empty());
        let mut w = W::new();
        w.push(&ws[1..]).push(&ws[1..]).push(&ws[1..4]);
        assert_eq!(w.pen(&ON).len(), 1, "period MAX_DRY_PERIOD");
    }

    #[test]
    fn loop_stop() {
        let mut w = W::new();
        for _ in 0..7 {
            w.push(&[" Beijing"]);
        }
        assert_eq!(w.h.looped(8), None);
        w.push(&[" Beijing"]);
        assert_eq!(w.h.looped(8), Some(1));
        assert_eq!(w.h.looped(0), None, "off");
        // "ab ab ab": a 2-character pattern counts with period 2 (4 characters) after 16 tokens
        let mut w = W::new();
        for _ in 0..15 {
            w.push(&[" ab"]);
        }
        assert_eq!(w.h.looped(8), None);
        w.push(&[" ab"]);
        assert_eq!(w.h.looped(8), Some(2));
        // data ("11 11 11"): 4x
        let mut w = W::new();
        for _ in 0..63 {
            w.push(&[" 11"]);
        }
        assert_eq!(w.h.looped(8), None);
        w.push(&[" 11"]);
        assert_eq!(w.h.looped(8), Some(2));
        // multi-token pattern
        let mut w = W::new();
        for _ in 0..8 {
            w.push(&["ido", "는"]);
        }
        assert_eq!(w.h.looped(8), Some(2));
        // not stopped: table rules, a punctuation run, short text, a broken pattern
        for pat in [&["|", "---"][..], &["========"], &[" -", "-"], &[" ", "|", " ", "---"]] {
            let mut w = W::new();
            for _ in 0..40 {
                w.push(pat);
            }
            assert_eq!(w.h.looped(8), None, "{pat:?}");
        }
        // "** ** ...": 4 characters over 2 tokens, stopped after 16
        let mut w = W::new();
        for _ in 0..15 {
            w.push(&[" **"]);
        }
        assert_eq!(w.h.looped(8), None);
        w.push(&[" **"]);
        assert_eq!(w.h.looped(8), Some(2));
        let mut w = W::new();
        for i in 0..20 {
            w.push(&["abcd", if i == 15 { "x" } else { "y" }]);
        }
        assert_eq!(w.h.looped(8), None, "only 4 repeats since the break");
        // inside code: 4x
        let mut w = W::new();
        w.push(&["```", "\n"]);
        for _ in 0..31 {
            w.push(&["0x00,"]);
        }
        assert_eq!(w.h.looped(8), None);
        w.push(&["0x00,"]);
        assert_eq!(w.h.looped(8), Some(1));
    }

    /// Host cost on a 32K-token response with a skewed token distribution (frequent tokens: many occurrences).
    #[test]
    fn cost_32k() {
        let mut h = History::default();
        let mut x = 12345u64;
        let mut next = || {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            // ~1/4 of the tokens are one of 4 very frequent ones, the rest spread over 4000
            if (x >> 60) < 4 {
                (x >> 58) as u32 % 4
            } else {
                4 + ((x >> 33) % 4000) as u32
            }
        };
        for _ in 0..32768 {
            let t = next();
            h.push(t, if t % 50 == 0 { b"\n" } else { b"w" });
        }
        let n = 4000;
        let drafts: Vec<u32> = (0..n).map(|_| next()).collect();
        let t0 = std::time::Instant::now();
        let mut tot = 0;
        for &d in &drafts {
            // one draft: the cost of a row whose last token is d
            tot += h.penalties(&ON, &[(d, b"w")]).len();
        }
        let per = t0.elapsed().as_secs_f64() / n as f64;
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            std::hint::black_box(h.looped(8));
        }
        let stop = t0.elapsed().as_secs_f64() / n as f64;
        eprintln!("32K tokens: DRY {:.1} µs per row ({tot} entries), loop check {:.2} µs", per * 1e6, stop * 1e6);
        if !cfg!(debug_assertions) {
            assert!(per < 100e-6, "{per}");
        }
    }
}
