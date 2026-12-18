// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Script-switch penalty, host side: the text state of the response that decides, before each step, whether the
//! Latin-initial tokens are penalized (engine/penalty.rs applies the penalty on the GPU).
//!
//! Korean answers of this model sometimes switch into an English word mid-sentence ("멸치·again 다시마", "부추 1
//! bunch"). The penalty B is subtracted from the logit of every vocabulary-A token whose text, after leading
//! whitespace, starts with an ASCII letter, when:
//! - the last letter of the response so far is Hangul (digits, spaces, punctuation and markdown symbols are skipped:
//!   "멸치·", "1 " and "3" after Korean all count as Korean context). Once a Latin token is emitted the last letter
//!   is Latin and the penalty stops, so English phrases continue freely; Korean after English is never affected;
//! - the last non-space character is not an opening bracket `(`, `（` or `[` (glosses like "훈민정음(Hunminjeongeum)",
//!   "(UNESCO)", markdown links "[React 문서](...)");
//! - the position is outside code: not inside a fenced block (a run of >= 3 backticks toggles it) or inline code (a
//!   run of 1 or 2 backticks outside a fence toggles it; a newline closes it), and not right after a backtick run
//!   whose meaning the next character decides.
//!
//! The state starts fresh for every response (the prompt does not count) with no last letter, so a response that
//! starts in English is not affected; `</think>` starts it fresh again (the answer after the thinking).
//!
//! The foreign-script penalty F (global mode: its lm_head outputs every script) generalizes it: answers of that head
//! slip words of other scripts into a sentence ("결정을前的에", "에는 دسترسی가", "существующ한", Chinese in Japanese).
//! Every letter belongs to a script group ([`Group`]); after a letter of group G, under the same conditions as
//! above (not after an opening bracket, outside code), every token whose first letter is of another group, not
//! Latin (terms and names in Latin script are normal in every language; after Hangul the penalty B above covers
//! them), has F subtracted from its logit; a group the request allows ([`Foreign::allow`]: the groups of the request's
//! own text, chosen by the server) has only the weaker [`Foreign::weak`] subtracted (a request that quotes a word in
//! Han does not ask for Chinese sentences). One token of the new script and the penalty stops, as for B.
//!
//! Greek is the exception that keeps symbols safe: π, μm, α-helix, Σ, Δt and Ω are written in answers in every
//! language. A token counts as Greek only when it holds two or more Greek letters (a Greek word); a token with one is
//! no switch, in any context ([`token_group`]), and a single Greek letter does not become the last letter of the
//! response either (a Greek word does, from its second letter on).

/// The text state of a response: fed the bytes of every emitted token (byte-level BPE: a character can be split over
/// tokens).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Script {
    /// incomplete UTF-8 sequence at the end of the last token
    pend: Vec<u8>,
    /// the group of the last letter (0: none yet)
    last: u8,
    /// the last non-space character is an opening bracket
    opener: bool,
    /// the last character is a Greek letter (a single one is a symbol, not the last letter of the response)
    greek: bool,
    fence: bool,
    inline: bool,
    /// backticks in the current run (its meaning is decided by the next other character)
    ticks: u32,
    /// the groups of the request's own text ([`Foreign::allow`], bit g: group g): returning to one after a Latin or
    /// `Other` letter is no switch; kept when `</think>` starts the state fresh
    allow: u32,
}

impl Script {
    /// The next token may be penalized if it starts a Latin word.
    pub fn penalize(&self) -> bool {
        self.last == Group::Hangul as u8 && !self.opener && !self.code()
    }

    /// Sets the groups of the request's own text ([`Foreign::allow`]); call it before the first token.
    pub fn allow(&mut self, allow: u32) {
        self.allow = allow;
    }

    /// The groups whose initial tokens the next token is penalized for by the foreign-script penalty (bit g: group g):
    /// every penalizable group but the last letter's; after a Latin or `Other` letter ("Python" + "으로") also but
    /// the request's own groups, which are a return, not a switch. None at the start, after an opening bracket and
    /// in code.
    pub fn foreign(&self) -> u32 {
        if self.last == 0 || self.opener || self.code() {
            return 0;
        }
        let keep = if self.last == Group::Latin as u8 || self.last == Group::Other as u8 {
            self.allow
        } else {
            1 << self.last
        };
        FOREIGN & !keep
    }

    /// Inside a code fence or inline code, or right after a backtick run (engine/repeat.rs exempts code).
    pub fn code(&self) -> bool {
        self.fence || self.inline || self.ticks > 0
    }

    /// Flags of the rows of a pass whose row m follows the texts `drafts[..m]` (row 0: the text so far): the state
    /// plain decoding would have at each row.
    pub fn row_flags<'a, const N: usize>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> [bool; N] {
        self.rows(drafts, Script::penalize)
    }

    /// The foreign-script masks ([`Script::foreign`]) of the rows of such a pass.
    pub fn row_masks<'a, const N: usize>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> [u32; N] {
        self.rows(drafts, Script::foreign)
    }

    /// `f` of the state each row of a pass has: row m follows the texts `drafts[..m]`.
    fn rows<'a, T, const N: usize>(
        &self,
        drafts: impl IntoIterator<Item = &'a [u8]>,
        f: impl Fn(&Script) -> T,
    ) -> [T; N] {
        let mut s = self.clone();
        let mut d = drafts.into_iter();
        std::array::from_fn(|m| {
            if m > 0 {
                if let Some(b) = d.next() {
                    s.push(b);
                }
            }
            f(&s)
        })
    }

    /// The flag of a row that follows the texts `drafts` (all of them): as the last of [`Script::row_flags`].
    pub fn flag_after<'a>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> bool {
        self.after(drafts).penalize()
    }

    /// The foreign-script mask of a row that follows the texts `drafts` (all of them).
    pub fn mask_after<'a>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> u32 {
        self.after(drafts).foreign()
    }

    fn after<'a>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> Script {
        let mut s = self.clone();
        drafts.into_iter().for_each(|b| s.push(b));
        s
    }

    /// Appends the text of an emitted token.
    pub fn push(&mut self, bytes: &[u8]) {
        if bytes == b"</think>" {
            *self = Script { allow: self.allow, ..Script::default() };
            return;
        }
        self.pend.extend_from_slice(bytes);
        let buf = std::mem::take(&mut self.pend);
        let mut rest = &buf[..];
        loop {
            match std::str::from_utf8(rest) {
                Ok(s) => {
                    s.chars().for_each(|c| self.ch(c));
                    break;
                }
                Err(e) => {
                    let (ok, bad) = rest.split_at(e.valid_up_to());
                    // (valid up to valid_up_to: the check cannot fail; rare path, a token ending inside a character)
                    std::str::from_utf8(ok).unwrap_or_default().chars().for_each(|c| self.ch(c));
                    match e.error_len() {
                        // invalid bytes: skipped
                        Some(n) => rest = &bad[n..],
                        // incomplete at the end: kept for the next token
                        None => {
                            self.pend = bad.to_vec();
                            break;
                        }
                    }
                }
            }
        }
    }

    fn ch(&mut self, c: char) {
        if c == '`' {
            self.ticks += 1;
            self.opener = false;
            return;
        }
        if self.ticks >= 3 {
            if !self.inline {
                self.fence = !self.fence;
            }
        } else if self.ticks > 0 && !self.fence {
            self.inline = !self.inline;
        }
        self.ticks = 0;
        if c == '\n' {
            self.inline = false;
        }
        let after_greek = std::mem::take(&mut self.greek);
        if c.is_whitespace() {
            return;
        }
        self.opener = matches!(c, '(' | '（' | '[');
        if c.is_alphabetic() {
            let g = group_of(c as u32);
            self.greek = g == Group::Greek;
            if g != Group::Greek || after_greek {
                self.last = g as u8;
            }
        }
    }
}

/// The script group of a letter. `Other`: a letter of no group below: a token starting with one is never penalized,
/// and after one every group the request does not use counts as a switch (as after Latin).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Group {
    Hangul = 1,
    Latin = 2,
    /// Han and kana (Japanese writes both)
    Cjk = 3,
    Cyrillic = 4,
    Arabic = 5,
    Greek = 6,
    Hebrew = 7,
    Thai = 8,
    Devanagari = 9,
    Other = 10,
}

/// The groups the foreign-script penalty applies to (bit g: group g): all but Latin and Other.
pub const FOREIGN: u32 = (1 << Group::Hangul as u32)
    | (1 << Group::Cjk as u32)
    | (1 << Group::Cyrillic as u32)
    | (1 << Group::Arabic as u32)
    | (1 << Group::Greek as u32)
    | (1 << Group::Hebrew as u32)
    | (1 << Group::Thai as u32)
    | (1 << Group::Devanagari as u32);

/// Code point ranges of the groups (`Other`: none of them).
const RANGES: &[(u32, u32, Group)] = &[
    (0xAC00, 0xD7A3, Group::Hangul),
    (0x1100, 0x11FF, Group::Hangul),
    (0x3130, 0x318F, Group::Hangul),
    (0xA960, 0xA97F, Group::Hangul),
    (0xD7B0, 0xD7FF, Group::Hangul),
    (0x41, 0x5A, Group::Latin),
    (0x61, 0x7A, Group::Latin),
    (0xC0, 0x24F, Group::Latin),
    (0x1E00, 0x1EFF, Group::Latin),
    // 々 〆 〇, 〡-〩, 〱-〵, 〻 〼: letters of Japanese (and Chinese) text
    (0x3005, 0x3007, Group::Cjk),
    (0x3021, 0x3029, Group::Cjk),
    (0x3031, 0x3035, Group::Cjk),
    (0x303B, 0x303C, Group::Cjk),
    (0x3040, 0x30FF, Group::Cjk),
    (0x31F0, 0x31FF, Group::Cjk),
    (0x3400, 0x4DBF, Group::Cjk),
    (0x4E00, 0x9FFF, Group::Cjk),
    (0xF900, 0xFAFF, Group::Cjk),
    (0xFF66, 0xFF9F, Group::Cjk),
    (0x20000, 0x3FFFF, Group::Cjk),
    (0x400, 0x52F, Group::Cyrillic),
    (0x600, 0x6FF, Group::Arabic),
    (0x750, 0x77F, Group::Arabic),
    (0xFB50, 0xFDFF, Group::Arabic),
    (0xFE70, 0xFEFF, Group::Arabic),
    (0x370, 0x3FF, Group::Greek),
    (0x590, 0x5FF, Group::Hebrew),
    (0xE00, 0xE7F, Group::Thai),
    (0x900, 0x97F, Group::Devanagari),
];

/// The group of the code point of a letter.
fn group_of(c: u32) -> Group {
    RANGES.iter().find(|r| (r.0..=r.1).contains(&c)).map_or(Group::Other, |r| r.2)
}

/// The group a token starts a word of (0: none): its first non-space character if that is a letter, also after one
/// joining punctuation mark as [`latin_initial`]. Greek only counts for a token of two or more Greek letters: a token
/// with one ("π", "μm", "Δt", "α-") is a symbol of any language's text, group 0. A token that ends inside its first character (byte-level BPE)
/// counts when every code point it could begin lies in one group; a token that starts inside a character (a
/// continuation byte) is none: the token before it decided.
pub fn token_group(bytes: &[u8]) -> u8 {
    let mut rest = bytes.trim_ascii_start();
    if let (Some(b), Some(&n)) = (rest.first(), rest.get(1)) {
        if b"|./-,:;~^=+&".contains(b) && n >= 0x80 {
            rest = &rest[1..];
        }
    }
    let Some(&b0) = rest.first() else { return 0 };
    let len = match b0 {
        0x00..=0x7F => return if b0.is_ascii_alphabetic() { Group::Latin as u8 } else { 0 },
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return 0,
    };
    let have = rest.iter().take(len).take_while(|&&b| b >= 0x80).count();
    if have == len {
        let Some(c) = std::str::from_utf8(&rest[..len]).ok().and_then(|s| s.chars().next()) else { return 0 };
        if !c.is_alphabetic() {
            return 0;
        }
        let g = group_of(c as u32);
        if g == Group::Greek && greek_letters(&rest[len..]) == 0 {
            return 0;
        }
        return g as u8;
    }
    // the code points the bytes so far can begin: lo..=hi
    let lead = [0, 0, 0x1F, 0x0F, 0x07][len] & b0 as u32;
    let mut lo = lead;
    for &b in &rest[1..have] {
        lo = (lo << 6) | (b as u32 & 0x3F);
    }
    let missing = 6 * (len - have) as u32;
    let (lo, hi) = (lo << missing, (lo << missing) | ((1 << missing) - 1));
    match RANGES.iter().find(|r| r.0 <= lo && hi <= r.1) {
        // (a token that ends inside its first character holds one letter at most)
        Some(r) if r.2 != Group::Latin && r.2 != Group::Greek => r.2 as u8,
        _ => 0,
    }
}

/// The number of Greek letters in `bytes` (the rest of a token after its first letter).
fn greek_letters(bytes: &[u8]) -> usize {
    String::from_utf8_lossy(bytes).chars().filter(|&c| c.is_alphabetic() && group_of(c as u32) == Group::Greek).count()
}

/// The foreign-script penalty of a response: `penalty` F (0: off), the weaker `weak` of the groups in `allow` (bit g:
/// group g; the request's own scripts).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Foreign {
    pub penalty: f32,
    pub weak: f32,
    pub allow: u32,
}

impl Foreign {
    /// Off.
    pub const OFF: Foreign = Foreign { penalty: 0.0, weak: 0.0, allow: 0 };

    /// The amount subtracted from a token of group `g` in a row of mask `mask` (the kernels' rule).
    pub fn amount(&self, mask: u32, g: u8) -> f32 {
        if (mask >> g) & 1 == 0 {
            0.0
        } else if (self.allow >> g) & 1 != 0 {
            self.weak
        } else {
            self.penalty
        }
    }

    /// The groups of the letters of `text` (bit g: group g), for [`Foreign::allow`].
    pub fn groups_of(text: &str) -> u32 {
        text.chars().filter(|c| c.is_alphabetic()).fold(0, |a, c| a | 1 << group_of(c as u32) as u32)
    }
}

/// The token's text starts with an ASCII letter after leading whitespace, or after one joining punctuation mark
/// (`|unique`, `.removeEventListener`, `/apple`, `-simple`: tokens that glue an English word onto Korean text; the
/// tokens the penalty applies to). Brackets, quotes, backticks, `_` and `*` are not joining marks, so `(Hunmin…`,
/// `` `useEffect` ``, `"React"`, `snake_case` and `**Bold**` pieces are left alone.
pub fn latin_initial(bytes: &[u8]) -> bool {
    let mut it = bytes.iter().skip_while(|b| b.is_ascii_whitespace());
    match it.next() {
        Some(b) if b.is_ascii_alphabetic() => true,
        Some(b) if b"|./-,:;~^=+&".contains(b) => it.next().is_some_and(|c| c.is_ascii_alphabetic()),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// the state after `pieces` (one token each)
    fn after(pieces: &[&str]) -> Script {
        let mut s = Script::default();
        pieces.iter().for_each(|p| s.push(p.as_bytes()));
        s
    }

    fn pen(text: &str) -> bool {
        after(&[text]).penalize()
    }

    #[test]
    fn last_letter_hangul() {
        assert!(!pen(""), "response start");
        assert!(pen("멸치"));
        assert!(pen("멸치·"));
        assert!(pen("부추 1 "));
        assert!(pen("부추 3"));
        assert!(pen("세계적으로도 "));
        assert!(pen("**요약**\n\n- "));
        assert!(pen("ㅋㅋ "));
        assert!(!pen("Hello "), "English answer");
        assert!(!pen("멸치 again "), "a Latin word was emitted: English continues");
        assert!(!pen("Python에서 list"));
        assert!(pen("Python에서 "));
        assert!(!pen("漢字 "), "Hanja");
        assert!(!pen("Δ "), "other letters");
    }

    #[test]
    fn foreign_groups() {
        let f = |text: &str| after(&[text]).foreign();
        let bit = |g: Group| 1u32 << g as u32;
        assert_eq!(f(""), 0, "response start");
        // the switches of the global head's answers
        for (before, to) in
            [("결정을", Group::Cjk), ("에는 ", Group::Arabic), ("있어요.\n", Group::Cyrillic), ("시간 ", Group::Cjk)]
        {
            assert_ne!(f(before) & bit(to), 0, "{before}");
        }
        let ko = f("한국어 ");
        assert_eq!(ko & bit(Group::Hangul), 0, "its own group");
        assert_eq!(ko & bit(Group::Latin), 0, "Latin is B's");
        let fo = Foreign { penalty: 4.0, weak: 1.0, allow: bit(Group::Cjk) };
        assert_eq!(fo.amount(ko, Group::Cjk as u8), 1.0, "allowed by the request: the weak amount");
        assert_eq!(fo.amount(ko, Group::Cyrillic as u8), 4.0);
        assert_eq!(fo.amount(ko, Group::Hangul as u8), 0.0);
        assert_ne!(f("The answer ") & bit(Group::Cjk), 0, "English to Chinese");
        assert_ne!(f("日本の四季は ") & bit(Group::Cyrillic), 0, "Japanese to Cyrillic");
        assert_eq!(f("日本の四季は ") & bit(Group::Cjk), 0, "kana and Han are one group");
        assert_eq!(f("気温は徐々") & bit(Group::Cjk), 0, "々 is a Japanese letter");
        assert_eq!(f("훈민정음("), 0, "after an opening bracket");
        assert_eq!(f("예:\n```\nx = 1 # "), 0, "in code");
        assert_eq!(f("Δ ") & bit(Group::Greek), 0);
        // Greek symbols are no switch: a single Greek letter is not the last letter of the response
        for before in ["원의 넓이는 π", "원의 넓이는 π ", "단위는 μ", "Explain Ω", "Δt를 "] {
            let m = f(before);
            assert_eq!(m, f(&before.replace(['π', 'μ', 'Ω', 'Δ'], "")), "{before}: as without the symbol");
        }
        assert_ne!(f("원의 넓이는 π를 ") & bit(Group::Cjk), 0, "Korean continues after a symbol");
        assert_ne!(f("원의 넓이는 π ") & bit(Group::Cyrillic), 0, "still foreign");
        assert!(pen("원의 넓이는 π"), "Hangul stays the last letter: B still applies");
        assert_ne!(f("Ελλάδα ") & bit(Group::Cyrillic), 0, "a Greek word is the last letter");
        assert_eq!(f("Ελλάδα ") & bit(Group::Greek), 0);
        assert_ne!(f("원의 ") & bit(Group::Greek), 0, "after Hangul Greek is foreign");
        assert_ne!(f("The answer ") & bit(Group::Greek), 0, "after Latin too");
        // amounts: a Greek word is penalized (F, or the weak share when the request has Greek), a symbol never
        let (ko, en) = (f("한국어 "), f("The answer "));
        let amount = |fo: Foreign, mask: u32, t: &str| fo.amount(mask, token_group(t.as_bytes()));
        for (fo, w) in [
            (Foreign { penalty: 4.0, weak: 1.0, allow: 0 }, 4.0),
            (Foreign { penalty: 4.0, weak: 1.0, allow: bit(Group::Greek) }, 1.0),
        ] {
            for mask in [ko, en] {
                assert_eq!(amount(fo, mask, " λόγος"), w, "a Greek word");
                for sym in ["π", " μm", "Δt", "Ω", "α-", " Σ"] {
                    assert_eq!(amount(fo, mask, sym), 0.0, "{sym}");
                }
            }
        }
        // returning to the request's own script after a Latin word or digits is no switch
        let mut ko = Script::default();
        ko.allow(bit(Group::Hangul) | bit(Group::Latin));
        ko.push("파이썬 Python".as_bytes());
        assert_eq!(ko.foreign() & bit(Group::Hangul), 0, "Python + 으로");
        assert_ne!(ko.foreign() & bit(Group::Cjk), 0, "Han is still foreign");
        ko.push(" 3".as_bytes());
        assert_eq!(ko.foreign() & bit(Group::Hangul), 0, "digits do not change the last letter");
        let mut ja = Script::default();
        ja.allow(bit(Group::Cjk) | bit(Group::Latin));
        ja.push("APIの".as_bytes());
        assert_eq!(ja.foreign() & bit(Group::Cjk), 0, "の after API");
        ja.push("Ա".as_bytes());
        assert_eq!(ja.foreign() & bit(Group::Cjk), 0, "after a letter of no group (Armenian)");
        let mut mixed = Script::default();
        mixed.allow(bit(Group::Cjk) | bit(Group::Hangul));
        mixed.push("한국어 ".as_bytes());
        assert_ne!(mixed.foreign() & bit(Group::Cjk), 0, "from another non-Latin script: the weak share stays");
        mixed.push("</think>x".as_bytes());
        assert_eq!(mixed.foreign() & bit(Group::Cjk), 0, "the allowed groups survive </think>");
        assert_eq!(Foreign::groups_of("學校의 뜻 abc"), bit(Group::Cjk) | bit(Group::Hangul) | bit(Group::Latin));
    }

    #[test]
    fn token_groups() {
        let g = |b: &[u8]| token_group(b);
        assert_eq!(g("前的".as_bytes()), Group::Cjk as u8);
        assert_eq!(g(" дела".as_bytes()), Group::Cyrillic as u8);
        assert_eq!(g("دسترسی".as_bytes()), Group::Arabic as u8);
        assert_eq!(g("の".as_bytes()), Group::Cjk as u8);
        assert_eq!(g("々".as_bytes()), Group::Cjk as u8);
        assert_eq!(g("한국".as_bytes()), Group::Hangul as u8);
        assert_eq!(g(b"again"), Group::Latin as u8);
        // Greek: a word is a switch, a single letter (a symbol) is none
        for t in [" λόγος", "Ελλάδα", "αβ", " ΔΣ", "-λόγος"] {
            assert_eq!(g(t.as_bytes()), Group::Greek as u8, "{t}");
        }
        for t in ["π", " π", "μm", " Δt", "Ω", "α-", "α-helix", " Σ", "Δ=", "μ,", " Ω)", "θ1", "(π"] {
            assert_eq!(g(t.as_bytes()), 0, "{t}");
        }
        assert_eq!(g(b"\xCE"), 0, "the first byte of a Greek letter");
        assert_eq!(g(b"\xCF"), 0);
        assert_eq!(g(",故事".as_bytes()), Group::Cjk as u8, "after a joining mark");
        // the first two bytes of 前 (E5 89 8D): U+5240..U+527F, all Han
        assert_eq!(g(b"\xE5\x89"), Group::Cjk as u8);
        assert_eq!(g(b"\xE5"), Group::Cjk as u8, "U+5000..U+5FFF");
        // E3 alone: U+3000..U+3FFF holds punctuation, kana and Hangul jamo: none
        assert_eq!(g(b"\xE3"), 0);
        assert_eq!(g(b"\xD0"), Group::Cyrillic as u8);
        for b in
            [&b" 1"[..], b"(", b"", "。".as_bytes(), "「".as_bytes(), "🌸".as_bytes(), b"\x89\x8D", "〜".as_bytes()]
        {
            assert_eq!(g(b), 0, "{b:?}");
        }
    }

    #[test]
    fn opening_brackets() {
        assert!(!pen("훈민정음("));
        assert!(!pen("훈민정음 ( "));
        assert!(!pen("유네스코（"));
        assert!(!pen("참고: ["));
        assert!(pen("훈민정음(1443)"), "only right after the bracket");
        assert!(pen("세종) "));
    }

    #[test]
    fn code() {
        assert!(!pen("예제:\n```"), "a backtick run: the next character decides");
        assert!(!pen("예제:\n```python\nx = 1 # 주석 "), "inside a fence");
        assert!(pen("예제:\n```python\nx = 1\n```\n\n위 코드는 "), "after the fence");
        assert!(!pen("함수 `"));
        assert!(!pen("함수 `함수 "), "inside inline code");
        assert!(pen("함수 `map`을 "));
        assert!(pen("함수 ``map``을 "), "double backticks");
        assert!(pen("열린 `코드\n다음 줄 "), "a newline closes inline code");
        assert!(!pen("```\n`한 "), "single backticks inside a fence stay in the fence");
        assert!(pen("```\n`한\n```\n한 "));
    }

    #[test]
    fn split_utf8_and_think() {
        // "한" = ED 95 9C split over tokens
        let mut s = Script::default();
        s.push(b"\xED\x95");
        assert!(!s.penalize());
        s.push(b"\x9C ");
        assert!(s.penalize());
        s.push(b"</think>");
        assert_eq!(s, Script::default());
        assert!(after(&["가", "\u{2}", "\u{FFFD}"]).penalize());
        s.push(b"\xFF\xFE");
        assert!(!s.penalize());
    }

    #[test]
    fn latin_tokens() {
        for t in [
            &b"again"[..],
            b" bunch",
            b"\n\nThe",
            b"Z",
            b"\tx",
            b"|unique",
            b".removeEventListener",
            b"/apple",
            b"-simple",
        ] {
            assert!(latin_initial(t), "{t:?}");
        }
        for t in [
            &b" 1"[..],
            b"(",
            b" ",
            b"",
            "다시".as_bytes(),
            b"<think>",
            b"_id",
            b"\xC3\xA9t\xC3\xA9",
            b"(Hun",
            b"`use",
            b"\"React",
            b"**Bold",
            b"- Item",
            b"|",
            b".5",
        ] {
            assert!(!latin_initial(t), "{t:?}");
        }
    }
}
