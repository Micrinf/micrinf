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

/// The text state of a response: fed the bytes of every emitted token (byte-level BPE: a character can be split over
/// tokens).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Script {
    /// incomplete UTF-8 sequence at the end of the last token
    pend: Vec<u8>,
    /// the last letter is Hangul
    hangul: bool,
    /// the last non-space character is an opening bracket
    opener: bool,
    fence: bool,
    inline: bool,
    /// backticks in the current run (its meaning is decided by the next other character)
    ticks: u32,
}

impl Script {
    /// The next token may be penalized if it starts a Latin word.
    pub fn penalize(&self) -> bool {
        self.hangul && !self.opener && !self.fence && !self.inline && self.ticks == 0
    }

    /// Inside a code fence or inline code, or right after a backtick run (engine/repeat.rs exempts code).
    pub fn code(&self) -> bool {
        self.fence || self.inline || self.ticks > 0
    }

    /// Flags of the rows of a pass whose row m follows the texts `drafts[..m]` (row 0: the text so far): the state
    /// plain decoding would have at each row.
    pub fn row_flags<'a, const N: usize>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> [bool; N] {
        let mut s = self.clone();
        let mut d = drafts.into_iter();
        std::array::from_fn(|m| {
            if m > 0 {
                if let Some(b) = d.next() {
                    s.push(b);
                }
            }
            s.penalize()
        })
    }

    /// The flag of a row that follows the texts `drafts` (all of them): as the last of [`Script::row_flags`].
    #[allow(dead_code)] // the CUDA engine includes this file and does not call it
    pub fn flag_after<'a>(&self, drafts: impl IntoIterator<Item = &'a [u8]>) -> bool {
        let mut s = self.clone();
        drafts.into_iter().for_each(|b| s.push(b));
        s.penalize()
    }

    /// Appends the text of an emitted token.
    pub fn push(&mut self, bytes: &[u8]) {
        if bytes == b"</think>" {
            *self = Script::default();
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
        if c.is_whitespace() {
            return;
        }
        self.opener = matches!(c, '(' | '（' | '[');
        if c.is_alphabetic() {
            self.hangul = is_hangul(c);
        }
    }
}

fn is_hangul(c: char) -> bool {
    matches!(c, '\u{AC00}'..='\u{D7A3}' | '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}'
        | '\u{D7B0}'..='\u{D7FF}')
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
