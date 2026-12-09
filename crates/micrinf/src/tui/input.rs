//! Multi-line input editor. Text is a list of chars with a cursor index; layout wraps by display width (wide
//! characters such as Hangul take two columns), so the terminal cursor — and with it the IME pre-edit /
//! candidate window — sits exactly where the next character goes.
//!
//! IME input: the terminal composes Hangul (or any IME text) itself and only sends the committed characters,
//! which arrive as ordinary `KeyCode::Char` key presses (or as a bracketed paste); both are inserted as-is.
use ratatui::crossterm::event::{KeyCode, KeyEvent, KeyModifiers};

use super::markdown::char_width;

#[derive(Debug, Default, Clone)]
pub struct InputBox {
    chars: Vec<char>,
    cursor: usize,
    /// text width of the box at the last render (for ↑/↓ over wrapped rows)
    pub width: usize,
}

impl InputBox {
    pub fn new() -> Self {
        Self { chars: vec![], cursor: 0, width: 80 }
    }

    pub fn text(&self) -> String {
        self.chars.iter().collect()
    }

    pub fn is_empty(&self) -> bool {
        self.chars.is_empty()
    }

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn clear(&mut self) {
        self.chars.clear();
        self.cursor = 0;
    }

    pub fn set_text(&mut self, s: &str) {
        self.chars = s.chars().collect();
        self.cursor = self.chars.len();
    }

    pub fn insert_char(&mut self, c: char) {
        if c == '\t' {
            self.insert_str("    ");
            return;
        }
        if c.is_control() && c != '\n' {
            return;
        }
        self.chars.insert(self.cursor, c);
        self.cursor += 1;
    }

    /// Paste: CRLF / CR become LF, other control characters are dropped.
    pub fn insert_str(&mut self, s: &str) {
        let s = s.replace("\r\n", "\n").replace('\r', "\n");
        for c in s.chars() {
            if c == '\t' {
                for _ in 0..4 {
                    self.chars.insert(self.cursor, ' ');
                    self.cursor += 1;
                }
            } else if c == '\n' || !c.is_control() {
                self.chars.insert(self.cursor, c);
                self.cursor += 1;
            }
        }
    }

    pub fn newline(&mut self) {
        self.insert_char('\n');
    }

    /// The char before the cursor.
    pub fn prev_char(&self) -> Option<char> {
        self.cursor.checked_sub(1).map(|i| self.chars[i])
    }

    pub fn backspace(&mut self) {
        if self.cursor > 0 {
            self.cursor -= 1;
            self.chars.remove(self.cursor);
        }
    }

    pub fn delete(&mut self) {
        if self.cursor < self.chars.len() {
            self.chars.remove(self.cursor);
        }
    }

    fn line_start(&self) -> usize {
        self.chars[..self.cursor].iter().rposition(|&c| c == '\n').map(|i| i + 1).unwrap_or(0)
    }

    fn line_end(&self) -> usize {
        self.chars[self.cursor..].iter().position(|&c| c == '\n').map(|i| self.cursor + i).unwrap_or(self.chars.len())
    }

    fn word_left(&self) -> usize {
        let mut i = self.cursor;
        while i > 0 && self.chars[i - 1].is_whitespace() {
            i -= 1;
        }
        while i > 0 && !self.chars[i - 1].is_whitespace() {
            i -= 1;
        }
        i
    }

    fn word_right(&self) -> usize {
        let n = self.chars.len();
        let mut i = self.cursor;
        while i < n && self.chars[i].is_whitespace() {
            i += 1;
        }
        while i < n && !self.chars[i].is_whitespace() {
            i += 1;
        }
        i
    }

    /// Cursor position (row, col) for every cursor index 0..=len, wrapping at `width - 1` columns (one column
    /// stays free for the cursor at the end of a full row).
    pub fn positions(&self, width: usize) -> Vec<(usize, usize)> {
        let wrap = width.saturating_sub(1).max(2);
        let mut pos = Vec::with_capacity(self.chars.len() + 1);
        let (mut row, mut col) = (0usize, 0usize);
        for &c in &self.chars {
            if c == '\n' {
                pos.push((row, col));
                row += 1;
                col = 0;
                continue;
            }
            let w = char_width(c);
            if col + w > wrap && col > 0 {
                row += 1;
                col = 0;
            }
            pos.push((row, col));
            col += w;
        }
        pos.push((row, col));
        pos
    }

    /// Visual rows (wrapped) and the cursor (row, col).
    pub fn layout(&self, width: usize) -> (Vec<String>, (usize, usize)) {
        let pos = self.positions(width);
        let n_rows = pos.last().map(|p| p.0 + 1).unwrap_or(1);
        let mut rows = vec![String::new(); n_rows];
        for (i, &c) in self.chars.iter().enumerate() {
            if c != '\n' {
                rows[pos[i].0].push(c);
            }
        }
        (rows, pos[self.cursor])
    }

    /// Move to the previous / next visual row; false at the first / last row.
    fn move_vertical(&mut self, down: bool) -> bool {
        let pos = self.positions(self.width.max(3));
        let (row, col) = pos[self.cursor];
        let target = if down {
            row + 1
        } else if row == 0 {
            return false;
        } else {
            row - 1
        };
        let in_row: Vec<usize> = (0..pos.len()).filter(|&i| pos[i].0 == target).collect();
        let Some(&last) = in_row.last() else { return false };
        // the rightmost index in the target row whose column does not exceed the current column
        self.cursor = in_row.iter().copied().rfind(|&i| pos[i].1 <= col).unwrap_or(last);
        // never land after a row's wrap point on the next row's first char when the row is shorter: fine as is
        let _ = last;
        true
    }

    pub fn move_up(&mut self) -> bool {
        self.move_vertical(false)
    }

    pub fn move_down(&mut self) -> bool {
        self.move_vertical(true)
    }

    /// Editing keys. Returns false if the key is not an editing key (the caller handles it).
    pub fn handle_key(&mut self, k: &KeyEvent) -> bool {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let alt = k.modifiers.contains(KeyModifiers::ALT);
        match k.code {
            // text: plain or shifted chars (AltGr = Ctrl+Alt on some platforms also types text)
            KeyCode::Char(c) if (!ctrl && !alt) || (ctrl && alt) => self.insert_char(c),
            KeyCode::Char('a') if ctrl => self.cursor = self.line_start(),
            KeyCode::Char('e') if ctrl => self.cursor = self.line_end(),
            KeyCode::Char('b') if ctrl => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Char('f') if ctrl => self.cursor = (self.cursor + 1).min(self.chars.len()),
            KeyCode::Char('b') if alt => self.cursor = self.word_left(),
            KeyCode::Char('f') if alt => self.cursor = self.word_right(),
            KeyCode::Char('u') if ctrl => {
                let s = self.line_start();
                self.chars.drain(s..self.cursor);
                self.cursor = s;
            }
            KeyCode::Char('k') if ctrl => {
                let e = self.line_end();
                if e == self.cursor && e < self.chars.len() {
                    self.chars.remove(e); // at line end: join with the next line
                } else {
                    self.chars.drain(self.cursor..e);
                }
            }
            KeyCode::Char('w') if ctrl => {
                let s = self.word_left();
                self.chars.drain(s..self.cursor);
                self.cursor = s;
            }
            KeyCode::Char('h') if ctrl => self.backspace(),
            KeyCode::Backspace if alt || ctrl => {
                let s = self.word_left();
                self.chars.drain(s..self.cursor);
                self.cursor = s;
            }
            KeyCode::Backspace => self.backspace(),
            KeyCode::Delete => self.delete(),
            KeyCode::Left if alt || ctrl => self.cursor = self.word_left(),
            KeyCode::Right if alt || ctrl => self.cursor = self.word_right(),
            KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Right => self.cursor = (self.cursor + 1).min(self.chars.len()),
            KeyCode::Home => self.cursor = self.line_start(),
            KeyCode::End => self.cursor = self.line_end(),
            KeyCode::Tab => self.insert_str("    "),
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::crossterm::event::{KeyEventKind, KeyEventState};

    fn key(code: KeyCode, m: KeyModifiers) -> KeyEvent {
        KeyEvent { code, modifiers: m, kind: KeyEventKind::Press, state: KeyEventState::NONE }
    }

    #[test]
    fn composed_hangul_arrives_as_chars() {
        // A Korean IME commits whole syllables; the terminal sends them as UTF-8 text, which crossterm reports
        // as Char key presses (sometimes with SHIFT when the IME used it).
        let mut b = InputBox::new();
        for c in "안녕하세요".chars() {
            assert!(b.handle_key(&key(KeyCode::Char(c), KeyModifiers::NONE)));
        }
        assert!(b.handle_key(&key(KeyCode::Char(' '), KeyModifiers::NONE)));
        assert!(b.handle_key(&key(KeyCode::Char('ㅋ'), KeyModifiers::SHIFT)));
        assert_eq!(b.text(), "안녕하세요 ㅋ");
        // each syllable is two columns wide: cursor after 5 syllables + space + jamo
        assert_eq!(b.layout(80).1, (0, 13));
        b.handle_key(&key(KeyCode::Backspace, KeyModifiers::NONE));
        b.handle_key(&key(KeyCode::Left, KeyModifiers::NONE));
        b.handle_key(&key(KeyCode::Char('!'), KeyModifiers::SHIFT));
        assert_eq!(b.text(), "안녕하세요! ");
        // pasted text (bracketed paste) with CRLF
        b.clear();
        b.insert_str("한국어\r\n입력\tok");
        assert_eq!(b.text(), "한국어\n입력    ok");
    }

    #[test]
    fn wraps_wide_chars_and_moves_vertically() {
        let mut b = InputBox::new();
        b.width = 9; // wraps at 8 columns
        b.insert_str("가나다라마바");
        let (rows, cur) = b.layout(9);
        assert_eq!(rows, vec!["가나다라", "마바"]);
        assert_eq!(cur, (1, 4));
        assert!(b.move_up());
        assert_eq!(b.cursor(), 2);
        assert!(!b.move_up());
        assert!(b.move_down());
        assert_eq!(b.cursor(), 6);
        assert!(!b.move_down());
        b.newline();
        b.insert_str("abc");
        let (rows, cur) = b.layout(9);
        assert_eq!(rows, vec!["가나다라", "마바", "abc"]);
        assert_eq!(cur, (2, 3));
    }

    #[test]
    fn editing_keys() {
        let mut b = InputBox::new();
        b.insert_str("hello world\nsecond");
        b.handle_key(&key(KeyCode::Char('w'), KeyModifiers::CONTROL));
        assert_eq!(b.text(), "hello world\n");
        b.handle_key(&key(KeyCode::Up, KeyModifiers::NONE)); // not an editing key
        b.handle_key(&key(KeyCode::Char('a'), KeyModifiers::CONTROL));
        assert_eq!(b.cursor(), 12);
        b.handle_key(&key(KeyCode::Backspace, KeyModifiers::NONE));
        assert_eq!(b.text(), "hello world");
        b.handle_key(&key(KeyCode::Char('u'), KeyModifiers::CONTROL));
        assert_eq!(b.text(), "");
        // control characters never enter the buffer
        b.insert_str("a\x1bb");
        assert_eq!(b.text(), "ab");
        assert!(!b.handle_key(&key(KeyCode::Char('c'), KeyModifiers::CONTROL)));
    }
}
