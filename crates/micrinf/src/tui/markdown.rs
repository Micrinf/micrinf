//! Small, forgiving Markdown → styled terminal lines renderer with word wrapping (display-width aware, so Hangul
//! and other wide characters wrap correctly). Supports fenced code blocks (also unterminated, while streaming),
//! headings, bullet / numbered / task lists, block quotes, rules, tables (passed through) and inline `code`,
//! **bold**, *italic*, ~~strike~~ and [links](url). Anything it does not understand is shown as plain text.
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::UnicodeWidthChar;

/// A run of text with one style.
pub type Seg = (String, Style);

pub fn char_width(c: char) -> usize {
    UnicodeWidthChar::width(c).unwrap_or(0)
}

pub fn str_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}

/// Make text safe for the terminal: tabs become 4 spaces, other control characters (ESC, CR, ...) are dropped so
/// model output can never emit terminal escape sequences.
pub fn sanitize(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\t' => out.push_str("    "),
            '\n' => out.push('\n'),
            c if c.is_control() => {}
            c => out.push(c),
        }
    }
    out
}

pub fn code_style() -> Style {
    Style::default().fg(Color::Yellow)
}

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn line_from(segs: Vec<(char, Style)>, prefix: &[Seg]) -> Line<'static> {
    let mut spans: Vec<Span<'static>> = prefix.iter().map(|(t, s)| Span::styled(t.clone(), *s)).collect();
    let mut cur = String::new();
    let mut cur_style: Option<Style> = None;
    for (c, st) in segs {
        if cur_style != Some(st) {
            if let Some(s) = cur_style {
                if !cur.is_empty() {
                    spans.push(Span::styled(std::mem::take(&mut cur), s));
                }
            }
            cur_style = Some(st);
        }
        cur.push(c);
    }
    if let Some(s) = cur_style {
        if !cur.is_empty() {
            spans.push(Span::styled(cur, s));
        }
    }
    Line::from(spans)
}

/// Greedy word wrap of `segs` (no newlines) to `width` columns. The first row starts with `first_prefix`, the
/// following rows with `cont_prefix`. Words longer than a row are broken by character.
pub fn wrap(segs: &[Seg], width: usize, first_prefix: &[Seg], cont_prefix: &[Seg]) -> Vec<Line<'static>> {
    let chars: Vec<(char, Style)> = segs.iter().flat_map(|(t, s)| t.chars().map(move |c| (c, *s))).collect();
    let pw1: usize = first_prefix.iter().map(|(t, _)| str_width(t)).sum();
    let pw2: usize = cont_prefix.iter().map(|(t, _)| str_width(t)).sum();
    let avail1 = width.saturating_sub(pw1).max(1);
    let avail2 = width.saturating_sub(pw2).max(1);
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut cur: Vec<(char, Style)> = Vec::new();
    let mut cur_w = 0usize;
    let push = |lines: &mut Vec<Line<'static>>, cur: &mut Vec<(char, Style)>| {
        while cur.last().map(|(c, _)| *c == ' ').unwrap_or(false) {
            cur.pop();
        }
        let prefix = if lines.is_empty() { first_prefix } else { cont_prefix };
        lines.push(line_from(std::mem::take(cur), prefix));
    };
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j < n && chars[j].0 != ' ' {
            j += 1;
        }
        let mut k = j;
        while k < n && chars[k].0 == ' ' {
            k += 1;
        }
        let word_w: usize = chars[i..j].iter().map(|(c, _)| char_width(*c)).sum();
        let space_w = k - j;
        let avail = if lines.is_empty() { avail1 } else { avail2 };
        if cur_w + word_w <= avail {
            cur.extend_from_slice(&chars[i..k]);
            cur_w += word_w + space_w;
            i = k;
        } else if cur_w > 0 {
            push(&mut lines, &mut cur);
            cur_w = 0;
            // drop the spaces that caused nothing; retry the word on a fresh row
        } else {
            // a word longer than the row: break it
            let mut w = 0;
            let mut m = i;
            while m < j {
                let cw = char_width(chars[m].0);
                if w + cw > avail && m > i {
                    break;
                }
                w += cw;
                m += 1;
            }
            cur.extend_from_slice(&chars[i..m]);
            push(&mut lines, &mut cur);
            cur_w = 0;
            i = m;
        }
    }
    if !cur.is_empty() || lines.is_empty() {
        push(&mut lines, &mut cur);
    }
    lines
}

/// Hard wrap by character (code: keeps all spaces).
pub fn wrap_chars(text: &str, style: Style, width: usize, prefix: &[Seg]) -> Vec<Line<'static>> {
    let pw: usize = prefix.iter().map(|(t, _)| str_width(t)).sum();
    let avail = width.saturating_sub(pw).max(1);
    let mut lines = Vec::new();
    let mut cur: Vec<(char, Style)> = Vec::new();
    let mut w = 0;
    for c in text.chars() {
        let cw = char_width(c);
        if w + cw > avail && !cur.is_empty() {
            lines.push(line_from(std::mem::take(&mut cur), prefix));
            w = 0;
        }
        cur.push((c, style));
        w += cw;
    }
    lines.push(line_from(cur, prefix));
    lines
}

/// Inline Markdown spans of one line.
pub fn inline(s: &str, base: Style) -> Vec<Seg> {
    let mut out: Vec<Seg> = Vec::new();
    let mut plain = String::new();
    let flush = |plain: &mut String, out: &mut Vec<Seg>| {
        if !plain.is_empty() {
            out.push((std::mem::take(plain), base));
        }
    };
    let b = s.as_bytes();
    let mut i = 0;
    while i < s.len() {
        let rest = &s[i..];
        // `code` (any run length; the closing run must match)
        if b[i] == b'`' {
            let run = rest.bytes().take_while(|&c| c == b'`').count();
            let fence = &rest[..run];
            if let Some(end) = rest[run..].find(fence) {
                let inner = &rest[run..run + end];
                if !inner.is_empty() {
                    flush(&mut plain, &mut out);
                    let inner = if inner.starts_with(' ') && inner.ends_with(' ') && inner.len() > 2 {
                        &inner[1..inner.len() - 1]
                    } else {
                        inner
                    };
                    out.push((inner.to_string(), base.patch(code_style())));
                    i += run + end + run;
                    continue;
                }
            }
            plain.push_str(fence);
            i += run;
            continue;
        }
        let delim = [("**", Modifier::BOLD), ("__", Modifier::BOLD), ("~~", Modifier::CROSSED_OUT)];
        let mut matched = false;
        for (d, m) in delim {
            if rest.starts_with(d) {
                if let Some(end) = rest[2..].find(d) {
                    let inner = &rest[2..2 + end];
                    if !inner.is_empty() && !inner.starts_with(' ') && !inner.ends_with(' ') {
                        flush(&mut plain, &mut out);
                        out.extend(inline(inner, base.add_modifier(m)));
                        i += 2 + end + 2;
                        matched = true;
                        break;
                    }
                }
            }
        }
        if matched {
            continue;
        }
        // *italic* (not `* ` bullets, not inside words like 2*3*4 when followed by space)
        if b[i] == b'*' && rest.len() > 1 && !rest[1..].starts_with([' ', '*']) {
            if let Some(end) = rest[1..].find('*') {
                let inner = &rest[1..1 + end];
                if !inner.is_empty() && !inner.ends_with(' ') {
                    flush(&mut plain, &mut out);
                    out.extend(inline(inner, base.add_modifier(Modifier::ITALIC)));
                    i += 1 + end + 1;
                    continue;
                }
            }
        }
        // [text](url)
        if b[i] == b'[' {
            if let Some(close) = rest.find("](") {
                if let Some(end) = rest[close + 2..].find(')') {
                    let text = &rest[1..close];
                    let url = &rest[close + 2..close + 2 + end];
                    if !text.is_empty() && !text.contains('[') && !url.contains(' ') {
                        flush(&mut plain, &mut out);
                        out.extend(inline(text, base.add_modifier(Modifier::UNDERLINED)));
                        if url != text {
                            out.push((format!(" ({url})"), base.patch(dim())));
                        }
                        i += close + 2 + end + 1;
                        continue;
                    }
                }
            }
        }
        let c = rest.chars().next().unwrap();
        plain.push(c);
        i += c.len_utf8();
    }
    flush(&mut plain, &mut out);
    out
}

/// Opening code fence: (fence char, run length, info string).
fn opening_fence(line: &str) -> Option<(char, usize, String)> {
    let t = line.trim_start();
    if line.len() - t.len() > 3 {
        return None;
    }
    let c = t.chars().next()?;
    if c != '`' && c != '~' {
        return None;
    }
    let run = t.chars().take_while(|&x| x == c).count();
    if run < 3 {
        return None;
    }
    let info = t[run..].trim();
    if c == '`' && info.contains('`') {
        return None;
    }
    Some((c, run, info.split_whitespace().next().unwrap_or("").to_string()))
}

fn is_closing_fence(line: &str, c: char, len: usize) -> bool {
    let t = line.trim();
    t.len() >= len && t.chars().all(|x| x == c)
}

fn heading(line: &str) -> Option<(usize, &str)> {
    let t = line.trim_start();
    let n = t.chars().take_while(|&c| c == '#').count();
    if (1..=6).contains(&n) && (t.len() == n || t[n..].starts_with(' ')) {
        Some((n, t[n..].trim().trim_end_matches('#').trim_end()))
    } else {
        None
    }
}

fn is_rule(line: &str) -> bool {
    let t: String = line.chars().filter(|c| !c.is_whitespace()).collect();
    t.len() >= 3 && (t.chars().all(|c| c == '-') || t.chars().all(|c| c == '*') || t.chars().all(|c| c == '_'))
}

/// List item: (indent columns, marker to show, rest).
fn list_item(line: &str) -> Option<(usize, String, &str)> {
    let t = line.trim_start_matches(' ');
    let indent = line.len() - t.len();
    for m in ["- ", "* ", "+ "] {
        if let Some(rest) = t.strip_prefix(m) {
            if let Some(r) = rest.strip_prefix("[ ] ") {
                return Some((indent, "☐ ".into(), r));
            }
            if let Some(r) = rest.strip_prefix("[x] ").or_else(|| rest.strip_prefix("[X] ")) {
                return Some((indent, "☑ ".into(), r));
            }
            return Some((indent, "• ".into(), rest));
        }
    }
    let digits = t.chars().take_while(|c| c.is_ascii_digit()).count();
    if (1..=9).contains(&digits) {
        let after = &t[digits..];
        if after.starts_with(". ") || after.starts_with(") ") {
            return Some((indent, format!("{}. ", &t[..digits]), &after[2..]));
        }
    }
    None
}

/// Render Markdown `text` to lines of at most `width` columns, every line starting with `indent` spaces.
pub fn render(text: &str, width: usize, indent: usize, base: Style) -> Vec<Line<'static>> {
    let text = sanitize(text);
    let pad = " ".repeat(indent);
    let pre = |s: &str, st: Style| -> Vec<Seg> { vec![(format!("{pad}{s}"), st)] };
    let plain_pre = pre("", base);
    let mut out: Vec<Line<'static>> = Vec::new();
    let mut fence: Option<(char, usize)> = None;
    for line in text.split('\n') {
        if let Some((c, len)) = fence {
            if is_closing_fence(line, c, len) {
                fence = None;
                out.push(Line::from(Span::styled(format!("{pad}└──"), dim())));
            } else {
                out.extend(wrap_chars(line, base.patch(Style::default().fg(Color::Reset)), width, &pre("│ ", dim())));
            }
            continue;
        }
        if let Some((c, len, info)) = opening_fence(line) {
            fence = Some((c, len));
            let label = if info.is_empty() { "code".to_string() } else { info };
            out.push(Line::from(vec![
                Span::styled(format!("{pad}┌── "), dim()),
                Span::styled(label, dim().add_modifier(Modifier::ITALIC)),
            ]));
            continue;
        }
        if line.trim().is_empty() {
            out.push(Line::from(""));
            continue;
        }
        if let Some((level, title)) = heading(line) {
            let st = match level {
                1 => base.add_modifier(Modifier::BOLD | Modifier::UNDERLINED).fg(Color::Magenta),
                2 => base.add_modifier(Modifier::BOLD).fg(Color::Cyan),
                _ => base.add_modifier(Modifier::BOLD),
            };
            out.extend(wrap(&inline(title, st), width, &plain_pre, &plain_pre));
            continue;
        }
        if is_rule(line) {
            out.push(Line::from(Span::styled(
                format!("{pad}{}", "─".repeat(width.saturating_sub(indent).clamp(1, 80))),
                dim(),
            )));
            continue;
        }
        let t = line.trim_start();
        if let Some(q) = t.strip_prefix('>') {
            let q = q.strip_prefix(' ').unwrap_or(q);
            let st = base.add_modifier(Modifier::ITALIC).fg(Color::Gray);
            let p = pre("▎ ", dim());
            out.extend(wrap(&inline(q, st), width, &p, &p));
            continue;
        }
        if let Some((ind, marker, rest)) = list_item(line) {
            let lead = " ".repeat(ind.min(12));
            let first = vec![(format!("{pad}{lead}"), base), (marker.clone(), base.fg(Color::Cyan))];
            let cont = pre(&format!("{lead}{}", " ".repeat(str_width(&marker))), base);
            out.extend(wrap(&inline(rest, base), width, &first, &cont));
            continue;
        }
        if t.starts_with('|') {
            // tables: keep the layout, draw the separators dim
            let is_sep = t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '));
            if is_sep {
                out.extend(wrap_chars(&t.replace('|', "┼").replace('-', "─"), dim(), width, &plain_pre));
            } else {
                let mut segs: Vec<Seg> = Vec::new();
                for (k, cell) in t.split('|').enumerate() {
                    if k > 0 {
                        segs.push(("│".into(), dim()));
                    }
                    segs.extend(inline(cell, base));
                }
                out.extend(wrap(&segs, width, &plain_pre, &plain_pre));
            }
            continue;
        }
        out.extend(wrap(&inline(line, base), width, &plain_pre, &plain_pre));
    }
    // drop trailing blank lines
    while out.last().map(|l| l.width() == 0).unwrap_or(false) {
        out.pop();
    }
    out
}

/// Plain text (no Markdown), wrapped, each line prefixed.
pub fn render_plain(
    text: &str,
    width: usize,
    first_prefix: &[Seg],
    cont_prefix: &[Seg],
    style: Style,
) -> Vec<Line<'static>> {
    let text = sanitize(text);
    let mut out = Vec::new();
    for (k, line) in text.split('\n').enumerate() {
        let fp = if k == 0 { first_prefix } else { cont_prefix };
        out.extend(wrap(&[(line.to_string(), style)], width, fp, cont_prefix));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect()).collect()
    }

    #[test]
    fn wraps_words_and_wide_chars() {
        let st = Style::default();
        let l = wrap(&[("hello world foo".into(), st)], 11, &[], &[]);
        assert_eq!(text(&l), vec!["hello world", "foo"]);
        let l = wrap(&[("abcdefghij".into(), st)], 4, &[("> ".into(), st)], &[("  ".into(), st)]);
        assert_eq!(text(&l), vec!["> ab", "  cd", "  ef", "  gh", "  ij"]);
        // Hangul is two columns wide
        let l = wrap(&[("안녕하세요 반갑습니다".into(), st)], 10, &[], &[]);
        assert_eq!(text(&l), vec!["안녕하세요", "반갑습니다"]);
        for line in &l {
            assert!(line.width() <= 10);
        }
        let l = wrap(&[("".into(), st)], 10, &[("  ".into(), st)], &[]);
        assert_eq!(text(&l), vec!["  "]);
    }

    #[test]
    fn inline_styles() {
        let base = Style::default();
        let s = inline("a **b** *c* `d*e` ~~f~~ [g](http://x) 2 * 3", base);
        let words: Vec<&str> = s.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(words, vec!["a ", "b", " ", "c", " ", "d*e", " ", "f", " ", "g", " (http://x)", " 2 * 3"]);
        assert!(s[1].1.add_modifier.contains(Modifier::BOLD));
        assert!(s[3].1.add_modifier.contains(Modifier::ITALIC));
        assert_eq!(s[5].1.fg, Some(Color::Yellow));
        assert!(s[7].1.add_modifier.contains(Modifier::CROSSED_OUT));
        // unterminated markers stay literal (streaming)
        let s = inline("**bold and `code", base);
        assert_eq!(s.iter().map(|(t, _)| t.as_str()).collect::<String>(), "**bold and `code");
    }

    #[test]
    fn blocks() {
        let md = "# Title\n\nSome *text*.\n\n- one\n- two\n  1. nested\n\n```rust\nfn main() {}\n```\n> quote\n---\n| a | b |\n|---|---|\n\n```\nunterminated";
        let lines = text(&render(md, 40, 2, Style::default()));
        assert_eq!(lines[0], "  Title");
        assert!(lines.contains(&"  Some text.".to_string()));
        assert!(lines.contains(&"  • one".to_string()));
        assert!(lines.contains(&"    1. nested".to_string()));
        assert!(lines.contains(&"  ┌── rust".to_string()));
        assert!(lines.contains(&"  │ fn main() {}".to_string()));
        assert!(lines.contains(&"  └──".to_string()));
        assert!(lines.contains(&"  ▎ quote".to_string()));
        assert!(lines.contains(&"  │ unterminated".to_string()));
        assert!(lines.iter().any(|l| l.starts_with("  ───")));
        assert!(lines.iter().any(|l| l.contains("│ a │ b │")));
    }

    #[test]
    fn sanitizes_control_chars() {
        assert_eq!(sanitize("a\x1b[31mb\tc\r\n"), "a[31mb    c\n");
    }
}
