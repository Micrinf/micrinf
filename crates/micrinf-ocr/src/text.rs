//! Clean-up and formatting of the recognizer's text, block by block.
//!
//! Port of `truncate_repetitive_content` and the LaTeX delimiter step of `_paddleocr_vl_assemble_parsing_results`
//! (PaddleX `pipelines/paddleocr_vl/{utils,pipeline}.py`), and of the formatting functions of
//! `common/result/converter/markdown_format_funcs.py` (Apache-2.0) that the Markdown uses.

use regex::Regex;
use std::collections::HashMap;
use std::sync::OnceLock;

fn chars(s: &str) -> Vec<char> {
    s.chars().collect()
}

fn find_shortest_repeating_unit(s: &[char]) -> Option<usize> {
    let n = s.len();
    (1..=n / 2).find(|&i| n.is_multiple_of(i) && (0..n).all(|k| s[k] == s[k % i]))
}

/// A phrase of `min_len` or more characters that the string ends with `min_repeats` times or more:
/// (length of the part before the repeats, length of the unit, repeat count).
fn find_repeating_suffix(s: &[char], min_len: usize, min_repeats: usize) -> Option<(usize, usize, usize)> {
    let n = s.len();
    let mut i = n / min_repeats;
    while i >= min_len && i > 0 {
        let unit = &s[n - i..];
        if n >= i * min_repeats && (1..=min_repeats).all(|r| &s[n - r * i..n - (r - 1) * i] == unit) {
            let mut count = 0;
            let mut end = n;
            while end >= i && &s[end - i..end] == unit {
                end -= i;
                count += 1;
            }
            return Some((n - count * i, i, count));
        }
        i -= 1;
    }
    None
}

/// Cuts degenerate repetition (a phrase, a string, or a line that repeats) out of a long answer; shorter than
/// `min_count` characters it is left alone (upstream: 5,000 for tables, 50 for the rest).
pub fn truncate_repetitive_content(content: &str, min_count: usize) -> String {
    const LINE_THRESHOLD: usize = 10;
    const CHAR_THRESHOLD: usize = 10;
    const MIN_LEN: usize = 10;
    let all = chars(content);
    if all.len() < min_count {
        return content.to_string();
    }
    let stripped = content.trim();
    if stripped.is_empty() {
        return content.to_string();
    }
    let sc = chars(stripped);
    if !stripped.contains('\n') && sc.len() > 100 {
        if let Some((prefix, unit, count)) = find_repeating_suffix(&sc, 8, 5) {
            if unit * count * 2 > sc.len() {
                return sc[..prefix].iter().collect();
            }
        }
    }
    if !stripped.contains('\n') && sc.len() > MIN_LEN {
        if let Some(unit) = find_shortest_repeating_unit(&sc) {
            if sc.len() / unit >= CHAR_THRESHOLD {
                return sc[..unit].iter().collect();
            }
        }
    }
    let lines: Vec<&str> = content.split('\n').map(str::trim).filter(|l| !l.is_empty()).collect();
    if lines.is_empty() || lines.len() < LINE_THRESHOLD {
        return content.to_string();
    }
    let mut counts: HashMap<&str, usize> = HashMap::new();
    let mut first_seen: Vec<&str> = Vec::new();
    for l in &lines {
        let e = counts.entry(l).or_insert(0);
        if *e == 0 {
            first_seen.push(l);
        }
        *e += 1;
    }
    // most_common: highest count, first seen wins a tie
    let mut best = first_seen[0];
    for l in &first_seen {
        if counts[l] > counts[best] {
            best = l;
        }
    }
    let count = counts[best];
    if count >= LINE_THRESHOLD && count as f64 / lines.len() as f64 >= 0.8 {
        return best.to_string();
    }
    content.to_string()
}

/// `\( ... \)` and `\[ ... \]` -> ` $ ... $` and ` $$ ... $$ ` (done when the text has both halves of a pair); a
/// formula number loses its `$`.
pub fn convert_latex_delimiters(text: &str, is_formula_number: bool) -> String {
    let has = (text.contains("\\(") && text.contains("\\)")) || (text.contains("\\[") && text.contains("\\]"));
    if !has {
        return text.to_string();
    }
    let t = text
        .replace('$', "")
        .replace("\\(", " $ ")
        .replace("\\)", " $")
        .replace("\\[\\[", "\\[")
        .replace("\\]\\]", "\\]")
        .replace("\\[", " $$ ")
        .replace("\\]", " $$ ");
    if is_formula_number {
        t.replace('$', "")
    } else {
        t
    }
}

/// `-\n` (a word broken at the end of a line) is joined, other newlines become spaces.
pub fn collapse_soft_newlines(s: &str) -> String {
    s.replace("-\n", "").replace('\n', " ")
}

fn title_pattern() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        let han = "一二三四五六七八九十百千万亿零壹贰叁肆伍陆柒捌玖拾";
        let numbering = format!(
            "(?:[1-9][0-9]*(?:\\.[1-9][0-9]*)*[\\.、]?|[\\(（](?:[1-9][0-9]*|[{han}]+)[\\)）]|[{han}]+[、\\.]?|(?:I|II|III|IV|V|VI|VII|VIII|IX|X)(?:\\.|\\s))"
        );
        Regex::new(&format!("(?s)^\\s*({numbering})(\\s*)(.*)$")).expect("title pattern")
    })
}

/// `format_title`: numbering joined to the title by one space, trailing dots cut, `#` level from the number of dots
/// (a title "2.1 Setup" is `###`; one without dots `##`).
pub fn format_title(content: &str) -> String {
    let mut title = content.to_string();
    if let Some(m) = title_pattern().captures(content) {
        title = format!("{} {}", m[1].trim(), m[3].trim_start());
    }
    let title = title.trim_end_matches('.').to_string();
    let level = if title.contains('.') { title.matches('.').count() + 1 } else { 1 };
    collapse_soft_newlines(&format!("#{} {}", "#".repeat(level), title))
}

/// `format_first_line`: when the first non-empty piece (split at `splitter`) is one of `templates`
/// (lowercase compare of the whole piece), it is replaced by `format(piece)`.
pub fn format_first_line(content: &str, templates: &[&str], splitter: &str, format: impl Fn(&str) -> String) -> String {
    let mut parts: Vec<String> = content.split(splitter).map(String::from).collect();
    for p in parts.iter_mut() {
        if p.trim().is_empty() {
            continue;
        }
        if templates.contains(&p.to_lowercase().as_str()) {
            *p = format(p);
        }
        break;
    }
    parts.join(splitter)
}

/// Paragraph text: `\n\n` -> `\n`, then every `\n` -> `\n\n` (one paragraph per line).
pub fn normalize_newlines(s: &str) -> String {
    s.replace("\n\n", "\n").replace('\n', "\n\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetition_is_cut_only_when_long_and_degenerate() {
        let normal =
            "A normal sentence that is long enough to pass the minimum length of the check, but it does not repeat.";
        assert_eq!(truncate_repetitive_content(normal, 50), normal);
        // short answers are not looked at
        assert_eq!(truncate_repetitive_content("ab".repeat(10).as_str(), 50), "ab".repeat(10));
        // a phrase repeated to the end: the prefix stays (values of the upstream function)
        let looped = format!("Start. {}", "and so on and so on, ".repeat(20));
        assert_eq!(truncate_repetitive_content(&looped, 50), "Start.");
        // a long string that is one unit repeated: the phrase rule comes first and leaves nothing
        assert_eq!(truncate_repetitive_content(&"xyz".repeat(40), 50), "");
        // a shorter one (100 characters or less) is cut to its unit
        assert_eq!(truncate_repetitive_content(&"xyz".repeat(30), 50), "xyz");
        // one line repeated on at least 80 % of the lines
        let lines = "same line\n".repeat(12) + "other\n";
        assert_eq!(truncate_repetitive_content(&lines, 50), "same line");
    }

    #[test]
    fn delimiters_and_titles() {
        assert_eq!(
            convert_latex_delimiters("\\[\\mathrm{E}=\\mathrm{mc}^{2}\\]", false),
            " $$ \\mathrm{E}=\\mathrm{mc}^{2} $$ "
        );
        assert_eq!(convert_latex_delimiters("E = mc\\(^{2}\\)", false), "E = mc $ ^{2} $");
        assert_eq!(convert_latex_delimiters("\\[(1)\\]", true), "  (1)  ");
        assert_eq!(convert_latex_delimiters("plain $x$", false), "plain $x$");
        assert_eq!(format_title("Document Parsing on a Laptop"), "## Document Parsing on a Laptop");
        assert_eq!(format_title("2.1   Setup."), "### 2.1 Setup");
        assert_eq!(format_title("1 Intro"), "## 1 Intro");
        assert_eq!(normalize_newlines("a\nb\n\nc"), "a\n\nb\n\nc");
        assert_eq!(
            format_first_line("Abstract The text", &["abstract"], " ", |l| format!("## {l}\n")),
            "## Abstract\n The text"
        );
    }
}
