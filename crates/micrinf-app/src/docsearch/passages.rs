//! A page's (or a Markdown file's) text cut into passages: at headings and between paragraphs, never inside a table
//! (a Markdown table or an HTML `<table>`) or a code fence; small paragraphs are packed together up to a size.

/// A passage is packed up to about this many characters (a table or a code block may be longer: it stays whole).
pub const MAX_PASSAGE: usize = 900;

#[derive(Debug, Clone, PartialEq)]
pub struct Piece {
    /// the nearest heading above it (its text, without the `#`s), also when it is on an earlier page
    pub heading: String,
    pub text: String,
}

/// `(level, text)` of a Markdown heading line.
pub fn heading_of(line: &str) -> Option<(usize, String)> {
    let t = line.trim_start();
    let level = t.chars().take_while(|&c| c == '#').count();
    if !(1..=6).contains(&level) || !t[level..].starts_with(' ') {
        return None;
    }
    let text = t[level..].trim().trim_end_matches('#').trim().to_string();
    (!text.is_empty()).then_some((level, text))
}

/// The blocks of `markdown`: heading lines, tables, code fences and paragraphs, each as one string, in order.
fn blocks(markdown: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut cur: Vec<&str> = Vec::new();
    let mut fence = false;
    let mut html_table = false;
    let flush = |cur: &mut Vec<&str>, out: &mut Vec<String>| {
        if !cur.is_empty() {
            out.push(cur.join("\n"));
            cur.clear();
        }
    };
    for line in markdown.lines() {
        let t = line.trim_start();
        if fence {
            cur.push(line);
            if t.starts_with("```") {
                fence = false;
                flush(&mut cur, &mut out);
            }
            continue;
        }
        if html_table {
            cur.push(line);
            if t.contains("</table>") {
                html_table = false;
                flush(&mut cur, &mut out);
            }
            continue;
        }
        if t.starts_with("```") {
            flush(&mut cur, &mut out);
            fence = t.strip_prefix("```").is_some_and(|r| !r.contains("```"));
            cur.push(line);
            if !fence {
                flush(&mut cur, &mut out);
            }
        } else if t.starts_with("<table") {
            flush(&mut cur, &mut out);
            cur.push(line);
            html_table = !t.contains("</table>");
            if !html_table {
                flush(&mut cur, &mut out);
            }
        } else if heading_of(line).is_some() {
            flush(&mut cur, &mut out);
            out.push(line.trim().to_string());
        } else if line.trim().is_empty() {
            flush(&mut cur, &mut out);
        } else if t.starts_with('|') != cur.first().is_some_and(|l| l.trim_start().starts_with('|')) {
            // a table starts or ends without a blank line
            flush(&mut cur, &mut out);
            cur.push(line);
        } else {
            cur.push(line);
        }
    }
    flush(&mut cur, &mut out);
    out
}

/// The passages of `markdown`; `heading` is the heading in force at its start (carried over from the page before).
/// Returns the passages and the heading in force at its end.
pub fn split(markdown: &str, mut heading: String) -> (Vec<Piece>, String) {
    let mut pieces = Vec::new();
    let mut cur = String::new();
    let mut cur_heading = heading.clone();
    let push = |cur: &mut String, h: &str, pieces: &mut Vec<Piece>| {
        if !cur.trim().is_empty() {
            pieces.push(Piece { heading: h.to_string(), text: cur.trim().to_string() });
        }
        cur.clear();
    };
    for b in blocks(markdown) {
        if let Some((_, h)) = b.lines().next().and_then(heading_of).filter(|_| !b.contains('\n')) {
            push(&mut cur, &cur_heading.clone(), &mut pieces);
            heading = h;
            cur_heading = heading.clone();
            // the heading line leads its passage (it is part of what is read and found)
            cur.push_str(&b);
            continue;
        }
        let big = b.chars().count() > MAX_PASSAGE;
        let is_block = b.trim_start().starts_with('|')
            || b.trim_start().starts_with("<table")
            || b.trim_start().starts_with("```");
        if !cur.is_empty() && (is_block || big || cur.chars().count() + b.chars().count() > MAX_PASSAGE) {
            // (a heading line alone stays with what follows it)
            if cur.lines().count() == 1 && heading_of(&cur).is_some() {
                cur.push_str("\n\n");
                cur.push_str(&b);
                push(&mut cur, &cur_heading.clone(), &mut pieces);
                continue;
            }
            push(&mut cur, &cur_heading.clone(), &mut pieces);
        }
        if !cur.is_empty() {
            cur.push_str("\n\n");
        }
        cur.push_str(&b);
        if is_block || big {
            push(&mut cur, &cur_heading.clone(), &mut pieces);
        }
    }
    push(&mut cur, &cur_heading.clone(), &mut pieces);
    (pieces, heading)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn headings_start_passages_and_are_carried_on() {
        let (p, end) = split("# One\n\nfirst text\n\n## Two\n\nsecond text\n\nmore", String::new());
        assert_eq!(p.len(), 2);
        assert_eq!((p[0].heading.as_str(), p[0].text.as_str()), ("One", "# One\n\nfirst text"));
        assert_eq!(p[1].heading, "Two");
        assert!(p[1].text.ends_with("second text\n\nmore"));
        assert_eq!(end, "Two");
        // the next page starts under the heading in force
        let (q, _) = split("continued text", end);
        assert_eq!(q[0].heading, "Two");
    }

    #[test]
    fn a_table_stays_whole_and_apart() {
        let md = "Intro line\n\n| a | b |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |\nAfter";
        let (p, _) = split(md, String::new());
        let t: Vec<&Piece> = p.iter().filter(|x| x.text.contains("| 1 | 2 |")).collect();
        assert_eq!(t.len(), 1);
        assert_eq!(t[0].text, "| a | b |\n| - | - |\n| 1 | 2 |\n| 3 | 4 |");
        assert!(p.iter().any(|x| x.text == "After"));
        let html = "<table>\n<tr><td>x</td></tr>\n\n<tr><td>y</td></tr>\n</table>\n\nnext";
        let (h, _) = split(html, String::new());
        assert_eq!(h.len(), 2);
        assert!(h[0].text.contains("<td>y</td>"));
        let long = format!("| h |\n| - |\n{}", "| row of a long table |\n".repeat(200));
        assert_eq!(split(&long, String::new()).0.len(), 1);
    }

    #[test]
    fn code_is_kept_whole_and_paragraphs_are_packed_to_a_size() {
        let (c, _) = split("text\n\n```\nlet a = 1;\n\nlet b = 2;\n```\n\ntail", String::new());
        assert!(c.iter().any(|x| x.text == "```\nlet a = 1;\n\nlet b = 2;\n```"));
        let para = "word ".repeat(40); // 200 characters
        let md = [para.trim(); 12].join("\n\n");
        let (p, _) = split(&md, String::new());
        assert!(p.len() >= 2 && p.iter().all(|x| x.text.chars().count() <= MAX_PASSAGE + 10));
        assert_eq!(split("", String::new()).0.len(), 0);
        assert_eq!(split("  \n\n ", String::new()).0.len(), 0);
    }
}
