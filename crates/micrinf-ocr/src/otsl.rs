//! Tables: the recognizer's OTSL (`<fcel>`, `<ecel>`, `<lcel>`, `<ucel>`, `<xcel>`, `<nl>`) -> cell grid -> HTML or
//! a Markdown pipe table.
//!
//! Port of `convert_otsl_to_html` and its helpers (`otsl_pad_to_sqr_v2`, `otsl_extract_tokens_and_text`,
//! `otsl_parse_texts`, `export_to_html`) of PaddleX `pipelines/paddleocr_vl/utils.py` (Apache-2.0). One change: a
//! `<fcel>` that is directly followed by another tag becomes an empty cell (upstream would take the tag's text).

const TAGS: [&str; 6] = ["<nl>", "<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>"];

fn tag_at(s: &str) -> Option<&'static str> {
    TAGS.iter().copied().find(|t| s.starts_with(t))
}

/// Splits a string at the tags: tags and the text pieces between them (`re.split` with a capturing group). Text
/// pieces that are only white space are dropped; the others are kept as they are.
fn split_tags(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < s.len() {
        if let Some(t) = tag_at(&s[i..]) {
            if i > start {
                out.push(&s[start..i]);
            }
            out.push(&s[i..i + t.len()]);
            i += t.len();
            start = i;
        } else {
            i += s[i..].chars().next().map_or(1, char::len_utf8);
        }
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out.retain(|p| !p.trim().is_empty());
    out
}

/// `otsl_pad_to_sqr_v2`: makes all rows the same width (the width with the least total change that still holds
/// every `<fcel>`), padding with `<ecel>` and cutting what is too long.
pub fn pad_to_rectangle(otsl: &str) -> String {
    let otsl = otsl.trim();
    if !otsl.contains("<nl>") {
        return format!("{otsl}<nl>");
    }
    // each row: its cells, a cell being a tag with the text after it
    let mut rows: Vec<Vec<String>> = Vec::new();
    for line in otsl.split("<nl>") {
        if line.is_empty() {
            continue;
        }
        let mut cells: Vec<String> = Vec::new();
        let mut i = 0;
        let mut current: Option<usize> = None;
        while i < line.len() {
            if let Some(t) = tag_at(&line[i..]) {
                cells.push(t.to_string());
                current = Some(cells.len() - 1);
                i += t.len();
            } else {
                let c = line[i..].chars().next().expect("char");
                if let Some(k) = current {
                    cells[k].push(c);
                }
                i += c.len_utf8();
            }
        }
        if !cells.is_empty() {
            rows.push(cells);
        }
    }
    if rows.is_empty() {
        return "<nl>".to_string();
    }
    let min_len = |r: &Vec<String>| r.iter().rposition(|c| c.starts_with("<fcel>")).map_or(0, |k| k + 1);
    let global_min = rows.iter().map(min_len).max().unwrap_or(0);
    let max_total = rows.iter().map(Vec::len).max().unwrap_or(0);
    let end = global_min.max(max_total);
    let (mut best_cost, mut width) = (usize::MAX, end);
    for w in global_min..=end {
        let cost: usize = rows.iter().map(|r| r.len().abs_diff(w)).sum();
        if cost < best_cost {
            best_cost = cost;
            width = w;
        }
    }
    let mut out = String::new();
    for r in &rows {
        for k in 0..width {
            out.push_str(r.get(k).map_or("<ecel>", String::as_str));
        }
        out.push_str("<nl>");
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cell {
    pub text: String,
    pub row: usize,
    pub col: usize,
    pub row_span: usize,
    pub col_span: usize,
}

/// A parsed table: the cells with their spans and the grid size.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Table {
    pub rows: usize,
    pub cols: usize,
    pub cells: Vec<Cell>,
}

/// OTSL text -> table (`otsl_parse_texts`). `None` when it holds no cell.
pub fn parse_otsl(otsl: &str) -> Option<Table> {
    let padded = pad_to_rectangle(otsl);
    let mixed = split_tags(&padded);
    let tokens: Vec<&str> = mixed.iter().copied().filter(|t| TAGS.contains(t)).collect();
    // rows of tags; empty rows (two <nl> in a row) do not exist
    let mut rows: Vec<Vec<&str>> = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for t in &tokens {
        if *t == "<nl>" {
            if !current.is_empty() {
                rows.push(std::mem::take(&mut current));
            }
        } else {
            current.push(t);
        }
    }
    if !current.is_empty() {
        rows.push(current);
    }
    let max_cols = rows.iter().map(Vec::len).max().unwrap_or(0);
    // complete the matrix and rebuild the text list around it
    let mut texts: Vec<&str> = Vec::new();
    {
        let mut ti = 0;
        for row in &mut rows {
            while row.len() < max_cols {
                row.push("<ecel>");
            }
            for &tok in row.iter() {
                texts.push(tok);
                if ti < mixed.len() && mixed[ti] == tok {
                    ti += 1;
                    if ti < mixed.len() && !TAGS.contains(&mixed[ti]) {
                        texts.push(mixed[ti]);
                        ti += 1;
                    }
                }
            }
            texts.push("<nl>");
            if ti < mixed.len() && mixed[ti] == "<nl>" {
                ti += 1;
            }
        }
    }
    let count = |r0: usize, c0: usize, which: &[&str], right: bool| -> usize {
        let (mut r, mut c, mut span) = (r0, c0, 0);
        loop {
            let t = rows.get(r).and_then(|row| row.get(c));
            if !matches!(t, Some(t) if which.contains(t)) {
                return span;
            }
            if right {
                c += 1;
            } else {
                r += 1;
            }
            span += 1;
        }
    };
    let (mut cells, mut r, mut c) = (Vec::new(), 0usize, 0usize);
    for (i, &text) in texts.iter().enumerate() {
        if text == "<fcel>" || text == "<ecel>" {
            let (mut row_span, mut col_span, mut offset) = (1, 1, 1);
            let mut cell_text = "";
            if text == "<fcel>" {
                offset = 2;
                if let Some(t) = texts.get(i + 1) {
                    if !TAGS.contains(t) {
                        cell_text = t;
                    } else {
                        offset = 1;
                    }
                }
            }
            let right = texts.get(i + offset).copied().unwrap_or("");
            let below = rows.get(r + 1).and_then(|row| row.get(c)).copied().unwrap_or("");
            if right == "<lcel>" || right == "<xcel>" {
                col_span += count(r, c + 1, &["<lcel>", "<xcel>"], true);
            }
            if below == "<ucel>" || below == "<xcel>" {
                row_span += count(r + 1, c, &["<ucel>", "<xcel>"], false);
            }
            cells.push(Cell { text: cell_text.trim().to_string(), row: r, col: c, row_span, col_span });
        }
        if ["<fcel>", "<ecel>", "<lcel>", "<ucel>", "<xcel>"].contains(&text) {
            c += 1;
        }
        if text == "<nl>" {
            r += 1;
            c = 0;
        }
    }
    if cells.is_empty() {
        return None;
    }
    Some(Table { rows: rows.len(), cols: max_cols, cells })
}

/// Python's `html.escape` (quote=True).
pub fn escape_html(s: &str) -> String {
    let mut o = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => o.push_str("&amp;"),
            '<' => o.push_str("&lt;"),
            '>' => o.push_str("&gt;"),
            '"' => o.push_str("&quot;"),
            '\'' => o.push_str("&#x27;"),
            _ => o.push(c),
        }
    }
    o
}

impl Table {
    /// The cell that covers grid position (`i`, `j`): the last cell written there, or `None` for a gap.
    fn grid(&self) -> Vec<Vec<Option<usize>>> {
        let mut g = vec![vec![None; self.cols]; self.rows];
        for (k, c) in self.cells.iter().enumerate() {
            for row in g.iter_mut().take((c.row + c.row_span).min(self.rows)).skip(c.row.min(self.rows)) {
                for slot in row.iter_mut().take((c.col + c.col_span).min(self.cols)).skip(c.col.min(self.cols)) {
                    *slot = Some(k);
                }
            }
        }
        g
    }

    /// `export_to_html`: `<table><tr><td ...>text</td>...</tr></table>`, text escaped, spans as attributes.
    pub fn to_html(&self) -> String {
        let grid = self.grid();
        let mut body = String::new();
        for (i, row) in grid.iter().enumerate() {
            body.push_str("<tr>");
            for (j, slot) in row.iter().enumerate() {
                match slot {
                    // a position nothing covers is an empty cell of its own
                    None => body.push_str("<td></td>"),
                    Some(k) => {
                        let c = &self.cells[*k];
                        if c.row != i || c.col != j {
                            continue;
                        }
                        let mut tag = String::from("td");
                        if c.row_span > 1 {
                            tag.push_str(&format!(" rowspan=\"{}\"", c.row_span));
                        }
                        if c.col_span > 1 {
                            tag.push_str(&format!(" colspan=\"{}\"", c.col_span));
                        }
                        body.push_str(&format!("<{tag}>{}</td>", escape_html(c.text.trim())));
                    }
                }
            }
            body.push_str("</tr>");
        }
        format!("<table>{body}</table>")
    }

    /// A Markdown pipe table (first row is the header); `None` when a cell spans several rows or columns, which a
    /// pipe table cannot say. `|` in a cell is escaped, line breaks become spaces.
    pub fn to_markdown(&self) -> Option<String> {
        if self.cells.iter().any(|c| c.row_span > 1 || c.col_span > 1) || self.rows == 0 || self.cols == 0 {
            return None;
        }
        let grid = self.grid();
        let text = |slot: &Option<usize>| -> String {
            slot.map_or(String::new(), |k| self.cells[k].text.replace('|', "\\|").replace('\n', " "))
        };
        let line = |row: &Vec<Option<usize>>| format!("| {} |", row.iter().map(text).collect::<Vec<_>>().join(" | "));
        let mut out = vec![line(&grid[0]), format!("|{}|", vec![" --- "; self.cols].join("|"))];
        out.extend(grid[1..].iter().map(line));
        Some(out.join("\n"))
    }
}

/// `convert_otsl_to_html`: OTSL -> HTML table; an empty string when there is no cell.
pub fn otsl_to_html(otsl: &str) -> String {
    parse_otsl(otsl).map(|t| t.to_html()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_golden_table() {
        let otsl = "<fcel>Model<fcel>Bits<fcel>Speed<nl><fcel>Small<fcel>4<fcel>62 tok/s<nl><fcel>Large<fcel>8<fcel>31 tok/s<nl><fcel>Mixed<fcel>6<fcel>44 tok/s<nl>";
        assert_eq!(
            otsl_to_html(otsl),
            "<table><tr><td>Model</td><td>Bits</td><td>Speed</td></tr><tr><td>Small</td><td>4</td><td>62 tok/s</td></tr>\
<tr><td>Large</td><td>8</td><td>31 tok/s</td></tr><tr><td>Mixed</td><td>6</td><td>44 tok/s</td></tr></table>"
        );
        let md = parse_otsl(otsl).unwrap().to_markdown().unwrap();
        assert_eq!(
            md,
            "| Model | Bits | Speed |\n| --- | --- | --- |\n| Small | 4 | 62 tok/s |\n| Large | 8 | 31 tok/s |\n| Mixed | 6 | 44 tok/s |"
        );
    }

    #[test]
    fn spans_and_empty_cells() {
        // a header spanning two columns, C spanning two rows (the cell below it is <ucel>), an empty cell
        let otsl = "<fcel>A<lcel><fcel>C<nl><fcel>x<fcel>y<ucel><nl><ecel><fcel>z<fcel>w<nl>";
        let t = parse_otsl(otsl).unwrap();
        assert_eq!((t.rows, t.cols), (3, 3));
        assert_eq!(
            t.to_html(),
            "<table><tr><td colspan=\"2\">A</td><td rowspan=\"2\">C</td></tr><tr><td>x</td><td>y</td></tr>\
<tr><td></td><td>z</td><td>w</td></tr></table>"
        );
        assert!(t.to_markdown().is_none());
        // the row span: y over the cell below it
        let t = parse_otsl("<fcel>a<fcel>b<nl><fcel>c<ucel><nl>").unwrap();
        assert_eq!(t.to_html(), "<table><tr><td>a</td><td rowspan=\"2\">b</td></tr><tr><td>c</td></tr></table>");
    }

    #[test]
    fn ragged_rows_are_squared_and_text_is_escaped() {
        // the second row is one cell short, the third has an extra one
        let t = parse_otsl("<fcel>a<fcel>b<nl><fcel>c<nl><fcel>d<fcel>e<ecel><nl>").unwrap();
        assert_eq!(t.cols, 2);
        assert_eq!(pad_to_rectangle("<fcel>a<fcel>b<nl><fcel>c<nl>"), "<fcel>a<fcel>b<nl><fcel>c<ecel><nl>");
        assert_eq!(
            otsl_to_html("<fcel>1 < 2 & \"x\"<nl>"),
            "<table><tr><td>1 &lt; 2 &amp; &quot;x&quot;</td></tr></table>"
        );
        assert_eq!(otsl_to_html("no table here"), "");
        assert_eq!(otsl_to_html(""), "");
    }
}
