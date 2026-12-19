//! The alternative text of a picture in the Markdown: `![caption](imgs/...)`. The caption is the `figure_title` that
//! belongs to the picture (the nearest picture of that caption, with the box above or below it and the same columns, at
//! a gap of at most [`MAX_GAP`] of the page height); without one it is "Figure" ("Chart" for a chart).
use crate::document::Block;

/// The farthest a caption is from its picture, as a part of the page height.
const MAX_GAP: f64 = 0.12;
/// Longest alternative text, in characters.
const MAX_CHARS: usize = 120;
const PICTURES: [&str; 3] = ["image", "chart", "seal"];

/// How much farther a caption above a picture counts than one below it, as a part of the page height (the title of a
/// plot sits above it, the caption of a figure below).
const ABOVE_PENALTY: f64 = 0.03;

/// The gap between two boxes when they share at least half of the narrower one's width (0 when they touch or
/// overlap vertically), else `None`; `page_height` is for the penalty of box `b` lying above `a`.
fn gap(a: [i32; 4], b: [i32; 4], page_height: usize) -> Option<f64> {
    let share = (a[2].min(b[2]) - a[0].max(b[0])) as f64;
    let narrow = (a[2] - a[0]).min(b[2] - b[0]).max(1) as f64;
    if share < 0.5 * narrow {
        return None;
    }
    let above = if b[1] < a[1] { ABOVE_PENALTY * page_height as f64 } else { 0.0 };
    Some((a[1].max(b[1]) - a[3].min(b[3])).max(0) as f64 + above)
}

/// Escapes text for `![...]`: backslash, brackets, backticks, angle brackets, `*` and `_` get a backslash.
pub fn escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '\\' | '[' | ']' | '`' | '<' | '>' | '*' | '_') {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// One line of at most [`MAX_CHARS`] characters.
fn shorten(text: &str) -> String {
    let line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if line.chars().count() <= MAX_CHARS {
        return line;
    }
    let cut: String = line.chars().take(MAX_CHARS).collect();
    format!("{}…", cut.trim_end())
}

/// The alternative text of picture block `i` (already escaped).
pub fn alt_text(blocks: &[Block], i: usize, page_height: usize) -> String {
    let p = &blocks[i];
    let max = MAX_GAP * page_height as f64;
    let mut best: Option<(f64, usize)> = None;
    for (j, c) in blocks.iter().enumerate() {
        if c.label != "figure_title" || c.stitched || c.content.trim().is_empty() {
            continue;
        }
        let Some(g) = gap(p.bbox, c.bbox, page_height).filter(|g| *g <= max) else { continue };
        // the caption belongs to its nearest picture
        let nearer = blocks.iter().enumerate().any(|(k, q)| {
            k != i && PICTURES.contains(&q.label.as_str()) && gap(q.bbox, c.bbox, page_height).is_some_and(|h| h < g)
        });
        if !nearer && best.is_none_or(|(b, _)| g < b) {
            best = Some((g, j));
        }
    }
    match best {
        Some((_, j)) => escape(&shorten(&blocks[j].content)),
        None if p.label == "chart" => "Chart".to_string(),
        None => "Figure".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(label: &str, bbox: [i32; 4], content: &str) -> Block {
        Block {
            class: 0,
            label: label.into(),
            score: 0.9,
            bbox,
            quad: [[0.0; 2]; 4],
            order: None,
            content: content.into(),
            raw: String::new(),
            image: None,
            group_id: 0,
            stitched: false,
            strips: 0,
        }
    }

    #[test]
    fn the_caption_below_or_above_names_the_picture() {
        let b = vec![
            block("figure_title", [0, 100, 500, 130], "Figure 1: Speed by [model]"),
            block("image", [0, 140, 500, 600], ""),
            block("figure_title", [0, 610, 500, 640], "Figure 2. Memory"),
            block("chart", [0, 680, 500, 900], ""),
        ];
        // the caption below the image wins over the title above it; the chart has none in reach
        assert_eq!(alt_text(&b, 1, 1000), "Figure 2. Memory");
        assert_eq!(alt_text(&b, 3, 1000), "Chart");
        // a title above the picture is used when nothing is below
        let b =
            vec![block("figure_title", [0, 100, 500, 130], "Speed by [model]"), block("image", [0, 140, 500, 600], "")];
        assert_eq!(alt_text(&b, 1, 1000), r"Speed by \[model\]");
        let b = vec![block("image", [0, 140, 500, 600], ""), block("figure_title", [0, 610, 500, 640], "Fig. 2")];
        assert_eq!(alt_text(&b, 0, 1000), "Fig. 2");
    }

    #[test]
    fn no_caption_in_reach_gives_figure_or_chart() {
        let far = vec![block("image", [0, 0, 500, 100], ""), block("figure_title", [0, 800, 500, 830], "Far away")];
        assert_eq!(alt_text(&far, 0, 1000), "Figure");
        let side =
            vec![block("image", [0, 0, 300, 100], ""), block("figure_title", [320, 105, 600, 130], "Other column")];
        assert_eq!(alt_text(&side, 0, 1000), "Figure");
        let empty = vec![block("chart", [0, 0, 500, 100], ""), block("figure_title", [0, 105, 500, 130], "  ")];
        assert_eq!(alt_text(&empty, 0, 1000), "Chart");
    }

    #[test]
    fn the_text_is_one_short_escaped_line() {
        assert_eq!(escape(r"a_b *c* \d `e` <f> [g]"), r"a\_b \*c\* \\d \`e\` \<f\> \[g\]");
        let long = "word ".repeat(60);
        let s = shorten(&format!("Line one\n{long}"));
        assert!(s.chars().count() <= MAX_CHARS + 1 && s.ends_with('…') && !s.contains('\n'));
    }
}
