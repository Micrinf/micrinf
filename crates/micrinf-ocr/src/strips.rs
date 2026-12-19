//! Tables that are shrunk too much to be read in one piece are read in horizontal strips: a table whose resize factor
//! (the recognizer's pixel cap over the crop's pixels) is small gives its small text too few pixels. [`plan_strips`] cuts the
//! crop into full-width strips of about the cap's height at the table's rules (or at blank rows when it has none), never
//! through a text line or a cell that spans rows; the strips are read as tables of their own and [`merge_strip_otsl`]
//! joins their OTSL into the one table.
use crate::image::Rgb;
use std::ops::Range;

/// When strips are used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StripMode {
    /// A table whose linear resize factor is below [`AUTO_THRESHOLD`].
    Auto,
    Off,
    /// Any table that is shrunk at all (factor below 1) and has a safe cut.
    Always,
}

/// The factor under which `Auto` cuts strips.
pub const AUTO_THRESHOLD: f64 = 0.8;

impl StripMode {
    pub fn from_name(s: &str) -> Option<StripMode> {
        match s {
            "auto" => Some(StripMode::Auto),
            "off" => Some(StripMode::Off),
            "always" => Some(StripMode::Always),
            _ => None,
        }
    }
}

fn gray(p: [u8; 3]) -> i32 {
    (p[0] as i32 * 77 + p[1] as i32 * 150 + p[2] as i32 * 29) >> 8
}

/// Rows of the cut candidates: runs of full-width rule rows (at least 90 % of the pixels much darker than the page), as
/// `(first row of the run, row after it)`; without any rule, runs of at least 8 uniform rows (nothing drawn across
/// them) as `(start, end)`.
fn candidates(img: &Rgb) -> Vec<(usize, usize)> {
    let (w, h) = (img.width, img.height);
    let rows: Vec<Vec<i32>> = (0..h).map(|y| (0..w).map(|x| gray(img.pixel(x, y))).collect()).collect();
    let mut all: Vec<i32> =
        rows.iter().step_by((h / 64).max(1)).flat_map(|r| r.iter().step_by((w / 64).max(1)).copied()).collect();
    all.sort_unstable();
    let bg = all[all.len() / 2];
    let runs = |pred: &dyn Fn(&[i32]) -> bool, min_len: usize| -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        let mut y = 0;
        while y < h {
            if pred(&rows[y]) {
                let start = y;
                while y < h && pred(&rows[y]) {
                    y += 1;
                }
                if y - start >= min_len {
                    out.push((start, y));
                }
            } else {
                y += 1;
            }
        }
        out
    };
    let rule = |r: &[i32]| r.iter().filter(|&&g| g < bg - 80).count() * 10 >= r.len() * 9;
    let rules = runs(&rule, 1);
    if !rules.is_empty() {
        return rules;
    }
    let uniform = |r: &[i32]| {
        let (lo, hi) = r.iter().fold((255, 0), |(l, h), &g| (l.min(g), h.max(g)));
        hi - lo <= 24
    };
    runs(&uniform, 8)
}

/// The row ranges of the strips of `img` (a table crop), or `None` when it is read whole: it is not shrunk below
/// `threshold` by the cap of `max_pixels`, or it has no safe cut. Strips are at most `max_pixels / width` rows high, so
/// each is read at scale 1; a cut leaves the rule it is at in both strips.
pub fn plan_strips(img: &Rgb, max_pixels: usize, threshold: f64) -> Option<Vec<Range<usize>>> {
    let (w, h) = (img.width, img.height);
    if w == 0 || h == 0 {
        return None;
    }
    let scale = (max_pixels as f64 / (w * h) as f64).sqrt();
    let strip_h = max_pixels / w;
    if scale >= threshold.min(1.0) || strip_h == 0 || h <= strip_h {
        return None;
    }
    let cuts = candidates(img);
    let mut out = Vec::new();
    let mut start = 0;
    while h - start > strip_h {
        // the lowest cut that keeps the strip within the cap and at least half of it; a rule run at the very top is no cut
        let best = cuts
            .iter()
            .filter(|&&(s, e)| s > start && e - start <= strip_h && e - start >= strip_h / 2)
            .max_by_key(|&&(_, e)| e)?;
        out.push(start..best.1);
        start = best.0;
    }
    out.push(start..h);
    Some(out)
}

/// The rows `rows` of `img` as an image.
pub fn crop_rows(img: &Rgb, rows: Range<usize>) -> Rgb {
    let w = img.width * 3;
    Rgb { width: img.width, height: rows.len(), data: img.data[rows.start * w..rows.end * w].to_vec() }
}

fn otsl_rows(text: &str) -> Vec<String> {
    text.split("<nl>").map(str::trim).filter(|r| !r.is_empty()).map(str::to_string).collect()
}

/// The strips' OTSL as the OTSL of one table: the first strip whole; of the others the rows after a header the model repeated
/// (the first strip's header rows, one row and the rows below it that continue its row-spanning cells, repeated as
/// they are); in the first row of a strip a cell that continues a cell above (`<ucel>`, `<xcel>`) has nothing above
/// any more and becomes an own cell.
pub fn merge_strip_otsl(texts: &[String]) -> String {
    let mut strips = texts.iter().map(|t| otsl_rows(t));
    let mut rows = strips.next().unwrap_or_default();
    let mut header = usize::from(!rows.is_empty());
    while header < rows.len() && rows[header].contains("<ucel>") {
        header += 1;
    }
    let head: Vec<String> = rows.iter().take(header).cloned().collect();
    for mut s in strips {
        if s.len() >= head.len() && !head.is_empty() && s[..head.len()] == head[..] {
            s.drain(..head.len());
        }
        if let Some(first) = s.first_mut() {
            *first = first.replace("<ucel>", "<fcel>").replace("<xcel>", "<lcel>");
        }
        rows.extend(s);
    }
    // a strip read alone sometimes leaves out the `<lcel>`s of a cell that spans the table's width (the model sees a narrower
    // table): a row shorter than the widest one is filled up by stretching its last cell
    let width = |r: &str| r.matches('<').count() - r.matches("<nl>").count();
    let widest = rows.iter().map(|r| width(r)).max().unwrap_or(0);
    for r in rows.iter_mut() {
        let last_text =
            r.rfind('<').is_some_and(|i| ["<fcel>", "<lcel>", "<xcel>"].iter().any(|t| r[i..].starts_with(t)));
        for _ in width(r)..widest {
            r.push_str(if last_text { "<lcel>" } else { "<ecel>" });
        }
    }
    rows.iter().map(|r| format!("{r}<nl>")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::otsl::{otsl_to_html, parse_otsl};

    /// A white table crop of `w` x `h` with a rule every `step` rows (and the vertical rules), and a text-like block in each
    /// cell, `block` rows high, `block_at` rows below the rule.
    fn table(w: usize, h: usize, step: usize, block: usize, block_at: usize) -> Rgb {
        let mut img = Rgb::new(w, h, 255);
        for y in 0..h {
            for x in 0..w {
                let rule = y % step == 0 || x % 400 == 0;
                let inside = y % step >= block_at && y % step < block_at + block && x % 400 > 40 && x % 400 < 300;
                if rule || inside {
                    img.set(x, y, [0, 0, 0]);
                }
            }
        }
        img
    }

    #[test]
    fn a_shrunk_table_is_cut_at_its_rules() {
        // 2000 x 2000 with the cap of 2000 x 600: factor 0.55, strips of at most 600 rows
        let img = table(2000, 2000, 150, 40, 50);
        let strips = plan_strips(&img, 2000 * 600, AUTO_THRESHOLD).expect("strips");
        assert!(strips.len() >= 4);
        assert_eq!(strips[0].start, 0);
        assert_eq!(strips.last().unwrap().end, 2000);
        for (i, r) in strips.iter().enumerate() {
            assert!(r.len() <= 600, "strip {i}: {} rows", r.len());
            // each cut is on a rule row: the next strip starts on one, the previous ends right after one
            if i > 0 {
                assert_eq!(r.start % 150, 0, "strip {i} starts at {}", r.start);
                assert_eq!(strips[i - 1].end, r.start + 1);
            }
        }
        // no text block is cut: the strips overlap only in the rule rows
        for w in strips.windows(2) {
            assert_eq!(w[0].end - w[1].start, 1);
        }
        let cropped = crop_rows(&img, strips[1].clone());
        assert_eq!((cropped.width, cropped.height), (2000, strips[1].len()));
        assert_eq!(cropped.pixel(5, 0), img.pixel(5, strips[1].start));
    }

    #[test]
    fn a_table_that_fits_or_is_shrunk_little_is_read_whole() {
        let img = table(2000, 2000, 150, 40, 50);
        // factor 0.55 against a threshold under it, and a cap that fits the whole crop
        assert!(plan_strips(&img, 2000 * 600, 0.5).is_none());
        assert!(plan_strips(&img, 2000 * 2000, AUTO_THRESHOLD).is_none());
        // factor 0.9: above the threshold, below it with `Always`'s threshold of 1
        let cap = (2000.0f64 * 2000.0 * 0.81) as usize;
        assert!(plan_strips(&img, cap, AUTO_THRESHOLD).is_none());
    }

    #[test]
    fn without_a_safe_cut_the_table_is_read_whole() {
        // text in every row: no rule across, no blank rows
        let mut img = Rgb::new(2000, 2000, 255);
        for y in 0..2000 {
            for x in (0..2000).step_by(7) {
                img.set(x, y, [0, 0, 0]);
            }
        }
        assert!(plan_strips(&img, 2000 * 600, AUTO_THRESHOLD).is_none());
    }

    #[test]
    fn a_table_without_rules_is_cut_in_blank_rows() {
        let mut img = Rgb::new(2000, 2000, 255);
        for y in 0..2000 {
            // 30 rows of text, 20 blank, repeating
            if y % 50 < 30 {
                for x in (100..1900).step_by(5) {
                    img.set(x, y, [0, 0, 0]);
                }
            }
        }
        let strips = plan_strips(&img, 2000 * 600, AUTO_THRESHOLD).expect("strips");
        for r in &strips[..strips.len() - 1] {
            // a strip ends where the blank run starts or inside it: never in text
            assert!(r.end % 50 >= 30 || r.end % 50 == 0, "ends at {}", r.end);
        }
    }

    #[test]
    fn strips_join_into_one_table_without_the_repeated_header() {
        let a = "<fcel>Name<fcel>Qty<nl><fcel>x<fcel>1<nl><fcel>y<fcel>2<nl>".to_string();
        // the model repeated the header in the second strip
        let b = "<fcel>Name<fcel>Qty<nl><fcel>z<fcel>3<nl>".to_string();
        let c = "<fcel>w<fcel>4<nl>".to_string();
        let merged = merge_strip_otsl(&[a, b, c]);
        assert_eq!(
            merged,
            "<fcel>Name<fcel>Qty<nl><fcel>x<fcel>1<nl><fcel>y<fcel>2<nl><fcel>z<fcel>3<nl><fcel>w<fcel>4<nl>"
        );
        let html = otsl_to_html(&merged);
        assert_eq!(html.matches("<tr>").count(), 5);
        assert!(parse_otsl(&merged).unwrap().to_markdown().unwrap().contains("| w | 4 |"));
    }

    #[test]
    fn a_two_row_header_with_row_spans_is_kept_once() {
        let head = "<fcel>A<fcel>B<lcel><nl><ucel><fcel>b1<fcel>b2<nl>";
        let a = format!("{head}<fcel>1<fcel>2<fcel>3<nl>");
        let b = format!("{head}<fcel>4<fcel>5<fcel>6<nl>");
        let merged = merge_strip_otsl(&[a, b]);
        assert_eq!(merged, format!("{head}<fcel>1<fcel>2<fcel>3<nl><fcel>4<fcel>5<fcel>6<nl>"));
        let html = otsl_to_html(&merged);
        assert!(html.contains("rowspan=\"2\""));
        assert_eq!(html.matches("<tr>").count(), 4);
    }

    #[test]
    fn a_cell_that_continues_upwards_across_a_cut_becomes_its_own() {
        let a = "<fcel>h1<fcel>h2<nl><fcel>x<fcel>1<nl>".to_string();
        // the second strip starts with a cell the model took as the continuation of one above the cut
        let b = "<ucel><fcel>2<nl><fcel>y<fcel>3<nl>".to_string();
        let merged = merge_strip_otsl(&[a, b]);
        assert_eq!(merged, "<fcel>h1<fcel>h2<nl><fcel>x<fcel>1<nl><fcel><fcel>2<nl><fcel>y<fcel>3<nl>");
        let html = otsl_to_html(&merged);
        assert!(!html.contains("rowspan"), "{html}");
    }

    #[test]
    fn a_short_row_of_a_strip_is_stretched_to_the_table_width() {
        let a = "<fcel>h<fcel>x<lcel><lcel><nl><fcel>a<fcel>b<fcel>c<fcel>d<nl>".to_string();
        // the second strip was read as a two column table
        let b = "<fcel>e<fcel>f g<nl><fcel>i<ecel><nl>".to_string();
        let merged = merge_strip_otsl(&[a, b]);
        assert_eq!(
            merged,
            "<fcel>h<fcel>x<lcel><lcel><nl><fcel>a<fcel>b<fcel>c<fcel>d<nl><fcel>e<fcel>f g<lcel><lcel><nl><fcel>i<ecel><ecel><ecel><nl>"
        );
        let html = otsl_to_html(&merged);
        assert!(html.contains("<td colspan=\"3\">f g</td>"), "{html}");
    }

    #[test]
    fn mode_names() {
        assert_eq!(StripMode::from_name("auto"), Some(StripMode::Auto));
        assert_eq!(StripMode::from_name("off"), Some(StripMode::Off));
        assert_eq!(StripMode::from_name("always"), Some(StripMode::Always));
        assert_eq!(StripMode::from_name("x"), None);
    }

    /// `MICRINF_STRIP_PNG=<a table crop>`: the cuts of a real crop (printed; each strip must fit the cap).
    #[test]
    fn the_strips_of_a_real_crop() {
        let Some(path) = std::env::var_os("MICRINF_STRIP_PNG") else {
            eprintln!("skipped: MICRINF_STRIP_PNG not set");
            return;
        };
        let img = crate::image::decode_image(&std::fs::read(path).unwrap()).unwrap();
        let cap = 1_003_520;
        let strips = plan_strips(&img, cap, 1.0);
        println!("{} x {}: {:?}", img.width, img.height, strips);
        for r in strips.iter().flatten() {
            assert!(img.width * r.len() <= cap);
        }
    }
}
