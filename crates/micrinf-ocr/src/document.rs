//! The recognizer's texts -> blocks -> one Markdown text and one JSON document.
//!
//! Follows `_paddleocr_vl_assemble_parsing_results` (text clean-up, table to HTML, LaTeX delimiters) and
//! `PaddleOCRVLResult._to_markdown` / `_to_json` with `MarkdownConverter` and `build_handle_funcs_dict`
//! (PaddleX `pipelines/paddleocr_vl/{pipeline,result}.py`, `common/result/converter/`; Apache-2.0), in their plain
//! form (`pretty=False`: no centring `<div>`s). Where this differs from upstream:
//! - a table is a pipe table (HTML only when a cell spans rows or columns, or with `TableStyle::Html`) written
//!   alone between blank lines (upstream: HTML, with extra newlines);
//! - a formula is trimmed, and a display formula without any `$` is wrapped in `$$ ... $$`;
//! - headings are numbered by the `format_title` rule only; the document-level step that sets heading levels from
//!   the whole document (`assign_levels_to_parsing_res`), merges tables across pages (`merge_tables_across_pages`),
//!   joins pages (`concatenate_pages`) and the optional `doc_postprocess` models is a later step, not built.

use crate::alt::alt_text;
use crate::classes::MARKDOWN_IGNORE_LABELS;
use crate::otsl::{otsl_to_html, parse_otsl};
use crate::page::PagePlan;
use crate::strips::merge_strip_otsl;
use crate::task::{task_for, Task, TaskConfig};
use crate::text::{
    collapse_soft_newlines, convert_latex_delimiters, format_first_line, format_title, normalize_newlines,
    truncate_repetitive_content,
};
use serde_json::{json, Value};

/// How tables go into the Markdown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TableStyle {
    /// `<table>` HTML, as upstream.
    Html,
    /// A pipe table; HTML only for a table with a spanning cell, which a pipe table cannot say (the default).
    Markdown,
}

#[derive(Debug, Clone)]
pub struct DocumentConfig {
    pub table: TableStyle,
    pub tasks: TaskConfig,
    /// Labels left out of the Markdown (they stay in the JSON).
    pub ignore_labels: Vec<String>,
    /// Put the number of a display formula in it as `\tag*{..}`.
    pub show_formula_number: bool,
}

impl Default for DocumentConfig {
    fn default() -> Self {
        Self {
            table: TableStyle::Markdown,
            tasks: TaskConfig::default(),
            ignore_labels: MARKDOWN_IGNORE_LABELS.iter().map(|s| s.to_string()).collect(),
            show_formula_number: false,
        }
    }
}

/// One block of the page, in reading order.
#[derive(Debug, Clone)]
pub struct Block {
    pub class: usize,
    pub label: String,
    pub score: f32,
    pub bbox: [i32; 4],
    pub quad: [[f64; 2]; 4],
    pub order: Option<u32>,
    /// What the recognizer said, cleaned (tables as HTML, LaTeX delimiters as `$`).
    pub content: String,
    /// The recognizer's text as it came (OTSL for tables).
    pub raw: String,
    /// The file of the picture of this block, when it has one.
    pub image: Option<String>,
    /// Index of the first block of the group this block was stitched into (as `group_id` upstream); the block's
    /// own index when it stands alone.
    pub group_id: usize,
    /// A box whose text is read with the first box of its group: it has no text of its own and is left out of the
    /// Markdown.
    pub stitched: bool,
    /// The strips a table was read in (0 when it was read whole).
    pub strips: usize,
}

#[derive(Debug, Clone)]
pub struct Document {
    pub width: usize,
    pub height: usize,
    pub blocks: Vec<Block>,
    config: DocumentConfig,
}

/// Brings the texts of the recognizer (one per job of the plan, in the order of `plan.jobs`; `None` for a job that
/// failed) together with the regions of the page.
pub fn assemble(plan: &PagePlan, texts: &[Option<String>], cfg: &DocumentConfig) -> Document {
    let mut blocks: Vec<Block> = plan
        .regions
        .iter()
        .map(|r| Block {
            class: r.class,
            label: r.label.to_string(),
            score: r.score,
            bbox: r.bbox,
            quad: r.quad,
            order: r.order,
            content: String::new(),
            raw: String::new(),
            image: None,
            group_id: 0,
            stitched: false,
            strips: 0,
        })
        .collect();
    // the jobs of one region (the strips of a table) are read as one text
    let mut done = vec![false; blocks.len()];
    for job in &plan.jobs {
        if std::mem::replace(&mut done[job.region], true) {
            continue;
        }
        let parts: Vec<String> = plan
            .jobs
            .iter()
            .zip(texts)
            .filter(|(o, _)| o.region == job.region)
            .map(|(_, t)| t.clone().unwrap_or_default())
            .collect();
        let b = &mut blocks[job.region];
        b.strips = if parts.len() > 1 { parts.len() } else { 0 };
        let raw = if parts.len() > 1 { merge_strip_otsl(&parts) } else { parts[0].clone() };
        let min_count = if b.label == "table" { 5000 } else { 50 };
        let mut s = truncate_repetitive_content(&raw, min_count);
        s = convert_latex_delimiters(&s, b.label == "formula_number");
        if job.task == Task::Table {
            let html = otsl_to_html(&s);
            if !html.is_empty() {
                s = html;
            }
        }
        b.raw = raw;
        b.content = s;
    }
    for p in &plan.pictures {
        blocks[p.region].image = Some(p.path.clone());
    }
    for (i, b) in blocks.iter_mut().enumerate() {
        b.group_id = plan.groups[i].unwrap_or(i);
        b.stitched = plan.groups[i].is_some()
            && !plan.jobs.iter().any(|j| j.region == i)
            && !plan.pictures.iter().any(|p| p.region == i);
    }
    Document { width: plan.width, height: plan.height, blocks, config: cfg.clone() }
}

impl Document {
    fn render(&self, i: usize, b: &Block, next: Option<&Block>) -> Option<String> {
        let c = b.content.as_str();
        let picture = |b: &Block| {
            let alt = if b.label == "table" { "Table".to_string() } else { alt_text(&self.blocks, i, self.height) };
            b.image.as_ref().map(|p| format!("![{alt}]({})", collapse_soft_newlines(p)))
        };
        let reads = |label: &str| task_for(label, &self.config.tasks).is_some();
        Some(match b.label.as_str() {
            "paragraph_title" => format_title(c),
            "doc_title" => collapse_soft_newlines(&format!("# {c}")),
            "text" | "vertical_text" | "reference_content" | "vision_footnote" => normalize_newlines(c),
            "figure_title" | "spotting" | "number" | "footnote" | "header" | "footer" | "aside_text" => c.to_string(),
            "abstract" => format_first_line(c, &["摘要", "abstract"], " ", |l| format!("## {l}\n")),
            "reference" => format_first_line(c, &["参考文献", "references"], "\n", |l| format!("## {l}")),
            "content" => c.replace("-\n", "  \n").replace('\n', "  \n"),
            "algorithm" => c.trim_matches('\n').to_string(),
            "chart" if reads("chart") => chart_to_html(c),
            "image" | "header_image" | "footer_image" | "chart" | "seal" => {
                let mut s = picture(b).unwrap_or_default();
                if reads(&b.label) && !c.trim().is_empty() {
                    s = format!("{s}\n\n{}", c.trim());
                }
                s.trim().to_string()
            }
            // a table that could not be read (its picture was kept instead) stays in the document as a picture
            "table" if c.trim().is_empty() && b.image.is_some() => picture(b).unwrap_or_default(),
            "table" => match (self.config.table, parse_otsl(&b.raw)) {
                (TableStyle::Markdown, Some(t)) if t.to_markdown().is_some() => t.to_markdown().unwrap_or_default(),
                _ => c.to_string(),
            },
            "display_formula" | "inline_formula" | "formula" => {
                let mut f = c.trim().to_string();
                if self.config.show_formula_number {
                    if let Some(n) = next.filter(|n| n.label == "formula_number") {
                        f = format!("$$ {} \\tag*{{{}}}$$", f.replace("$$", "").trim(), n.content.trim());
                    }
                }
                if b.label == "display_formula" && !f.contains('$') && !f.is_empty() {
                    f = format!("$$ {f} $$");
                }
                f
            }
            _ => return None,
        })
    }

    /// What block `i` contributes to the Markdown: `None` for a block that is left out (an ignored label, a stitched box,
    /// a label the converter has no form for).
    pub fn region_markdown(&self, i: usize) -> Option<String> {
        let b = &self.blocks[i];
        if b.stitched || self.config.ignore_labels.contains(&b.label) {
            return None;
        }
        self.render(i, b, self.blocks.get(i + 1))
    }

    /// The Markdown of the page: blocks in reading order, one blank line between them. Labels in
    /// `ignore_labels`, and labels the converter has no form for (`formula_number`), are left out.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        for piece in (0..self.blocks.len()).filter_map(|i| self.region_markdown(i)) {
            if !out.is_empty() {
                out.push_str("\n\n");
            }
            out.push_str(&piece);
        }
        out
    }

    /// The JSON of the page: size and one entry per region (class, quad, order, text), in reading order.
    pub fn to_json(&self) -> Value {
        let regions: Vec<Value> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(id, b)| {
                let mut v = json!({
                    "id": id,
                    "class": b.class,
                    "label": b.label,
                    "score": (b.score as f64 * 1e4).round() / 1e4,
                    "bbox": b.bbox,
                    "quad": b.quad,
                    "order": b.order,
                    "group_id": b.group_id,
                    "text": b.content,
                });
                if let Some(p) = &b.image {
                    v["image"] = json!(p);
                }
                v
            })
            .collect();
        json!({ "width": self.width, "height": self.height, "regions": regions })
    }
}

impl Document {
    /// This page as an entry of `pages` in a saved document's `document.json` (docs/ocr-documents.md): page number
    /// from 1, the original page's size, the file of the page image, and per region the recognizer's raw text and
    /// what it contributes to the Markdown.
    pub fn page_json(&self, page: usize, image: &str) -> Value {
        let regions: Vec<Value> = self
            .blocks
            .iter()
            .enumerate()
            .map(|(id, b)| {
                let mut v = json!({
                    "id": id,
                    "label": b.label,
                    "score": (b.score as f64 * 1e4).round() / 1e4,
                    "bbox": b.bbox,
                    "quad": b.quad,
                    "order": b.order,
                    "group_id": b.group_id,
                    "text": b.raw,
                    "markdown": self.region_markdown(id),
                });
                if let Some(p) = &b.image {
                    v["image"] = json!(p);
                }
                if b.strips > 1 {
                    v["strips"] = json!(b.strips);
                }
                v
            })
            .collect();
        json!({ "page": page, "width": self.width, "height": self.height, "image": image, "regions": regions })
    }
}

/// `format_chart2html_table`: the recognizer's chart text (rows of `a | b | c`, the first row is the header) as an
/// HTML table.
fn chart_to_html(content: &str) -> String {
    let mut lines = content.split('\n');
    let cells = |l: &str, tag: &str| {
        l.split('|').map(|c| format!("<{tag} style='text-align: center;'>{}</{tag}>", c.trim())).collect::<String>()
    };
    let mut html = String::from("<table border=1 style='margin: auto; width: max-content;'>\n");
    html.push_str(&format!("  <thead><tr>{}</tr></thead>\n  <tbody>\n", cells(lines.next().unwrap_or(""), "th")));
    for l in lines {
        html.push_str(&format!("    <tr>{}</tr>\n", cells(l, "td")));
    }
    html.push_str("  </tbody>\n</table>");
    html
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::Rgb;
    use crate::layout::Region;
    use crate::page::{Job, Picture};

    fn region(label: &'static str, class: usize, order: Option<u32>) -> Region {
        Region {
            class,
            label,
            score: 0.9,
            bbox: [0, 0, 10, 10],
            quad: [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]],
            order,
        }
    }

    fn job(region: usize, task: Task) -> Job {
        Job { region, task, image: Rgb::new(1, 1, 0), target: (28, 28) }
    }

    #[test]
    fn pictures_ignored_labels_and_formula_numbers() {
        let regions = vec![
            region("header", 12, None),
            region("doc_title", 6, Some(1)),
            region("image", 14, None),
            region("display_formula", 5, Some(2)),
            region("formula_number", 11, Some(3)),
            region("number", 16, None),
        ];
        let plan = PagePlan {
            width: 100,
            height: 100,
            regions,
            groups: vec![None; 6],
            jobs: vec![
                job(0, Task::Ocr),
                job(1, Task::Ocr),
                job(3, Task::Formula),
                job(4, Task::Ocr),
                job(5, Task::Ocr),
            ],
            pictures: vec![Picture {
                region: 2,
                path: "imgs/img_in_image_box_0_0_10_10.jpg".into(),
                image: Rgb::new(1, 1, 0),
            }],
            correction: None,
        };
        let texts: Vec<Option<String>> = ["Page header", "A Title\nin two lines", "E = mc^2", "\\[(1)\\]", "7"]
            .iter()
            .map(|s| Some(s.to_string()))
            .collect();
        let doc = assemble(&plan, &texts, &DocumentConfig::default());
        // header and number are left out; the formula without delimiters is wrapped; the number block has no form
        assert_eq!(
            doc.to_markdown(),
            "# A Title in two lines\n\n![Figure](imgs/img_in_image_box_0_0_10_10.jpg)\n\n$$ E = mc^2 $$"
        );
        let cfg = DocumentConfig { show_formula_number: true, ..DocumentConfig::default() };
        assert!(assemble(&plan, &texts, &cfg).to_markdown().ends_with("\n\n$$ E = mc^2 \\tag*{(1)}$$"));
        // the JSON keeps the ignored regions
        let j = doc.to_json();
        assert_eq!(j["regions"].as_array().unwrap().len(), 6);
        assert_eq!(j["regions"][0]["text"], "Page header");
        assert_eq!(j["regions"][2]["image"], "imgs/img_in_image_box_0_0_10_10.jpg");
    }

    #[test]
    fn every_picture_chart_and_table_is_in_the_markdown_in_reading_order() {
        let mut regions = vec![
            region("text", 22, Some(1)),
            region("image", 14, None),
            region("figure_title", 7, None),
            region("chart", 3, None),
            region("table", 21, None),
            region("text", 22, Some(2)),
        ];
        // the boxes: a figure with its caption below, a chart without one, then a table
        regions[0].bbox = [0, 0, 100, 40];
        regions[1].bbox = [0, 50, 100, 200];
        regions[2].bbox = [0, 205, 100, 230];
        regions[3].bbox = [0, 300, 100, 450];
        regions[4].bbox = [0, 500, 100, 600];
        regions[5].bbox = [0, 700, 100, 740];
        let plan = PagePlan {
            width: 100,
            height: 1000,
            regions,
            groups: vec![None; 6],
            jobs: vec![job(0, Task::Ocr), job(2, Task::Ocr), job(4, Task::Table), job(5, Task::Ocr)],
            pictures: vec![
                Picture { region: 1, path: "imgs/a.jpg".into(), image: Rgb::new(1, 1, 0) },
                Picture { region: 3, path: "imgs/b.jpg".into(), image: Rgb::new(1, 1, 0) },
            ],
            correction: None,
        };
        let texts: Vec<Option<String>> = ["Intro", "Figure 1: A [sketch]", "<fcel>A<fcel>B<nl>", "End"]
            .iter()
            .map(|s| Some(s.to_string()))
            .collect();
        let md = assemble(&plan, &texts, &DocumentConfig::default()).to_markdown();
        assert_eq!(
            md,
            "Intro\n\n![Figure 1: A \\[sketch\\]](imgs/a.jpg)\n\nFigure 1: A [sketch]\n\n![Chart](imgs/b.jpg)\n\n| A | B |\n| --- | --- |\n\nEnd"
        );
    }

    #[test]
    fn an_unreadable_table_stays_as_a_picture() {
        let mut regions = vec![region("table", 21, None)];
        regions[0].bbox = [0, 0, 100, 10];
        let plan = PagePlan {
            width: 100,
            height: 100,
            regions,
            groups: vec![None],
            jobs: vec![],
            pictures: vec![Picture { region: 0, path: "imgs/t.jpg".into(), image: Rgb::new(1, 1, 0) }],
            correction: None,
        };
        assert_eq!(assemble(&plan, &[], &DocumentConfig::default()).to_markdown(), "![Table](imgs/t.jpg)");
    }

    #[test]
    fn a_table_with_spans_stays_html_in_the_default_style() {
        let plan = PagePlan {
            width: 100,
            height: 100,
            regions: vec![region("table", 21, None)],
            groups: vec![None],
            jobs: vec![job(0, Task::Table)],
            pictures: vec![],
            correction: None,
        };
        let texts = vec![Some("<fcel>A<lcel><nl><fcel>x<fcel>y<nl>".to_string())];
        let md = assemble(&plan, &texts, &DocumentConfig::default()).to_markdown();
        assert_eq!(md, "<table><tr><td colspan=\"2\">A</td></tr><tr><td>x</td><td>y</td></tr></table>");
    }

    #[test]
    fn a_stitched_box_has_no_text_and_no_line_of_its_own() {
        let plan = PagePlan {
            width: 100,
            height: 100,
            regions: vec![region("text", 22, Some(1)), region("text", 22, Some(2)), region("text", 22, Some(3))],
            groups: vec![Some(0), Some(0), Some(2)],
            jobs: vec![job(0, Task::Ocr), job(2, Task::Ocr)],
            pictures: vec![],
            correction: None,
        };
        let texts = vec![Some("one paragraph over two columns".to_string()), Some("next".to_string())];
        let doc = assemble(&plan, &texts, &DocumentConfig::default());
        assert_eq!(doc.to_markdown(), "one paragraph over two columns\n\nnext");
        let j = doc.to_json();
        assert_eq!(j["regions"][1]["group_id"], 0);
        assert_eq!(j["regions"][1]["text"], "");
        assert_eq!(j["regions"][2]["group_id"], 2);
    }

    #[test]
    fn the_strips_of_a_table_are_one_table() {
        let plan = PagePlan {
            width: 100,
            height: 100,
            regions: vec![region("text", 22, Some(1)), region("table", 21, Some(2))],
            groups: vec![None; 2],
            jobs: vec![job(0, Task::Ocr), job(1, Task::Table), job(1, Task::Table), job(1, Task::Table)],
            pictures: vec![],
            correction: None,
        };
        let texts: Vec<Option<String>> = [
            "intro",
            "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl>",
            "<fcel>A<fcel>B<nl><fcel>3<fcel>4<nl>",
            "<fcel>5<fcel>6<nl>",
        ]
        .iter()
        .map(|s| Some(s.to_string()))
        .collect();
        let doc = assemble(&plan, &texts, &DocumentConfig::default());
        assert_eq!(doc.to_markdown(), "intro\n\n| A | B |\n| --- | --- |\n| 1 | 2 |\n| 3 | 4 |\n| 5 | 6 |");
        let j = doc.page_json(1, "pages/p0001.jpg");
        assert_eq!(j["regions"][1]["strips"], 3);
        assert!(j["regions"][0].get("strips").is_none());
        assert_eq!(j["regions"][1]["text"], "<fcel>A<fcel>B<nl><fcel>1<fcel>2<nl><fcel>3<fcel>4<nl><fcel>5<fcel>6<nl>");
    }
}
