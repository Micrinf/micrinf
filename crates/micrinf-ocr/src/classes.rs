//! The 25 classes of the layout model (`id2label` of PP-DocLayoutV4) and the label groups of the pipeline.

pub const LABELS: [&str; 25] = [
    "abstract",
    "algorithm",
    "aside_text",
    "chart",
    "content",
    "display_formula",
    "doc_title",
    "figure_title",
    "footer",
    "footer_image",
    "footnote",
    "formula_number",
    "header",
    "header_image",
    "image",
    "inline_formula",
    "number",
    "paragraph_title",
    "reference",
    "reference_content",
    "seal",
    "table",
    "text",
    "vertical_text",
    "vision_footnote",
];

pub const NUM_CLASSES: usize = LABELS.len();

/// The id of a label.
pub fn class_id(label: &str) -> Option<usize> {
    LABELS.iter().position(|l| *l == label)
}

/// Labels that get no reading-order number (`SKIP_ORDER_LABELS` of the upstream layout post-processing).
pub const SKIP_ORDER_LABELS: [&str; 11] = [
    "figure_title",
    "vision_footnote",
    "image",
    "chart",
    "table",
    "header",
    "header_image",
    "footer",
    "footer_image",
    "footnote",
    "aside_text",
];

/// Labels that are pictures, not text (`IMAGE_LABELS` of the upstream pipeline): never sent to the recognizer.
pub const IMAGE_LABELS: [&str; 3] = ["image", "header_image", "footer_image"];

/// Labels that the upstream Markdown leaves out (`markdown_ignore_labels`).
pub const MARKDOWN_IGNORE_LABELS: [&str; 7] =
    ["number", "footnote", "header", "header_image", "footer", "footer_image", "aside_text"];

/// How a class that is contained in a box of another class is treated (`layout_merge_bboxes_mode` of the upstream
/// configuration of PP-DocLayoutV4): `Large` removes a box that lies inside a box of this class, `Small` keeps
/// the inner one, `Union` does nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MergeMode {
    Union,
    Large,
    Small,
}

/// The upstream defaults: `large` for chart, display_formula, doc_title, inline_formula, paragraph_title.
pub fn default_merge_modes() -> [MergeMode; NUM_CLASSES] {
    let mut m = [MergeMode::Union; NUM_CLASSES];
    for label in ["chart", "display_formula", "doc_title", "inline_formula", "paragraph_title"] {
        m[class_id(label).expect("known label")] = MergeMode::Large;
    }
    m
}
