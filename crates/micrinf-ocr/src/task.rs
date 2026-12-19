//! Which regions go to the recognizer, with which prompt and at which size.
//!
//! Follows `get_layout_parsing_results` and `_paddleocr_vl_collect_page_vlm_entries_core` of the PaddleX
//! PaddleOCR-VL pipeline (`pipelines/paddleocr_vl/pipeline.py`, Apache-2.0) and the model's `smart_resize`
//! (patch 14, merge 2, 112,896 to 1,003,520 pixels).
//!
//! Not built (later): `tokenize_figure_of_table` (pictures inside a table are painted as tokens before the table is recognized) and
//! the `Spotting:` task (it needs a layout class that PP-DocLayoutV4 does not have).

use crate::classes::{IMAGE_LABELS, MARKDOWN_IGNORE_LABELS};
use anyhow::Result;

/// What the recognizer is asked to do with an image (the model card's prompts; engine common's type).
pub use micrinf_engine_common::ocr::Task;

/// Pixel limits of the recognizer's input (`preprocessor_config.json`); the same for every task upstream.
pub const MIN_PIXELS: usize = micrinf_engine_common::ocr::image::LIMITS.min_pixels;
pub const MAX_PIXELS: usize = micrinf_engine_common::ocr::image::LIMITS.max_pixels;
/// Side multiple of a resized image: patch 14 x merge 2.
pub const FACTOR: usize = micrinf_engine_common::ocr::image::FACTOR;

/// The size (height, width) the recognizer brings an image to (`smart_resize`, engine common's).
pub fn smart_resize(height: usize, width: usize, min_pixels: usize, max_pixels: usize) -> Result<(usize, usize)> {
    use micrinf_engine_common::vision::ImageLimits;
    micrinf_engine_common::ocr::image::smart_resize(height, width, ImageLimits { min_pixels, max_pixels })
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Which tasks are on. Charts and seals are off by default: they stay pictures in the document.
#[derive(Debug, Clone, Default)]
pub struct TaskConfig {
    pub chart: bool,
    pub seal: bool,
    /// Also read the text of `image`, `header_image` and `footer_image` regions.
    pub ocr_for_images: bool,
    /// Do not recognize the labels the Markdown leaves out (header, footer, number, footnote, aside text, header
    /// and footer images). Upstream does recognize them (they appear in the JSON); skipping saves recognizer time.
    pub skip_markdown_ignored: bool,
}

/// The task of a region label, or `None` when the region is not recognized (it stays a picture).
pub fn task_for(label: &str, cfg: &TaskConfig) -> Option<Task> {
    if cfg.skip_markdown_ignored && MARKDOWN_IGNORE_LABELS.contains(&label) {
        return None;
    }
    let picture = (!cfg.ocr_for_images && IMAGE_LABELS.contains(&label))
        || (label == "chart" && !cfg.chart)
        || (label == "seal" && !cfg.seal);
    if picture {
        return None;
    }
    Some(if label == "table" {
        Task::Table
    } else if label == "chart" {
        Task::Chart
    } else if label.contains("formula") && label != "formula_number" {
        Task::Formula
    } else if label == "seal" {
        Task::Seal
    } else {
        Task::Ocr
    })
}

/// Is the picture of this label part of the Markdown (a picture region, or a chart / seal that is not read)?
pub fn is_picture(label: &str, cfg: &TaskConfig) -> bool {
    task_for(label, cfg).is_none() && (IMAGE_LABELS.contains(&label) || label == "chart" || label == "seal")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompts_and_routing() {
        let cfg = TaskConfig::default();
        assert_eq!(task_for("text", &cfg), Some(Task::Ocr));
        assert_eq!(task_for("paragraph_title", &cfg), Some(Task::Ocr));
        assert_eq!(task_for("table", &cfg), Some(Task::Table));
        assert_eq!(task_for("display_formula", &cfg), Some(Task::Formula));
        assert_eq!(task_for("inline_formula", &cfg), Some(Task::Formula));
        assert_eq!(task_for("formula_number", &cfg), Some(Task::Ocr));
        assert_eq!(task_for("image", &cfg), None);
        assert_eq!(task_for("footer_image", &cfg), None);
        assert_eq!(task_for("chart", &cfg), None);
        assert_eq!(task_for("seal", &cfg), None);
        assert!(is_picture("chart", &cfg) && !is_picture("text", &cfg));
        let on = TaskConfig { chart: true, seal: true, ..cfg.clone() };
        assert_eq!(task_for("chart", &on), Some(Task::Chart));
        assert_eq!(task_for("seal", &on), Some(Task::Seal));
        assert_eq!(task_for("image", &TaskConfig { ocr_for_images: true, ..cfg.clone() }), Some(Task::Ocr));
        // header and footer are read upstream; the option turns that off
        assert_eq!(task_for("header", &cfg), Some(Task::Ocr));
        assert_eq!(task_for("header", &TaskConfig { skip_markdown_ignored: true, ..cfg }), None);
        assert_eq!(Task::Table.prompt(), "Table Recognition:");
        assert_eq!(Task::Formula.prompt(), "Formula Recognition:");
    }

    #[test]
    fn sizes_follow_the_original_rule() {
        // grids checked against the original model: 12 x 52, 14 x 92, 84 x 60 patches
        assert_eq!(smart_resize(140, 620, MIN_PIXELS, MAX_PIXELS).unwrap(), (168, 728));
        assert_eq!(smart_resize(208, 1300, MIN_PIXELS, MAX_PIXELS).unwrap(), (196, 1288));
        assert_eq!(smart_resize(1754, 1240, MIN_PIXELS, MAX_PIXELS).unwrap(), (1176, 840));
        assert_eq!(smart_resize(10, 600, MIN_PIXELS, MAX_PIXELS).unwrap().0 % 28, 0);
        assert!(smart_resize(10, 3000, MIN_PIXELS, MAX_PIXELS).is_err());
    }
}
