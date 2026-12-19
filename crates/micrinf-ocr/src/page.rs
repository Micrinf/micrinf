//! One page, CPU side, before the recognizer: layout outputs -> regions -> crops with their prompts.
//! (The result side is [`crate::document`].)
//!
//! Follows `_paddleocr_vl_prepare_page_core` of the PaddleX PaddleOCR-VL pipeline (Apache-2.0): page correction
//! (off by default), crop of every region, formula margin trim, the task of each region.

use crate::classes::IMAGE_LABELS;
use crate::crop::{crop_margin, crop_region};
use crate::image::Rgb;
use crate::inside::drop_inside_pictures;
use crate::layout::{post_process, LayoutConfig, LayoutOutputs, Region};
use crate::merge::{merge_blocks, CropBlock};
use crate::rectify::{plan_page_correction, PageCorrection, RectifyConfig};
use crate::strips::{crop_rows, plan_strips, StripMode, AUTO_THRESHOLD};
use crate::task::{is_picture, smart_resize, task_for, Task, TaskConfig, MAX_PIXELS, MIN_PIXELS};
use crate::trim::trim_overlaps;
use anyhow::Result;

#[derive(Debug, Clone)]
pub struct PageConfig {
    pub layout: LayoutConfig,
    pub tasks: TaskConfig,
    /// Page rectification from `warp_params`; `None` (the default) leaves the page as it is.
    pub rectify: Option<RectifyConfig>,
    /// Stitch `text` boxes that the layout model split (a paragraph over two columns, a text around a figure) into
    /// one image (`merge_layout_blocks` of the upstream pipeline, on by default).
    pub merge_blocks: bool,
    /// Move the top of a text box that starts inside the line of the box above it ([`crate::trim`]); not in the upstream
    /// pipeline.
    pub trim_overlaps: bool,
    /// Drop the text boxes that lie inside a picture ([`crate::inside`]), so that their text is not read a second time
    /// after the picture; not in the upstream pipeline.
    pub drop_inside_pictures: bool,
    pub min_pixels: usize,
    pub max_pixels: usize,
    /// Tables shrunk by the pixel cap are read in strips ([`crate::strips`]).
    pub strips: StripMode,
}

impl Default for PageConfig {
    fn default() -> Self {
        Self {
            layout: LayoutConfig::default(),
            tasks: TaskConfig::default(),
            rectify: None,
            merge_blocks: true,
            trim_overlaps: true,
            drop_inside_pictures: true,
            min_pixels: MIN_PIXELS,
            max_pixels: MAX_PIXELS,
            strips: StripMode::Auto,
        }
    }
}

/// An image for the recognizer.
#[derive(Debug, Clone)]
pub struct Job {
    /// Index into [`PagePlan::regions`].
    pub region: usize,
    pub task: Task,
    pub image: Rgb,
    /// The size (height, width) the recognizer resizes the image to; its grid is that over 14.
    pub target: (usize, usize),
}

impl Job {
    pub fn prompt(&self) -> &'static str {
        self.task.prompt()
    }
}

/// A region that stays a picture in the document.
#[derive(Debug, Clone)]
pub struct Picture {
    pub region: usize,
    /// Relative path the Markdown refers to (`imgs/img_in_<label>_box_<x1>_<y1>_<x2>_<y2>.jpg`).
    pub path: String,
    pub image: Rgb,
}

/// The CPU work for one page.
#[derive(Debug, Clone)]
pub struct PagePlan {
    pub width: usize,
    pub height: usize,
    /// In reading order (boxes of a stitched group follow its first box).
    pub regions: Vec<Region>,
    /// Per region: the group it was stitched into (the position in `regions` of the first box of the group); `None` for a box that stands alone. The first box of a group has the job with the
    /// stitched image, the other boxes have no job.
    pub groups: Vec<Option<usize>>,
    pub jobs: Vec<Job>,
    pub pictures: Vec<Picture>,
    pub correction: Option<PageCorrection>,
}

/// Moves a region from one pixel size to another: the quad by the factors, the box as the rounded bounds of the
/// scaled box, kept inside the page.
fn scale_region(r: &mut Region, sx: f64, sy: f64, page: &Rgb) {
    for p in &mut r.quad {
        *p = [p[0] * sx, p[1] * sy];
    }
    let b = r.bbox;
    let (w, h) = (page.width as i32, page.height as i32);
    r.bbox = [
        ((b[0] as f64 * sx).round() as i32).clamp(0, w),
        ((b[1] as f64 * sy).round() as i32).clamp(0, h),
        ((b[2] as f64 * sx).round() as i32).clamp(0, w),
        ((b[3] as f64 * sy).round() as i32).clamp(0, h),
    ];
}

/// Path of the file of a picture region (`construct_img_path`).
pub fn picture_path(region: &Region) -> String {
    format!(
        "imgs/img_in_{}_box_{}_{}_{}_{}.jpg",
        region.label, region.bbox[0], region.bbox[1], region.bbox[2], region.bbox[3]
    )
}

impl PagePlan {
    /// Puts `p<page>_` before the file name of every picture (`imgs/p0001_img_in_...`, page from 1), so that the
    /// pictures of the pages of one document do not share names. Call before [`crate::document::assemble`].
    pub fn prefix_pictures(&mut self, page: usize) {
        for p in &mut self.pictures {
            if let Some(name) = p.path.strip_prefix("imgs/") {
                p.path = format!("imgs/p{page:04}_{name}");
            }
        }
    }
}

/// Layout outputs of a `page` -> regions, crops and prompts.
pub fn plan_page(page: &Rgb, outputs: &LayoutOutputs, cfg: &PageConfig) -> Result<PagePlan> {
    plan_page_from(page, outputs, cfg, (page.width, page.height))
}

/// Like [`plan_page`], for layout outputs of the same page drawn at another size (`layout_size`, width x height): the
/// regions are found in that size, as the layout model saw the page, and scaled to the pixels of `page`, which the
/// crops are cut from.
pub fn plan_page_from(
    page: &Rgb,
    outputs: &LayoutOutputs,
    cfg: &PageConfig,
    layout_size: (usize, usize),
) -> Result<PagePlan> {
    let mut regions = post_process(outputs, layout_size.0, layout_size.1, &cfg.layout)?;
    if layout_size != (page.width, page.height) {
        for r in &mut regions {
            scale_region(r, page.width as f64 / layout_size.0 as f64, page.height as f64 / layout_size.1 as f64, page);
        }
    }
    if cfg.trim_overlaps {
        trim_overlaps(&mut regions);
    }
    if cfg.drop_inside_pictures {
        drop_inside_pictures(&mut regions, page.width, page.height);
    }
    let correction = match (&cfg.rectify, outputs.warp_params) {
        (Some(r), Some(w)) => plan_page_correction(page.height, page.width, w, r),
        _ => None,
    };
    let crops: Vec<CropBlock> = regions
        .iter()
        .enumerate()
        .map(|(i, r)| CropBlock {
            region: i,
            label: r.label.to_string(),
            bbox: r.bbox,
            quad: r.quad,
            image: Some(crop_region(page, r.bbox, &r.quad, correction.as_ref())),
            group_id: None,
            merge_aligns: None,
        })
        .collect();
    let crops = if cfg.merge_blocks {
        let mut keep: Vec<&str> = Vec::new();
        if !cfg.tasks.ocr_for_images {
            keep.extend(IMAGE_LABELS);
        }
        if !cfg.tasks.chart {
            keep.push("chart");
        }
        if !cfg.tasks.seal {
            keep.push("seal");
        }
        keep.push("table");
        merge_blocks(&crops, &keep, correction.as_ref())
    } else {
        crops
    };
    // the group id of upstream counts boxes before the stitching; here it is the position of the first box
    let groups: Vec<Option<usize>> =
        crops.iter().map(|b| b.group_id.and_then(|g| crops.iter().position(|c| c.region == g))).collect();
    let regions: Vec<Region> = crops.iter().map(|b| regions[b.region].clone()).collect();

    let (mut jobs, mut pictures) = (Vec::new(), Vec::new());
    for (i, (r, block)) in regions.iter().zip(crops).enumerate() {
        let Some(crop) = block.image else { continue };
        if crop.width == 0 || crop.height == 0 {
            continue;
        }
        match task_for(r.label, &cfg.tasks) {
            Some(task) => {
                let image = if task == Task::Formula {
                    // a margin trim that leaves 2 pixels or less is not used
                    let trimmed = crop_margin(&crop);
                    if trimmed.width > 2 && trimmed.height > 2 {
                        trimmed
                    } else {
                        crop
                    }
                } else {
                    crop
                };
                // a strip beyond the recognizer's aspect-ratio limit (200) cannot be read: no job, empty text
                let Ok(target) = smart_resize(image.height, image.width, cfg.min_pixels, cfg.max_pixels) else {
                    // a table that cannot be read is not lost: its picture goes into the document
                    if task == Task::Table {
                        pictures.push(Picture { region: i, path: picture_path(r), image });
                    }
                    continue;
                };
                // a table shrunk by the cap: its strips are jobs of the same region, in order
                let threshold = match cfg.strips {
                    StripMode::Off => 0.0,
                    StripMode::Auto => AUTO_THRESHOLD,
                    StripMode::Always => 1.0,
                };
                let strips: Option<Vec<Job>> = (task == Task::Table && threshold > 0.0)
                    .then(|| plan_strips(&image, cfg.max_pixels, threshold))
                    .flatten()
                    .and_then(|ranges| {
                        ranges
                            .into_iter()
                            .map(|r| {
                                let strip = crop_rows(&image, r);
                                let target =
                                    smart_resize(strip.height, strip.width, cfg.min_pixels, cfg.max_pixels).ok()?;
                                Some(Job { region: i, task, image: strip, target })
                            })
                            .collect()
                    });
                match strips {
                    Some(v) => jobs.extend(v),
                    None => jobs.push(Job { region: i, task, image, target }),
                }
            }
            None => {
                if is_picture(r.label, &cfg.tasks) {
                    pictures.push(Picture { region: i, path: picture_path(r), image: crop });
                }
            }
        }
    }
    Ok(PagePlan { width: page.width, height: page.height, regions, groups, jobs, pictures, correction })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_scales_to_the_pixels_of_the_page_it_is_cut_from() {
        let page = Rgb::new(200, 100, 255);
        let mut r = Region {
            class: 0,
            label: "text",
            score: 0.9,
            bbox: [10, 20, 144, 72],
            quad: [[10.0, 20.0], [144.0, 20.0], [144.0, 72.0], [10.0, 72.0]],
            order: Some(1),
        };
        // a page drawn at 144 dpi (144 x 72) read at 200 dpi (200 x 100)
        scale_region(&mut r, 200.0 / 144.0, 100.0 / 72.0, &page);
        assert_eq!(r.bbox, [14, 28, 200, 100]);
        assert!((r.quad[2][0] - 200.0).abs() < 1e-9 && (r.quad[2][1] - 100.0).abs() < 1e-9);
        assert!((r.quad[0][0] - 10.0 * 200.0 / 144.0).abs() < 1e-9);
    }

    #[test]
    fn a_scaled_box_stays_inside_the_page() {
        let page = Rgb::new(10, 10, 255);
        let mut r =
            Region { class: 0, label: "text", score: 0.9, bbox: [0, 0, 9, 9], quad: [[0.0; 2]; 4], order: None };
        scale_region(&mut r, 1.2, 1.2, &page);
        assert_eq!(r.bbox, [0, 0, 10, 10]);
    }
}
