//! Stitching of split text boxes: `merge_blocks` of the PaddleOCR-VL pipeline.
//!
//! Port of `merge_blocks`, `merge_images` and `calc_merged_wh` (PaddleX `pipelines/paddleocr_vl/utils.py`) with
//! `calculate_overlap_ratio` and `calculate_projection_overlap_ratio` (`layout_parsing/utils.py`), Apache-2.0.
//! A paragraph that the layout model cut into several `text` boxes (the end of one column and the start of the next,
//! or a text that wraps a figure) is recognized as one image: the crops are put under one another, left, right or
//! centre aligned, and the text comes back once, for the first box of the group.
//!
//! Two consecutive `text` boxes (the boxes of other labels between them do not count) are joined when
//! - *cross*: they do not overlap horizontally, the second starts right of the first and above its bottom, at a gap
//!   below 30 % of the wider one (the next column);
//! - *up-down*: they overlap horizontally, the second is under the first within half of the taller height, exactly one
//!   of their left and right edges is aligned (within 5 pixels) and a picture or table touches the box that
//!   encloses both (the text wraps it).
//!
//! A group whose stitched image is three times taller than wide is not stitched.

use crate::geometry::{bounds, Point};
use crate::image::Rgb;
use crate::rectify::{apply, PageCorrection};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Align {
    Left,
    Right,
    Center,
}

/// A cropped region on its way to the recognizer.
#[derive(Debug, Clone)]
pub struct CropBlock {
    /// Index of the region in the layout result (before merging).
    pub region: usize,
    pub label: String,
    pub bbox: [i32; 4],
    pub quad: [Point; 4],
    /// The pixels; `None` for a box whose text is read with the first box of its group.
    pub image: Option<Rgb>,
    /// Index of the first box of the group (in the list given to [`merge_blocks`]); `None` for a box that stands alone.
    pub group_id: Option<usize>,
    /// The alignments of the stitching (first box of a group only).
    pub merge_aligns: Option<Vec<Align>>,
}

fn overlap_union(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let iw = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    let ih = (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    let inter = iw * ih;
    let area = |x: &[f64; 4]| ((x[2] - x[0]) * (x[3] - x[1])).abs();
    let reference = area(a) + area(b) - inter;
    if reference == 0.0 {
        0.0
    } else {
        inter / reference
    }
}

/// `calculate_projection_overlap_ratio(.., "horizontal")`: overlap of the x ranges over their union.
fn horizontal_projection_overlap(a: &[f64; 4], b: &[f64; 4]) -> f64 {
    let overlap = a[2].min(b[2]) - a[0].max(b[0]);
    if overlap <= 0.0 {
        return 0.0;
    }
    let reference = a[2].max(b[2]) - a[0].min(b[0]);
    if reference > 0.0 {
        overlap / reference
    } else {
        0.0
    }
}

/// The boxes the grouping compares: the boxes themselves, or the bounds of the quads mapped by the page correction
/// (a quarter turn is the matrix `[[0, 1, 0], [-1, 0, 0], [0, 0, 1]]` to the power k).
fn comparison_boxes(blocks: &[CropBlock], correction: Option<&PageCorrection>) -> Vec<[f64; 4]> {
    let map: Option<Box<dyn Fn(Point) -> Point>> = match correction {
        None => None,
        Some(PageCorrection::Homography(h)) => {
            let h = *h;
            Some(Box::new(move |p| apply(&h, p)))
        }
        Some(PageCorrection::Rot90(k)) => {
            let k = *k;
            Some(Box::new(move |p| {
                let mut p = p;
                for _ in 0..k {
                    p = [p[1], -p[0]];
                }
                p
            }))
        }
    };
    blocks
        .iter()
        .map(|b| match &map {
            None => b.bbox.map(|v| v as f64),
            Some(f) => {
                let pts: Vec<Point> = b.quad.iter().map(|&p| f(p)).collect();
                bounds(&pts)
            }
        })
        .collect()
}

/// `merge_images`: the images one under another on a white canvas, as wide as the widest.
pub fn merge_images(images: &[&Rgb], aligns: &[Align]) -> Rgb {
    assert!(!images.is_empty() && aligns.len() + 1 == images.len());
    if images.len() == 1 {
        return images[0].clone();
    }
    let mut offsets = vec![0usize; images.len()];
    let mut merged_w = images[0].width;
    for i in 1..images.len() {
        let w2 = images[i].width;
        let step = merged_w.max(w2);
        let (x1, x2) = match aligns[i - 1] {
            Align::Center => ((step - merged_w) / 2, (step - w2) / 2),
            Align::Right => (step - merged_w, step - w2),
            Align::Left => (0, 0),
        };
        for o in offsets.iter_mut().take(i) {
            *o += x1;
        }
        offsets[i] = x2;
        merged_w = step;
    }
    let total_h: usize = images.iter().map(|i| i.height).sum();
    let mut canvas = Rgb::new(merged_w, total_h, 255);
    let mut y0 = 0;
    for (img, &x0) in images.iter().zip(&offsets) {
        for y in 0..img.height {
            let dst = ((y0 + y) * merged_w + x0) * 3;
            canvas.data[dst..dst + img.width * 3]
                .copy_from_slice(&img.data[y * img.width * 3..(y + 1) * img.width * 3]);
        }
        y0 += img.height;
    }
    canvas
}

/// `merge_blocks`: `non_merge_labels` (pictures and tables) are never merged. Blocks come back in the order of the
/// original: the boxes of a group follow its first box, and the non-merge boxes that lay between them follow the group.
pub fn merge_blocks(
    blocks: &[CropBlock],
    non_merge_labels: &[&str],
    correction: Option<&PageCorrection>,
) -> Vec<CropBlock> {
    let boxes = comparison_boxes(blocks, correction);
    let is_non_merge = |i: usize| non_merge_labels.contains(&blocks[i].label.as_str());
    let to_merge: Vec<usize> = (0..blocks.len()).filter(|&i| !is_non_merge(i)).collect();
    let aligned = |a: f64, b: f64| (a - b).abs() <= 5.0;

    let overlaps_other_box = |idx: usize, prev: usize| -> bool {
        let (p, b) = (&boxes[prev], &boxes[idx]);
        let union = [p[0].min(b[0]), p[1].min(b[1]), p[2].max(b[2]), p[3].max(b[3])];
        (0..blocks.len()).any(|k| k != idx && k != prev && is_non_merge(k) && overlap_union(&union, &boxes[k]) > 0.0)
    };

    // groups of consecutive mergeable boxes
    let mut groups: Vec<(Vec<usize>, Vec<Align>)> = Vec::new();
    let (mut current, mut aligns): (Vec<usize>, Vec<Align>) = (Vec::new(), Vec::new());
    for (i, &idx) in to_merge.iter().enumerate() {
        if current.is_empty() {
            current = vec![idx];
            aligns = Vec::new();
            continue;
        }
        let prev = to_merge[i - 1];
        let (pb, bb) = (&boxes[prev], &boxes[idx]);
        let iou_h = horizontal_projection_overlap(bb, pb);
        let same_text = blocks[idx].label == "text" && blocks[prev].label == "text";
        let is_cross = iou_h == 0.0
            && same_text
            && bb[0] > pb[2]
            && bb[1] < pb[3]
            && bb[0] - pb[2] < (pb[2] - pb[0]).max(bb[2] - bb[0]) * 0.3;
        let is_updown = iou_h > 0.0
            && same_text
            && bb[3] >= pb[1]
            && (bb[1] - pb[3]).abs() < (pb[3] - pb[1]).max(bb[3] - bb[1]) * 0.5
            && (aligned(bb[0], pb[0]) ^ aligned(bb[2], pb[2]))
            && overlaps_other_box(idx, prev);
        let mode = if is_cross {
            Some(Align::Center)
        } else if is_updown {
            Some(if aligned(bb[0], pb[0]) {
                Align::Left
            } else if aligned(bb[2], pb[2]) {
                Align::Right
            } else {
                Align::Center
            })
        } else {
            None
        };
        match mode {
            Some(m) => {
                current.push(idx);
                aligns.push(m);
            }
            None => {
                groups.push((std::mem::take(&mut current), std::mem::take(&mut aligns)));
                current = vec![idx];
            }
        }
    }
    if !current.is_empty() {
        groups.push((current, aligns));
    }

    let mut out: Vec<CropBlock> = Vec::new();
    let mut used = vec![false; blocks.len()];
    let mut idx = 0;
    while idx < blocks.len() {
        let group = groups.iter().find(|(g, _)| g.iter().min() == Some(&idx) && g.iter().all(|&i| !used[i]));
        if let Some((members, aligns)) = group {
            let end = *members.iter().max().expect("group");
            let imgs: Vec<&Rgb> = members.iter().filter_map(|&i| blocks[i].image.as_ref()).collect();
            if imgs.len() == members.len() {
                let w = imgs.iter().map(|i| i.width).max().unwrap_or(0);
                let h: usize = imgs.iter().map(|i| i.height).sum();
                let ratio = if w != 0 { h as f64 / w as f64 } else { f64::INFINITY };
                if ratio >= 3.0 {
                    for &m in members {
                        let mut b = blocks[m].clone();
                        b.merge_aligns = None;
                        out.push(b);
                        used[m] = true;
                    }
                } else {
                    let merged = merge_images(&imgs, aligns);
                    for (j, &m) in members.iter().enumerate() {
                        let mut b = blocks[m].clone();
                        b.image = if j == 0 { Some(merged.clone()) } else { None };
                        b.merge_aligns = if j == 0 { Some(aligns.clone()) } else { None };
                        b.group_id = Some(members[0]);
                        out.push(b);
                        used[m] = true;
                    }
                }
            } else {
                // a box without pixels cannot be stitched: it stays as it is
                for &m in members {
                    out.push(blocks[m].clone());
                    used[m] = true;
                }
            }
            // non-merge boxes that lay inside the span of the group follow it
            for n in idx + 1..end {
                if is_non_merge(n) {
                    out.push(blocks[n].clone());
                    used[n] = true;
                }
            }
            idx = end + 1;
            continue;
        }
        if is_non_merge(idx) && !used[idx] {
            out.push(blocks[idx].clone());
            used[idx] = true;
        }
        idx += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stitching_aligns_and_pads_with_white() {
        let (a, b) = (Rgb::new(4, 2, 10), Rgb::new(2, 1, 20));
        let c = merge_images(&[&a, &b], &[Align::Center]);
        assert_eq!((c.width, c.height), (4, 3));
        assert_eq!(c.pixel(0, 2), [255; 3]);
        assert_eq!(c.pixel(1, 2), [20; 3]);
        assert_eq!(c.pixel(2, 2), [20; 3]);
        let r = merge_images(&[&a, &b], &[Align::Right]);
        assert_eq!((r.pixel(1, 2), r.pixel(2, 2)), ([255; 3], [20; 3]));
        // the second wider than the first: the first moves
        let l = merge_images(&[&b, &a], &[Align::Right]);
        assert_eq!((l.pixel(0, 0), l.pixel(2, 0), l.pixel(3, 0)), ([255; 3], [20; 3], [20; 3]));
    }
}
