//! Box clean-up of the layout post-processing: quad NMS, containment, and the final overlap filter.
//!
//! Follow PaddleX (Apache-2.0): `nms_quad`, `check_containment_quad` (`models/layout_analysis/processors.py`) and
//! `filter_boxes` with its two thresholds. Areas are the shoelace areas of the quads; intersections come from
//! [`crate::geometry`] (shapely in the original).

use crate::classes::MergeMode;
use crate::geometry::{bounds, intersection_area, polygon_area, Point};

/// One candidate box while the post-processing runs: class, score and the quad in page pixels.
#[derive(Debug, Clone)]
pub struct Candidate {
    pub class: usize,
    pub score: f64,
    pub quad: [Point; 4],
}

/// Pairwise helper: intersection of the quads `i` and `j`.
fn inter(c: &[Candidate], i: usize, j: usize) -> f64 {
    intersection_area(&c[i].quad, &c[j].quad)
}

/// NMS on the IoU of quads (`nms_quad`): highest score first; a box goes when its IoU with a kept box reaches
/// `iou_same` (same class) or `iou_diff` (other class). Returns the kept indices in the order they were chosen.
pub fn nms_quad(c: &[Candidate], iou_same: f64, iou_diff: f64) -> Vec<usize> {
    let areas: Vec<f64> = c.iter().map(|b| polygon_area(&b.quad)).collect();
    // numpy: argsort ascending, then reversed (ties come out in reverse index order)
    let mut indices: Vec<usize> = (0..c.len()).collect();
    indices.sort_by(|&a, &b| c[a].score.total_cmp(&c[b].score).then(a.cmp(&b)));
    indices.reverse();
    let mut selected = Vec::new();
    while !indices.is_empty() {
        let current = indices.remove(0);
        selected.push(current);
        indices.retain(|&i| {
            let ia = inter(c, current, i);
            let union = areas[current] + areas[i] - ia;
            let iou = if union > 0.0 { ia / union } else { 0.0 };
            let threshold = if c[current].class == c[i].class { iou_same } else { iou_diff };
            iou < threshold
        });
    }
    selected
}

/// `check_containment_quad`: `(contains_other, contained_by_other)`. Box `i` is contained in `j` when at least
/// 90 % of its area lies inside `j`. `category` and `mode` restrict the pairs: `Large` looks at boxes `j` of that
/// class, `Small` at boxes `i` of that class. (The `formula_index` rule of the original does not apply: the
/// PP-DocLayoutV4 label list has no class called `formula`.)
pub fn check_containment(c: &[Candidate], category: usize, mode: MergeMode) -> (Vec<bool>, Vec<bool>) {
    let n = c.len();
    let areas: Vec<f64> = c.iter().map(|b| polygon_area(&b.quad)).collect();
    let (mut contains, mut contained) = (vec![false; n], vec![false; n]);
    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let pair = (mode == MergeMode::Large && c[j].class == category)
                || (mode == MergeMode::Small && c[i].class == category);
            if !pair {
                continue;
            }
            if areas[i] > 0.0 && inter(c, i, j) / areas[i] >= 0.9 {
                contained[i] = true;
                contains[j] = true;
            }
        }
    }
    (contains, contained)
}

/// Overlap above which an inline formula is dropped in favour of the box it overlaps (`INLINE_FORMULA_OVERLAP_THRESH`).
pub const INLINE_FORMULA_OVERLAP: f64 = 0.5;
/// Overlap (intersection over the smaller area) above which the smaller of two boxes is dropped (`BLOCK_OVERLAP_THRESH`).
pub const BLOCK_OVERLAP: f64 = 0.7;

/// What `filter_boxes` needs to know of a region: its label, integer box and quad.
#[derive(Debug, Clone)]
pub struct Overlapping<'a> {
    pub label: &'a str,
    pub bbox: [i32; 4],
    pub quad: [Point; 4],
}

/// `filter_boxes` for quads: the indices of the regions that stay. "reference" boxes are not looked at (they are
/// dropped, as upstream does); boxes narrower or lower than 6 pixels go; of two boxes that overlap by more than
/// [`BLOCK_OVERLAP`] of the smaller one the smaller goes, except between a picture-like class (image, seal, chart,
/// or a table next to those) and another class.
pub fn filter_overlap(boxes: &[Overlapping]) -> Vec<usize> {
    let idx: Vec<usize> = (0..boxes.len()).filter(|&i| boxes[i].label != "reference").collect();
    let poly_areas: Vec<f64> = idx.iter().map(|&i| polygon_area(&boxes[i].quad)).collect();
    let n = idx.len();
    let mut dropped = vec![false; n];
    let overlap = |a: usize, b: usize| {
        let small = poly_areas[a].min(poly_areas[b]);
        if small <= 0.0 {
            0.0
        } else {
            intersection_area(&boxes[idx[a]].quad, &boxes[idx[b]].quad) / small
        }
    };
    for i in 0..n {
        let bi = &boxes[idx[i]];
        let (w, h) = (bi.bbox[2] - bi.bbox[0], bi.bbox[3] - bi.bbox[1]);
        if w < 6 || h < 6 {
            dropped[i] = true;
        }
        for j in i + 1..n {
            if dropped[i] || dropped[j] {
                continue;
            }
            let bj = &boxes[idx[j]];
            let r = overlap(i, j);
            if (bi.label == "inline_formula" || bj.label == "inline_formula") && r > INLINE_FORMULA_OVERLAP {
                if bi.label == "inline_formula" {
                    dropped[i] = true;
                }
                if bj.label == "inline_formula" {
                    dropped[j] = true;
                }
                continue;
            }
            if r > BLOCK_OVERLAP {
                let visual = |l: &str| matches!(l, "image" | "table" | "seal" | "chart");
                let different = bi.label != bj.label;
                if (visual(bi.label) || visual(bj.label)) && different {
                    let has_table = bi.label == "table" || bj.label == "table";
                    let all_visual = visual(bi.label) && visual(bj.label);
                    if !has_table || all_visual {
                        continue;
                    }
                }
                if polygon_area(&bi.quad) >= polygon_area(&bj.quad) {
                    dropped[j] = true;
                } else {
                    dropped[i] = true;
                }
            }
        }
    }
    (0..n).filter(|&k| !dropped[k]).map(|k| idx[k]).collect()
}

/// Axis-aligned box of a quad as (min x, min y, max x, max y).
pub fn quad_bounds(q: &[Point; 4]) -> [f64; 4] {
    bounds(q)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rect(class: usize, score: f64, b: [f64; 4]) -> Candidate {
        Candidate { class, score, quad: [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] }
    }

    #[test]
    fn nms_same_class_vs_other_class() {
        let c = vec![
            rect(22, 0.9, [0., 0., 100., 100.]),
            rect(22, 0.8, [5., 5., 100., 100.]),
            rect(21, 0.7, [5., 5., 100., 100.]),
        ];
        // box 1 is a near duplicate of the same class (IoU 0.9 >= 0.6); box 2 differs in class (0.9 < 0.98)
        assert_eq!(nms_quad(&c, 0.6, 0.98), vec![0, 2]);
    }

    #[test]
    fn containment_large_removes_inner() {
        let c = vec![rect(5, 0.6, [70., 714., 230., 772.]), rect(5, 0.5, [70., 714., 600., 775.])];
        let (contains, contained) = check_containment(&c, 5, MergeMode::Large);
        assert_eq!((contains, contained), (vec![false, true], vec![true, false]));
    }

    #[test]
    fn filter_keeps_table_over_image_pair_and_drops_small_text() {
        let q = |b: [f64; 4]| [[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]];
        let a = Overlapping { label: "table", bbox: [0, 0, 100, 100], quad: q([0., 0., 100., 100.]) };
        let b = Overlapping { label: "image", bbox: [0, 0, 100, 100], quad: q([0., 0., 100., 100.]) };
        let t = Overlapping { label: "text", bbox: [0, 0, 100, 100], quad: q([0., 0., 100., 90.]) };
        assert_eq!(filter_overlap(&[a.clone(), b.clone()]), vec![0, 1]);
        // table over text: the smaller area goes
        assert_eq!(filter_overlap(&[a, t]), vec![0]);
        let thin = Overlapping { label: "text", bbox: [0, 0, 50, 5], quad: q([0., 0., 50., 5.]) };
        assert!(filter_overlap(&[thin]).is_empty());
    }
}
