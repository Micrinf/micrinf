//! Layout post-processing: the raw outputs of PP-DocLayoutV4 -> regions in reading order.
//!
//! Follows, in this order (all Apache-2.0):
//! - `PPDocLayoutV4ImageProcessor.post_process_object_detection` and `_quad_to_corners` (transformers): sigmoid
//!   scores, top-300 over query x class, corners = centre + (offset - 0.5), scaled to the page;
//! - `LayoutAnalysisProcess.apply` (PaddleX `models/layout_analysis/processors.py`): rounding of the boxes, score
//!   threshold, reading order of the kept queries, quad NMS, removal of a page-sized `image`, containment by class,
//!   sort by order, unclip, `restructured_boxes` (integer box clipped to the page);
//! - `filter_boxes` and `update_order_index` of the same file (see [`crate::overlap`]);
//! - the defaults of the pipeline configuration `PaddleOCR-VL-1.8.yaml` (threshold 0.3, NMS on, unclip 1.0).
//!
//! Not built: `layout_split_formula` (an option of PaddleX that splits stacked display formulas by ink rows), the
//! mask and polygon paths of the other layout models.

use crate::classes::{class_id, default_merge_modes, MergeMode, LABELS, NUM_CLASSES, SKIP_ORDER_LABELS};
use crate::geometry::{polygon_area, Point};
use crate::order::decode_order;
use crate::overlap::{check_containment, filter_overlap, nms_quad, quad_bounds, Candidate, Overlapping};
use anyhow::{bail, Result};

/// The raw outputs of the layout model for one page (batch dimension removed).
pub struct LayoutOutputs<'a> {
    pub num_queries: usize,
    /// `num_queries x NUM_CLASSES` logits (row-major).
    pub logits: &'a [f32],
    /// `num_queries x 10`: centre x, y, then four corner offsets (x, y) shifted by +0.5, all normalised.
    pub boxes: &'a [f32],
    /// `num_queries x num_queries`: "i before j" logits.
    pub relative_order: &'a [f32],
    /// `num_queries x num_queries`: "j directly follows i" logits.
    pub successor_order: &'a [f32],
    /// `(roll in degrees, quadrant confidence, shear in degrees, kx, ky)`.
    pub warp_params: Option<[f32; 5]>,
}

/// Score threshold: one number or one per class.
#[derive(Debug, Clone)]
pub enum Threshold {
    All(f32),
    PerClass([f32; NUM_CLASSES]),
}

impl Threshold {
    fn of(&self, class: usize) -> f32 {
        match self {
            Threshold::All(t) => *t,
            Threshold::PerClass(t) => t[class],
        }
    }
}

/// Settings of the post-processing; [`LayoutConfig::default`] is the upstream setting for PP-DocLayoutV4.
#[derive(Debug, Clone)]
pub struct LayoutConfig {
    pub threshold: Threshold,
    pub nms: bool,
    /// (width, height) factors; (1, 1) leaves the boxes as they are.
    pub unclip: (f64, f64),
    pub merge_modes: [MergeMode; NUM_CLASSES],
    /// `filter_boxes`: drop boxes that overlap a bigger one.
    pub filter_overlap: bool,
}

impl Default for LayoutConfig {
    fn default() -> Self {
        Self {
            threshold: Threshold::All(0.3),
            nms: true,
            unclip: (1.0, 1.0),
            merge_modes: default_merge_modes(),
            filter_overlap: true,
        }
    }
}

/// One region of the page.
#[derive(Debug, Clone, PartialEq)]
pub struct Region {
    pub class: usize,
    pub label: &'static str,
    pub score: f32,
    /// (x min, y min, x max, y max) in page pixels, inside the page.
    pub bbox: [i32; 4],
    /// Corners in page pixels (top left, top right, bottom right, bottom left).
    pub quad: [Point; 4],
    /// 1-based position in the reading order among regions that have one; `None` for the labels in
    /// [`SKIP_ORDER_LABELS`] (tables, figures, headers, ...).
    pub order: Option<u32>,
}

/// Page-pixel quads of all queries: `centre + (offset - 0.5)`, times (width, height).
fn query_quads(boxes: &[f32], q: usize, width: f64, height: f64) -> Vec<[Point; 4]> {
    (0..q)
        .map(|i| {
            let b = &boxes[i * 10..i * 10 + 10];
            let mut quad = [[0.0; 2]; 4];
            for (k, p) in quad.iter_mut().enumerate() {
                // float32 like the model's own arithmetic, then the page scale in double
                let x = b[0] + (b[2 + 2 * k] - 0.5);
                let y = b[1] + (b[3 + 2 * k] - 0.5);
                *p = [x as f64 * width, y as f64 * height];
            }
            quad
        })
        .collect()
}

/// numpy `round` (half to even) of a double.
fn round_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// Regions of one page of `width` x `height` pixels, in reading order.
pub fn post_process(out: &LayoutOutputs, width: usize, height: usize, cfg: &LayoutConfig) -> Result<Vec<Region>> {
    let q = out.num_queries;
    if out.logits.len() != q * NUM_CLASSES
        || out.boxes.len() != q * 10
        || out.relative_order.len() != q * q
        || out.successor_order.len() != q * q
    {
        bail!("layout: output sizes do not match {q} queries x {NUM_CLASSES} classes");
    }
    let (w, h) = (width as f64, height as f64);
    let quads = query_quads(out.boxes, q, w, h);

    // top-q of the q x classes scores (descending; equal scores keep the flat index order)
    let mut flat: Vec<(f32, usize)> =
        out.logits.iter().enumerate().map(|(i, &l)| (1.0 / (1.0 + (-l).exp()), i)).collect();
    flat.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    flat.truncate(q);

    // threshold on the score; the boxes are the rounded bounds of the quads
    struct Row {
        class: usize,
        query: usize,
        score: f32,
        bounds: [f64; 4],
    }
    let mut rows: Vec<Row> = Vec::new();
    for (score, idx) in flat {
        let (class, query) = (idx % NUM_CLASSES, idx / NUM_CLASSES);
        if score > cfg.threshold.of(class) {
            let b = quad_bounds(&quads[query]).map(round_even);
            rows.push(Row { class, query, score, bounds: b });
        }
    }
    if rows.is_empty() {
        return Ok(Vec::new());
    }

    // reading order of the distinct kept queries (a query kept under two classes gets one rank)
    let mut distinct: Vec<usize> = rows.iter().map(|r| r.query).collect();
    distinct.sort_unstable();
    distinct.dedup();
    let m = distinct.len();
    let sub = |full: &[f32]| -> Vec<f32> {
        let mut s = Vec::with_capacity(m * m);
        for &a in &distinct {
            for &b in &distinct {
                s.push(full[a * q + b]);
            }
        }
        s
    };
    let ranks = decode_order(m, &sub(out.successor_order), &sub(out.relative_order));
    let rank_of = |query: usize| ranks[distinct.binary_search(&query).expect("kept query")];

    let mut cands: Vec<Candidate> =
        rows.iter().map(|r| Candidate { class: r.class, score: r.score as f64, quad: quads[r.query] }).collect();
    let mut order: Vec<usize> = rows.iter().map(|r| rank_of(r.query)).collect();
    let mut bounds: Vec<[f64; 4]> = rows.iter().map(|r| r.bounds).collect();

    fn select<T: Clone>(v: &[T], keep: &[usize]) -> Vec<T> {
        keep.iter().map(|&k| v[k].clone()).collect()
    }
    let apply = |keep: Vec<usize>, cands: &mut Vec<Candidate>, order: &mut Vec<usize>, bounds: &mut Vec<[f64; 4]>| {
        *cands = select(cands, &keep);
        *order = select(order, &keep);
        *bounds = select(bounds, &keep);
    };

    if cfg.nms {
        let keep = nms_quad(&cands, 0.6, 0.98);
        apply(keep, &mut cands, &mut order, &mut bounds);
    }

    // a box of class `image` that covers almost the page goes, unless that removes everything
    if cands.len() > 1 {
        let image = class_id("image").expect("label");
        let thres = if w > h { 0.82 } else { 0.93 };
        let large: Vec<bool> =
            cands.iter().map(|c| c.class == image && polygon_area(&c.quad) > thres * w * h).collect();
        if !large.iter().all(|&l| l) {
            let keep: Vec<usize> = (0..cands.len()).filter(|&i| !large[i]).collect();
            apply(keep, &mut cands, &mut order, &mut bounds);
        }
    }

    // containment by class (`layout_merge_bboxes_mode`); all modes look at the same boxes
    let mut keep_mask = vec![true; cands.len()];
    for (category, mode) in cfg.merge_modes.iter().enumerate() {
        if *mode == MergeMode::Union {
            continue;
        }
        let (contains, contained) = check_containment(&cands, category, *mode);
        for i in 0..cands.len() {
            keep_mask[i] &= match mode {
                MergeMode::Large => !contained[i],
                _ => !contains[i] || contained[i],
            };
        }
    }
    let keep: Vec<usize> = (0..cands.len()).filter(|&i| keep_mask[i]).collect();
    apply(keep, &mut cands, &mut order, &mut bounds);
    if cands.is_empty() {
        return Ok(Vec::new());
    }

    // sort by reading order (stable)
    let mut by_order: Vec<usize> = (0..cands.len()).collect();
    by_order.sort_by_key(|&i| order[i]);
    apply(by_order, &mut cands, &mut order, &mut bounds);

    // unclip, then the integer box clipped to the page (`restructured_boxes`); empty boxes go
    let mut regions: Vec<Region> = Vec::new();
    for (i, c) in cands.iter().enumerate() {
        let [x1, y1, x2, y2] = bounds[i];
        let (cx, cy, bw, bh) =
            ((x2 - x1) / 2.0 + x1, (y2 - y1) / 2.0 + y1, (x2 - x1) * cfg.unclip.0, (y2 - y1) * cfg.unclip.1);
        let (x1, y1, x2, y2) = (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0);
        let bbox = [x1.max(0.0) as i32, y1.max(0.0) as i32, x2.min(w) as i32, y2.min(h) as i32];
        if bbox[2] <= bbox[0] || bbox[3] <= bbox[1] {
            continue;
        }
        regions.push(Region {
            class: c.class,
            label: LABELS[c.class],
            score: c.score as f32,
            bbox,
            quad: c.quad,
            order: None,
        });
    }

    if cfg.filter_overlap {
        let view: Vec<Overlapping> =
            regions.iter().map(|r| Overlapping { label: r.label, bbox: r.bbox, quad: r.quad }).collect();
        let keep = filter_overlap(&view);
        regions = keep.into_iter().map(|i| regions[i].clone()).collect();
    }
    // `update_order_index`: numbers only for labels that are read in the flow of the text
    let mut next = 1;
    for r in &mut regions {
        if !SKIP_ORDER_LABELS.contains(&r.label) {
            r.order = Some(next);
            next += 1;
        }
    }
    Ok(regions)
}
