// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! What the tower reads besides the patches: the learned position embedding resampled to the image's grid, and the
//! 2-D rotary angles. Both are per patch, in the order of `image::patchify` (merge groups).
use super::image::Grid;
use crate::model::{VIS_GRID, VIS_HD, VIS_MERGE};

/// (row, column) of each patch in the grid, in the order of merge groups (`get_vision_position_ids`).
pub fn patch_positions(grid: Grid) -> Vec<[u32; 2]> {
    let mut out = Vec::with_capacity(grid.patches());
    for gy in 0..grid.h / VIS_MERGE {
        for gx in 0..grid.w / VIS_MERGE {
            for my in 0..VIS_MERGE {
                for mx in 0..VIS_MERGE {
                    out.push([(gy * VIS_MERGE + my) as u32, (gx * VIS_MERGE + mx) as u32]);
                }
            }
        }
    }
    out
}

/// The learned position table (48 x 48 rows) resampled bilinearly (corners aligned) to the image's grid: each patch
/// is the sum of four table rows times four weights.
#[derive(Clone, Debug, PartialEq)]
pub struct PositionTaps {
    /// table row of each tap: (top, left), (top, right), (bottom, left), (bottom, right) of the patch's cell
    pub index: Vec<[u32; 4]>,
    pub weight: Vec<[f32; 4]>,
}

/// The two taps and weights of one axis: position `i` of `n` on a table of `VIS_GRID` rows
/// (`_interpolation_axis_taps_weights`, bilinear, `align_corners=True`).
fn axis(i: u32, n: usize) -> ([u32; 2], [f32; 2]) {
    let side = VIS_GRID as u32;
    let src = i as f32 * (side - 1) as f32 / (n.saturating_sub(1).max(1)) as f32;
    let floor = src.floor();
    let mut taps = [0u32; 2];
    let mut w = [0f32; 2];
    for k in 0..2 {
        taps[k] = ((floor as i64 + k as i64).clamp(0, side as i64 - 1)) as u32;
        w[k] = (1.0 - (src - floor - k as f32).abs()).max(0.0);
    }
    (taps, w)
}

/// The position taps of every patch of `grid`.
pub fn position_taps(grid: Grid) -> PositionTaps {
    let n = grid.patches();
    let mut index = Vec::with_capacity(n);
    let mut weight = Vec::with_capacity(n);
    for [row, col] in patch_positions(grid) {
        let (ht, hw) = axis(row, grid.h);
        let (wt, ww) = axis(col, grid.w);
        let mut ix = [0u32; 4];
        let mut wx = [0f32; 4];
        for a in 0..2 {
            for b in 0..2 {
                ix[a * 2 + b] = ht[a] * VIS_GRID as u32 + wt[b];
                wx[a * 2 + b] = hw[a] * ww[b];
            }
        }
        index.push(ix);
        weight.push(wx);
    }
    PositionTaps { index, weight }
}

/// Angles' base of the tower's rotary: theta 10,000 (the default of the vision config) over a spatial dimension of
/// `VIS_HD / 2`.
const VIS_THETA: f32 = 10000.0;

/// Rotary tables of the tower: for each patch `VIS_HD / 2` = 36 values: the row's 18 angles, then the column's 18.
/// The head's 72 values are rotated in pairs (i, i + 36): cos and sin of entry i (mod 36) are used for both.
#[derive(Clone, Debug, PartialEq)]
pub struct VisionRope {
    pub cos: Vec<f32>,
    pub sin: Vec<f32>,
}

/// Values per patch in [`VisionRope`].
pub const ROPE_HALF: usize = VIS_HD / 2;

/// The frequencies of one axis: `1 / theta^(2k / 36)` for k in 0..18.
pub fn vision_inv_freq() -> Vec<f32> {
    let spatial = ROPE_HALF as f32;
    (0..ROPE_HALF / 2).map(|k| 1.0 / VIS_THETA.powf((2 * k) as f32 / spatial)).collect()
}

/// The rotary tables of every patch of `grid`.
pub fn vision_rope(grid: Grid) -> VisionRope {
    let inv = vision_inv_freq();
    let n = grid.patches();
    let (mut cos, mut sin) = (Vec::with_capacity(n * ROPE_HALF), Vec::with_capacity(n * ROPE_HALF));
    for pos in patch_positions(grid) {
        for axis in pos {
            for f in &inv {
                let angle = axis as f32 * f;
                cos.push(angle.cos());
                sin.push(angle.sin());
            }
        }
    }
    VisionRope { cos, sin }
}
