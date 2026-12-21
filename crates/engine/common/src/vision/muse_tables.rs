// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! What Muse Glimmer's image tower reads besides the patches, per patch of the grid (raster order): the order of the
//! window attention, the learned position table resampled to the grid, and the 2-D rotary angles.
use super::muse_image::MuseGrid;

/// Rows and columns of the learned position table; also the side of an attention window in patches.
pub const POS_SIDE: usize = 32;
/// Values of a head, and the angles per patch (half a head; the other half repeats them).
pub const HEAD_DIM: usize = 96;
pub const ROPE_ANGLES: usize = HEAD_DIM / 2;
/// The rotary base.
pub const ROPE_THETA: f32 = 10000.0;

/// The order the tower works in: windows of 32 x 32 patches from the top left (raster between windows and inside one).
/// `index[w]` is the patch in row `w`; `bounds` are the window boundaries in that order (`bounds[0] = 0`, the last
/// is the number of patches); a window at the right or bottom edge is smaller.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Windows {
    pub index: Vec<u32>,
    pub bounds: Vec<u32>,
}

pub fn windows(grid: MuseGrid) -> Windows {
    let mut index = Vec::with_capacity(grid.patches());
    let mut bounds = vec![0u32];
    for wy in (0..grid.h).step_by(POS_SIDE) {
        for wx in (0..grid.w).step_by(POS_SIDE) {
            for y in wy..(wy + POS_SIDE).min(grid.h) {
                for x in wx..(wx + POS_SIDE).min(grid.w) {
                    index.push((y * grid.w + x) as u32);
                }
            }
            bounds.push(index.len() as u32);
        }
    }
    Windows { index, bounds }
}

/// Four table rows and weights per patch (bilinear, half-pixel centres, taps outside the table weigh nothing). The
/// original's tap code is given the grid as (width, height) and reads the raster index `i` as row `i / h`, column
/// `i % h` of a grid of `w` rows and `h` columns; for a square image that is the grid itself.
pub struct PositionTaps {
    pub index: Vec<[u32; 4]>,
    pub weight: Vec<[f32; 4]>,
}

fn axis(i: usize, size: usize) -> ([u32; 2], [f32; 2]) {
    let src = (i as f32 + 0.5) * POS_SIDE as f32 / size as f32 - 0.5;
    let floor = src.floor();
    let mut taps = [0u32; 2];
    let mut w = [0f32; 2];
    for k in 0..2 {
        let raw = floor as i64 + k as i64;
        taps[k] = raw.clamp(0, POS_SIDE as i64 - 1) as u32;
        w[k] = if (0..POS_SIDE as i64).contains(&raw) { (1.0 - (src - floor - k as f32).abs()).max(0.0) } else { 0.0 };
    }
    (taps, w)
}

pub fn position_taps(grid: MuseGrid) -> PositionTaps {
    let n = grid.patches();
    let (mut index, mut weight) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for i in 0..n {
        let (rt, rw) = axis(i / grid.h, grid.w);
        let (ct, cw) = axis(i % grid.h, grid.h);
        let mut idx = [0u32; 4];
        let mut wgt = [0f32; 4];
        for a in 0..2 {
            for b in 0..2 {
                idx[a * 2 + b] = rt[a] * POS_SIDE as u32 + ct[b];
                wgt[a * 2 + b] = rw[a] * cw[b];
            }
        }
        index.push(idx);
        weight.push(wgt);
    }
    PositionTaps { index, weight }
}

/// Per patch: the 48 cosines then the 48 sines of the angles, which rotate pairs (d, d + 48) of a head: the first 24
/// angles are the column + 1 times the frequencies, the next 24 the row + 1 times them.
pub fn rope(grid: MuseGrid) -> Vec<f32> {
    let freqs: Vec<f32> =
        (0..ROPE_ANGLES / 2).map(|j| 1.0 / ROPE_THETA.powf(2.0 * j as f32 / ROPE_ANGLES as f32)).collect();
    let mut out = vec![0f32; grid.patches() * 2 * ROPE_ANGLES];
    for i in 0..grid.patches() {
        let (row, col) = ((i / grid.w + 1) as f32, (i % grid.w + 1) as f32);
        let o = &mut out[i * 2 * ROPE_ANGLES..][..2 * ROPE_ANGLES];
        for (j, f) in freqs.iter().enumerate() {
            for (k, pos) in [col, row].into_iter().enumerate() {
                let a = pos * f;
                o[k * freqs.len() + j] = a.cos();
                o[ROPE_ANGLES + k * freqs.len() + j] = a.sin();
            }
        }
    }
    out
}
