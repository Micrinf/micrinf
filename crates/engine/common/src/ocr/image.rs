// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! An image before the OCR recognizer's tower: the size it is brought to (patches of 14 pixels, groups of 2 x 2),
//! resize and normalisation (those of the Qwen4 tower: `vision::resize_rgb`), the cut into 14 x 14 patches in merge-group
//! order, and the learned 27 x 27 position table resampled to the grid.
use crate::vision::{normalise, patch_positions, resize_rgb, Grid, ImageLimits, Patches, PositionTaps};
use crate::{Error, Result};

pub const PATCH: usize = 14;
pub const MERGE: usize = 2;
/// The side a resized image is a multiple of.
pub const FACTOR: usize = PATCH * MERGE;
/// Values of one patch: 3 channels x 14 x 14.
pub const PATCH_LEN: usize = 3 * PATCH * PATCH;
/// The position table is `POS_SIDE` x `POS_SIDE` rows.
pub const POS_SIDE: usize = 27;

/// The model's limits (`preprocessor_config.json`): 112,896 to 1,003,520 pixels (130 to 1,280 rows of the language model).
pub const LIMITS: ImageLimits = ImageLimits { min_pixels: 112_896, max_pixels: 1_003_520 };

/// The size (height, width) an image is resized to (`smart_resize` of the original model: a side below 28 is raised to
/// 28 with the other following, both sides are multiples of 28, the area within `limits`).
pub fn smart_resize(height: usize, width: usize, limits: ImageLimits) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error("image: empty".into()));
    }
    let (mut h, mut w) = (height as f64, width as f64);
    let f = FACTOR as f64;
    if h < f {
        w = (w * f / h).round_ties_even();
        h = f;
    }
    if w < f {
        h = (h * f / w).round_ties_even();
        w = f;
    }
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error(format!("image: the aspect ratio must be below 200, got {:.1}", h.max(w) / h.min(w))));
    }
    let mut hb = (h / f).round_ties_even() * f;
    let mut wb = (w / f).round_ties_even() * f;
    if hb * wb > limits.max_pixels as f64 {
        let beta = (h * w / limits.max_pixels as f64).sqrt();
        hb = f.max((h / beta / f).floor() * f);
        wb = f.max((w / beta / f).floor() * f);
    } else if hb * wb < limits.min_pixels as f64 {
        let beta = (limits.min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

/// Cuts a normalised planar image (3 x height x width, both multiples of 28) into 14 x 14 patches ordered by merge
/// group (the patches of each 2 x 2 group follow one another, row-major inside the group, the groups go row by row);
/// the values of a patch are channel, row, column.
pub fn patchify(planar: &[f32], height: usize, width: usize) -> Result<Patches> {
    if height == 0
        || width == 0
        || !height.is_multiple_of(FACTOR)
        || !width.is_multiple_of(FACTOR)
        || planar.len() != 3 * height * width
    {
        return Err(Error(format!(
            "image: {width} x {height} is not a multiple of {FACTOR} (or the data has the wrong size)"
        )));
    }
    let grid = Grid { h: height / PATCH, w: width / PATCH };
    let mut data = vec![0f32; grid.patches() * PATCH_LEN];
    for (n, [row, col]) in patch_positions(grid).into_iter().enumerate() {
        let (py, px) = (row as usize * PATCH, col as usize * PATCH);
        let patch = &mut data[n * PATCH_LEN..][..PATCH_LEN];
        for c in 0..3 {
            for r in 0..PATCH {
                patch[(c * PATCH + r) * PATCH..][..PATCH]
                    .copy_from_slice(&planar[(c * height + py + r) * width + px..][..PATCH]);
            }
        }
    }
    Ok(Patches { grid, temporal: 1, data })
}

/// An RGB image (height x width x 3 bytes) -> its patches: `smart_resize` within `limits`, bicubic resize, normalise
/// (mean 0.5, std 0.5), patchify.
pub fn prepare_image(rgb: &[u8], height: usize, width: usize, limits: ImageLimits) -> Result<Patches> {
    let (h, w) = smart_resize(height, width, limits)?;
    let resized = resize_rgb(rgb, height, width, h, w)?;
    patchify(&normalise(&resized), h, w)
}

/// The two table rows and weights of position `i` of `n` on an axis of `POS_SIDE` rows: bilinear interpolation with
/// `align_corners=False` (the source index is `(i + 0.5) * POS_SIDE / n - 0.5`, not below 0; its upper neighbour is
/// clamped to the table).
fn axis_taps(i: usize, n: usize) -> ([u32; 2], [f32; 2]) {
    let src = ((i as f32 + 0.5) * POS_SIDE as f32 / n as f32 - 0.5).max(0.0);
    let lo = (src.floor() as usize).min(POS_SIDE - 1);
    let hi = (lo + 1).min(POS_SIDE - 1);
    let frac = src - lo as f32;
    ([lo as u32, hi as u32], [1.0 - frac, frac])
}

/// The position table resampled bilinearly to `grid` (`align_corners=False`): each patch is the sum of four table rows
/// times four weights, in the order of the patches.
pub fn position_taps(grid: Grid) -> PositionTaps {
    let mut index = Vec::with_capacity(grid.patches());
    let mut weight = Vec::with_capacity(grid.patches());
    for [row, col] in patch_positions(grid) {
        let (ht, hw) = axis_taps(row as usize, grid.h);
        let (wt, ww) = axis_taps(col as usize, grid.w);
        let (mut ix, mut wx) = ([0u32; 4], [0f32; 4]);
        for a in 0..2 {
            for b in 0..2 {
                ix[a * 2 + b] = ht[a] * POS_SIDE as u32 + wt[b];
                wx[a * 2 + b] = hw[a] * ww[b];
            }
        }
        index.push(ix);
        weight.push(wx);
    }
    PositionTaps { index, weight }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resize_matches_the_original_rule() {
        // 620 x 140: below the minimum area, scaled up to 728 x 168 (grid 12 x 52, checked against the original)
        assert_eq!(smart_resize(140, 620, LIMITS).unwrap(), (168, 728));
        assert_eq!(smart_resize(208, 1300, LIMITS).unwrap(), (196, 1288));
        assert_eq!(smart_resize(1754, 1240, LIMITS).unwrap(), (1176, 840));
        // a thin strip: the short side is raised to 28 first
        assert_eq!(smart_resize(10, 600, LIMITS).unwrap().0 % 28, 0);
        assert!(smart_resize(10, 3000, LIMITS).is_err());
    }

    #[test]
    fn patches_follow_merge_groups() {
        let (h, w) = (56, 84);
        let planar: Vec<f32> = (0..3 * h * w).map(|i| i as f32).collect();
        let p = patchify(&planar, h, w).unwrap();
        assert_eq!((p.grid.h, p.grid.w), (4, 6));
        // patch 1 is the right neighbour of patch 0 inside the group; patch 2 is below patch 0
        assert_eq!(p.data[PATCH_LEN], planar[PATCH]);
        assert_eq!(p.data[2 * PATCH_LEN], planar[PATCH * w]);
        // channel 1 starts after channel 0's 14 x 14 values
        assert_eq!(p.data[PATCH * PATCH], planar[h * w]);
    }

    #[test]
    fn taps_sum_to_one_and_stay_in_the_table() {
        let t = position_taps(Grid { h: 12, w: 52 });
        for (ix, wx) in t.index.iter().zip(&t.weight) {
            assert!((wx.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            assert!(ix.iter().all(|&i| (i as usize) < POS_SIDE * POS_SIDE));
        }
        // the table's own size: every patch is one row
        assert_eq!(axis_taps(5, POS_SIDE), ([5, 6], [1.0, 0.0]));
        // half the size: between rows
        let (ix, w) = axis_taps(0, 54);
        assert_eq!(ix, [0, 1]);
        assert!((w[1] - 0.0).abs() < 1e-6, "{w:?}");
    }
}
