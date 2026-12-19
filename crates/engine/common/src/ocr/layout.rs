// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The page before the layout model (PP-DocLayoutV4): resize to 800 x 800 with bicubic interpolation and scale to 0..1
//! (`preprocessor_config.json`: mean 0, standard deviation 1).
use crate::{Error, Result};

/// Side of the square the page is resized to.
pub const SIDE: usize = 800;

/// The four taps (first source index, weights) of every output position of an axis `n_in` -> `n_out`: the cubic
/// convolution of PyTorch's `interpolate(mode="bicubic", align_corners=False)` (a = -0.75, no antialiasing, taps
/// clamped to the border).
fn taps(n_in: usize, n_out: usize) -> Vec<([usize; 4], [f32; 4])> {
    const A: f32 = -0.75;
    let near = |x: f32| ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let far = |x: f32| ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A;
    let scale = n_in as f32 / n_out as f32;
    (0..n_out)
        .map(|o| {
            let src = (o as f32 + 0.5) * scale - 0.5;
            let base = src.floor();
            let t = src - base;
            let idx = |k: i64| (base as i64 + k).clamp(0, n_in as i64 - 1) as usize;
            ([idx(-1), idx(0), idx(1), idx(2)], [far(t + 1.0), near(t), near(1.0 - t), far(2.0 - t)])
        })
        .collect()
}

/// An RGB page (height x width x 3 bytes) -> the model's input: 3 x 800 x 800 floats (planar), the page resized with
/// bicubic interpolation (rounded and clamped to 0..255 as the original does for 8-bit images) and divided by 255.
pub fn prepare_page(rgb: &[u8], height: usize, width: usize) -> Result<Vec<f32>> {
    if rgb.len() != height * width * 3 || height == 0 || width == 0 {
        return Err(Error(format!("page: {} bytes are not {width} x {height} RGB", rgb.len())));
    }
    let (tx, ty) = (taps(width, SIDE), taps(height, SIDE));
    let mut out = vec![0f32; 3 * SIDE * SIDE];
    let mut mid = vec![0f32; height * SIDE];
    for c in 0..3 {
        // horizontal pass (float, not rounded), then the vertical pass
        for y in 0..height {
            for (x, (idx, w)) in tx.iter().enumerate() {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += w[k] * rgb[(y * width + idx[k]) * 3 + c] as f32;
                }
                mid[y * SIDE + x] = acc;
            }
        }
        for (y, (idx, w)) in ty.iter().enumerate() {
            for x in 0..SIDE {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += w[k] * mid[idx[k] * SIDE + x];
                }
                out[(c * SIDE + y) * SIDE + x] = acc.round_ties_even().clamp(0.0, 255.0) / 255.0;
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn taps_sum_to_one() {
        for (n_in, n_out) in [(1240, 800), (1754, 800), (100, 800)] {
            for (_, w) in taps(n_in, n_out) {
                assert!((w.iter().sum::<f32>() - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn a_flat_page_stays_flat() {
        let page = vec![200u8; 30 * 20 * 3];
        let out = prepare_page(&page, 30, 20).unwrap();
        assert!(out.iter().all(|&v| (v - 200.0 / 255.0).abs() < 1e-6));
        assert!(prepare_page(&page, 31, 20).is_err());
    }
}
