// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! An image before the tower: the size it is brought to and how many rows it gives the language model (`Grid`,
//! `smart_resize`), then bicubic resize, normalisation and the cut into patches in the original model's order.
use crate::model::{VIS_MERGE, VIS_PATCH, VIS_TEMPORAL};
use crate::{Error, Result};

/// The side the resized image is a multiple of: a patch times the merge group.
pub const FACTOR: usize = VIS_PATCH * VIS_MERGE;

/// The model's lower limit of pixels per image (`preprocessor_config.json`, `size.shortest_edge`).
pub const MIN_IMAGE_PIXELS: usize = 65_536;

/// Micrinf's own upper limit of pixels per image, far below the model's (16,777,216): the tower's time and memory grow
/// with the square of the patches. 1,572,864 pixels are at most 1,536 rows (tokens) of the language model, e.g.
/// 1,536 x 1,024.
pub const MAX_IMAGE_PIXELS: usize = 1536 * 1024;
const _: () = assert!(MAX_IMAGE_PIXELS < 16_777_216 && MAX_IMAGE_PIXELS > MIN_IMAGE_PIXELS);

/// The pixel range an image is resized into (`smart_resize`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLimits {
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl Default for ImageLimits {
    fn default() -> Self {
        ImageLimits { min_pixels: MIN_IMAGE_PIXELS, max_pixels: MAX_IMAGE_PIXELS }
    }
}

/// The patch grid of a resized image: patches per column and per row (both multiples of the merge side).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grid {
    pub h: usize,
    pub w: usize,
}

impl Grid {
    /// The grid of an image of `height` x `width` pixels that `smart_resize` produced.
    pub fn of_pixels(height: usize, width: usize) -> Grid {
        Grid { h: height / VIS_PATCH, w: width / VIS_PATCH }
    }

    /// Patches the tower sees.
    pub fn patches(&self) -> usize {
        self.h * self.w
    }

    /// Rows the image gives the language model, and so the number of `<|image_pad|>` in the prompt: merge groups of
    /// 2 x 2 patches (`grid_thw.prod() // merge_size ** 2`).
    pub fn pads(&self) -> usize {
        self.h * self.w / (VIS_MERGE * VIS_MERGE)
    }

    /// The grid in merge groups (what the prompt's positions use).
    pub fn merged(&self) -> (usize, usize) {
        (self.h / VIS_MERGE, self.w / VIS_MERGE)
    }
}

/// Rounds half to even.
fn round_half_even(x: f64) -> f64 {
    x.round_ties_even()
}

/// The size (height, width) an image of `height` x `width` pixels is resized to: both sides multiples of 32, the area
/// within `limits`, the aspect ratio kept as closely as possible. An image whose longer side is more than 200 times
/// the shorter is refused.
pub fn smart_resize(height: usize, width: usize, limits: ImageLimits) -> Result<(usize, usize)> {
    if height == 0 || width == 0 {
        return Err(Error("image: empty".into()));
    }
    let (h, w) = (height as f64, width as f64);
    if h.max(w) / h.min(w) > 200.0 {
        return Err(Error(format!("image: the aspect ratio must be below 200, got {:.1}", h.max(w) / h.min(w))));
    }
    let f = FACTOR as f64;
    let mut hb = round_half_even(h / f) * f;
    let mut wb = round_half_even(w / f) * f;
    if hb * wb > limits.max_pixels as f64 {
        let beta = (h * w / limits.max_pixels as f64).sqrt();
        hb = f.max(((h / beta / f).floor()) * f);
        wb = f.max(((w / beta / f).floor()) * f);
    } else if hb * wb < limits.min_pixels as f64 {
        let beta = (limits.min_pixels as f64 / (h * w)).sqrt();
        hb = (h * beta / f).ceil() * f;
        wb = (w * beta / f).ceil() * f;
    }
    Ok((hb as usize, wb as usize))
}

/// Values of one patch with `temporal` frames: channels x frames x patch x patch.
pub const fn patch_len(temporal: usize) -> usize {
    3 * temporal * VIS_PATCH * VIS_PATCH
}

/// The patches of an image, one row per patch.
#[derive(Clone, Debug, PartialEq)]
pub struct Patches {
    pub grid: Grid,
    /// frames per patch: [`VIS_TEMPORAL`] (the original model's layout: an image is repeated over both frames) or 1
    /// (the two frames of an image are the same, so the tower's patch convolution can add its two kernel frames up
    /// and read half the values)
    pub temporal: usize,
    /// `grid.patches()` rows of `patch_len(temporal)` normalised values, in the order of merge groups: the patches of
    /// each 2 x 2 group follow one another (row-major inside the group), the groups go row by row
    pub data: Vec<f32>,
}

/// The Keys cubic kernel with a = -0.5, the one of the original model's image processing.
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

/// For each output index: the first input index and the normalised weights of the input values it reads. The kernel
/// is widened by the scale when the image shrinks (antialiasing).
fn taps(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = n_in as f64 / n_out as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    (0..n_out)
        .map(|i| {
            let center = scale * (i as f64 + 0.5);
            let min = ((center - support + 0.5) as i64).max(0) as usize;
            let max = (((center + support + 0.5) as i64).max(0) as usize).min(n_in);
            let mut w: Vec<f64> = (min..max).map(|j| cubic((j as f64 - center + 0.5) / filter_scale)).collect();
            let sum: f64 = w.iter().sum();
            for v in &mut w {
                *v /= sum;
            }
            (min, w.into_iter().map(|v| v as f32).collect())
        })
        .collect()
}

/// Resizes an RGB image (`rgb`: height x width x 3 bytes) to `out_h` x `out_w` with antialiased bicubic
/// interpolation, horizontal pass first, each pass rounded to the nearest and clamped to 0..=255 as the original
/// model's image processing does for uint8 images (its fixed-point arithmetic differs by one level in a few percent
/// of the values). The result is planar: 3 x `out_h` x `out_w`.
pub fn resize_rgb(rgb: &[u8], height: usize, width: usize, out_h: usize, out_w: usize) -> Result<Vec<u8>> {
    if rgb.len() != height * width * 3 || height == 0 || width == 0 || out_h == 0 || out_w == 0 {
        return Err(Error(format!("image: {} bytes are not {width} x {height} RGB", rgb.len())));
    }
    let (tx, ty) = (taps(width, out_w), taps(height, out_h));
    let mut out = vec![0u8; 3 * out_h * out_w];
    // the horizontal pass of one input row, then the vertical pass over the rows each output row needs
    let mut mid = vec![0f32; 3 * height * out_w];
    for c in 0..3 {
        for y in 0..height {
            let row = &mut mid[(c * height + y) * out_w..][..out_w];
            for (x, (start, w)) in tx.iter().enumerate() {
                let mut acc = 0f32;
                for (k, wk) in w.iter().enumerate() {
                    acc += wk * rgb[(y * width + start + k) * 3 + c] as f32;
                }
                // the intermediate is a uint8 image too (the original rounds and clamps it): overshoot of the cubic
                // kernel at sharp edges (white text on black) is cut here
                row[x] = acc.clamp(0.0, 255.0).round_ties_even();
            }
        }
        for (y, (start, w)) in ty.iter().enumerate() {
            for x in 0..out_w {
                let mut acc = 0f32;
                for (k, wk) in w.iter().enumerate() {
                    acc += wk * mid[(c * height + start + k) * out_w + x];
                }
                out[(c * out_h + y) * out_w + x] = acc.clamp(0.0, 255.0).round_ties_even() as u8;
            }
        }
    }
    Ok(out)
}

/// The processor's normalisation (mean 0.5, standard deviation 0.5 per channel, after scaling to 0..1), fused as
/// `(x - 127.5) / 127.5`.
pub fn normalise(planar: &[u8]) -> Vec<f32> {
    planar.iter().map(|&v| (v as f32 - 127.5) / 127.5).collect()
}

/// Cuts a normalised planar image (3 x height x width, both multiples of 32) into patches: patches of 16 x 16 pixels,
/// ordered by merge group; the values of a patch are channel, frame, row, column. `temporal` frames are copies of the
/// image.
pub fn patchify(planar: &[f32], height: usize, width: usize, temporal: usize) -> Result<Patches> {
    let f = VIS_PATCH * VIS_MERGE;
    if height == 0
        || width == 0
        || !height.is_multiple_of(f)
        || !width.is_multiple_of(f)
        || planar.len() != 3 * height * width
    {
        return Err(Error(format!(
            "image: {width} x {height} is not a multiple of {f} (or the data has the wrong size)"
        )));
    }
    if temporal != 1 && temporal != VIS_TEMPORAL {
        return Err(Error(format!("patchify: {temporal} frames per patch")));
    }
    let grid = Grid::of_pixels(height, width);
    let plen = patch_len(temporal);
    let mut data = vec![0f32; grid.patches() * plen];
    let mut n = 0;
    for gy in 0..grid.h / VIS_MERGE {
        for gx in 0..grid.w / VIS_MERGE {
            for my in 0..VIS_MERGE {
                for mx in 0..VIS_MERGE {
                    let (py, px) = ((gy * VIS_MERGE + my) * VIS_PATCH, (gx * VIS_MERGE + mx) * VIS_PATCH);
                    let patch = &mut data[n * plen..][..plen];
                    for c in 0..3 {
                        for t in 0..temporal {
                            for r in 0..VIS_PATCH {
                                let src = &planar[(c * height + py + r) * width + px..][..VIS_PATCH];
                                patch[((c * temporal + t) * VIS_PATCH + r) * VIS_PATCH..][..VIS_PATCH]
                                    .copy_from_slice(src);
                            }
                        }
                    }
                    n += 1;
                }
            }
        }
    }
    Ok(Patches { grid, temporal, data })
}

/// An image the engine can get the tower's rows for without having its patches yet: its digest (what it is known by:
/// its file and the limits), its grid, and how to make its patches (decode, resize, cut), which the engine calls only
/// when it has no rows for the digest.
pub struct ImageSource {
    pub digest: [u8; 32],
    pub grid: Grid,
    load: Box<dyn Fn() -> Result<Patches> + Send + Sync>,
}

impl ImageSource {
    pub fn new(digest: [u8; 32], grid: Grid, load: impl Fn() -> Result<Patches> + Send + Sync + 'static) -> Self {
        ImageSource { digest, grid, load: Box::new(load) }
    }

    /// The patches of the image (decodes it).
    pub fn patches(&self) -> Result<Patches> {
        let p = (self.load)()?;
        if p.grid != self.grid {
            return Err(Error(format!("an image of grid {:?} was read as {:?}", self.grid, p.grid)));
        }
        Ok(p)
    }
}

impl std::fmt::Debug for ImageSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ImageSource({:?})", self.grid)
    }
}

/// An RGB image (`rgb`: height x width x 3 bytes) -> its patches: `smart_resize` within `limits`, resize, normalise,
/// patchify with `temporal` frames per patch.
pub fn prepare_image(rgb: &[u8], height: usize, width: usize, limits: ImageLimits, temporal: usize) -> Result<Patches> {
    let (h, w) = smart_resize(height, width, limits)?;
    let resized = resize_rgb(rgb, height, width, h, w)?;
    patchify(&normalise(&resized), h, w, temporal)
}
