// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! An image before Muse Glimmer's image tower: the size it is brought to (`smart_resize`: at most `max_tokens` merged
//! tokens, the aspect ratio kept as closely as possible), a Lanczos resize, normalisation, and the cut into patches of
//! 14 x 14 pixels in raster order. `tools/muse/vision_ref.py` is the reference these are tested against.
use crate::{Error, Result};

/// Side of a patch in pixels.
pub const PATCH: usize = 14;
/// Patches per side of a merged token (2 x 2 patches are one row of the language model).
pub const MERGE: usize = 2;
/// Values of one patch: 3 channels x 14 x 14. The model's patch also has two time frames, which are the same picture
/// for an image: the extract adds the two frames of the kernel up (`tools/muse/vision_extract.py`).
pub const PATCH_VALUES: usize = 3 * PATCH * PATCH;
/// The most merged tokens (rows for the language model) one image may give: the model's own limit.
pub const MAX_TOKENS: usize = 4096;

/// The patch grid of a prepared image: patches down and across (both even).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MuseGrid {
    pub h: usize,
    pub w: usize,
}

impl MuseGrid {
    pub fn patches(&self) -> usize {
        self.h * self.w
    }

    /// Rows the image gives the language model (`<|patch|>` tokens between `<|image_start|>` and `<|image_end|>`).
    pub fn tokens(&self) -> usize {
        self.patches() / (MERGE * MERGE)
    }
}

/// The patches of an image: `grid.patches()` rows of `PATCH_VALUES` normalised values (channel, row, column), patch
/// by patch in raster order.
#[derive(Clone, Debug, PartialEq)]
pub struct MusePatches {
    pub grid: MuseGrid,
    pub data: Vec<f32>,
}

impl MusePatches {
    /// The patches in the form an [`ImageSource`](super::ImageSource) hands to the engine: `temporal` 1 and `data` as it is here
    /// (588 values per patch, raster order; the engine's Muse worker reads them as such, the Qwen layouts do not apply).
    pub fn into_source_patches(self) -> super::Patches {
        super::Patches { grid: super::Grid { h: self.grid.h, w: self.grid.w }, temporal: 1, data: self.data }
    }

    /// The reverse of [`MusePatches::into_source_patches`]; an error when the sizes do not fit.
    pub fn from_source_patches(p: &super::Patches) -> Result<MusePatches> {
        let grid = MuseGrid { h: p.grid.h, w: p.grid.w };
        if p.temporal != 1 || p.data.len() != grid.patches() * PATCH_VALUES {
            return Err(Error(format!(
                "the image's patches are not Muse's ({} values for {} x {} patches, {} frames)",
                p.data.len(),
                grid.h,
                grid.w,
                p.temporal
            )));
        }
        Ok(MusePatches { grid, data: p.data.clone() })
    }
}

/// CPython's hash of the tuple (a, b) of small non-negative integers (the xxHash-based one, Python 3.8 and later).
fn tuple_hash(a: u64, b: u64) -> u64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let mut acc = P5;
    for lane in [a, b] {
        acc = acc.wrapping_add(lane.wrapping_mul(P2)).rotate_left(31).wrapping_mul(P1);
    }
    acc = acc.wrapping_add(2 ^ (P5 ^ 3527539));
    if acc == u64::MAX {
        1546275796
    } else {
        acc
    }
}

/// The distinct pairs in the order Python's `list(set(pairs))` gives them: a set of at most four small entries lives
/// in a table of 8 slots, an entry goes to slot `hash & 7`, and on a collision the slot `5 i + 1 + perturb` is tried
/// (perturb: the hash shifted right by 5 each time). The processor takes the first closest candidate of that list, so a
/// tie is decided by this order.
fn set_order(pairs: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let mut table: [Option<(usize, usize)>; 8] = [None; 8];
    for &p in pairs {
        let hash = tuple_hash(p.0 as u64, p.1 as u64);
        let (mut i, mut perturb) = ((hash & 7) as usize, hash);
        loop {
            match table[i] {
                None => {
                    table[i] = Some(p);
                    break;
                }
                Some(q) if q == p => break,
                _ => {
                    perturb >>= 5;
                    i = (i.wrapping_mul(5).wrapping_add(1).wrapping_add(perturb as usize)) & 7;
                }
            }
        }
    }
    table.into_iter().flatten().collect()
}

/// The size (height, width) in pixels an image of `height` x `width` is resized to: the patch grid (in blocks of
/// 28 pixels, 2 x 2 patches) closest to the image's aspect ratio with at most `max_tokens` blocks, as the model's image
/// processor chooses it. Small images are enlarged as well.
pub fn smart_resize(height: usize, width: usize, max_tokens: usize) -> Result<(usize, usize)> {
    if height == 0 || width == 0 || max_tokens == 0 {
        return Err(Error("image: empty".into()));
    }
    let block = (PATCH * MERGE) as f64;
    let (mut ih, mut iw) = (height as f64 / block, width as f64 / block);
    let ratio = iw / ih;
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).powf(0.5);
        iw = ih * ratio;
    }
    let ends = |x: f64| [x.floor() as usize, x.ceil() as usize];
    let mut pairs = Vec::with_capacity(4);
    for a in ends(ih) {
        for b in ends(iw) {
            pairs.push((a, b));
        }
    }
    let mut cands: Vec<(usize, usize)> =
        set_order(&pairs).into_iter().filter(|&(a, b)| a >= 1 && b >= 1 && a * b <= max_tokens).collect();
    if cands.is_empty() {
        // One dimension is below a block. Keep it at one and bound the long side.
        cands.push(if ih < iw { (1, max_tokens) } else { (max_tokens, 1) });
    }
    let want = height as f64 / width as f64;
    let mut best = cands[0];
    for &c in &cands[1..] {
        if (c.0 as f64 / c.1 as f64 - want).abs() < (best.0 as f64 / best.1 as f64 - want).abs() {
            best = c;
        }
    }
    Ok((best.0 * PATCH * MERGE, best.1 * PATCH * MERGE))
}

/// sinc(x) = sin(pi x) / (pi x).
fn sinc(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let p = std::f64::consts::PI * x;
        p.sin() / p
    }
}

fn lanczos3(x: f64) -> f64 {
    let x = x.abs();
    if x < 3.0 {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// For each output index the first input index and the normalised weights of an antialiased Lanczos-3 resize (the
/// support is 3 x the scale when the image shrinks).
fn taps(n_in: usize, n_out: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = n_in as f64 / n_out as f64;
    let fs = scale.max(1.0);
    let support = 3.0 * fs;
    (0..n_out)
        .map(|i| {
            let center = (i as f64 + 0.5) * scale;
            let lo = ((center - support + 0.5) as i64).max(0) as usize;
            let hi = (((center + support + 0.5) as i64).max(0) as usize).min(n_in);
            let mut w: Vec<f64> = (lo..hi).map(|j| lanczos3((j as f64 - center + 0.5) / fs)).collect();
            let sum: f64 = w.iter().sum();
            w.iter_mut().for_each(|v| *v /= sum);
            (lo, w)
        })
        .collect()
}

/// Rounds half to even and clamps to 0..=255 (every pass of the resize is a uint8 image).
fn byte(x: f64) -> f64 {
    x.round_ties_even().clamp(0.0, 255.0)
}

/// Resizes an RGB image (`rgb`: height x width x 3 bytes) to `out_h` x `out_w`: Lanczos-3, antialiased, the horizontal
/// pass first, each pass rounded to a byte. The result is planar: 3 x `out_h` x `out_w`.
pub fn resize_lanczos(rgb: &[u8], height: usize, width: usize, out_h: usize, out_w: usize) -> Result<Vec<u8>> {
    if rgb.len() != height * width * 3 || height == 0 || width == 0 || out_h == 0 || out_w == 0 {
        return Err(Error(format!("image: {} bytes are not {width} x {height} RGB", rgb.len())));
    }
    let (tx, ty) = (taps(width, out_w), taps(height, out_h));
    let mut mid = vec![0f64; 3 * height * out_w];
    for y in 0..height {
        for (x, (lo, w)) in tx.iter().enumerate() {
            for c in 0..3 {
                let acc: f64 = w.iter().enumerate().map(|(k, wk)| wk * rgb[(y * width + lo + k) * 3 + c] as f64).sum();
                mid[(c * height + y) * out_w + x] = byte(acc);
            }
        }
    }
    let mut out = vec![0u8; 3 * out_h * out_w];
    for c in 0..3 {
        for (y, (lo, w)) in ty.iter().enumerate() {
            for x in 0..out_w {
                let acc: f64 = w.iter().enumerate().map(|(k, wk)| wk * mid[(c * height + lo + k) * out_w + x]).sum();
                out[(c * out_h + y) * out_w + x] = byte(acc) as u8;
            }
        }
    }
    Ok(out)
}

/// The processor's normalisation, x / 255 then (x - 0.5) / 0.5, as `x / 127.5 - 1`.
pub fn normalise(planar: &[u8]) -> Vec<f32> {
    planar.iter().map(|&v| (v as f32 / 255.0 - 0.5) / 0.5).collect()
}

/// Cuts a normalised planar image (3 x height x width, both multiples of 28) into patches of 14 x 14 in raster order.
pub fn patchify(planar: &[f32], height: usize, width: usize) -> Result<MusePatches> {
    let f = PATCH * MERGE;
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
    let grid = MuseGrid { h: height / PATCH, w: width / PATCH };
    let mut data = vec![0f32; grid.patches() * PATCH_VALUES];
    for gy in 0..grid.h {
        for gx in 0..grid.w {
            let patch = &mut data[(gy * grid.w + gx) * PATCH_VALUES..][..PATCH_VALUES];
            for c in 0..3 {
                for r in 0..PATCH {
                    let src = &planar[(c * height + gy * PATCH + r) * width + gx * PATCH..][..PATCH];
                    patch[(c * PATCH + r) * PATCH..][..PATCH].copy_from_slice(src);
                }
            }
        }
    }
    Ok(MusePatches { grid, data })
}

/// An RGB image (`rgb`: height x width x 3 bytes) -> its patches: `smart_resize` to at most `max_tokens` tokens,
/// Lanczos resize (not when the size is already right), normalise, patchify.
pub fn prepare_image(rgb: &[u8], height: usize, width: usize, max_tokens: usize) -> Result<MusePatches> {
    let (h, w) = smart_resize(height, width, max_tokens)?;
    let planar = if (h, w) == (height, width) {
        let mut p = vec![0u8; 3 * h * w];
        for (i, px) in rgb.chunks_exact(3).enumerate() {
            for c in 0..3 {
                p[c * h * w + i] = px[c];
            }
        }
        p
    } else {
        resize_lanczos(rgb, height, width, h, w)?
    };
    patchify(&normalise(&planar), h, w)
}
