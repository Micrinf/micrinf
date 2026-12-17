//! The image tower (Qwen4-MoE vision model, 27 blocks) on Metal: patches in, one 2048-wide row per merged 2 x 2 group
//! of patches out. The host side (sizes, patches, tables) is `micrinf_engine_common::vision`.
//!
//! Everything is fp16 except the residual stream (float) and the sums inside the kernels. Products run on
//! `dense_matmul_prefill_nax` (K and N multiples of 128, rows rounded up to 64), the rest on kernels/vision.metal. An
//! image is one pass; its scratch buffers are allocated per call (a 1.5 MP image: about 0.3 GB).
mod weights;

use micrinf_engine_common::{
    model::{VIS_H, VIS_MERGE},
    vision::{position_taps, tables::ROPE_HALF, vision_rope, Patches},
};

use crate::{
    device::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Result},
    specs::prefill::{
        build, Enc, DENSE_MATMUL_PREFILL_NAX, VISION_ATTENTION_FLASH, VISION_ATTENTION_FLASH_NAX, VISION_BIAS_ADD,
        VISION_BIAS_GELU, VISION_EMBED_ADD, VISION_LAYERNORM, VISION_QKV_ROPE, VISION_RESIDUAL_ADD,
    },
};
use weights::{Pair, Weights};

/// Values of one patch: 3 channels x 16 x 16 (the two frames of an image are one: see `Patches::temporal`).
pub const PATCH_LEN: usize = 768;
/// Width of the q | k | v product.
const QKV_OUT: usize = 3 * VIS_H;
/// The MLP's width (4,304) padded with zeros to a multiple of 128 (tools/vision_extract.py).
const INTER_PADDED: usize = 4352;
/// Width of a merge group (2 x 2 patches of 1,152) and of the merger's first product.
const MERGE_IN: usize = VIS_MERGE * VIS_MERGE * VIS_H;
/// Width of an output row: the language model's hidden size.
pub const OUT_H: usize = 2048;
/// Rows of every product are rounded up to this (the matrix tile).
const TILE: usize = 64;
/// Largest number of patches of one image (`MAX_IMAGE_PIXELS` / 16^2, with room for a limit raised a little).
pub const MAX_PATCHES: usize = 6144;

/// The products' shapes (K, N): patch, qkv, proj, fc1, fc2, merger fc1, merger fc2.
const GEMMS: [(usize, usize); 7] = [
    (PATCH_LEN, VIS_H),
    (VIS_H, QKV_OUT),
    (VIS_H, VIS_H),
    (VIS_H, INTER_PADDED),
    (INTER_PADDED, VIS_H),
    (MERGE_IN, MERGE_IN),
    (MERGE_IN, OUT_H),
];
const G_PATCH: usize = 0;
const G_QKV: usize = 1;
const G_PROJ: usize = 2;
const G_FC1: usize = 3;
const G_FC2: usize = 4;
const G_MERGE1: usize = 5;
const G_MERGE2: usize = 6;

struct Pipes {
    gemm: Vec<Pipeline>,
    embed: Pipeline,
    layernorm: Pipeline,
    qkv_rope: Pipeline,
    attention: Pipeline,
    /// the attention is the matrix-unit form (another grid)
    attention_nax: bool,
    residual: Pipeline,
    gelu_tanh: Pipeline,
    gelu_erf: Pipeline,
    bias_add: Pipeline,
}

/// The image tower's weights and pipelines.
pub struct Tower {
    gpu: Gpu,
    w: Weights,
    p: Pipes,
}

/// The rows of one image: `rows` x 2048 fp16 at the start of `buf` (the buffer is larger: the products' padding).
#[derive(Clone)]
pub struct ImageRows {
    pub buf: Buffer,
    pub rows: usize,
}

impl Tower {
    /// Loads the tower of the vision folder `dir` (`micrinf_engine_common::vision::vision_in`) and builds its
    /// pipelines.
    pub fn open(gpu: &Gpu, dir: &std::path::Path) -> Result<Tower> {
        let w = weights::load(gpu, dir)?;
        let mut insts: Vec<_> =
            GEMMS.iter().map(|&(k, n)| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64])).collect();
        insts.push(VISION_EMBED_ADD.instance(&[]));
        insts.push(VISION_LAYERNORM.instance(&[]));
        let nax_attention = crate::device::choose::vision_attention_nax(gpu);
        insts.push(VISION_QKV_ROPE.instance(&[if nax_attention { 96 } else { 72 }]));
        insts.push(if nax_attention {
            VISION_ATTENTION_FLASH_NAX.instance(&[])
        } else {
            VISION_ATTENTION_FLASH.instance(&[])
        });
        insts.push(VISION_RESIDUAL_ADD.instance(&[]));
        insts.push(VISION_BIAS_GELU.instance(&[INTER_PADDED as i64, 0]));
        insts.push(VISION_BIAS_GELU.instance(&[MERGE_IN as i64, 1]));
        insts.push(VISION_BIAS_ADD.instance(&[OUT_H as i64]));
        let mut pipes = build(gpu, &insts)?.into_iter();
        let gemm: Vec<Pipeline> = pipes.by_ref().take(GEMMS.len()).collect();
        let mut next = || pipes.next().expect("one pipeline per instance");
        let p = Pipes {
            gemm,
            embed: next(),
            layernorm: next(),
            qkv_rope: next(),
            attention: next(),
            attention_nax: nax_attention,
            residual: next(),
            gelu_tanh: next(),
            gelu_erf: next(),
            bias_add: next(),
        };
        Ok(Tower { gpu: gpu.share(), w, p })
    }

    /// Runs the tower on one image (`patches` with one frame per patch) and waits for the rows.
    pub fn run(&self, patches: &Patches) -> Result<ImageRows> {
        if patches.temporal != 1 {
            return Err(Error("the tower takes patches of one frame (Patches::temporal = 1)".into()));
        }
        let n = patches.grid.patches();
        if n == 0 || n > MAX_PATCHES || patches.data.len() != n * PATCH_LEN {
            return Err(Error(format!("{n} patches ({} values) do not fit the tower", patches.data.len())));
        }
        let m = n / (VIS_MERGE * VIS_MERGE);
        let np = n.next_multiple_of(TILE);
        let mp = m.next_multiple_of(TILE);
        // rows of the LayerNorm output: the merger reads them as [mp][4 x 1152]
        let xr = np.max(4 * mp);
        let g = &self.gpu;
        let half = |rows: usize, cols: usize| g.buffer(rows * cols * 2);
        let (taps, rope) = (position_taps(patches.grid), vision_rope(patches.grid));
        let patch_x = g.buffer(np * PATCH_LEN * 2)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        let px = unsafe { patch_x.as_mut_slice::<u16>() };
        px.fill(0);
        for (d, s) in px.iter_mut().zip(&patches.data) {
            *d = f16_bits(*s);
        }
        let idx = g.buffer_from(&taps.index.iter().flatten().copied().collect::<Vec<u32>>())?;
        let wgt = g.buffer_from(&taps.weight.iter().flatten().copied().collect::<Vec<f32>>())?;
        // per patch: its 36 cosines, then its 36 sines
        let cs: Vec<f32> = (0..n)
            .flat_map(|r| rope.cos[r * ROPE_HALF..][..ROPE_HALF].iter().chain(&rope.sin[r * ROPE_HALF..][..ROPE_HALF]))
            .copied()
            .collect();
        let cs = g.buffer_from(&cs)?;
        let prm_n = g.buffer_from(&[n as i32])?;
        let prm_np = g.buffer_from(&[n as i32, np as i32])?;
        let prm_m = g.buffer_from(&[m as i32])?;
        let h = g.buffer(np * VIS_H * 4)?;
        let x = half(xr, VIS_H)?;
        let qkv = half(np, QKV_OUT)?;
        let ld = if self.p.attention_nax { 96 } else { 72 };
        // 64 rows more than the heads have: the matrix-unit form reads keys in steps of 96, and np is a multiple of
        // 64, so the last step of the last head reads up to 64 rows past them (masked, but they must be there)
        let heads = || half(16 * np + 64, ld);
        let (q, k, v) = (heads()?, heads()?, heads()?);
        let attn = half(np, VIS_H)?;
        let mlp = half(np, INTER_PADDED)?;
        let m1 = half(mp, MERGE_IN)?;
        let out = half(mp, OUT_H)?;
        let t = [128usize, 1, 1];
        let gemm = |enc: &dyn Enc, which: usize, x: &Buffer, w: &Buffer, y: &Buffer, rows: usize| {
            let cols = GEMMS[which].1;
            enc.dispatch(&self.p.gemm[which], &[a(x), a(w), a(y)], [cols, rows.div_ceil(TILE), 1], t)
        };
        let ln = |enc: &dyn Enc, wb: &Pair, rows: usize| {
            enc.dispatch(&self.p.layernorm, &[a(&h), a(&wb[0]), a(&wb[1]), a(&prm_n), a(&x)], [128, rows, 1], t)
        };
        self.gpu.run(|enc| {
            // patch product, then + bias + the interpolated position embedding (x holds the product)
            gemm(enc, G_PATCH, &patch_x, &self.w.patch[0], &x, np)?;
            enc.dispatch(
                &self.p.embed,
                &[a(&x), a(&self.w.patch[1]), a(&self.w.pos), a(&idx), a(&wgt), a(&prm_n), a(&h)],
                [VIS_H, np, 1],
                t,
            )?;
            for b in &self.w.blocks {
                ln(enc, &b.ln1, np)?;
                gemm(enc, G_QKV, &x, &b.qkv[0], &qkv, np)?;
                enc.dispatch(
                    &self.p.qkv_rope,
                    &[a(&qkv), a(&b.qkv[1]), a(&cs), a(&prm_np), a(&q), a(&k), a(&v)],
                    [36 * 16, np, 1],
                    [192, 1, 1],
                )?;
                enc.dispatch(
                    &self.p.attention,
                    &[a(&q), a(&k), a(&v), a(&prm_np), a(&attn)],
                    if self.p.attention_nax { [np / 64 * 192, 16, 1] } else { [np / 32 * 128, 16, 1] },
                    if self.p.attention_nax { [192, 1, 1] } else { t },
                )?;
                gemm(enc, G_PROJ, &attn, &b.proj[0], &x, np)?;
                enc.dispatch(&self.p.residual, &[a(&x), a(&b.proj[1]), a(&prm_n), a(&h)], [VIS_H, n, 1], t)?;
                ln(enc, &b.ln2, np)?;
                gemm(enc, G_FC1, &x, &b.fc1[0], &mlp, np)?;
                enc.dispatch(&self.p.gelu_tanh, &[a(&b.fc1[1]), a(&prm_n), a(&mlp)], [INTER_PADDED, n, 1], t)?;
                gemm(enc, G_FC2, &mlp, &b.fc2[0], &x, np)?;
                enc.dispatch(&self.p.residual, &[a(&x), a(&b.fc2[1]), a(&prm_n), a(&h)], [VIS_H, n, 1], t)?;
            }
            // merger: LayerNorm of every patch (rows up to 4 mp zero), then each group of four as one row
            ln(enc, &self.w.merger_ln, xr)?;
            gemm(enc, G_MERGE1, &x, &self.w.merger_fc1[0], &m1, mp)?;
            enc.dispatch(&self.p.gelu_erf, &[a(&self.w.merger_fc1[1]), a(&prm_m), a(&m1)], [MERGE_IN, m, 1], t)?;
            gemm(enc, G_MERGE2, &m1, &self.w.merger_fc2[0], &out, mp)?;
            enc.dispatch(&self.p.bias_add, &[a(&self.w.merger_fc2[1]), a(&prm_m), a(&out)], [OUT_H, m, 1], t)?;
            Ok(())
        })?;
        Ok(ImageRows { buf: out, rows: m })
    }
}

/// A whole buffer as a kernel argument.
fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// fp16 bits of `x`, rounded to nearest even (overflow gives infinity).
pub(crate) fn f16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let (h, rem, half) = (m >> shift, m & ((1 << shift) - 1), 1u32 << (shift - 1));
        return sign | (h + (rem > half || (rem == half && h & 1 == 1)) as u32) as u16;
    }
    let h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    sign | (h + (rem > 0x1000 || (rem == 0x1000 && h & 1 == 1)) as u32) as u16
}

#[cfg(test)]
mod tests {
    use super::f16_bits;

    #[test]
    fn fp16_conversion() {
        for (x, bits) in [
            (0.0f32, 0x0000u16),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-1.0, 0xbc00),
            (0.5, 0x3800),
            (65504.0, 0x7bff),
            (65520.0, 0x7c00),
            (1.0 / 3.0, 0x3555),
            (6.1035156e-5, 0x0400),
            (5.9604645e-8, 0x0001),
            (1.0009766, 0x3c01),
            (1.0004883, 0x3c00),
            (1.0014648, 0x3c02),
            (-0.999, 0xbbfe),
        ] {
            assert_eq!(f16_bits(x), bits, "{x}");
        }
        assert_eq!(f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f16_bits(f32::NAN) & 0x7c00, 0x7c00);
    }
}
