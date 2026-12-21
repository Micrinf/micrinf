//! The image tower (Qwen4-MoE vision model, 27 blocks) on Metal: patches in, one 2048-wide row per merged 2 x 2 group
//! of patches out. The host side (sizes, patches, tables) is `micrinf_engine_common::vision`.
//!
//! Everything is fp16 except the residual stream (float) and the sums inside the kernels. Products run on
//! `dense_matmul_prefill_nax` (K and N multiples of 128, rows rounded up to 64), the rest on kernels/vision.metal. An
//! image is one pass; its scratch buffers are allocated per call (a 1.5 MP image: about 0.3 GB).
pub(crate) mod weights;

use micrinf_engine_common::{
    model::{VIS_H, VIS_MERGE},
    vision::{position_taps, tables::ROPE_HALF, vision_rope, Grid, Patches, PositionTaps, VisionRope},
};

use crate::{
    device::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Result},
    specs::prefill::{
        build, Enc, DENSE_MATMUL_INT8_PREFILL_NAX, DENSE_MATMUL_PREFILL_NAX, VISION_ATTENTION_FLASH,
        VISION_ATTENTION_FLASH_NAX, VISION_ATTENTION_PAD80_NAX, VISION_ATTENTION_PV8_NAX, VISION_ATTENTION_Q8K_NAX,
        VISION_BIAS_ADD, VISION_BIAS_GELU, VISION_CAPTURE, VISION_EMBED_ADD, VISION_LAYERNORM, VISION_QKV_ROPE,
        VISION_QK_QUANTIZE, VISION_RESIDUAL_ADD, VISION_ROTATE_QUANT, VISION_VALUES_QUANTIZE, VISION_VALUES_SCALE,
        VISION_WIDEN,
    },
};
use weights::{Pair, Weights};

/// Values of one patch: 3 channels x 16 x 16 (the two frames of an image are one: see `Patches::temporal`).
pub const PATCH_LEN: usize = 768;

/// What differs between the towers that run on these kernels: the products' sizes at both ends and the norms around
/// the merger. Everything else (27 blocks of width 1152, 16 heads of 72, 2 x 2 merge) is the same.
#[derive(Clone, Copy, Debug)]
pub struct Spec {
    /// values of one patch as the host gives them
    pub patch_len: usize,
    /// the patch product's K: `patch_len` rounded up to 128, the weight's extra columns zero
    pub patch_k: usize,
    /// width of an output row
    pub out_h: usize,
    /// the matrix-unit attention reads heads of 80 values (vision_attention_pad80_nax) instead of 96
    pub attn80: bool,
    /// the merger's LayerNorm takes eps 1e-6 (6) or 1e-5 (5)
    pub merger_eps_e: i64,
}

/// The Qwen4 tower.
pub const QWEN: Spec = Spec { patch_len: PATCH_LEN, patch_k: PATCH_LEN, out_h: OUT_H, attn80: false, merger_eps_e: 6 };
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
fn gemms(spec: &Spec) -> [(usize, usize); 7] {
    [
        (spec.patch_k, VIS_H),
        (VIS_H, QKV_OUT),
        (VIS_H, VIS_H),
        (VIS_H, INTER_PADDED),
        (INTER_PADDED, VIS_H),
        (MERGE_IN, MERGE_IN),
        (MERGE_IN, spec.out_h),
    ]
}
const G_PATCH: usize = 0;
const G_QKV: usize = 1;
const G_PROJ: usize = 2;
const G_FC1: usize = 3;
const G_FC2: usize = 4;
const G_MERGE1: usize = 5;
const G_MERGE2: usize = 6;

/// The INT8 x INT8 products (`gemm`: those of `gemms` after the patch product) and the input quantizers for K of 1152,
/// 4352 and 4608.
struct QPipes {
    gemm: Vec<Pipeline>,
    quant: Vec<Pipeline>,
}

struct Pipes {
    gemm: Vec<Pipeline>,
    embed: Pipeline,
    layernorm: Pipeline,
    /// the merger's LayerNorm when its eps is not the blocks' (`Spec::merger_eps_e`)
    layernorm_merger: Option<Pipeline>,
    widen: Pipeline,
    qkv_rope: Pipeline,
    attention: Pipeline,
    /// the attention is the matrix-unit form (another grid)
    attention_nax: bool,
    /// values per row of q, k and v for the attention (72, 80 or 96)
    attention_ld: usize,
    capture: Pipeline,
    /// the products as INT8 x INT8: their pipelines (`Weights::int8`)
    q: Option<QPipes>,
    /// the scores in INT8 (`MICRINF_VISION_ATTENTION=q8`, and with `q8pv` the weights times v as well): the quantization
    /// of q and k (and of v) runs before `attention` (vision_attention_q8k_nax, vision_attention_pv8_nax)
    q8: Option<Vec<Pipeline>>,
    /// `q8` includes v (the pipelines are quantize and the values' scale and quantization)
    q8_values: bool,
    residual: Pipeline,
    gelu_tanh: Pipeline,
    gelu_erf: Pipeline,
    bias_add: Pipeline,
}

/// The image tower's weights and pipelines.
pub struct Tower {
    gpu: Gpu,
    spec: Spec,
    gemms: [(usize, usize); 7],
    w: Weights,
    p: Pipes,
    /// profiling only: the parts of the blocks left out of a run ([`Tower::set_skip`])
    skip: std::cell::Cell<u32>,
    /// profiling only: q, k and v of every block of the next run, kept ([`Tower::set_keep_heads`])
    keep: std::cell::Cell<bool>,
    kept: std::cell::RefCell<Vec<[Buffer; 3]>>,
    /// profiling only: keep every product's input ([`Tower::probe`])
    probe: std::cell::Cell<bool>,
    captures: std::cell::RefCell<Vec<Capture>>,
}

/// A product's input kept by [`Tower::probe`] with the product's fp16 weight (`n` x `k`).
pub struct Capture {
    pub name: &'static str,
    pub block: usize,
    /// rows of the image (the buffer has more, zeros)
    pub rows: usize,
    pub k: usize,
    pub n: usize,
    pub x: Buffer,
    /// the product's output before the bias (`rows` x `n`)
    pub y: Option<Buffer>,
    pub w: Buffer,
}

/// An image for [`Tower::run_with`]: `data` is `grid.patches()` rows of `Spec::patch_len` values in merge-group order,
/// `taps` and `rope` are per patch in the same order.
pub struct Input<'a> {
    pub grid: Grid,
    pub data: &'a [f32],
    pub taps: PositionTaps,
    pub rope: VisionRope,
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
        Tower::with_weights(gpu, weights::load(gpu, dir)?, QWEN)
    }

    /// A tower of `spec` on weights built by the caller (the OCR model reads its own files).
    pub(crate) fn with_weights(gpu: &Gpu, w: Weights, spec: Spec) -> Result<Tower> {
        let gemms = gemms(&spec);
        let mut insts: Vec<_> =
            gemms.iter().map(|&(k, n)| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64])).collect();
        insts.push(VISION_EMBED_ADD.instance(&[]));
        insts.push(VISION_LAYERNORM.instance(&[6]));
        let own_merger_ln = spec.merger_eps_e != 6;
        if own_merger_ln {
            insts.push(VISION_LAYERNORM.instance(&[spec.merger_eps_e]));
        }
        insts.push(VISION_WIDEN.instance(&[]));
        let nax_attention = crate::device::choose::vision_attention_nax(gpu);
        let pad80 = nax_attention && spec.attn80 && std::env::var("MICRINF_VISION_ATTENTION").as_deref() != Ok("nax96");
        let ld: i64 = if pad80 {
            80
        } else if nax_attention {
            96
        } else {
            72
        };
        insts.push(VISION_QKV_ROPE.instance(&[ld]));
        let mode = std::env::var("MICRINF_VISION_ATTENTION").unwrap_or_default();
        let q8 = pad80 && (mode == "q8" || mode == "q8pv");
        let q8_values = q8 && mode == "q8pv";
        if q8 {
            insts.push(VISION_QK_QUANTIZE.instance(&[ld]));
        }
        if q8_values {
            insts.push(VISION_VALUES_SCALE.instance(&[ld]));
            insts.push(VISION_VALUES_QUANTIZE.instance(&[ld]));
        }
        insts.push(if q8_values {
            VISION_ATTENTION_PV8_NAX.instance(&[ld])
        } else if q8 {
            VISION_ATTENTION_Q8K_NAX.instance(&[ld])
        } else if pad80 {
            VISION_ATTENTION_PAD80_NAX.instance(&[])
        } else if nax_attention {
            VISION_ATTENTION_FLASH_NAX.instance(&[])
        } else {
            VISION_ATTENTION_FLASH.instance(&[])
        });
        insts.push(VISION_CAPTURE.instance(&[]));
        insts.push(VISION_RESIDUAL_ADD.instance(&[]));
        insts.push(VISION_BIAS_GELU.instance(&[INTER_PADDED as i64, 0]));
        insts.push(VISION_BIAS_GELU.instance(&[MERGE_IN as i64, 1]));
        insts.push(VISION_BIAS_ADD.instance(&[spec.out_h as i64]));
        let has_q = w.int8.is_some();
        if has_q {
            insts
                .extend(gemms[1..].iter().map(|&(k, n)| DENSE_MATMUL_INT8_PREFILL_NAX.instance(&[k as i64, n as i64])));
            insts.extend([VIS_H, INTER_PADDED, MERGE_IN].map(|k| VISION_ROTATE_QUANT.instance(&[k as i64])));
        }
        let mut pipes = build(gpu, &insts)?.into_iter();
        let gemm: Vec<Pipeline> = pipes.by_ref().take(gemms.len()).collect();
        let mut next = || pipes.next().expect("one pipeline per instance");
        let mut p = Pipes {
            gemm,
            embed: next(),
            layernorm: next(),
            layernorm_merger: if own_merger_ln { Some(next()) } else { None },
            widen: next(),
            qkv_rope: next(),
            q8: if q8 { Some((0..if q8_values { 3 } else { 1 }).map(|_| next()).collect()) } else { None },
            q8_values,
            attention: next(),
            attention_nax: nax_attention,
            attention_ld: ld as usize,
            capture: next(),
            q: None,
            residual: next(),
            gelu_tanh: next(),
            gelu_erf: next(),
            bias_add: next(),
        };
        if has_q {
            let gemm = (0..gemms.len() - 1).map(|_| next()).collect();
            p.q = Some(QPipes { gemm, quant: (0..3).map(|_| next()).collect() });
        }
        Ok(Tower {
            gpu: gpu.share(),
            spec,
            gemms,
            w,
            p,
            skip: std::cell::Cell::new(0),
            probe: Default::default(),
            captures: Default::default(),
            keep: std::cell::Cell::new(false),
            kept: Default::default(),
        })
    }

    /// For profiling: keeps q, k and v (rows of the heads' width, `[16][NP][LD]` fp16) of every block of the following
    /// runs for [`Tower::take_heads`].
    #[doc(hidden)]
    pub fn set_keep_heads(&self, on: bool) {
        self.keep.set(on);
    }

    /// The q, k and v buffers of the last run made with [`Tower::set_keep_heads`], one triple per block.
    #[doc(hidden)]
    pub fn take_heads(&self) -> Vec<[Buffer; 3]> {
        std::mem::take(&mut *self.kept.borrow_mut())
    }

    /// For profiling: leaves parts of every block out of the following runs (the results are meaningless) to time the
    /// rest. Bits: 1 LayerNorms, 2 qkv product, 4 rotary, 8 attention, 16 output product, 32 residual adds, 64 first
    /// MLP product, 128 GELU, 256 second MLP product, 512 the INT8 products' input rotation and quantization.
    #[doc(hidden)]
    pub fn set_skip(&self, mask: u32) {
        self.skip.set(mask);
    }

    /// For profiling: runs the tower on `input` and returns the input of every product (the patch product aside) with
    /// its weight.
    #[doc(hidden)]
    pub fn probe(&self, input: &Input) -> Result<Vec<Capture>> {
        self.probe.set(true);
        self.captures.borrow_mut().clear();
        let r = self.run_with(input);
        self.probe.set(false);
        r?;
        Ok(self.captures.take())
    }

    /// Runs the tower on one image (`patches` with one frame per patch) and waits for the rows.
    pub fn run(&self, patches: &Patches) -> Result<ImageRows> {
        if patches.temporal != 1 {
            return Err(Error("the tower takes patches of one frame (Patches::temporal = 1)".into()));
        }
        self.run_with(&Input {
            grid: patches.grid,
            data: &patches.data,
            taps: position_taps(patches.grid),
            rope: vision_rope(patches.grid),
        })
    }

    /// Runs the tower on an image whose position tables the caller made.
    pub fn run_with(&self, input: &Input) -> Result<ImageRows> {
        let pending = self.submit(input)?;
        self.finish(pending).map(|(rows, _)| rows)
    }

    /// Finishes a [`Tower::submit`]: waits for the GPU and returns the rows with the GPU time.
    pub fn finish(&self, p: TowerPending) -> Result<(ImageRows, f64)> {
        let time = p.pending.wait()?;
        if self.probe.get() {
            *self.captures.borrow_mut() = p.kept;
        }
        if self.keep.get() {
            *self.kept.borrow_mut() = p.layers;
        }
        Ok((p.rows, time.seconds))
    }

    /// Encodes and commits the tower on an image whose position tables the caller made, without waiting: the CPU may
    /// work (or other queues run) meanwhile; [`Tower::finish`] waits. The scratch buffers stay alive in the result.
    pub fn submit(&self, input: &Input) -> Result<TowerPending> {
        let (grid, plen) = (input.grid, self.spec.patch_len);
        let n = grid.patches();
        if n == 0 || n > MAX_PATCHES || input.data.len() != n * plen {
            return Err(Error(format!("{n} patches ({} values) do not fit the tower", input.data.len())));
        }
        let m = n / (VIS_MERGE * VIS_MERGE);
        let np = n.next_multiple_of(TILE);
        let mp = m.next_multiple_of(TILE);
        // rows of the LayerNorm output: the merger reads them as [mp][4 x 1152]
        let xr = np.max(4 * mp);
        let g = &self.gpu;
        let half = |rows: usize, cols: usize| g.buffer(rows * cols * 2);
        let (taps, rope) = (&input.taps, &input.rope);
        let (pk, out_h) = (self.spec.patch_k, self.spec.out_h);
        let patch_x = g.buffer(np * pk * 2)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        let px = unsafe { patch_x.as_mut_slice::<u16>() };
        px.fill(0);
        for (row, src) in px.chunks_mut(pk).zip(input.data.chunks(plen)) {
            for (d, s) in row.iter_mut().zip(src) {
                *d = f16_bits(*s);
            }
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
        // profiling: the products' inputs are copied to buffers of their own
        let probe = self.probe.get();
        let cap_prm = [
            g.buffer_from(&[n as i32, VIS_H as i32])?,
            g.buffer_from(&[n as i32, INTER_PADDED as i32])?,
            g.buffer_from(&[m as i32, MERGE_IN as i32])?,
        ];
        let kept: std::cell::RefCell<Vec<Capture>> = std::cell::RefCell::new(Vec::new());
        let out_prm = std::cell::RefCell::new(Vec::new());
        // after the product: its output (before the bias) into the last capture
        let keep_y = |enc: &dyn Enc, y: &Buffer, rows: usize, cols: usize| -> Result<()> {
            if !probe {
                return Ok(());
            }
            let prm = g.buffer_from(&[rows as i32, cols as i32])?;
            let copy = g.buffer(rows.max(1).next_multiple_of(TILE) * cols * 2)?;
            enc.dispatch(&self.p.capture, &[a(y), a(&prm), a(&copy)], [cols, rows, 1], [128, 1, 1])?;
            out_prm.borrow_mut().push(prm);
            kept.borrow_mut().last_mut().expect("a capture before").y = Some(copy);
            Ok(())
        };
        let keep = |enc: &dyn Enc,
                    name: &'static str,
                    block: usize,
                    src: &Buffer,
                    w: &Buffer,
                    which: usize,
                    rows: usize,
                    k: usize,
                    nn: usize|
         -> Result<()> {
            if !probe {
                return Ok(());
            }
            let copy = g.buffer(rows.max(1).next_multiple_of(TILE) * k * 2)?;
            enc.dispatch(&self.p.capture, &[a(src), a(&cap_prm[which]), a(&copy)], [k, rows, 1], [128, 1, 1])?;
            kept.borrow_mut().push(Capture { name, block, rows, k, n: nn, x: copy, y: None, w: w.clone() });
            Ok(())
        };
        let h = g.buffer(np * VIS_H * 4)?;
        let x = half(xr, VIS_H)?;
        let qkv = half(np, QKV_OUT)?;
        let ld = self.p.attention_ld;
        // 64 rows more than the heads have: the matrix-unit form reads keys in steps of 96, and np is a multiple of
        // 64, so the last step of the last head reads up to 64 rows past them (masked, but they must be there)
        let heads = || half(16 * np + 64, ld);
        let (q, k, v) = (heads()?, heads()?, heads()?);
        let attn = half(np, VIS_H)?;
        // the INT8 scores: q and k as bytes with a scale per row; with the weights times v as well v as bytes and its
        // scales per head and channel
        let q8bufs = if self.p.q8.is_some() {
            let rows = (16 * np + 64) * ld;
            Some([
                g.buffer(rows)?,
                g.buffer(rows)?,
                g.buffer(16 * np * 4)?,
                g.buffer(16 * np * 4)?,
                g.buffer(if self.p.q8_values { rows } else { 4 })?,
                g.buffer(16 * 72 * 4)?,
            ])
        } else {
            None
        };
        let keep_heads = self.keep.get();
        let layers: Vec<[Buffer; 3]> = if keep_heads {
            (0..self.w.blocks.len()).map(|_| Ok([heads()?, heads()?, heads()?])).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let mlp = half(np, INTER_PADDED)?;
        let m1 = half(mp, MERGE_IN)?;
        let out = half(mp, out_h)?;
        let t = [128usize, 1, 1];
        // INT8 x INT8: the quantized input (int8 values, one scale per row), as large as the largest input
        let (xq, xs) = match &self.p.q {
            Some(_) => (g.buffer((np * INTER_PADDED).max(xr * VIS_H).max(mp * MERGE_IN))?, g.buffer(np * 4)?),
            None => (g.buffer(4)?, g.buffer(4)?),
        };
        // a product of the blocks or the merger: the input `x_in` of `rows` rows (K of `which`) times the weight
        let product = |enc: &dyn Enc,
                       which: usize,
                       x_in: &Buffer,
                       fp: &Buffer,
                       q8: Option<&weights::Q8>,
                       y: &Buffer,
                       rows: usize| {
            match (&self.p.q, q8) {
                (Some(qp), Some(q8)) => {
                    let (kidx, cols) = (
                        match which {
                            G_FC2 => 1,
                            G_MERGE1 | G_MERGE2 => 2,
                            _ => 0,
                        },
                        self.gemms[which].1,
                    );
                    if self.skip.get() & 512 == 0 {
                        enc.dispatch(&qp.quant[kidx], &[a(x_in), a(&xq), a(&xs)], [128, rows, 1], t)?;
                    }
                    enc.dispatch(
                        &qp.gemm[which - 1],
                        &[a(&xq), a(&q8[0]), a(&xs), a(&q8[1]), a(y)],
                        [cols, rows.div_ceil(TILE), 1],
                        t,
                    )
                }
                _ => {
                    let cols = self.gemms[which].1;
                    enc.dispatch(&self.p.gemm[which], &[a(x_in), a(fp), a(y)], [cols, rows.div_ceil(TILE), 1], t)
                }
            }
        };
        let gemm = |enc: &dyn Enc, which: usize, x: &Buffer, w: &Buffer, y: &Buffer, rows: usize| {
            let cols = self.gemms[which].1;
            enc.dispatch(&self.p.gemm[which], &[a(x), a(w), a(y)], [cols, rows.div_ceil(TILE), 1], t)
        };
        let ln_with = |enc: &dyn Enc, pipe: &Pipeline, wb: &Pair, rows: usize| {
            enc.dispatch(pipe, &[a(&h), a(&wb[0]), a(&wb[1]), a(&prm_n), a(&x)], [128, rows, 1], t)
        };
        let ln = |enc: &dyn Enc, wb: &Pair, rows: usize| ln_with(enc, &self.p.layernorm, wb, rows);
        let pending = self.gpu.submit(|enc| {
            // patch product, then + bias + the interpolated position embedding (x holds the product)
            gemm(enc, G_PATCH, &patch_x, &self.w.patch[0], &x, np)?;
            enc.dispatch(
                &self.p.embed,
                &[a(&x), a(&self.w.patch[1]), a(&self.w.pos), a(&idx), a(&wgt), a(&prm_n), a(&h)],
                [VIS_H, np, 1],
                t,
            )?;
            let skip = self.skip.get();
            let on = |bit: u32| skip & bit == 0;
            for (bi, b) in self.w.blocks.iter().enumerate() {
                let q8b = self.w.int8.as_ref().map(|i| &i.blocks[bi]);
                let qkv_heads = if keep_heads { layers[bi].clone() } else { [q.clone(), k.clone(), v.clone()] };
                let [q, k, v] = &qkv_heads;
                if on(1) {
                    ln(enc, &b.ln1, np)?;
                }
                if on(2) {
                    keep(enc, "qkv", bi, &x, &b.qkv[0], 0, n, VIS_H, QKV_OUT)?;
                    product(enc, G_QKV, &x, &b.qkv[0], q8b.map(|q| &q.qkv), &qkv, np)?;
                    keep_y(enc, &qkv, n, QKV_OUT)?;
                }
                if on(4) {
                    enc.dispatch(
                        &self.p.qkv_rope,
                        &[a(&qkv), a(&b.qkv[1]), a(&cs), a(&prm_np), a(q), a(k), a(v)],
                        [36 * 16, np, 1],
                        [192, 1, 1],
                    )?;
                }
                if let (true, Some(qp), Some([q8, k8, qs, ks, v8, vs])) = (on(8), &self.p.q8, &q8bufs) {
                    enc.dispatch(
                        &qp[0],
                        &[a(q), a(k), a(&prm_np), a(q8), a(k8), a(qs), a(ks)],
                        [np, 16, 1],
                        [64, 1, 1],
                    )?;
                    if self.p.q8_values {
                        enc.dispatch(&qp[1], &[a(v), a(&prm_np), a(vs)], [576, 16, 1], [576, 1, 1])?;
                        enc.dispatch(
                            &qp[2],
                            &[a(v), a(vs), a(&prm_np), a(v8)],
                            [self.p.attention_ld, np, 16],
                            [self.p.attention_ld, 1, 1],
                        )?;
                        enc.dispatch(
                            &self.p.attention,
                            &[a(q8), a(k8), a(qs), a(ks), a(v8), a(vs), a(&prm_np), a(&attn)],
                            [np / 64 * 192, 16, 1],
                            [192, 1, 1],
                        )?;
                    } else {
                        enc.dispatch(
                            &self.p.attention,
                            &[a(q8), a(k8), a(qs), a(ks), a(v), a(&prm_np), a(&attn)],
                            [np / 64 * 192, 16, 1],
                            [192, 1, 1],
                        )?;
                    }
                } else if on(8) {
                    enc.dispatch(
                        &self.p.attention,
                        &[a(q), a(k), a(v), a(&prm_np), a(&attn)],
                        if self.p.attention_nax { [np / 64 * 192, 16, 1] } else { [np / 32 * 128, 16, 1] },
                        if self.p.attention_nax { [192, 1, 1] } else { t },
                    )?;
                }
                if on(16) {
                    keep(enc, "proj", bi, &attn, &b.proj[0], 0, n, VIS_H, VIS_H)?;
                    product(enc, G_PROJ, &attn, &b.proj[0], q8b.map(|q| &q.proj), &x, np)?;
                    keep_y(enc, &x, n, VIS_H)?;
                }
                if on(32) {
                    enc.dispatch(&self.p.residual, &[a(&x), a(&b.proj[1]), a(&prm_n), a(&h)], [VIS_H, n, 1], t)?;
                }
                if on(1) {
                    ln(enc, &b.ln2, np)?;
                }
                if on(64) {
                    keep(enc, "fc1", bi, &x, &b.fc1[0], 0, n, VIS_H, INTER_PADDED)?;
                    product(enc, G_FC1, &x, &b.fc1[0], q8b.map(|q| &q.fc1), &mlp, np)?;
                    keep_y(enc, &mlp, n, INTER_PADDED)?;
                }
                if on(128) {
                    enc.dispatch(&self.p.gelu_tanh, &[a(&b.fc1[1]), a(&prm_n), a(&mlp)], [INTER_PADDED, n, 1], t)?;
                }
                if on(256) {
                    keep(enc, "fc2", bi, &mlp, &b.fc2[0], 1, n, INTER_PADDED, VIS_H)?;
                    product(enc, G_FC2, &mlp, &b.fc2[0], q8b.map(|q| &q.fc2), &x, np)?;
                    keep_y(enc, &x, n, VIS_H)?;
                }
                if on(32) {
                    enc.dispatch(&self.p.residual, &[a(&x), a(&b.fc2[1]), a(&prm_n), a(&h)], [VIS_H, n, 1], t)?;
                }
            }
            // merger: LayerNorm of every patch (rows up to 4 mp zero), then each group of four as one row
            if let Some(post) = &self.w.post_ln {
                ln(enc, post, np)?;
                enc.dispatch(&self.p.widen, &[a(&x), a(&prm_n), a(&h)], [VIS_H, np, 1], t)?;
            }
            ln_with(enc, self.p.layernorm_merger.as_ref().unwrap_or(&self.p.layernorm), &self.w.merger_ln, xr)?;
            keep(enc, "merger1", self.w.blocks.len(), &x, &self.w.merger_fc1[0], 2, m, MERGE_IN, MERGE_IN)?;
            product(enc, G_MERGE1, &x, &self.w.merger_fc1[0], self.w.int8.as_ref().map(|i| &i.merger_fc1), &m1, mp)?;
            keep_y(enc, &m1, m, MERGE_IN)?;
            enc.dispatch(&self.p.gelu_erf, &[a(&self.w.merger_fc1[1]), a(&prm_m), a(&m1)], [MERGE_IN, m, 1], t)?;
            keep(enc, "merger2", self.w.blocks.len(), &m1, &self.w.merger_fc2[0], 2, m, MERGE_IN, out_h)?;
            product(enc, G_MERGE2, &m1, &self.w.merger_fc2[0], self.w.int8.as_ref().map(|i| &i.merger_fc2), &out, mp)?;
            keep_y(enc, &out, m, out_h)?;
            enc.dispatch(&self.p.bias_add, &[a(&self.w.merger_fc2[1]), a(&prm_m), a(&out)], [out_h, m, 1], t)?;
            Ok(())
        })?;
        // the command buffer retains what it uses, but the residency set must keep it until the GPU is done
        let mut hold = vec![patch_x, idx, wgt, cs, prm_n, prm_np, prm_m, h, x, qkv, q, k, v, attn, mlp, m1, xq, xs];
        hold.extend(cap_prm);
        hold.extend(out_prm.into_inner());
        hold.extend(q8bufs.into_iter().flatten());
        Ok(TowerPending {
            pending,
            rows: ImageRows { buf: out, rows: m },
            kept: kept.into_inner(),
            layers,
            _hold: hold,
        })
    }
}

/// A tower run that is committed and not waited for ([`Tower::submit`]).
#[must_use = "finish it with Tower::finish"]
pub struct TowerPending {
    pending: crate::device::gpu::Pending,
    rows: ImageRows,
    kept: Vec<Capture>,
    layers: Vec<[Buffer; 3]>,
    _hold: Vec<Buffer>,
}

impl TowerPending {
    /// Whether the GPU has finished (without waiting).
    pub fn is_done(&self) -> bool {
        self.pending.is_done()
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
