//! Muse Glimmer's image tower on Metal: 14-pixel patches in raster order in, one 6656-wide row per merged 2 x 2 group of
//! patches out (the rows the text model takes in place of the `<|patch|>` tokens). 50 blocks of width 1536 with windowed
//! (32 x 32 patches) and full attention, then the 2 x 2 merge, the adapter (two products with GELU) and the projection
//! with an RMSNorm. The host side (sizes, patches, tables) is `micrinf_engine_common::vision::muse_image` / `muse_tables`.
//!
//! Everything is fp16 except the residual stream (float) and the sums inside the kernels. Products run on
//! `dense_matmul_prefill_nax` (K and N multiples of 128, rows rounded up to 64), the rest on kernels/vision_muse.metal. The
//! patches are put in window order on the host, so every kernel works on contiguous rows. An image is one pass; the scratch
//! buffers are allocated per call and the weights (3.8 GB in fp16) live as long as the [`Tower`].
pub mod convert;
pub(crate) mod weights;

/// What the products of the tower run as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    /// fp16 weights (3.8 GB, `vision/`): the reference of the codes
    Fp16,
    /// the 4-bit trellis codes (1 GB, `vision-codes.safetensors`), decoded to fp16 for each product
    Codes,
}

use std::path::Path;

use micrinf_engine_common::vision::{
    muse_image::{MusePatches, PATCH_VALUES},
    muse_tables::{position_taps, rope, windows, Windows, POS_SIDE},
};

use crate::{
    device::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Result},
    specs::{
        prefill::{build, Enc, DENSE_MATMUL_PREFILL_NAX},
        vision_muse::{
            VISION_MUSE_ATTENTION_WINDOW_NAX, VISION_MUSE_BIAS_GELU, VISION_MUSE_DECODE, VISION_MUSE_EMBED,
            VISION_MUSE_GELU, VISION_MUSE_LAYERNORM, VISION_MUSE_MERGE_NORM, VISION_MUSE_QKV_ROPE,
            VISION_MUSE_RESIDUAL_ADD, VISION_MUSE_RMS_NORM,
        },
    },
    vision::f16_bits,
};
use weights::{Mat, Weights};

pub const DEPTH: usize = 50;
pub const WIDTH: usize = 1536;
const HEADS: usize = 16;
const HEAD_DIM: usize = 96;
const QKV_OUT: usize = 3 * WIDTH;
const MLP: usize = 8960;
const POS_ROWS: usize = POS_SIDE * POS_SIDE;
/// The patch product's K: the 588 values of a patch padded to a multiple of 128 (the weight's extra columns are zero).
const PATCH_K: usize = 640;
/// Width of a merge group (2 x 2 patches, channel-major) and of the adapter.
const MERGE_IN: usize = 4 * WIDTH;
const ADAPTER: usize = 4096;
/// Width of an output row: the text model's hidden size.
pub const OUT_H: usize = 6656;
/// Rows of every product are rounded up to this (the matrix tile).
const TILE: usize = 64;
/// Most patches of one image: 4096 merged tokens.
pub const MAX_PATCHES: usize = 4 * 4096;
/// Rows after the last head of q, k and v: the attention reads keys in steps of 96 from any row.
const TAIL_ROWS: usize = 128;
/// The last block's output products (proj, fc2) reach 1e5 on some patches, past fp16: tools/muse/vision_extract.py divides
/// their weights and biases by this (a power of two: exact) and the residual add of that block multiplies it back.
const LAST_SCALE: i64 = 16;

/// The products' shapes (K, N): patch, qkv, proj, fc1, fc2, adapter 1, adapter 2, projection.
const GEMMS: [(usize, usize); 8] = [
    (PATCH_K, WIDTH),
    (WIDTH, QKV_OUT),
    (WIDTH, WIDTH),
    (WIDTH, MLP),
    (MLP, WIDTH),
    (MERGE_IN, ADAPTER),
    (ADAPTER, ADAPTER),
    (ADAPTER, OUT_H),
];
const G_PATCH: usize = 0;
const G_QKV: usize = 1;
const G_PROJ: usize = 2;
const G_FC1: usize = 3;
const G_FC2: usize = 4;
const G_ADAPTER1: usize = 5;
const G_ADAPTER2: usize = 6;
const G_OUT: usize = 7;
/// The decode kernel's variants: the key of the segment format (3INST bits per segment, or 48 for N3F2 4.0) and columns of a
/// rotation block.
const DECODES: [(usize, usize); 6] = [(512, 512), (512, 256), (1024, 512), (1024, 256), (48, 512), (48, 256)];
/// The largest matrix decoded for a product (rows x columns): the projection.
const MAX_DECODED: usize = OUT_H * ADAPTER;

struct Pipes {
    gemm: Vec<Pipeline>,
    /// the decode of a coded matrix, one per entry of `DECODES`
    decode: Vec<Pipeline>,
    embed: Pipeline,
    layernorm: Pipeline,
    qkv_rope: Pipeline,
    attention: Pipeline,
    residual: Pipeline,
    /// the residual add of the last block, whose products' weights were divided by `LAST_SCALE`
    residual_scaled: Pipeline,
    gelu_mlp: Pipeline,
    gelu_adapter: Pipeline,
    merge_norm: Pipeline,
    rms_norm: Pipeline,
}

/// The image tower's weights and pipelines.
pub struct Tower {
    gpu: Gpu,
    w: Weights,
    p: Pipes,
    /// the fp16 weights of the matrix being multiplied (coded weights only)
    dec: Option<Buffer>,
    /// the number of segments per row of the matrices (int32 at the offsets of `SEGS`, 256 bytes apart)
    segs: Buffer,
}

/// The columns of the coded matrices / 128, in the order of the arguments' offsets in `Tower::segs`.
const SEGS: [usize; 4] = [WIDTH / 128, MLP / 128, MERGE_IN / 128, ADAPTER / 128];

/// The rows of one image: `rows` x 6656 fp16 at the start of `buf` (the buffer is larger: the products' padding).
#[derive(Clone)]
pub struct ImageRows {
    pub buf: Buffer,
    pub rows: usize,
}

/// The rows before the last two steps: after the final LayerNorm and the 2 x 2 merge (`rows` x 6144) and after the projection
/// (`rows` x 6656), fp16.
pub struct Stages {
    pub tower_out: Buffer,
    pub projected: Buffer,
}

/// Everything one image's run uses, allocated per call.
struct Run {
    n: usize,
    np: usize,
    m: usize,
    /// per window-order row: the first and one past the last key of the row's window, and of the whole image
    win_lo: Buffer,
    win_hi: Buffer,
    full_lo: Buffer,
    full_hi: Buffer,
    prm_n: Buffer,
    prm_np: Buffer,
    prm_m: Buffer,
    prm_merge: Buffer,
    patch_x: Buffer,
    idx: Buffer,
    wgt: Buffer,
    cs: Buffer,
    windex: Buffer,
    h: Buffer,
    x: Buffer,
    qkv: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    attn: Buffer,
    mlp: Buffer,
    shuffled: Buffer,
    a1: Buffer,
    a2: Buffer,
    proj: Buffer,
    out: Buffer,
    wins: Windows,
}

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

impl Tower {
    /// Loads the tower of the vision folder `dir` (tools/muse/vision_extract.py) and builds its pipelines.
    pub fn open(gpu: &Gpu, dir: &Path, precision: Precision) -> Result<Tower> {
        if !crate::device::choose::matrix_units(gpu) {
            return Err(Error("Muse Glimmer's image tower needs the matrix units of an Apple M5 or later".into()));
        }
        let w = weights::load(gpu, dir, precision)?;
        let mut insts: Vec<_> =
            GEMMS.iter().map(|&(k, n)| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64])).collect();
        insts.push(VISION_MUSE_EMBED.instance(&[]));
        insts.push(VISION_MUSE_LAYERNORM.instance(&[]));
        insts.push(VISION_MUSE_QKV_ROPE.instance(&[]));
        insts.push(VISION_MUSE_ATTENTION_WINDOW_NAX.instance(&[]));
        insts.push(VISION_MUSE_RESIDUAL_ADD.instance(&[1]));
        insts.push(VISION_MUSE_RESIDUAL_ADD.instance(&[LAST_SCALE]));
        insts.push(VISION_MUSE_BIAS_GELU.instance(&[MLP as i64]));
        insts.push(VISION_MUSE_GELU.instance(&[ADAPTER as i64]));
        insts.push(VISION_MUSE_MERGE_NORM.instance(&[]));
        insts.push(VISION_MUSE_RMS_NORM.instance(&[]));
        let codes = precision == Precision::Codes;
        if codes {
            insts.extend(DECODES.iter().map(|&(nb, blk)| VISION_MUSE_DECODE.instance(&[nb as i64, blk as i64])));
        }
        let mut pipes = build(gpu, &insts)?.into_iter();
        let gemm: Vec<Pipeline> = pipes.by_ref().take(GEMMS.len()).collect();
        let mut next = || pipes.next().expect("one pipeline per instance");
        let mut p = Pipes {
            gemm,
            decode: vec![],
            embed: next(),
            layernorm: next(),
            qkv_rope: next(),
            attention: next(),
            residual: next(),
            residual_scaled: next(),
            gelu_mlp: next(),
            gelu_adapter: next(),
            merge_norm: next(),
            rms_norm: next(),
        };
        let (mut dec, segs) = (None, gpu.buffer(SEGS.len() * 256)?);
        if codes {
            p.decode = DECODES.iter().map(|_| next()).collect();
            dec = Some(gpu.buffer(MAX_DECODED * 2)?);
            // SAFETY: a fresh buffer: no other view, never submitted to the GPU
            let bytes = unsafe { segs.as_mut_slice::<u8>() };
            for (i, s) in SEGS.iter().enumerate() {
                bytes[i * 256..i * 256 + 4].copy_from_slice(&(*s as i32).to_le_bytes());
            }
        }
        Ok(Tower { gpu: gpu.share(), w, p, dec, segs })
    }

    /// Runs the tower on one image and waits for the rows; returns them with the GPU time.
    pub fn run(&self, patches: &MusePatches) -> Result<(ImageRows, f64)> {
        let r = self.prepare(patches)?;
        let pending = self.gpu.submit(|enc| {
            self.embed(enc, &r)?;
            for i in 0..DEPTH {
                self.layer(enc, &r, i)?;
            }
            self.tail(enc, &r)
        })?;
        let t = pending.wait()?;
        Ok((ImageRows { buf: r.out.clone(), rows: r.m }, t.seconds))
    }

    /// As [`Tower::run`] in steps of a few blocks, each its own command buffer: `cancel` is looked at before every step (the
    /// result is then `None`), and `progress(blocks_done, DEPTH)` is called after each.
    pub fn run_steps(
        &self,
        patches: &MusePatches,
        cancel: &std::sync::atomic::AtomicBool,
        progress: &mut dyn FnMut(usize, usize),
    ) -> Result<Option<ImageRows>> {
        use std::sync::atomic::Ordering;
        const STEP: usize = 5;
        let r = self.prepare(patches)?;
        self.gpu.run(|enc| self.embed(enc, &r))?;
        for first in (0..DEPTH).step_by(STEP) {
            if cancel.load(Ordering::Relaxed) {
                return Ok(None);
            }
            self.gpu.run(|enc| {
                for i in first..(first + STEP).min(DEPTH) {
                    self.layer(enc, &r, i)?;
                }
                Ok(())
            })?;
            progress((first + STEP).min(DEPTH), DEPTH);
        }
        if cancel.load(Ordering::Relaxed) {
            return Ok(None);
        }
        self.gpu.run(|enc| self.tail(enc, &r))?;
        Ok(Some(ImageRows { buf: r.out.clone(), rows: r.m }))
    }

    /// As [`Tower::run`], also returning what the stages before the last norm produced (for checking against a reference).
    pub fn run_stages(&self, patches: &MusePatches) -> Result<(ImageRows, Stages)> {
        let r = self.prepare(patches)?;
        let pending = self.gpu.submit(|enc| {
            self.embed(enc, &r)?;
            for i in 0..DEPTH {
                self.layer(enc, &r, i)?;
            }
            self.tail(enc, &r)
        })?;
        pending.wait()?;
        Ok((
            ImageRows { buf: r.out.clone(), rows: r.m },
            Stages { tower_out: r.shuffled.clone(), projected: r.proj.clone() },
        ))
    }

    /// For checking against a reference: runs the tower in steps and gives `f` the residual stream (patch order, float,
    /// `n` x 1536) after the embedding (`None`) and after each block (`Some(block)`); returns the rows as `run` does.
    pub fn run_probe(&self, patches: &MusePatches, mut f: impl FnMut(Option<usize>, &[f32])) -> Result<ImageRows> {
        let r = self.prepare(patches)?;
        let mut show = |which: Option<usize>| {
            // SAFETY: the command buffer that wrote `h` has completed (`Gpu::run` waits); no GPU work is in flight
            let h = unsafe { r.h.as_slice::<f32>() };
            // back to patch order
            let mut out = vec![0f32; r.n * WIDTH];
            for (w, &p) in r.wins.index.iter().enumerate() {
                out[p as usize * WIDTH..][..WIDTH].copy_from_slice(&h[w * WIDTH..][..WIDTH]);
            }
            f(which, &out);
        };
        self.gpu.run(|enc| self.embed(enc, &r))?;
        show(None);
        for i in 0..DEPTH {
            self.gpu.run(|enc| self.layer(enc, &r, i))?;
            show(Some(i));
        }
        self.gpu.run(|enc| self.tail(enc, &r))?;
        Ok(ImageRows { buf: r.out.clone(), rows: r.m })
    }

    /// The bytes of the scratch buffers of one run on an image of `patches` patches (allocated per call and freed after it).
    pub fn scratch_bytes(&self, patches: usize) -> usize {
        let np = patches.next_multiple_of(TILE);
        let mp = (patches / 4).next_multiple_of(TILE);
        let heads = 3 * (HEADS * np + TAIL_ROWS) * HEAD_DIM * 2;
        let table = np * (PATCH_K * 2 + 16 + 16 + 96 * 4 + 4 + 4 * 4) + np * 4 * 4;
        let rows = np * WIDTH * 4 + np * WIDTH * 2 * 2 + np * QKV_OUT * 2 + np * MLP * 2;
        let tail = mp * (MERGE_IN * 2 + 2 * ADAPTER * 2 + 2 * OUT_H * 2);
        heads + table + rows + tail
    }

    fn prepare(&self, patches: &MusePatches) -> Result<Run> {
        let grid = patches.grid;
        let n = grid.patches();
        if n == 0
            || n > MAX_PATCHES
            || !grid.h.is_multiple_of(2)
            || !grid.w.is_multiple_of(2)
            || patches.data.len() != n * PATCH_VALUES
        {
            return Err(Error(format!("{n} patches (grid {} x {}) do not fit the tower", grid.h, grid.w)));
        }
        let (m, np) = (n / 4, n.next_multiple_of(TILE));
        let mp = m.next_multiple_of(TILE);
        let g = &self.gpu;
        let wins = windows(grid);
        let taps = position_taps(grid);
        let angles = rope(grid);
        // the per-patch inputs in window order
        let patch_x = g.buffer(np * PATCH_K * 2)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        let px = unsafe { patch_x.as_mut_slice::<u16>() };
        px.fill(0);
        for (row, &p) in px.chunks_mut(PATCH_K).zip(&wins.index) {
            for (d, s) in row.iter_mut().zip(&patches.data[p as usize * PATCH_VALUES..][..PATCH_VALUES]) {
                *d = f16_bits(*s);
            }
        }
        let idx = g.buffer_from(&wins.index.iter().flat_map(|&p| taps.index[p as usize]).collect::<Vec<u32>>())?;
        let wgt = g.buffer_from(&wins.index.iter().flat_map(|&p| taps.weight[p as usize]).collect::<Vec<f32>>())?;
        let cs = g.buffer_from(
            &wins.index.iter().flat_map(|&p| angles[p as usize * 96..][..96].to_vec()).collect::<Vec<f32>>(),
        )?;
        let windex = g.buffer_from(&wins.index)?;
        // key ranges
        let (mut lo, mut hi) = (vec![0i32; np], vec![0i32; np]);
        for b in wins.bounds.windows(2) {
            lo[b[0] as usize..b[1] as usize].fill(b[0] as i32);
            hi[b[0] as usize..b[1] as usize].fill(b[1] as i32);
        }
        let mut full_hi = vec![0i32; np];
        full_hi[..n].fill(n as i32);
        let heads = || -> Result<Buffer> {
            let b = g.buffer((HEADS * np + TAIL_ROWS) * HEAD_DIM * 2)?;
            // SAFETY: a fresh buffer: no other view, never submitted to the GPU
            let all = unsafe { b.as_mut_slice::<u16>() };
            all[HEADS * np * HEAD_DIM..].fill(0);
            Ok(b)
        };
        let half = |rows: usize, cols: usize| g.buffer(rows * cols * 2);
        // the rows of the merged input the tower does not fill are read by the products (and quantized): zero
        let shuffled = half(mp, MERGE_IN)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        unsafe { shuffled.as_mut_slice::<u16>() }.fill(0);
        Ok(Run {
            n,
            np,
            m,
            win_lo: g.buffer_from(&lo)?,
            win_hi: g.buffer_from(&hi)?,
            full_lo: g.buffer_from(&vec![0i32; np])?,
            full_hi: g.buffer_from(&full_hi)?,
            prm_n: g.buffer_from(&[n as i32])?,
            prm_np: g.buffer_from(&[n as i32, np as i32])?,
            prm_m: g.buffer_from(&[m as i32])?,
            prm_merge: g.buffer_from(&[n as i32, grid.w as i32])?,
            patch_x,
            idx,
            wgt,
            cs,
            windex,
            h: g.buffer(np * WIDTH * 4)?,
            x: half(np, WIDTH)?,
            qkv: half(np, QKV_OUT)?,
            q: heads()?,
            k: heads()?,
            v: heads()?,
            attn: half(np, WIDTH)?,
            mlp: half(np, MLP)?,
            shuffled,
            a1: half(mp, ADAPTER)?,
            a2: half(mp, ADAPTER)?,
            proj: half(mp, OUT_H)?,
            out: half(mp, OUT_H)?,
            wins,
        })
    }

    /// `x_in` (`rows` rows) times the weight `w` of product
    /// `which` into `y`.
    fn product(&self, enc: &dyn Enc, which: usize, x_in: &Buffer, w: &Mat, y: &Buffer, rows: usize) -> Result<()> {
        let n = GEMMS[which].1;
        match w {
            Mat::Code(c) => {
                let dec = self.dec.as_ref().expect("coded weights come with the decode buffer");
                let cols = GEMMS[which].0;
                let which_decode = DECODES.iter().position(|&d| d == (c.key, c.blk)).expect("checked at load");
                let seg = SEGS.iter().position(|&s| s == cols / 128).expect("a coded matrix's width");
                let prm = Arg { buf: &self.segs, offset: seg * 256 };
                enc.dispatch(
                    &self.p.decode[which_decode],
                    &[a(&c.words), a(&c.scale), a(&c.signs), prm, a(dec)],
                    [128 * cols / c.blk, n, 1],
                    [128, 1, 1],
                )?;
                enc.barrier();
                enc.dispatch(&self.p.gemm[which], &[a(x_in), a(dec), a(y)], [n, rows.div_ceil(TILE), 1], [128, 1, 1])?;
                // the next decode overwrites what this product reads
                enc.barrier();
                Ok(())
            }
            Mat::F16(w) => {
                enc.dispatch(&self.p.gemm[which], &[a(x_in), a(w), a(y)], [n, rows.div_ceil(TILE), 1], [128, 1, 1])
            }
        }
    }

    /// Patch product, position embedding, ln_pre: the residual stream `h`.
    fn embed(&self, enc: &dyn Enc, r: &Run) -> Result<()> {
        self.product(enc, G_PATCH, &r.patch_x, &self.w.patch, &r.x, r.np)?;
        enc.dispatch(
            &self.p.embed,
            &[
                a(&r.x),
                a(&self.w.pos),
                a(&r.idx),
                a(&r.wgt),
                a(&self.w.ln_pre[0]),
                a(&self.w.ln_pre[1]),
                a(&r.prm_n),
                a(&r.h),
            ],
            [128, r.np, 1],
            [128, 1, 1],
        )
    }

    /// Block `i`.
    fn layer(&self, enc: &dyn Enc, r: &Run, i: usize) -> Result<()> {
        let b = &self.w.blocks[i];
        let t = [128usize, 1, 1];
        let full = i % 4 == 3 || i == DEPTH - 1;
        let residual = if i == DEPTH - 1 { &self.p.residual_scaled } else { &self.p.residual };
        enc.dispatch(
            &self.p.layernorm,
            &[a(&r.h), a(&b.ln1[0]), a(&b.ln1[1]), a(&r.prm_n), a(&r.x)],
            [128, r.np, 1],
            t,
        )?;
        self.product(enc, G_QKV, &r.x, &b.qkv.w, &r.qkv, r.np)?;
        enc.dispatch(
            &self.p.qkv_rope,
            &[a(&r.qkv), a(&b.qkv.b), a(&r.cs), a(&r.prm_np), a(&r.q), a(&r.k), a(&r.v)],
            [HEADS * 48, r.np, 1],
            [192, 1, 1],
        )?;
        let (lo, hi) = if full { (&r.full_lo, &r.full_hi) } else { (&r.win_lo, &r.win_hi) };
        enc.dispatch(
            &self.p.attention,
            &[a(&r.q), a(&r.k), a(&r.v), a(lo), a(hi), a(&r.prm_np), a(&r.attn)],
            [r.np / 64 * 192, HEADS, 1],
            [192, 1, 1],
        )?;
        self.product(enc, G_PROJ, &r.attn, &b.proj.w, &r.x, r.np)?;
        enc.dispatch(residual, &[a(&r.x), a(&b.proj.b), a(&r.prm_n), a(&r.h)], [WIDTH, r.n, 1], t)?;
        enc.dispatch(
            &self.p.layernorm,
            &[a(&r.h), a(&b.ln2[0]), a(&b.ln2[1]), a(&r.prm_n), a(&r.x)],
            [128, r.np, 1],
            t,
        )?;
        self.product(enc, G_FC1, &r.x, &b.fc1.w, &r.mlp, r.np)?;
        enc.dispatch(&self.p.gelu_mlp, &[a(&b.fc1.b), a(&r.prm_n), a(&r.mlp)], [MLP, r.n, 1], t)?;
        self.product(enc, G_FC2, &r.mlp, &b.fc2.w, &r.x, r.np)?;
        enc.dispatch(residual, &[a(&r.x), a(&b.fc2.b), a(&r.prm_n), a(&r.h)], [WIDTH, r.n, 1], t)
    }

    /// ln_post with the merge, the adapter, the projection and the RMSNorm: the rows.
    fn tail(&self, enc: &dyn Enc, r: &Run) -> Result<()> {
        let t = [128usize, 1, 1];
        enc.dispatch(
            &self.p.merge_norm,
            &[a(&r.h), a(&self.w.ln_post[0]), a(&self.w.ln_post[1]), a(&r.windex), a(&r.prm_merge), a(&r.shuffled)],
            [128, r.np, 1],
            t,
        )?;
        self.product(enc, G_ADAPTER1, &r.shuffled, &self.w.adapter1, &r.a1, r.m)?;
        enc.dispatch(&self.p.gelu_adapter, &[a(&r.prm_m), a(&r.a1)], [ADAPTER, r.m, 1], t)?;
        self.product(enc, G_ADAPTER2, &r.a1, &self.w.adapter2, &r.a2, r.m)?;
        enc.dispatch(&self.p.gelu_adapter, &[a(&r.prm_m), a(&r.a2)], [ADAPTER, r.m, 1], t)?;
        self.product(enc, G_OUT, &r.a2, &self.w.out, &r.proj, r.m)?;
        enc.dispatch(&self.p.rms_norm, &[a(&r.proj), a(&r.prm_m), a(&r.out)], [128, r.m.next_multiple_of(TILE), 1], t)
    }
}

#[cfg(test)]
mod tests;
