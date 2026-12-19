//! The recognizer's language model (ERNIE-4.5 style, 18 layers) on Metal: prefill of one sequence and greedy decode
//! of a batch of sequences, each with its own slot of the KV cache.
//!
//! Weights are FP16 (read as BF16 from the original file), the residual stream is float. A decode step of B sequences
//! is one pass over B rows on the same products as prefill (dense_matmul_prefill_nax: 64 rows cost no more than 1, the
//! step is bound by reading the weights), so batching regions is nearly free.
use std::path::Path;

use micrinf_engine_common::ocr::{rope_angles, LM_H, LM_HD, LM_INTER, LM_KV_HEADS, LM_LAYERS, LM_PAIRS, LM_VOCAB};

use super::hf::Hf;
use super::lm_q8::{self, Q8};
use crate::device::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Result};
use crate::specs::{
    ocr::{
        OCR_ATTENTION_DECODE, OCR_ATTENTION_MERGE, OCR_ATTENTION_PREFILL, OCR_DEQUANT_INT8, OCR_HEAD_ARGMAX,
        OCR_MATMUL_INT8_PREFILL_NAX, OCR_MATMUL_ROWS, OCR_MATMUL_ROWS_INT8, OCR_QKV_ROPE_CACHE, OCR_RESIDUAL_ADD,
        OCR_RMS_NORM, OCR_SWIGLU,
    },
    prefill::{build, Enc, DENSE_MATMUL_PREFILL_NAX},
};

const QKV_N: usize = (16 + 2 * LM_KV_HEADS) * LM_HD;
const Q_N: usize = 16 * LM_HD;
const TILE: usize = 64;
/// Decode steps of up to this many rows use `ocr_matmul_rows`, larger ones the matrix tiles.
pub const ROWS: usize = 16;
/// Row counts the few-rows products are built for; a step uses the smallest that holds its rows (the sums of a row do
/// not depend on it, so the answers do not either).
const ROW_SIZES: [usize; 4] = [1, 2, 4, ROWS];
/// Parts the keys of a decode row's attention are split in (threadgroups per row and head).
const SPLITS: usize = 8;
/// Positions of a cache page (the kernels' `>> 7`).
pub const PAGE: usize = 128;

/// A linear's weights: FP16 `[N][K]`, or 8-bit affine groups of 128 (`ocr_matmul_rows_int8`, `Hf::int8_matrix`).
enum Mat {
    F16(Buffer),
    Q8 {
        q: Buffer,
        s: Buffer,
        b: Buffer,
    },
    /// rotated int8 [N][K] with one f32 scale per row (`--lm-int8x8`, `Hf::q8_matrix`)
    R8 {
        q: Buffer,
        s: Buffer,
    },
}

/// How the language model's linears are stored and multiplied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LmWeights {
    /// FP16
    Fp16,
    /// 8-bit affine groups of 128; products in FP16
    Int8,
    /// rotated int8 with a scale per output channel, the input rows rotated and quantized per row: int8 x int8 products
    Int8x8,
}

/// The products' K, in the order qkv, o, gu, down, head (the index of their pipelines and FP16 copies).
/// the tile of the 8-bit prefill product (rows and simdgroups)
const NAX_BM: usize = 64;
const NAX_WM: usize = 4;
/// the tile of the 8-bit product of a decode step of 5 to 16 rows
const WIDE_BM: usize = 32;
const WIDE_WM: usize = 2;
pub(super) const KS: [usize; 5] = [LM_H, Q_N, LM_H, LM_INTER, LM_H];
/// the products' N (outputs), in the same order
pub(super) const DIMS: [usize; 5] = [QKV_N, LM_H, 2 * LM_INTER, LM_H, LM_VOCAB];

struct Layer {
    ln1: Buffer,
    qkv: Mat,
    o: Mat,
    ln2: Buffer,
    gu: Mat,
    down: Mat,
}

struct Pipes {
    qkv: Pipeline,
    o: Pipeline,
    gu: Pipeline,
    down: Pipeline,
    head: Pipeline,
    /// the same products for a decode step of at most `ROWS` rows, one set per size in [`ROW_SIZES`] (a kernel that
    /// computes 16 rows costs 16 rows of arithmetic also for the one row a table's decode step usually has)
    rows_qkv: [Pipeline; ROW_SIZES.len()],
    rows_o: [Pipeline; ROW_SIZES.len()],
    rows_gu: [Pipeline; ROW_SIZES.len()],
    rows_down: [Pipeline; ROW_SIZES.len()],
    rows_head: [Pipeline; ROW_SIZES.len()],
    /// 8-bit weights: few-rows products by kind and size (`kind * ROW_SIZES.len() + size`), and the FP16 copies for a prefill
    q_rows: Vec<Pipeline>,
    dequant: Vec<Pipeline>,
    /// 8-bit weights, prefill: the staged NAX product that dequantizes in its weight-tile load, by kind
    q_nax: Vec<Pipeline>,
    /// 8-bit weights, a decode step of 5 to 16 rows: the same product with 32-row tiles of 2 simdgroups, by kind
    q_nax32: Vec<Pipeline>,
    rms: Pipeline,
    rope: Pipeline,
    attn_prefill: Pipeline,
    attn_decode: Pipeline,
    attn_merge: Pipeline,
    residual: Pipeline,
    swiglu: Pipeline,
    argmax: Pipeline,
}

/// One row of a decode step: which slot, the token, where its key goes in the slot's cache and its rotary position.
#[derive(Clone, Copy, Debug)]
pub struct DecodeRow {
    pub seq: usize,
    pub token: u32,
    pub cache_pos: usize,
    pub rope_pos: i32,
}

/// Run state buffers of one pass (rows up to `max_rows`).
struct Scratch {
    h: Buffer,
    x: Buffer,
    qkv: Buffer,
    q: Buffer,
    attn: Buffer,
    y: Buffer,
    gu: Buffer,
    act: Buffer,
    cs: Buffer,
    rowinfo: Buffer,
    logits: Buffer,
    tok: Buffer,
    /// the parts of the decode attention: values [rows][16][SPLITS][128] and maximum and sum [rows][16][SPLITS][2]
    part_o: Buffer,
    part_ml: Buffer,
    /// 8-bit weights: the FP16 copy of one product's matrix, made for each prefill product (by kind)
    deq: Vec<Buffer>,
}

pub struct Lm {
    gpu: Gpu,
    layers: Vec<Layer>,
    embed: Buffer,
    norm: Buffer,
    head: Mat,
    p: Pipes,
    kc: Vec<Buffer>,
    vc: Vec<Buffer>,
    s: Scratch,
    /// page of each 128 positions of each slot, [seqs][maxpages] (the kernels' `ptab`)
    ptab: Buffer,
    /// pages not in use, and the pages each slot holds in order
    free: Vec<i32>,
    held: Vec<Vec<i32>>,
    /// GPU seconds of the last pass
    gpu_seconds: std::cell::Cell<f64>,
    /// 8-bit weights: a prefill dequantizes in the product's tile load (on), or makes an FP16 copy first (off; to measure)
    direct: std::cell::Cell<bool>,
    /// 8-bit weights: a decode step of 5 to 16 rows uses the 32-row NAX tile (on), or `ocr_matmul_rows_int8` up to 16 rows (off)
    wide: std::cell::Cell<bool>,
    /// `--lm-int8x8`: the products' pipelines and quantized rows
    q8: Option<Q8>,
    /// the tests keep the input of every product (layer * 4 + kind, the head last): copy pipelines and one buffer each
    capture: Option<(Vec<Pipeline>, Vec<Buffer>)>,
    seqs: usize,
    maxlen: usize,
    max_rows: usize,
}

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

impl Lm {
    /// Loads the model of `dir` (`model.safetensors`) with `seqs` cache slots of up to `maxlen` positions that share
    /// `pages` pages of [`PAGE`] positions (a slot holds pages as its text grows and gives them back with
    /// [`Lm::release`]; one page of all layers is 2.3 MB); a prefill takes up to `max_rows` rows.
    pub fn open(gpu: &Gpu, dir: &Path, seqs: usize, maxlen: usize, max_rows: usize, pages: usize) -> Result<Lm> {
        Lm::open_with(gpu, dir, seqs, maxlen, max_rows, pages, false)
    }

    /// As [`Lm::open`]; `int8`: the linears (not the embedding, the norms or the tower) are quantized at load from the
    /// original BF16 to 8-bit affine groups of 128 (round to nearest) and read as such by decode steps; a prefill makes
    /// an FP16 copy of each matrix before its product. The weight cache keeps them in `lm-int8`.
    pub fn open_with(
        gpu: &Gpu,
        dir: &Path,
        seqs: usize,
        maxlen: usize,
        max_rows: usize,
        pages: usize,
        int8: bool,
    ) -> Result<Lm> {
        Lm::open_mode(gpu, dir, seqs, maxlen, max_rows, pages, if int8 { LmWeights::Int8 } else { LmWeights::Fp16 })
    }

    /// As [`Lm::open_with`] with the choice of [`LmWeights`]; `Int8x8` keeps its weights in the cache part `lm-q8x8`.
    pub fn open_mode(
        gpu: &Gpu,
        dir: &Path,
        seqs: usize,
        maxlen: usize,
        max_rows: usize,
        pages: usize,
        mode: LmWeights,
    ) -> Result<Lm> {
        let (int8, q8x8) = (mode == LmWeights::Int8, mode == LmWeights::Int8x8);
        let tag = ["lm", "lm-int8", "lm-q8x8"][mode as usize];
        let hf = Hf::open_cached(gpu, &dir.join("model.safetensors"), tag)?;
        // a linear of `rows` x `cols` made of the tensors `names` (their rows one after the other)
        let mat = |key: &str, names: &[(String, usize)], cols: usize| -> Result<Mat> {
            let rows: usize = names.iter().map(|n| n.1).sum();
            let all = || -> Result<Vec<f32>> {
                let mut all = Vec::with_capacity(rows * cols);
                for (n, r) in names {
                    all.extend(hf.f32s(n, &[*r, cols])?);
                }
                Ok(all)
            };
            if q8x8 {
                let [q, s] = hf.q8_matrix(key, rows, cols, all)?;
                Ok(Mat::R8 { q, s })
            } else if int8 {
                let [q, s, b] = hf.int8_matrix(key, rows, cols, all)?;
                Ok(Mat::Q8 { q, s, b })
            } else {
                hf.cached(key, || hf.half_matrix(&all()?, rows, cols, rows, cols)).map(Mat::F16)
            }
        };
        let mut layers = Vec::with_capacity(LM_LAYERS);
        for i in 0..LM_LAYERS {
            let p = |s: &str| format!("model.layers.{i}.{s}");
            layers.push(Layer {
                ln1: hf.vector(&p("input_layernorm.weight"), LM_H, LM_H)?,
                qkv: mat(
                    &p("self_attn.qkv_proj.weight"),
                    &[
                        (p("self_attn.q_proj.weight"), Q_N),
                        (p("self_attn.k_proj.weight"), 256),
                        (p("self_attn.v_proj.weight"), 256),
                    ],
                    LM_H,
                )?,
                o: mat(&p("self_attn.o_proj.weight"), &[(p("self_attn.o_proj.weight"), LM_H)], Q_N)?,
                ln2: hf.vector(&p("post_attention_layernorm.weight"), LM_H, LM_H)?,
                gu: mat(
                    &format!("{} {}", p("mlp.gate_proj.weight"), p("mlp.up_proj.weight")),
                    &[(p("mlp.gate_proj.weight"), LM_INTER), (p("mlp.up_proj.weight"), LM_INTER)],
                    LM_H,
                )?,
                down: mat(&p("mlp.down_proj.weight"), &[(p("mlp.down_proj.weight"), LM_H)], LM_INTER)?,
            });
        }
        let embed = hf.matrix("model.embed_tokens.weight", LM_VOCAB, LM_H, LM_VOCAB, LM_H)?;
        let norm = hf.vector("model.norm.weight", LM_H, LM_H)?;
        let head = mat("lm_head.weight", &[("lm_head.weight".to_string(), LM_VOCAB)], LM_H)?;
        hf.loaded();

        let g = |k, n| DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]);
        let r = |k, n, rows: usize| OCR_MATMUL_ROWS.instance(&[k as i64, n as i64, rows as i64]);
        let insts = [g(LM_H, QKV_N), g(Q_N, LM_H), g(LM_H, 2 * LM_INTER), g(LM_INTER, LM_H), g(LM_H, LM_VOCAB)];
        let mut insts: Vec<_> = insts.into();
        // each few-rows product in every size: the pipelines are taken in this order below
        for (k, n) in [(LM_H, QKV_N), (Q_N, LM_H), (LM_H, 2 * LM_INTER), (LM_INTER, LM_H), (LM_H, LM_VOCAB)] {
            insts.extend(ROW_SIZES.map(|rows| r(k, n, rows)));
        }
        insts.extend([
            OCR_RMS_NORM.instance(&[]),
            OCR_QKV_ROPE_CACHE.instance(&[]),
            OCR_ATTENTION_PREFILL.instance(&[]),
            OCR_ATTENTION_DECODE.instance(&[SPLITS as i64]),
            OCR_ATTENTION_MERGE.instance(&[SPLITS as i64]),
            OCR_RESIDUAL_ADD.instance(&[]),
            OCR_SWIGLU.instance(&[]),
            OCR_HEAD_ARGMAX.instance(&[]),
        ]);
        let dims = DIMS;
        if int8 {
            for (k, n) in KS.into_iter().zip(dims) {
                insts.extend(ROW_SIZES.map(|rows| OCR_MATMUL_ROWS_INT8.instance(&[k as i64, n as i64, rows as i64])));
            }
            insts.extend(KS.into_iter().zip(dims).map(|(k, n)| OCR_DEQUANT_INT8.instance(&[k as i64, n as i64])));
            insts.extend(KS.into_iter().zip(dims).map(|(k, n)| {
                OCR_MATMUL_INT8_PREFILL_NAX.instance(&[k as i64, n as i64, NAX_BM as i64, NAX_WM as i64])
            }));
            insts.extend(KS.into_iter().zip(dims).map(|(k, n)| {
                OCR_MATMUL_INT8_PREFILL_NAX.instance(&[k as i64, n as i64, WIDE_BM as i64, WIDE_WM as i64])
            }));
        }
        if q8x8 {
            insts.extend(Q8::instances());
        }
        let mut it = build(gpu, &insts)?.into_iter();
        let mut next = || it.next().expect("one pipeline per instance");
        let p = Pipes {
            qkv: next(),
            o: next(),
            gu: next(),
            down: next(),
            head: next(),
            rows_qkv: [next(), next(), next(), next()],
            rows_o: [next(), next(), next(), next()],
            rows_gu: [next(), next(), next(), next()],
            rows_down: [next(), next(), next(), next()],
            rows_head: [next(), next(), next(), next()],
            rms: next(),
            rope: next(),
            attn_prefill: next(),
            attn_decode: next(),
            attn_merge: next(),
            residual: next(),
            swiglu: next(),
            argmax: next(),
            q_rows: Vec::new(),
            dequant: Vec::new(),
            q_nax: Vec::new(),
            q_nax32: Vec::new(),
        };
        let mut p = p;
        if int8 {
            p.q_rows = (0..KS.len() * ROW_SIZES.len()).map(|_| next()).collect();
            p.dequant = (0..KS.len()).map(|_| next()).collect();
            p.q_nax = (0..KS.len()).map(|_| next()).collect();
            p.q_nax32 = (0..KS.len()).map(|_| next()).collect();
        }
        let np = max_rows.next_multiple_of(TILE);
        let q8 = if q8x8 { Some(Q8::new(gpu, &mut it, np)?) } else { None };
        let half = |rows: usize, cols: usize| gpu.buffer(rows * cols * 2);
        let zeroed = |b: Buffer| {
            // SAFETY: a fresh buffer: no other view, never submitted to the GPU
            unsafe { b.as_mut_slice::<u8>() }.fill(0);
            b
        };
        let cache = || -> Result<Vec<Buffer>> {
            (0..LM_LAYERS).map(|_| Ok(zeroed(gpu.buffer(pages * LM_KV_HEADS * PAGE * LM_HD * 2)?))).collect()
        };
        let s = Scratch {
            h: gpu.buffer(np * LM_H * 4)?,
            x: half(np, LM_H)?,
            qkv: half(np, QKV_N)?,
            q: half(np, Q_N)?,
            attn: half(np, Q_N)?,
            y: half(np, LM_H)?,
            gu: half(np, 2 * LM_INTER)?,
            act: half(np, LM_INTER)?,
            cs: gpu.buffer(np * 2 * LM_PAIRS * 4)?,
            rowinfo: gpu.buffer(np * 2 * 4)?,
            logits: half(TILE, LM_VOCAB)?,
            tok: gpu.buffer(TILE * 2 * 4)?,
            part_o: gpu.buffer(TILE * 16 * SPLITS * 128 * 4)?,
            part_ml: gpu.buffer(TILE * 16 * SPLITS * 2 * 4)?,
            deq: if int8 {
                KS.iter().zip(dims).map(|(&k, n)| gpu.buffer(k * n * 2)).collect::<Result<_>>()?
            } else {
                Vec::new()
            },
        };
        let ptab = zeroed(gpu.buffer(seqs * maxlen.div_ceil(PAGE) * 4)?);
        Ok(Lm {
            gpu: gpu.share(),
            layers,
            embed,
            norm,
            head,
            p,
            kc: cache()?,
            vc: cache()?,
            s,
            ptab,
            free: (0..pages as i32).rev().collect(),
            held: vec![Vec::new(); seqs],
            gpu_seconds: std::cell::Cell::new(0.0),
            direct: std::cell::Cell::new(true),
            wide: std::cell::Cell::new(true),
            q8,
            capture: None,
            seqs,
            maxlen,
            max_rows,
        })
    }

    /// The embedding of token `id` as floats.
    pub fn embedding(&self, id: u32) -> Vec<f32> {
        // SAFETY: the table is written once at load; no GPU pass writes it
        let t = unsafe { self.embed.as_slice::<u16>() };
        t[id as usize * LM_H..][..LM_H].iter().map(|&b| crate::weights::npy::f16_to_f32(b)).collect()
    }

    /// Runs the prompt `embeds` (rows x 1024 floats; text rows from [`Lm::embedding`], image rows from the tower) with
    /// the 3-D positions `pos` through the model into slot `seq` and returns the first generated token and its
    /// logit. The logits of the last row stay readable with [`Lm::last_logits`].
    pub fn prefill(&mut self, seq: usize, embeds: &[f32], pos: &[[i32; 3]]) -> Result<(u32, f32)> {
        let n = pos.len();
        if seq >= self.seqs || n == 0 || n > self.max_rows || embeds.len() != n * LM_H || n > self.maxlen {
            return Err(Error(format!("prefill: {n} rows into slot {seq} do not fit")));
        }
        let mut cs = Vec::with_capacity(n * 2 * LM_PAIRS);
        for p in pos {
            let ang = rope_angles(*p);
            cs.extend(ang.iter().map(|x| x.cos()));
            cs.extend(ang.iter().map(|x| x.sin()));
        }
        self.release(seq);
        self.reserve(seq, n)?;
        let info: Vec<i32> = (0..n).flat_map(|r| [seq as i32, r as i32]).collect();
        self.write(&self.s.h, embeds);
        self.write(&self.s.cs, &cs);
        self.write(&self.s.rowinfo, &info);
        self.pass(n, 1, n - 1, false)?;
        Ok(self.token(0))
    }

    /// Pages nobody holds.
    pub fn free_pages(&self) -> usize {
        self.free.len()
    }

    /// The GPU time of the last pass in milliseconds (what the device ran, not the CPU's encoding and waiting).
    pub fn last_gpu_ms(&self) -> f64 {
        self.gpu_seconds.get() * 1e3
    }

    /// 8-bit weights: whether a prefill dequantizes inside the product (the default) or through an FP16 copy.
    pub fn set_int8_direct(&self, on: bool) {
        self.direct.set(on);
    }

    /// 8-bit weights: whether a decode step of 5 to 16 rows uses the NAX product (the default) or the few-rows kernel.
    pub fn set_int8_wide(&self, on: bool) {
        self.wide.set(on);
    }

    /// For the tests: whether the next passes keep the input rows of every product ([`Lm::captured`]).
    pub fn set_capture(&mut self, on: bool) -> Result<()> {
        self.capture = if on {
            let insts = lm_q8::copy_instances();
            let pipes = build(&self.gpu, &insts)?;
            let rows = self.max_rows.next_multiple_of(TILE);
            let kinds = |slot: usize| if slot == LM_LAYERS * 4 { 4 } else { slot % 4 };
            let bufs = (0..=LM_LAYERS * 4).map(|i| self.gpu.buffer(rows * KS[kinds(i)] * 2)).collect::<Result<_>>()?;
            Some((pipes, bufs))
        } else {
            None
        };
        Ok(())
    }

    /// The input rows (`rows` of them) of product `kind` (0 qkv, 1 o, 2 gate+up, 3 down, 4 head) of `layer` in the last
    /// pass, as floats; needs [`Lm::set_capture`].
    pub fn captured(&self, layer: usize, kind: usize, rows: usize) -> Vec<f32> {
        let slot = if kind == 4 { LM_LAYERS * 4 } else { layer * 4 + kind };
        let bufs = &self.capture.as_ref().expect("set_capture(true) before the pass").1;
        // SAFETY: no pass is running (every pass waits for the GPU)
        let v = unsafe { bufs[slot].as_slice::<u16>() };
        v[..rows * KS[kind]].iter().map(|&b| crate::weights::npy::f16_to_f32(b)).collect()
    }

    /// For the tests: the product `kind` (0 qkv, 1 o, 2 gate+up, 3 down; 4 head) of `layer` on the rows `x` (floats, a
    /// multiple of K of them, at most 64 rows for the head) with this model's weights, as the model computes it.
    pub fn check_product(&self, layer: usize, kind: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (k, n) = (KS[kind], DIMS[kind]);
        let rows = x.len() / k;
        let np = rows.next_multiple_of(TILE);
        if !x.len().is_multiple_of(k)
            || rows == 0
            || np > self.max_rows.next_multiple_of(TILE)
            || kind == 4 && np > TILE
        {
            return Err(Error(format!("check_product: {} values for K {k}", x.len())));
        }
        let (src, y) = match kind {
            0 => (&self.s.x, &self.s.qkv),
            1 => (&self.s.attn, &self.s.y),
            2 => (&self.s.x, &self.s.gu),
            3 => (&self.s.act, &self.s.y),
            _ => (&self.s.x, &self.s.logits),
        };
        let mut halves = vec![0u16; np * k];
        for (d, v) in halves.iter_mut().zip(x) {
            *d = crate::vision::f16_bits(*v);
        }
        self.write(src, &halves);
        let l = &self.layers[layer];
        let w = [&l.qkv, &l.o, &l.gu, &l.down, &self.head][kind];
        self.gpu.run(|enc| match w {
            Mat::F16(w) => {
                let p = [&self.p.qkv, &self.p.o, &self.p.gu, &self.p.down, &self.p.head][kind];
                enc.dispatch(p, &[a(src), a(w), a(y)], [n, np / TILE, 1], [128, 1, 1])
            }
            Mat::R8 { q, s } => {
                self.q8.as_ref().expect("int8x8 pipelines").product(enc, kind, src, (q, s), y, rows, np)
            }
            Mat::Q8 { .. } => Err(Error("check_product: not for the 8-bit affine weights".into())),
        })?;
        // SAFETY: the pass has finished
        let out = unsafe { y.as_slice::<u16>() };
        Ok(out[..rows * n].iter().map(|&b| crate::weights::npy::f16_to_f32(b)).collect())
    }

    /// Pages the pool has in all.
    pub fn total_pages(&self) -> usize {
        self.kc[0].len() / (LM_KV_HEADS * PAGE * LM_HD * 2)
    }

    /// Pages slot `seq` holds.
    pub fn held_pages(&self, seq: usize) -> usize {
        self.held[seq].len()
    }

    /// Gives the pages of slot `seq` back.
    pub fn release(&mut self, seq: usize) {
        self.free.extend(self.held[seq].drain(..).rev());
    }

    /// Makes slot `seq` hold the pages of positions `0..len`; an error when the pool has none left.
    fn reserve(&mut self, seq: usize, len: usize) -> Result<()> {
        let need = len.div_ceil(PAGE);
        let have = self.held[seq].len();
        if need > have {
            if self.free.len() < need - have {
                return Err(Error(format!("cache: no free page for slot {seq} at position {len}")));
            }
            // SAFETY: the table is read by passes only while they run, and every pass is waited for
            let tab = unsafe { self.ptab.as_mut_slice::<i32>() };
            let width = self.maxlen.div_ceil(PAGE);
            for i in have..need {
                let page = self.free.pop().unwrap();
                self.held[seq].push(page);
                tab[seq * width + i] = page;
            }
        }
        Ok(())
    }

    /// The longest sequence the cache holds.
    pub fn maxlen(&self) -> usize {
        self.maxlen
    }

    /// One decode step of `rows` (at most 64, different slots): the next token of each.
    pub fn decode(&mut self, rows: &[DecodeRow]) -> Result<Vec<(u32, f32)>> {
        let n = rows.len();
        if n == 0 || n > TILE {
            return Err(Error(format!("decode: {n} rows")));
        }
        for r in rows {
            if r.seq < self.seqs && r.cache_pos < self.maxlen {
                self.reserve(r.seq, r.cache_pos + 1)?;
            }
        }
        let mut embeds = Vec::with_capacity(n * LM_H);
        let (mut cs, mut info) = (Vec::with_capacity(n * 2 * LM_PAIRS), Vec::with_capacity(2 * n));
        for r in rows {
            if r.seq >= self.seqs || r.cache_pos >= self.maxlen {
                return Err(Error(format!("decode: slot {} position {} do not fit", r.seq, r.cache_pos)));
            }
            embeds.extend(self.embedding(r.token));
            let ang = rope_angles([r.rope_pos; 3]);
            cs.extend(ang.iter().map(|x| x.cos()));
            cs.extend(ang.iter().map(|x| x.sin()));
            info.extend([r.seq as i32, r.cache_pos as i32]);
        }
        self.write(&self.s.h, &embeds);
        self.write(&self.s.cs, &cs);
        self.write(&self.s.rowinfo, &info);
        self.pass(n, n, 0, true)?;
        Ok((0..n).map(|r| self.token(r)).collect())
    }

    /// The logits of the last pass's first output row (row `n - 1` of a prefill).
    pub fn last_logits(&self) -> Vec<f32> {
        // SAFETY: no pass is running (every pass waits for the GPU)
        let l = unsafe { self.s.logits.as_slice::<u16>() };
        l[..LM_VOCAB].iter().map(|&b| crate::weights::npy::f16_to_f32(b)).collect()
    }

    fn token(&self, r: usize) -> (u32, f32) {
        // SAFETY: no pass is running (every pass waits for the GPU)
        let t = unsafe { self.s.tok.as_slice::<u32>() };
        (t[2 * r], f32::from_bits(t[2 * r + 1]))
    }

    fn write<T: micrinf_engine_common::Pod>(&self, b: &Buffer, v: &[T]) {
        // SAFETY: no pass is running (every pass waits for the GPU), so nothing else views the buffer
        let dst = unsafe { b.as_mut_slice::<T>() };
        dst[..v.len()].copy_from_slice(v);
    }

    /// The layers over `n` rows of `h` (cs and rowinfo written), then the head on `out` rows from row `first`.
    fn pass(&self, n: usize, out: usize, first: usize, decode: bool) -> Result<()> {
        let np = n.next_multiple_of(TILE);
        let s = &self.s;
        let prm = |v: &[i32]| self.gpu.buffer_from(v);
        let prm_n = prm(&[n as i32, 0])?;
        let prm_rope = prm(&[n as i32, self.maxlen.div_ceil(PAGE) as i32])?;
        let prm_res = prm(&[n as i32])?;
        let prm_fin = prm(&[out as i32, first as i32])?;
        let prm_out = prm(&[out as i32])?;
        let t = [128usize, 1, 1];
        let prm_np = prm(&[np as i32])?;
        let prm_orows = prm(&[out.next_multiple_of(TILE) as i32])?;
        // few rows (a decode step): the weights are read by `ocr_matmul_rows`, else by the matrix tiles
        let few = decode && n <= ROWS;
        let size = ROW_SIZES.iter().position(|&r| r >= n).unwrap_or(ROW_SIZES.len() - 1);
        let gemm = |enc: &dyn Enc,
                    pipes: (&Pipeline, &[Pipeline; ROW_SIZES.len()]),
                    kind: usize,
                    x: &Buffer,
                    w: &Mat,
                    y: &Buffer,
                    rows: usize,
                    cols: usize,
                    slot: usize| {
            if let Some((copy, bufs)) = &self.capture {
                let (m, prm) = if kind == 4 { (out, &prm_out) } else { (n, &prm_res) };
                lm_q8::copy_rows(
                    enc,
                    &copy[lm_q8::copy_index(kind)],
                    kind,
                    x,
                    &bufs[slot],
                    prm,
                    m.next_multiple_of(TILE),
                )?;
            }
            let dense = |enc: &dyn Enc, w: &Buffer| {
                if few {
                    enc.dispatch(&pipes.1[size], &[a(x), a(w), a(y)], [cols / 16 * 128, 1, 1], t)
                } else {
                    enc.dispatch(pipes.0, &[a(x), a(w), a(y)], [cols, rows.div_ceil(TILE), 1], t)
                }
            };
            match w {
                Mat::F16(w) => dense(enc, w),
                Mat::R8 { q, s: sc } => {
                    let m = if kind == 4 { out } else { n };
                    self.q8.as_ref().expect("int8x8 pipelines").product(enc, kind, x, (q, sc), y, m, rows)
                }
                Mat::Q8 { q, s: sc, b } if decode && (5..=ROWS).contains(&n) && self.wide.get() => enc.dispatch(
                    &self.p.q_nax32[kind],
                    &[a(x), a(q), a(sc), a(b), a(if rows == np { &prm_res } else { &prm_fin }), a(y)],
                    [cols / 64 * WIDE_WM * 32, 1, 1],
                    [WIDE_WM * 32, 1, 1],
                ),
                Mat::Q8 { q, s: sc, b } if few => enc.dispatch(
                    &self.p.q_rows[kind * ROW_SIZES.len() + size],
                    &[a(x), a(q), a(sc), a(b), a(y)],
                    [cols / 16 * 128, 1, 1],
                    t,
                ),
                Mat::Q8 { q, s: sc, b } if self.direct.get() => {
                    let prm = if rows == np { &prm_np } else { &prm_orows };
                    enc.dispatch(
                        &self.p.q_nax[kind],
                        &[a(x), a(q), a(sc), a(b), a(prm), a(y)],
                        [cols / 64 * NAX_WM * 32, rows.div_ceil(NAX_BM), 1],
                        [NAX_WM * 32, 1, 1],
                    )
                }
                Mat::Q8 { q, s: sc, b } => {
                    enc.dispatch(
                        &self.p.dequant[kind],
                        &[a(q), a(sc), a(b), a(&s.deq[kind])],
                        [KS[kind] / 8, cols, 1],
                        t,
                    )?;
                    dense(enc, &s.deq[kind])
                }
            }
        };
        let time = self.gpu.run(|enc| {
            for (l, w) in self.layers.iter().enumerate() {
                enc.dispatch(&self.p.rms, &[a(&s.h), a(&w.ln1), a(&prm_n), a(&s.x)], [128, np, 1], t)?;
                gemm(enc, (&self.p.qkv, &self.p.rows_qkv), 0, &s.x, &w.qkv, &s.qkv, np, QKV_N, l * 4)?;
                enc.dispatch(
                    &self.p.rope,
                    &[
                        a(&s.qkv),
                        a(&s.cs),
                        a(&s.rowinfo),
                        a(&self.ptab),
                        a(&prm_rope),
                        a(&s.q),
                        a(&self.kc[l]),
                        a(&self.vc[l]),
                    ],
                    [64 * 20, np, 1],
                    [64, 1, 1],
                )?;
                if decode {
                    enc.dispatch(
                        &self.p.attn_decode,
                        &[
                            a(&s.q),
                            a(&self.kc[l]),
                            a(&self.vc[l]),
                            a(&s.rowinfo),
                            a(&self.ptab),
                            a(&prm_rope),
                            a(&s.part_o),
                            a(&s.part_ml),
                        ],
                        [128, 16, np * SPLITS],
                        t,
                    )?;
                    enc.dispatch(
                        &self.p.attn_merge,
                        &[a(&s.part_o), a(&s.part_ml), a(&prm_res), a(&s.attn)],
                        [128, 16, np],
                        t,
                    )?;
                } else {
                    enc.dispatch(
                        &self.p.attn_prefill,
                        &[
                            a(&s.q),
                            a(&self.kc[l]),
                            a(&self.vc[l]),
                            a(&s.rowinfo),
                            a(&self.ptab),
                            a(&prm_rope),
                            a(&s.attn),
                        ],
                        [n.div_ceil(32) * 128, 16, 1],
                        t,
                    )?;
                }
                gemm(enc, (&self.p.o, &self.p.rows_o), 1, &s.attn, &w.o, &s.y, np, LM_H, l * 4 + 1)?;
                enc.dispatch(&self.p.residual, &[a(&s.y), a(&prm_res), a(&s.h)], [LM_H, n, 1], t)?;
                enc.dispatch(&self.p.rms, &[a(&s.h), a(&w.ln2), a(&prm_n), a(&s.x)], [128, np, 1], t)?;
                gemm(enc, (&self.p.gu, &self.p.rows_gu), 2, &s.x, &w.gu, &s.gu, np, 2 * LM_INTER, l * 4 + 2)?;
                enc.dispatch(&self.p.swiglu, &[a(&s.gu), a(&prm_res), a(&s.act)], [LM_INTER, np, 1], t)?;
                gemm(enc, (&self.p.down, &self.p.rows_down), 3, &s.act, &w.down, &s.y, np, LM_H, l * 4 + 3)?;
                enc.dispatch(&self.p.residual, &[a(&s.y), a(&prm_res), a(&s.h)], [LM_H, n, 1], t)?;
            }
            let orows = out.next_multiple_of(TILE);
            enc.dispatch(&self.p.rms, &[a(&s.h), a(&self.norm), a(&prm_fin), a(&s.x)], [128, orows, 1], t)?;
            gemm(
                enc,
                (&self.p.head, &self.p.rows_head),
                4,
                &s.x,
                &self.head,
                &s.logits,
                orows,
                LM_VOCAB,
                LM_LAYERS * 4,
            )?;
            enc.dispatch(&self.p.argmax, &[a(&s.logits), a(&prm_out), a(&s.tok)], [1024, out, 1], [1024, 1, 1])?;
            Ok(())
        })?;
        self.gpu_seconds.set(time.seconds);
        Ok(())
    }
}
