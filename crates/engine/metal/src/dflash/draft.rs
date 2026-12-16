//! The draft model on the GPU: INT8 matrices (BF16 norms / conv kernels), the per-sequence context ring (K / V of the committed positions inside
//! the sliding window), the context append and the block forward (kernels/dflash.metal), the target lm_head's
//! candidates of the drafted positions and the selector walk (select.rs).
use std::path::Path;

use super::checkpoint::{Checkpoint, Dt};
use super::config::DraftConfig;
use super::select::{top_k, Candidates, Codebooks};
use super::{H, HD, NF, NH, NKV, RANK, TOPK};
use crate::engine::{c8_chunk, c8_chunks, c8_mvn_args, c8_nax_fits, t_c8can, t_c8rot, t_c8rows_m};
use crate::gpu::{Arg, Buffer, Encoder, Error, Gpu, Result};
use crate::mlx_kernel::Dtype;
use crate::mtp::head::C8Kernels;
use crate::mtp::specs::{self as ms, i, t, Instance, Kernels};
use crate::mtp::{Embeddings, LmHead};

/// Width of a target feature row: the five captured layers' mixed outputs, concatenated (fp16).
pub const FEAT: usize = NF * H;
/// lm_head stage-1 block / candidates per block (as the engine's two-stage head).
const LM_BLOCK: usize = 2048;
const LM_TOPK: usize = 64;

/// An INT8 matrix in the arena (MLX affine 8-bit, groups of 128 along K; see [`quantize_q8`]): byte offsets of its
/// weights (u8 [n][k]), scales and biases (float [n][k / 128]).
#[derive(Clone, Copy, Debug)]
struct QMat {
    w: usize,
    s: usize,
    b: usize,
    n: usize,
    k: usize,
}

impl QMat {
    /// Rows r0 .. r0 + n of the matrix.
    fn rows(&self, r0: usize, n: usize) -> QMat {
        let g = 4 * (self.k / 128);
        QMat { w: self.w + r0 * self.k, s: self.s + r0 * g, b: self.b + r0 * g, n, k: self.k }
    }
}

/// One layer's weights in the arena: INT8 matrices, BF16 norms / conv base kernels (byte offsets).
#[derive(Clone, Copy, Debug)]
struct LayerW {
    /// q_proj | k_proj | v_proj rows [NH HD + 2 NKV HD][H]
    qkv: QMat,
    o: QMat,
    /// gate_proj | up_proj rows [2 I][H]
    gu: QMat,
    down: QMat,
    /// attention / MLP conv: kernel_projection [4 H / 16][H], base_kernel [2][2][H]
    akp: QMat,
    abase: usize,
    mkp: QMat,
    mbase: usize,
    in_norm: usize,
    post_norm: usize,
    qn: usize,
    kn: usize,
}

/// One sequence's draft context: K / V of every draft layer for the committed positions, in ring slot `pos % window`
/// with the position as its tag (-1: empty). A slot is used by attention only if its tag is inside the query's
/// window and before the block, so missing or stale rows are skipped, never misread.
struct Ring {
    /// [layers][window][NKV][HD] fp16
    kc: Buffer,
    vc: Buffer,
    /// int [window]
    tags: Buffer,
    /// position after the last appended row (an append elsewhere first clears the ring)
    next: usize,
}

impl Ring {
    fn clear(&mut self) {
        // SAFETY: host write between GPU passes (every pass is waited for)
        unsafe { self.tags.as_mut_slice::<i32>() }.fill(-1);
        self.next = 0;
    }
}

/// Source rows of a context append: `rows` target feature rows (fp16 [rows][FEAT]) at `buf` + `offset`.
#[derive(Clone, Copy)]
pub struct FeatRows<'a> {
    pub buf: &'a Buffer,
    pub offset: usize,
    pub rows: usize,
}

/// What [`DraftModel::propose_all`] does for one sequence.
#[derive(Clone, Copy)]
pub struct Ask<'a> {
    pub slot: usize,
    /// the committed rows' target features and the position of the first
    pub f: FeatRows<'a>,
    pub pos0: usize,
    /// the last token, at position pos0 + f.rows
    pub anchor: u32,
    /// drafts to propose after it (0: only the context rows)
    pub drafts: usize,
}

/// The rows of one sequence's block in a forward: r0 .. r0 + n.
#[derive(Clone, Copy, Debug)]
struct Block {
    slot: usize,
    r0: usize,
    n: usize,
}

/// Wall seconds spent in the draft's stages (each stage waits for its GPU pass).
#[derive(Clone, Copy, Debug, Default)]
pub struct Prof {
    pub append: f64,
    pub forward: f64,
    pub cands: f64,
    pub walk: f64,
}

pub struct DraftModel {
    pub cfg: DraftConfig,
    /// neural-accelerator kernels: bit 1 the linears (kDfLinearN: fp16 operands), bit 2 the lm_head candidate stage
    /// of 2+ rows (kDfLm4N); MICRINF_DF_NAX (default [`DF_NAX`]), [`DraftModel::set_nax`]
    nax: u32,
    /// time per stage since load
    pub prof: Prof,
    k: Kernels,
    arena: Buffer,
    layers: Vec<LayerW>,
    fc: QMat,
    hidden_norm: usize,
    norm: usize,
    hproj: QMat,
    books: Codebooks,
    rings: Vec<Ring>,
    /// the lattice of each sequence's last proposal (candidates and selector projections of its positions), kept
    /// between engine units: a drafter is rebuilt for every decode unit, the proposal of one is drafted from in the next
    lats: Vec<Option<Lattice>>,
    /// rows per append pass
    app: usize,
    /// the blocks of the last forward (one per sequence), and the most rows its buffers hold
    blocks: Vec<Block>,
    max_rows: usize,
    // block activations (T = block rows), float
    x: Buffer,
    a: Buffer,
    a2: Buffer,
    coef: Buffer,
    qkv: Buffer,
    q: Buffer,
    kb: Buffer,
    vb: Buffer,
    o: Buffer,
    /// the context parts of the block attention (kDfCtxAttn)
    part: Buffer,
    att: Buffer,
    gu: Buffer,
    act: Buffer,
    hn: Buffer,
    hh: Buffer,
    proj: Buffer,
    rope_b: Buffer,
    prm: Buffer,
    /// int table i -> i (row counts bound at offset 4 R)
    ntab: Buffer,
    // context append
    fco: Buffer,
    hctx: Buffer,
    kvb: Buffer,
    rope_c: Buffer,
    slots: Buffer,
    // lm_head candidates (when built for a target vocabulary)
    lm: Option<LmBufs>,
}

/// A proposal's candidates: per drafted position its top candidates (`cands[i]`: position p0 + 1 + i) and the
/// selector projection rows ([positions][RANK]), after the anchor token.
#[derive(Clone, Debug, Default)]
pub struct Lattice {
    pub anchor: u32,
    pub cands: Vec<Candidates>,
    pub proj: Vec<f32>,
}

struct LmBufs {
    vocab_a: usize,
    mpr: usize,
    logits: Buffer,
    cand: Buffer,
    exact: Buffer,
    /// a trellis target lm_head ([`DraftModel::set_trellis_lm`]): its kernels and the x' rows of both stages
    /// ([2][rows][H] fp16: stage 1, then stage 2 when its signs differ)
    c8: Option<(C8Kernels, Buffer)>,
}

/// Arena layout of the draft's weights: BF16 tensors copied as they are (tensor, shape, byte offset) and INT8
/// matrices (their BF16 source tensors, stacked as rows, and the place of the result).
#[derive(Default)]
struct Layout {
    size: usize,
    raw: Vec<(String, Vec<usize>, usize)>,
    mats: Vec<(Vec<(String, usize)>, QMat)>,
}

impl Layout {
    fn at(&mut self, bytes: usize) -> usize {
        let at = self.size.next_multiple_of(256);
        self.size = at + bytes;
        at
    }

    /// A tensor `name` of `shape`, as BF16.
    fn put(&mut self, name: String, shape: &[usize]) -> usize {
        let at = self.at(2 * shape.iter().product::<usize>());
        self.raw.push((name, shape.to_vec(), at));
        at
    }

    /// One INT8 matrix of the tensors `parts` ([rows][k] each) stacked.
    fn mat(&mut self, parts: &[(String, usize)], k: usize) -> QMat {
        let n: usize = parts.iter().map(|p| p.1).sum();
        let w = self.at(n * k);
        let s = self.at(4 * n * (k / 128));
        let b = self.at(4 * n * (k / 128));
        let m = QMat { w, s, b, n, k };
        self.mats.push((parts.to_vec(), m));
        m
    }
}

/// MLX affine 8-bit quantization of one row (groups of 128; scales / biases rounded to fp16 as MLX stores them):
/// writes the codes, scales and biases. [`dequantize_q8`] gives the values the kernels compute with.
pub fn quantize_q8(row: &[f32], q: &mut [u8], s: &mut [f32], b: &mut [f32]) {
    let f16 = |v: f64| crate::npy::f16_to_f32(crate::npy::f32_to_f16(v as f32)) as f64;
    for (g, x) in row.chunks(128).enumerate() {
        let (mut mx, mut mn) = (f64::MIN, f64::MAX);
        for &v in x {
            mx = mx.max(v as f64);
            mn = mn.min(v as f64);
        }
        let neg = mn.abs() > mx.abs();
        let mut scale = ((mx - mn) / 255.0).max(1e-7);
        if !neg {
            scale = -scale;
        }
        let edge = if neg { mn } else { mx };
        let q0 = (edge / scale).round_ties_even();
        if q0 != 0.0 {
            scale = edge / q0;
        }
        let (sc, bi) = (f16(scale), f16(edge));
        for (j, &v) in x.iter().enumerate() {
            q[g * 128 + j] = ((v as f64 - bi) / sc).round_ties_even().clamp(0.0, 255.0) as u8;
        }
        s[g] = sc as f32;
        b[g] = bi as f32;
    }
}

/// The values of a row quantized by [`quantize_q8`] (as the kernels form them: s q + b in float).
pub fn dequantize_q8(row: &[f32]) -> Vec<f32> {
    let g = row.len() / 128;
    let (mut q, mut s, mut b) = (vec![0u8; row.len()], vec![0f32; g], vec![0f32; g]);
    quantize_q8(row, &mut q, &mut s, &mut b);
    q.iter().enumerate().map(|(i, &c)| (c as f32).mul_add(s[i / 128], b[i / 128])).collect()
}

fn t_lin(k: usize, n: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(k)), ("N", i(n))]
}

impl DraftModel {
    /// Loads the draft checkpoint in `dir` ([`Checkpoint`]) for `seqs` sequences; context appends run in passes
    /// of at most `app` rows. With `vocab_a`, the kernels of the target lm_head's candidate stage are built too.
    pub fn load(gpu: &Gpu, dir: &Path, seqs: usize, app: usize, vocab_a: Option<usize>) -> Result<DraftModel> {
        let ck = Checkpoint::open(dir)?;
        let cfg = ck.cfg.clone();
        let inter = cfg.inter;
        let w = cfg.window;
        // ---- weights: the matrices quantized to INT8 (q | k | v and gate | up stacked: one matrix each), norms and
        // conv base kernels in BF16, all in one arena
        let mut lay = Layout::default();
        let mut layers = Vec::new();
        for l in 0..cfg.layers {
            let p = |s: &str| format!("layers.{l}.{s}");
            let qkv = lay.mat(
                &[
                    (p("self_attn.q_proj.weight"), NH * HD),
                    (p("self_attn.k_proj.weight"), NKV * HD),
                    (p("self_attn.v_proj.weight"), NKV * HD),
                ],
                H,
            );
            let gu = lay.mat(&[(p("mlp.gate_proj.weight"), inter), (p("mlp.up_proj.weight"), inter)], H);
            layers.push(LayerW {
                qkv,
                o: lay.mat(&[(p("self_attn.o_proj.weight"), H)], NH * HD),
                gu,
                down: lay.mat(&[(p("mlp.down_proj.weight"), H)], inter),
                akp: lay.mat(&[(p("attention_conv.kernel_projection.weight"), 4 * H / 16)], H),
                abase: lay.put(p("attention_conv.base_kernel"), &[2, 2, H]),
                mkp: lay.mat(&[(p("mlp_conv.kernel_projection.weight"), 4 * H / 16)], H),
                mbase: lay.put(p("mlp_conv.base_kernel"), &[2, 2, H]),
                in_norm: lay.put(p("input_layernorm.weight"), &[H]),
                post_norm: lay.put(p("post_attention_layernorm.weight"), &[H]),
                qn: lay.put(p("self_attn.q_norm.weight"), &[HD]),
                kn: lay.put(p("self_attn.k_norm.weight"), &[HD]),
            });
        }
        let fc = lay.mat(&[("fc.weight".into(), H)], FEAT);
        let hidden_norm = lay.put("hidden_norm.weight".into(), &[H]);
        let norm = lay.put("norm.weight".into(), &[H]);
        let hproj = lay.mat(&[("candidate_selector.hidden_projection.weight".into(), RANK)], H);
        let arena = gpu.buffer(lay.size)?;
        {
            // SAFETY: fresh buffer, never submitted yet
            let dst = unsafe { arena.as_mut_slice::<u8>() };
            for (name, shape, at) in &lay.raw {
                let v = ck.bf16(name, shape)?;
                dst[*at..*at + v.len()].copy_from_slice(&v);
            }
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
            for (parts, m) in &lay.mats {
                let mut src = Vec::new();
                let mut dt = None;
                for (name, rows) in parts {
                    let (v, d) = ck.raw(name, &[*rows, m.k])?;
                    if dt.is_some_and(|x| x != d) {
                        return Err(Error(format!("draft matrix {parts:?}: mixed dtypes")));
                    }
                    dt = Some(d);
                    src.extend(v);
                }
                let dt = dt.unwrap_or(Dt::Bf16);
                let g = m.k / 128;
                let mut sb = vec![0f32; 2 * m.n * g];
                let (ss, bb) = sb.split_at_mut(m.n * g);
                let wq = &mut dst[m.w..m.w + m.n * m.k];
                let per = m.n.div_ceil(threads);
                let k = m.k;
                std::thread::scope(|sc| {
                    for (((wq, ss), bb), src) in wq
                        .chunks_mut(per * k)
                        .zip(ss.chunks_mut(per * g))
                        .zip(bb.chunks_mut(per * g))
                        .zip(src.chunks(per * k * dt.size()))
                    {
                        sc.spawn(move || {
                            let mut row = vec![0f32; k];
                            for (r, raw) in src.chunks(k * dt.size()).enumerate() {
                                dt.decode(raw, &mut row);
                                let (q, s, b) = (
                                    &mut wq[r * k..(r + 1) * k],
                                    &mut ss[r * g..(r + 1) * g],
                                    &mut bb[r * g..(r + 1) * g],
                                );
                                quantize_q8(&row, q, s, b);
                            }
                        });
                    }
                });
                for (at, v) in [(m.s, &sb[..m.n * g]), (m.b, &sb[m.n * g..])] {
                    for (j, x) in v.iter().enumerate() {
                        dst[at + 4 * j..at + 4 * j + 4].copy_from_slice(&x.to_le_bytes());
                    }
                }
            }
        }
        // ---- selector codebooks: read row by row from the file
        let (pi, pd) = ck.tensor("candidate_selector.predecessor_codebook", &[cfg.vocab, RANK])?;
        let (si, sd) = ck.tensor("candidate_selector.successor_codebook", &[cfg.vocab, RANK])?;
        if pd != sd {
            return Err(Error("draft selector codebooks: mixed dtypes".into()));
        }
        let books = Codebooks::new(ck.st.file.try_clone()?, pi.begin, si.begin, cfg.vocab, RANK, pd);
        // ---- kernels
        let sp = ms::spec;
        // (a block per sequence)
        let tb = cfg.block * seqs.max(1);
        let lin_shapes = [
            (H, 2 * NKV * HD),
            (H, 4 * H / 16),
            (H, (NH + 2 * NKV) * HD),
            (NH * HD, H),
            (H, 2 * inter),
            (inter, H),
            (H, RANK),
        ];
        let mut insts: Vec<Instance> = vec![
            sp("kDfLinearH").instance(&t_lin(FEAT, H)),
            sp("kDfLinear").instance(&t_lin(H, 2 * NKV * HD)),
            sp("kDfLinear").instance(&t_lin(H, 4 * H / 16)),
            sp("kDfLinear").instance(&t_lin(H, (NH + 2 * NKV) * HD)),
            sp("kDfLinear").instance(&t_lin(NH * HD, H)),
            sp("kDfLinear").instance(&t_lin(H, 2 * inter)),
            sp("kDfLinear").instance(&t_lin(inter, H)),
            sp("kDfLinear").instance(&t_lin(H, RANK)),
            sp("kDfRms").instance(&[("H", i(H)), ("XS", i(H)), ("YS", i(H))]),
            sp("kDfQkRope").instance(&[("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD))]),
            sp("kDfCtxKv").instance(&[("NKV", i(NKV)), ("D", i(HD))]),
            sp("kDfCtxAttn").instance(&t_ctx_attn(w)),
            sp("kDfAttn").instance(&t_attn()),
            sp("kDfSwiglu").instance(&[("I", i(inter))]),
            sp("kDfHalf").instance(&[]),
        ];
        let nax = std::env::var("MICRINF_DF_NAX").ok().and_then(|v| v.parse().ok()).unwrap_or(DF_NAX);
        for &(k, n) in &lin_shapes {
            if lin_tiles(k, n) {
                insts.push(sp("kDfLinearW").instance(&t_lin_t(k, n)));
            }
            if k.is_multiple_of(128) {
                insts.push(sp("kDfLinearN").instance(&t_lin_n(k, n)));
            }
        }
        insts.push(sp("kDfLinearNH").instance(&t_lin_n(FEAT, H)));
        if lin_tiles(FEAT, H) {
            insts.push(sp("kDfLinearWH").instance(&t_lin_t(FEAT, H)));
        }
        for side in 0..2 {
            for res in [false, true] {
                insts.push(sp("kDfConv").instance(&[("H", i(H)), ("SIDE", i(side)), ("RES", ms::b(res))]));
            }
        }
        let lm = match vocab_a {
            Some(v) => {
                let nb = v.div_ceil(LM_BLOCK);
                let mpr = nb * LM_TOPK;
                let r = (cfg.block - 1) * seqs.max(1);
                insts.push(sp("kMtpQmv").instance(&lm4_targs(v)));
                insts.push(sp("kDfLm4W").instance(&lm4m_targs(v)));
                insts.push(sp("kDfLm4N").instance(&lm4n_targs(v)));
                insts.push(sp("kBlockTopkR").instance(&[("V", i(v)), ("BLOCK", i(LM_BLOCK)), ("TOPK", i(LM_TOPK))]));
                for rows in 1..cfg.block {
                    insts.push(sp("kQ8Rows").instance(&q8_targs(mpr, rows)));
                }
                Some(LmBufs {
                    vocab_a: v,
                    mpr,
                    logits: gpu.buffer(r * v * 2)?,
                    cand: gpu.buffer(r * mpr * 4)?,
                    exact: gpu.buffer(r * mpr * 2)?,
                    c8: None,
                })
            }
            None => None,
        };
        let k = Kernels::build(gpu, &insts)?;
        let f32b = |n: usize| gpu.buffer(4 * n.max(1));
        let mut rings = Vec::with_capacity(seqs);
        for _ in 0..seqs.max(1) {
            let mut r = Ring {
                kc: gpu.buffer(cfg.layers * w * NKV * HD * 2)?,
                vc: gpu.buffer(cfg.layers * w * NKV * HD * 2)?,
                tags: f32b(w)?,
                next: 0,
            };
            r.clear();
            rings.push(r);
        }
        let app = app.max(8).min(w).max(1);
        let ntab: Vec<i32> = (0..=app.max(tb) as i32).collect();
        Ok(DraftModel {
            nax,
            k,
            arena,
            layers,
            fc,
            hidden_norm,
            norm,
            hproj,
            books,
            prof: Prof::default(),
            lats: vec![None; rings.len()],
            rings,
            app,
            blocks: vec![],
            max_rows: tb,
            x: f32b(tb * H)?,
            a: f32b(tb * H)?,
            a2: f32b(tb * H)?,
            coef: f32b(tb * 4 * H / 16)?,
            qkv: f32b(tb * (NH + 2 * NKV) * HD)?,
            q: f32b(tb * NH * HD)?,
            kb: f32b(tb * NKV * HD)?,
            vb: f32b(tb * NKV * HD)?,
            o: f32b(tb * NH * HD)?,
            part: f32b(seqs.max(1) * cfg.block.div_ceil(4) * ATTN_PART_ROW)?,
            att: f32b(tb * H)?,
            gu: f32b(tb * 2 * inter)?,
            act: f32b(tb * inter)?,
            hn: f32b(tb * H)?,
            hh: gpu.buffer(tb * H * 2)?,
            proj: f32b(tb * RANK)?,
            rope_b: f32b(tb * HD)?,
            prm: gpu.buffer(16 * seqs.max(1))?,
            ntab: gpu.buffer_from(&ntab)?,
            fco: f32b(app * H)?,
            hctx: f32b(app * H)?,
            kvb: f32b(app * 2 * NKV * HD)?,
            rope_c: f32b(app * HD)?,
            slots: gpu.buffer(4 * app)?,
            lm,
            cfg,
        })
    }

    /// Bytes of GPU memory the draft holds (weights, rings, scratch).
    pub fn gpu_bytes(&self) -> usize {
        let rings: usize = self.rings.iter().map(|r| r.kc.len() + r.vc.len() + r.tags.len()).sum();
        self.arena.len() + rings + self.fco.len() + self.hctx.len() + self.kvb.len()
    }

    fn wa(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena, offset: off }
    }

    /// Builds the candidate stage for a trellis target lm_head (LmHead `s1` stage 1 and / or `c8` stage-2 rows:
    /// kC8Rot, kC8MvN, kC8RowsM of kernels/c8.metal, the target's own kernels and tensors; no copy of the head).
    /// Needs the lm_head stage of [`Self::load`] (`vocab_a`).
    pub fn set_trellis_lm(&mut self, gpu: &Gpu, s1_bits: usize) -> Result<()> {
        let lm = self.lm.as_mut().ok_or_else(|| Error("draft: lm_head stage not built".into()))?;
        if lm.c8.is_some() {
            return Ok(());
        }
        let (v, mpr) = (lm.vocab_a, lm.mpr);
        let r = lm.logits.len() / (v * 2);
        let sp = crate::specs::spec;
        let mut insts = vec![sp("kC8Rot").instance(&t_c8rot(H, 1, 0), &[])];
        insts.push(sp("kC8Can").instance(&t_c8can(H, v, v, s1_bits, 0, 1).0, &[]));
        for rows in 1..=c8_chunk().min(r) {
            insts.push(sp("kC8MvN").instance(&c8_mvn_args(H, v, v, rows, s1_bits).0, &[]));
        }
        for rows in 1..self.cfg.block {
            for bits in 4..=8 {
                insts.push(sp("kC8RowsM").instance(&t_c8rows_m(rows * mpr, mpr, H, bits).0, &[]));
            }
        }
        lm.c8 = Some((C8Kernels::build(gpu, insts)?, gpu.buffer(2 * r * H * 2)?));
        Ok(())
    }

    fn nr(&self, rows: usize) -> Arg<'_> {
        Arg { buf: &self.ntab, offset: 4 * rows }
    }

    fn dispatch(
        &self,
        enc: &Encoder,
        src: &'static str,
        targs: &[(&'static str, crate::mlx_kernel::TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.k.get(src, targs)?, args, grid, tg)
    }

    /// y [rows][n] = W [n][k] x [rows][k] (float input; `half`: fp16 input)
    fn linear(&self, enc: &Encoder, m: &QMat, x: Arg, y: Arg, rows: usize, half: bool) -> Result<()> {
        let args = [self.wa(m.w), self.wa(m.s), self.wa(m.b), x, self.nr(rows), y];
        if self.nax & 1 != 0 && m.k.is_multiple_of(128) {
            let src = if half { "kDfLinearNH" } else { "kDfLinearN" };
            let grid = [128, m.n.div_ceil(64), rows.div_ceil(16)];
            return self.dispatch(enc, src, &t_lin_n(m.k, m.n), &args, grid, [128, 1, 1]);
        }
        if rows <= 8 && lin_tiles(m.k, m.n) {
            let src = if half { "kDfLinearWH" } else { "kDfLinearW" };
            let grid = [32, 2 * m.n.div_ceil(16 * LIN_NT), 1];
            return self.dispatch(enc, src, &t_lin_t(m.k, m.n), &args, grid, [32, 2, 1]);
        }
        let src = if half { "kDfLinearH" } else { "kDfLinear" };
        self.dispatch(enc, src, &t_lin(m.k, m.n), &args, [32, m.n / 4, rows.div_ceil(8)], [32, 2, 1])
    }

    fn rms(&self, enc: &Encoder, x: Arg, w: usize, y: Arg, rows: usize) -> Result<()> {
        let ta = [("H", i(H)), ("XS", i(H)), ("YS", i(H))];
        self.dispatch(enc, "kDfRms", &ta, &[x, self.wa(w), y], [256 * rows, 1, 1], [256, 1, 1])
    }

    /// Selects the neural-accelerator kernels ([`DraftModel`] `nax` bits; 0: simdgroup matrices / ALU as before).
    pub fn set_nax(&mut self, bits: u32) {
        self.nax = bits;
    }

    /// Clears sequence `slot`'s context (a new conversation, a restored state).
    pub fn clear(&mut self, slot: usize) {
        if let Some(r) = self.rings.get_mut(slot) {
            r.clear();
        }
        self.forget(slot);
    }

    /// Forgets sequence `slot`'s last proposal.
    pub fn forget(&mut self, slot: usize) {
        if let Some(l) = self.lats.get_mut(slot) {
            *l = None;
        }
    }

    /// The lattice of sequence `slot`'s last proposal (None: no proposal kept).
    pub fn lattice(&self, slot: usize) -> Option<&Lattice> {
        self.lats.get(slot)?.as_ref()
    }

    /// Selector scores of the candidates `c` of a position (projection row `proj`) after the token `prev`:
    /// `unary + <pred[prev] * proj, succ[c]>`, in candidate order ([`Codebooks::walk`]'s scores).
    pub fn edge_scores(&self, prev: u32, c: &Candidates, proj: &[f32]) -> Result<Vec<f32>> {
        self.books.scores(prev, c, proj)
    }

    /// Position after sequence `slot`'s last appended context row.
    pub fn next_pos(&self, slot: usize) -> usize {
        self.rings.get(slot).map_or(0, |r| r.next)
    }

    /// Appends the context rows of positions `pos0 .. pos0 + f.rows` (their target features) to sequence `slot`'s
    /// ring. Rows that do not continue the ring (`pos0` != its next position: the sequence's state changed
    /// elsewhere) first clear it. Only the last `window` rows can matter and are written.
    pub fn append(&mut self, gpu: &Gpu, slot: usize, f: FeatRows, pos0: usize) -> Result<()> {
        let t0 = std::time::Instant::now();
        let r = self.append_rows(gpu, slot, f, pos0);
        self.prof.append += t0.elapsed().as_secs_f64();
        r
    }

    fn append_rows(&mut self, gpu: &Gpu, slot: usize, f: FeatRows, pos0: usize) -> Result<()> {
        let r0 = self.append_start(slot, f, pos0)?;
        let r = self.append_rows_from(gpu, slot, f, pos0, r0);
        if r.is_err() {
            // the ring's next position already counts the rows that were not written
            self.clear(slot);
        }
        r
    }

    fn append_rows_from(&mut self, gpu: &Gpu, slot: usize, f: FeatRows, pos0: usize, mut r0: usize) -> Result<()> {
        while r0 < f.rows {
            let n = self.append_inputs(slot, f, pos0, r0, 0);
            let x = Arg { buf: f.buf, offset: f.offset + r0 * FEAT * 2 };
            gpu.run(|enc| self.enc_append(enc, x, n, &[(slot, 0, n)]))?;
            r0 += n;
        }
        Ok(())
    }

    /// Starts an append of `f` at `pos0` to sequence `slot`'s ring: the first row that can matter.
    fn append_start(&mut self, slot: usize, f: FeatRows, pos0: usize) -> Result<usize> {
        let w = self.cfg.window;
        let ring = self.rings.get_mut(slot).ok_or_else(|| Error(format!("draft: no sequence {slot}")))?;
        if pos0 != ring.next {
            ring.clear();
        }
        ring.next = pos0 + f.rows;
        Ok(f.rows.saturating_sub(w))
    }

    /// Host inputs of the append chunk of rows r0.. at row `base` of the append buffers (returns its row count: what
    /// they still hold at most).
    fn append_inputs(&mut self, slot: usize, f: FeatRows, pos0: usize, r0: usize, base: usize) -> usize {
        let w = self.cfg.window;
        let n = (f.rows - r0).min(self.app - base);
        let p = pos0 + r0;
        let ring = &self.rings[slot];
        // SAFETY: host writes between GPU passes (every pass is waited for)
        let (tags, slots, rope) = unsafe {
            (ring.tags.as_mut_slice::<i32>(), self.slots.as_mut_slice::<i32>(), self.rope_c.as_mut_slice::<f32>())
        };
        for j in 0..n {
            let s = (p + j) % w;
            tags[s] = (p + j) as i32;
            slots[base + j] = s as i32;
        }
        rope_rows(self.cfg.rope_theta, p, n, &mut rope[base * HD..]);
        n
    }

    /// Context rows from the `rows` feature rows `x`: the weights run over all of them, then the rows `base` .. `base` +
    /// n of every `parts` = (sequence, base, n) go to its ring. (Rows of `x` in no part are computed for nothing.)
    fn enc_append(&self, enc: &Encoder, x: Arg, rows: usize, parts: &[(usize, usize, usize)]) -> Result<()> {
        let w = self.cfg.window;
        let a = Arg::from;
        self.linear(enc, &self.fc, x, a(&self.fco), rows, true)?;
        self.rms(enc, a(&self.fco), self.hidden_norm, a(&self.hctx), rows)?;
        let lsz = w * NKV * HD * 2;
        for (l, lw) in self.layers.iter().enumerate() {
            // k_proj | v_proj: rows NH HD.. of the fused projection
            let kvw = lw.qkv.rows(NH * HD, 2 * NKV * HD);
            self.linear(enc, &kvw, a(&self.hctx), a(&self.kvb), rows, false)?;
            for &(slot, base, n) in parts {
                let ring = &self.rings[slot];
                let args = [
                    row_at(&self.kvb, base, 2 * NKV * HD),
                    self.wa(lw.kn),
                    row_at(&self.rope_c, base, HD),
                    row_at(&self.slots, base, 1),
                    Arg { buf: &ring.kc, offset: l * lsz },
                    Arg { buf: &ring.vc, offset: l * lsz },
                ];
                let ta = [("NKV", i(NKV)), ("D", i(HD))];
                self.dispatch(enc, "kDfCtxKv", &ta, &args, [HD * 2 * NKV, n, 1], [HD, 1, 1])?;
            }
        }
        Ok(())
    }

    /// The block forward of sequence `slot`: rows `x` (float [n][H], n <= block: the anchor's and the mask token's
    /// embeddings; attention and the convolutions are causal, so the first n rows of a block do not depend on the
    /// rest) at positions p0 .. p0 + n over the ring's context; leaves the final normed hidden rows in
    /// [`DraftModel::hidden`] and the selector projections of rows 1.. in [`DraftModel::proj`].
    pub fn forward(&mut self, gpu: &Gpu, slot: usize, x: &[f32], p0: usize) -> Result<()> {
        self.forward_inputs(x, &[(slot, x.len() / H, p0)])?;
        gpu.run(|enc| self.enc_forward(enc))?;
        Ok(())
    }

    /// Host inputs of a forward of rows `x`: the blocks `at` = (sequence, rows, position of the first) one after another.
    fn forward_inputs(&mut self, x: &[f32], at: &[(usize, usize, usize)]) -> Result<()> {
        let rows: usize = at.iter().map(|a| a.1).sum();
        let bad = |&(slot, n, _): &(usize, usize, usize)| n == 0 || n > self.cfg.block || slot >= self.rings.len();
        if at.is_empty() || at.iter().any(bad) || rows > self.max_rows || x.len() != rows * H {
            return Err(Error("draft forward: input rows".into()));
        }
        self.blocks.clear();
        // SAFETY: host writes between GPU passes
        let (xb, prm, rope) = unsafe {
            (self.x.as_mut_slice::<f32>(), self.prm.as_mut_slice::<i32>(), self.rope_b.as_mut_slice::<f32>())
        };
        xb[..x.len()].copy_from_slice(x);
        let mut r0 = 0;
        for (g, &(slot, n, p0)) in at.iter().enumerate() {
            prm[4 * g] = p0 as i32;
            rope_rows(self.cfg.rope_theta, p0, n, &mut rope[r0 * HD..]);
            self.blocks.push(Block { slot, r0, n });
            r0 += n;
        }
        Ok(())
    }

    /// Rows of the last forward, and how many of them are drafted positions (all but the anchors).
    fn rows(&self) -> (usize, usize) {
        let n: usize = self.blocks.iter().map(|b| b.n).sum();
        (n, n - self.blocks.len())
    }

    /// The forward of all blocks: the weights over the rows of all of them at once, the convolutions and the attention
    /// (which read a row's own block and its sequence's ring) per block. Afterwards `proj` and `hh` hold the drafted
    /// positions' rows alone, block after block.
    fn enc_forward(&self, enc: &Encoder) -> Result<()> {
        let w = self.cfg.window;
        let lsz = w * NKV * HD * 2;
        let a = Arg::from;
        let tb = self.rows().0;
        let conv = |x: &Buffer, base: usize, side: usize, res: bool, y: &Buffer| -> Result<()> {
            let ta = [("H", i(H)), ("SIDE", i(side)), ("RES", ms::b(res))];
            for b in &self.blocks {
                let [x, xr, y] = [x, &self.x, y].map(|v| row_at(v, b.r0, H));
                let args = [x, row_at(&self.coef, b.r0, 4 * H / 16), self.wa(base), xr, y];
                self.dispatch(enc, "kDfConv", &ta, &args, [H, b.n, 1], [256, 1, 1])?;
            }
            Ok(())
        };
        for (l, lw) in self.layers.iter().enumerate() {
            // attention sublayer
            self.rms(enc, a(&self.x), lw.in_norm, a(&self.a), tb)?;
            self.linear(enc, &lw.akp, a(&self.a), a(&self.coef), tb, false)?;
            conv(&self.a, lw.abase, 0, false, &self.a2)?;
            self.linear(enc, &lw.qkv, a(&self.a2), a(&self.qkv), tb, false)?;
            let ta = [("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD))];
            let args =
                [a(&self.qkv), self.wa(lw.qn), self.wa(lw.kn), a(&self.rope_b), a(&self.q), a(&self.kb), a(&self.vb)];
            self.dispatch(enc, "kDfQkRope", &ta, &args, [HD * (NH + 2 * NKV), tb, 1], [HD, 1, 1])?;
            for (g, b) in self.blocks.iter().enumerate() {
                let ring = &self.rings[b.slot];
                let q = row_at(&self.q, b.r0, NH * HD);
                let part = row_at(&self.part, g * self.cfg.block.div_ceil(4), ATTN_PART_ROW);
                let args = [
                    q,
                    Arg { buf: &ring.kc, offset: l * lsz },
                    Arg { buf: &ring.vc, offset: l * lsz },
                    a(&ring.tags),
                    row_at(&self.prm, g, 4),
                    self.nr(b.n),
                    part,
                ];
                let grid = [128 * ATTN_PARTS, NKV, b.n.div_ceil(4)];
                self.dispatch(enc, "kDfCtxAttn", &t_ctx_attn(w), &args, grid, [128, 1, 1])?;
                let [kb, vb] = [&self.kb, &self.vb].map(|v| row_at(v, b.r0, NKV * HD));
                let args = [q, kb, vb, part, row_at(&self.o, b.r0, NH * HD)];
                self.dispatch(enc, "kDfAttn", &t_attn(), &args, [32 * NH, b.n, 1], [32, 1, 1])?;
            }
            self.linear(enc, &lw.o, a(&self.o), a(&self.att), tb, false)?;
            conv(&self.att, lw.abase, 1, true, &self.x)?;
            // MLP sublayer
            self.rms(enc, a(&self.x), lw.post_norm, a(&self.a), tb)?;
            self.linear(enc, &lw.mkp, a(&self.a), a(&self.coef), tb, false)?;
            conv(&self.a, lw.mbase, 0, false, &self.a2)?;
            self.linear(enc, &lw.gu, a(&self.a2), a(&self.gu), tb, false)?;
            let inter = self.cfg.inter;
            let ta = [("I", i(inter))];
            self.dispatch(enc, "kDfSwiglu", &ta, &[a(&self.gu), a(&self.act)], [inter, tb, 1], [256, 1, 1])?;
            self.linear(enc, &lw.down, a(&self.act), a(&self.att), tb, false)?;
            conv(&self.att, lw.mbase, 1, true, &self.x)?;
        }
        self.rms(enc, a(&self.x), self.norm, a(&self.hn), tb)?;
        // the drafted positions: rows 1.. of every block
        let mut to = 0;
        for b in self.blocks.iter().filter(|b| b.n > 1) {
            let (h1, n) = (row_at(&self.hn, b.r0 + 1, H), b.n - 1);
            self.linear(enc, &self.hproj, h1, row_at(&self.proj, to, RANK), n, false)?;
            let hh = Arg { buf: &self.hh, offset: to * H * 2 };
            self.dispatch(enc, "kDfHalf", &[], &[h1, hh], [n * H, 1, 1], [256, 1, 1])?;
            to += n;
        }
        Ok(())
    }

    /// Final normed hidden rows of the last forward (float [n][H]).
    pub fn hidden(&self) -> Vec<f32> {
        self.hn.to_vec::<f32>()[..self.rows().0 * H].to_vec()
    }

    /// Selector projections of the drafted positions of the last forward (float [positions][RANK]).
    pub fn proj(&self) -> Vec<f32> {
        self.proj.to_vec::<f32>()[..self.rows().1 * RANK].to_vec()
    }

    /// K / V rows of layer `l` in sequence `slot`'s ring slot `s` (float [NKV HD] each) and the slot's tag.
    pub fn ring_row(&self, slot: usize, l: usize, s: usize) -> (Vec<f32>, Vec<f32>, i32) {
        let r = &self.rings[slot];
        let o = (l * self.cfg.window + s) * NKV * HD;
        let row = |b: &Buffer| b.to_vec::<u16>()[o..o + NKV * HD].iter().map(|&h| crate::npy::f16_to_f32(h)).collect();
        (row(&r.kc), row(&r.vc), r.tags.to_vec::<i32>()[s])
    }

    /// Candidates of the drafted positions of the last forward: the target lm_head (two-stage: 4-bit scores,
    /// the per-block top 64 rescored with the INT8 head) and the top `TOPK` of each row (token ids via `vmap`).
    pub fn candidates(&self, gpu: &Gpu, head: &LmHead, vmap: &[i32]) -> Result<Vec<Candidates>> {
        gpu.run(|enc| self.enc_candidates(enc, head))?;
        self.read_candidates(vmap)
    }

    fn enc_candidates(&self, enc: &Encoder, head: &LmHead) -> Result<()> {
        let lm = self.lm.as_ref().ok_or_else(|| Error("draft: lm_head stage not built".into()))?;
        let (v, mpr) = (lm.vocab_a, lm.mpr);
        if head.vocab_a != v {
            return Err(Error("draft: lm_head vocabulary".into()));
        }
        // (the second stage has kernels for the rows of one block)
        let step = self.cfg.block - 1;
        let chunks = |r: usize| (0..r).step_by(step).map(move |c| (c, step.min(r - c)));
        let half = |b, c: usize, w: usize| Arg { buf: b, offset: c * w * 2 };
        let all = self.rows().1;
        if all == 0 {
            return Ok(());
        }
        if head.s1.is_some() || head.c8.is_some() {
            return self.enc_candidates_c8(enc, head, lm, all);
        }
        for (c, r) in chunks(all) {
            let (x, y) = (half(&self.hh, c, H), half(&lm.logits, c, v));
            let args = [head.w4, head.s4, head.b4, x, self.nr(r), y];
            if self.nax & 2 != 0 && r > LM4_ROWS {
                self.dispatch(enc, "kDfLm4N", &lm4n_targs(v), &args, [128, v.div_ceil(64), 1], [128, 1, 1])?;
            } else if r > LM4_ROWS {
                // one weight pass for 2..8 rows on the matrix units
                let grid = [32, 2 * v.div_ceil(16 * LM4_NT), 1];
                self.dispatch(enc, "kDfLm4W", &lm4m_targs(v), &args, grid, [32, 2, 1])?;
            } else {
                let args = [head.w4, head.s4, head.b4, x, x, x, self.nr(r), y];
                self.dispatch(enc, "kMtpQmv", &lm4_targs(v), &args, [32, v / 4, r.div_ceil(4)], [32, 2, 1])?;
            }
        }
        self.enc_topk(enc, lm, all)?;
        for (c, r) in chunks(all) {
            let (cand, exact) = (Arg { buf: &lm.cand, offset: c * mpr * 4 }, half(&lm.exact, c, mpr));
            let args = [half(&self.hh, c, H), head.w8, head.s8, head.b8, cand, exact];
            let grid = [(r * mpr).div_ceil(8) * 256, 1, 1];
            self.dispatch(enc, "kQ8Rows", &q8_targs(mpr, r), &args, grid, [256, 1, 1])?;
        }
        Ok(())
    }

    /// The best ids of every block of the first stage's scores of `r` rows.
    fn enc_topk(&self, enc: &Encoder, lm: &LmBufs, r: usize) -> Result<()> {
        let (v, nb) = (lm.vocab_a, lm.vocab_a.div_ceil(LM_BLOCK));
        let tb = [("V", i(v)), ("BLOCK", i(LM_BLOCK)), ("TOPK", i(LM_TOPK))];
        let args = [Arg::from(&lm.logits), Arg::from(&lm.cand)];
        self.dispatch(enc, "kBlockTopkR", &tb, &args, [nb * 256, r, 1], [256, 1, 1])
    }

    /// [`Self::enc_candidates`] with a trellis target lm_head: x' of the `r` rows of hh (kC8Rot, per stage signs),
    /// stage 1 (`s1`: kC8MvN in dispatches of up to c8_chunk rows, else the 4-bit copy), the block top-k, stage 2
    /// (`c8`: kC8RowsM, else kQ8Rows). The same kernels and per-row arithmetic as the target's verify passes.
    fn enc_candidates_c8(&self, enc: &Encoder, head: &LmHead, lm: &LmBufs, r: usize) -> Result<()> {
        let (k8, xr) = lm.c8.as_ref().ok_or_else(|| Error("draft: trellis lm_head stage not built".into()))?;
        let (v, mpr) = (lm.vocab_a, lm.mpr);
        let a = Arg::from;
        let rmax = lm.logits.len() / (v * 2);
        let x = a(&self.hh);
        let x2 = Arg { buf: xr, offset: rmax * H * 2 };
        let d = |src: &str, t: &[(&'static str, crate::mlx_kernel::TArg)], args: &[Arg], g: [usize; 3]| {
            enc.dispatch(k8.get(src, t)?, args, g, [256, 1, 1])
        };
        let rot = t_c8rot(H, 1, 0);
        if let Some(s1) = head.s1 {
            d("kC8Rot", &rot, &[x, s1[2], x, a(xr), x], [256, r, 1])?;
        }
        if let (Some(c8), false) = (head.c8, head.s1.is_some() && head.share) {
            d("kC8Rot", &rot, &[x, c8[2], x, x2, x], [256, r, 1])?;
        }
        match head.s1 {
            Some(s1) => {
                // (on the matrix units from the rows and in the order of sums of the target's own head)
                let nax = c8_nax_fits(H, v, r);
                if nax {
                    let (t, g, tg) = t_c8can(H, v, v, head.s1_bits, 0, r);
                    let args = [s1[0], s1[1], a(xr), self.nr(r), a(xr), a(xr), a(&lm.logits)];
                    enc.dispatch(k8.get("kC8Can", &t)?, &args, g, tg)?;
                }
                for (c0, rows) in c8_chunks(r).filter(|_| !nax) {
                    let (t, g) = c8_mvn_args(H, v, v, rows, head.s1_bits);
                    let xo = Arg { buf: xr, offset: c0 * H * 2 };
                    let yo = Arg { buf: &lm.logits, offset: c0 * v * 2 };
                    d("kC8MvN", &t, &[s1[0], s1[1], xo, yo], g)?;
                }
            }
            None => {
                let args = [head.w4, head.s4, head.b4, x, x, x, self.nr(r), a(&lm.logits)];
                self.dispatch(enc, "kMtpQmv", &lm4_targs(v), &args, [32, v / 4, r.div_ceil(4)], [32, 2, 1])?;
            }
        }
        self.enc_topk(enc, lm, r)?;
        let step = self.cfg.block - 1;
        for c in (0..r).step_by(step) {
            let n = step.min(r - c);
            let half = |b, o: usize, w: usize| Arg { buf: b, offset: (o + c * w) * 2 };
            let (cand, exact) = (Arg { buf: &lm.cand, offset: c * mpr * 4 }, half(&lm.exact, 0, mpr));
            match head.c8 {
                Some(c8) => {
                    let x2 = half(xr, if head.s1.is_some() && head.share { 0 } else { rmax * H }, H);
                    let (t, g) = t_c8rows_m(n * mpr, mpr, H, head.rescore_bits);
                    d("kC8RowsM", &t, &[c8[0], c8[1], x2, cand, exact], g)?;
                }
                None => {
                    let args = [half(&self.hh, 0, H), head.w8, head.s8, head.b8, cand, exact];
                    let grid = [(n * mpr).div_ceil(8) * 256, 1, 1];
                    self.dispatch(enc, "kQ8Rows", &q8_targs(mpr, n), &args, grid, [256, 1, 1])?;
                }
            }
        }
        Ok(())
    }

    fn read_candidates(&self, vmap: &[i32]) -> Result<Vec<Candidates>> {
        let lm = self.lm.as_ref().ok_or_else(|| Error("draft: lm_head stage not built".into()))?;
        let (v, mpr, r) = (lm.vocab_a, lm.mpr, self.rows().1);
        // SAFETY: the pass that wrote them was waited for (the GPU is idle)
        let (cand, exact) = unsafe { (lm.cand.as_slice::<i32>(), lm.exact.as_slice::<u16>()) };
        let mut out = Vec::with_capacity(r);
        for row in 0..r {
            let it = (row * mpr..(row + 1) * mpr)
                .map(|j| (crate::npy::f16_to_f32(exact[j]), cand[j] as u32))
                .filter(|&(_, ix)| (ix as usize) < v);
            let mut c = Candidates::default();
            for (val, ix) in top_k(it, TOPK) {
                let tok = vmap.get(ix as usize).copied().unwrap_or(-1);
                if tok >= 0 {
                    c.tokens.push(tok as u32);
                    c.unary.push(val);
                }
            }
            out.push(c);
        }
        Ok(out)
    }

    /// The first `k` drafts of sequence `slot`'s last proposal: the selector's greedy walk over its lattice.
    pub fn drafts(&self, slot: usize, k: usize) -> Result<Vec<u32>> {
        let l = self.lattice(slot).ok_or_else(|| Error("draft: no proposal".into()))?;
        self.books.walk(l.anchor, &l.cands[..k.min(l.cands.len())], &l.proj)
    }

    /// [`DraftModel::append`] of `f` at `pos0` and then one proposal of sequence `slot`: `drafts` (1..block) drafts from
    /// the block [anchor, mask x drafts] at positions p0.. (forward and lm_head candidates); when the rows fit one
    /// append chunk (the usual cycle) both go into one GPU pass (no round trip between them). Returns the first draft
    /// only: a tree takes its own ways through the lattice, a chain asks for [`DraftModel::drafts`].
    #[allow(clippy::too_many_arguments)]
    pub fn append_propose(
        &mut self,
        gpu: &Gpu,
        slot: usize,
        f: FeatRows,
        pos0: usize,
        anchor: u32,
        p0: usize,
        drafts: usize,
        emb: &dyn Embeddings,
        head: &LmHead,
        vmap: &[i32],
    ) -> Result<Vec<u32>> {
        debug_assert_eq!(p0, pos0 + f.rows);
        self.propose_all(gpu, &[Ask { slot, f, pos0, anchor, drafts: drafts.max(1) }], emb, head, vmap, &|| Ok(()))?;
        self.drafts(slot, 1)
    }

    /// [`DraftModel::append_propose`] for several sequences in one GPU pass, whose blocks share the weights' passes.
    /// The proposals are in [`DraftModel::lattice`] (and [`DraftModel::drafts`]). `queued` runs when the pass is on the GPU
    /// (the CPU has not waited for it yet).
    pub fn propose_all(
        &mut self,
        gpu: &Gpu,
        asks: &[Ask],
        emb: &dyn Embeddings,
        head: &LmHead,
        vmap: &[i32],
        queued: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        let r = self.propose_rows(gpu, asks, emb, head, vmap, queued);
        if r.is_err() {
            // (the appends went into the failed pass: the rings' next positions count rows that may be unwritten)
            asks.iter().for_each(|a| self.clear(a.slot));
        }
        r
    }

    fn propose_rows(
        &mut self,
        gpu: &Gpu,
        asks: &[Ask],
        emb: &dyn Embeddings,
        head: &LmHead,
        vmap: &[i32],
        queued: &dyn Fn() -> Result<()>,
    ) -> Result<()> {
        // the context rows: in the same pass when they lie close together in one buffer (the rows of a tree pass), as
        // the append buffers then hold everything from the first to the last of them
        let t0 = std::time::Instant::now();
        let mut pending = Vec::with_capacity(asks.len());
        for a in asks {
            self.forget(a.slot);
            let r0 = self.append_start(a.slot, a.f, a.pos0)?;
            if r0 < a.f.rows {
                pending.push((a, r0, a.f.offset + r0 * FEAT * 2));
            }
        }
        let from = pending.iter().map(|p| p.2).min().unwrap_or(0);
        let to = pending.iter().map(|p| p.2 + (p.0.f.rows - p.1) * FEAT * 2).max().unwrap_or(0);
        let one = pending
            .iter()
            .all(|p| std::ptr::eq(p.0.f.buf, pending[0].0.f.buf) && (p.2 - from).is_multiple_of(FEAT * 2));
        let span = (to - from).div_ceil(FEAT * 2);
        if !one || span > self.app {
            for &(a, r0, _) in &pending {
                self.append_rows_from(gpu, a.slot, a.f, a.pos0, r0)?;
            }
            pending.clear();
        }
        let mut parts = Vec::with_capacity(pending.len());
        for &(a, r0, at) in &pending {
            let base = (at - from) / (FEAT * 2);
            parts.push((a.slot, base, self.append_inputs(a.slot, a.f, a.pos0, r0, base)));
        }
        let t1 = std::time::Instant::now();
        self.prof.append += (t1 - t0).as_secs_f64();
        let mut ids = Vec::new();
        let mut at = Vec::new();
        for a in asks.iter().filter(|a| a.drafts > 0) {
            let n = a.drafts.min(self.cfg.block - 1) + 1;
            ids.push(a.anchor);
            ids.resize(ids.len() + n - 1, self.cfg.mask_token);
            at.push((a.slot, n, a.pos0 + a.f.rows));
        }
        if !at.is_empty() {
            let mut rows = vec![0u16; ids.len() * H];
            emb.embed_rows(&ids, &mut rows)?;
            let x: Vec<f32> = rows.iter().map(|&h| crate::npy::f16_to_f32(h)).collect();
            self.forward_inputs(&x, &at)?;
        }
        if pending.is_empty() && at.is_empty() {
            return queued();
        }
        let pass = gpu.submit(|enc| {
            if let Some(p) = pending.first() {
                self.enc_append(enc, Arg { buf: p.0.f.buf, offset: from }, span, &parts)?;
            }
            if at.is_empty() {
                return Ok(());
            }
            self.enc_forward(enc)?;
            self.enc_candidates(enc, head)
        })?;
        let q = queued();
        pass.wait()?;
        q?;
        let t2 = std::time::Instant::now();
        self.prof.forward += (t2 - t1).as_secs_f64();
        if at.is_empty() {
            return Ok(());
        }
        let mut cands = self.read_candidates(vmap)?;
        let t3 = std::time::Instant::now();
        self.books.expect(&cands);
        let proj = self.proj();
        let mut from = 0;
        for (b, &(_, n, _)) in self.blocks.iter().zip(&at) {
            let rest = cands.split_off(n - 1);
            let anchor = asks.iter().find(|a| a.slot == b.slot).map_or(0, |a| a.anchor);
            let proj = proj[from * RANK..(from + n - 1) * RANK].to_vec();
            self.lats[b.slot] = Some(Lattice { anchor, cands: std::mem::replace(&mut cands, rest), proj });
            from += n - 1;
        }
        self.prof.cands += (t3 - t2).as_secs_f64();
        self.prof.walk += t3.elapsed().as_secs_f64();
        Ok(())
    }
}

/// `buf` (4-byte values) from row `r` of `w` values on.
fn row_at(buf: &Buffer, r: usize, w: usize) -> Arg<'_> {
    Arg { buf, offset: r * w * 4 }
}

/// neox RoPE table of `n` rows at positions p0.. into out[row][HD / 2][cos, sin], the HF / SGLang way: inv_freq =
/// 1 / theta^(2 i / HD) rounded to float, the angle = float(pos) * inv_freq in float, cos / sin of that angle.
pub fn rope_rows(theta: f64, p0: usize, n: usize, out: &mut [f32]) {
    for r in 0..n {
        let pos = (p0 + r) as f32;
        for f in 0..HD / 2 {
            let inv = (1.0 / theta.powf((2 * f) as f64 / HD as f64)) as f32;
            let ang = (pos * inv) as f64;
            out[r * HD + 2 * f] = ang.cos() as f32;
            out[r * HD + 2 * f + 1] = ang.sin() as f32;
        }
    }
}

/// Tiles of 8 outputs per simdgroup of kDfLinearW (the draft's linears of up to 8 rows on the matrix units: 0.48 vs
/// 1.0 ms per layer at 8 rows, 0.46 vs 0.93 at 4, M5 Air; a threadgroup-staged variant gave 0.71).
const LIN_NT: usize = 1;

/// Whether kDfLinearW takes the shape (K groups of 128, N whole tiles).
fn lin_tiles(k: usize, n: usize) -> bool {
    k.is_multiple_of(128) && n.is_multiple_of(8)
}

fn t_lin_t(k: usize, n: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(k)), ("N", i(n)), ("NT", i(LIN_NT))]
}

/// Default of MICRINF_DF_NAX: the draft linears and the lm_head candidate stage on the neural accelerators (M5 Air,
/// 8 rows: forward + append + candidates 6.7 -> 5.9 ms per cycle; 256-row append 23.0 -> 8.2 ms; lm_head stage
/// 2.0 -> 1.6 ms at 7-8 rows). Hidden rows within 1.5e-3 of the float reference (fp16 operands).
const DF_NAX: u32 = 3;

fn t_lin_n(k: usize, n: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(k)), ("N", i(n)), ("OT", t(Dtype::F16))]
}

/// Parts of the ring in the block attention (kDfCtxAttn, one threadgroup each per KV head and 4 query rows)
const ATTN_PARTS: usize = 8;
/// Floats of the context parts of 4 query rows
const ATTN_PART_ROW: usize = NKV * ATTN_PARTS * 32 * (HD + 2);

fn t_ctx_attn(win: usize) -> [(&'static str, crate::mlx_kernel::TArg); 5] {
    [("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD)), ("WIN", i(win)), ("SEG", i(ATTN_PARTS))]
}

fn t_attn() -> [(&'static str, crate::mlx_kernel::TArg); 4] {
    [("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD)), ("SEG", i(ATTN_PARTS))]
}

fn lm4n_targs(v: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(H)), ("N", i(v)), ("MB", i(1)), ("ORD", i(0))]
}

/// Rows of the draft's lm_head stage on kMtpQmv (1.25 ms for one row); more rows take kDfLm4W (one weight pass of up
/// to 8 rows on the matrix units, LM4_NT tiles per simdgroup: 1.73 ms flat vs kMtpQmv 1.78 / 2.37 / 3.15 / 5.5 ms at
/// 2 / 3 / 4 / 7 rows, M5 Air).
const LM4_ROWS: usize = 1;
const LM4_NT: usize = 4;

fn lm4m_targs(v: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(H)), ("N", i(v)), ("NT", i(LM4_NT))]
}

/// kMtpQmv of the 4-bit lm_head (4 rows per weight pass, as the engine's)
fn lm4_targs(v: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(H)), ("N", i(v)), ("BITS", i(4)), ("MR", i(4)), ("XM", i(0)), ("EPI", i(0))]
}

fn q8_targs(mpr: usize, rows: usize) -> Vec<(&'static str, crate::mlx_kernel::TArg)> {
    vec![("K", i(H)), ("M", i(rows * mpr)), ("MPR", i(mpr)), ("OutT", t(Dtype::F16))]
}
