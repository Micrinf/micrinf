//! The MTP draft head forward (the reference `Model::mtp_step` + `mtp_moe`) for S rows:
//!
//! ```text
//! e    = fc_embedding(rms(embed(next id), pre_fc_norm_embedding))             [S, 2048]
//! h    = fc_hidden(rms(bus, pre_fc_norm_hidden)) per 2048 stream + tile(e)      [S, 8192] (one RMS over 8192)
//! h    = h + attn(attn_hyper(h)) * inj              full attention over the MTP KV cache (rows appended at offset)
//! h    = h + moe(mlp_hyper(h)) * inj2               256 experts top-8: INT8 (one weight read per distinct expert), or
//!                                                    the trellis store mtp/experts/ on the routed-expert kernels
//! bus' = h;  logits = lm_head(mixer(h))             base lm_head (two-stage, or exact INT8 for validation)
//! ```
//! Rows are processed in passes of <= 8 (one command buffer for the whole step, passes separated by barriers); row r
//! of the step gets cache row / RoPE position `cache.offset + r` (as the reference: position = MTP cache row). Rows before
//! `full_from` only append their K/V (what the next rows and later steps attend to; their MoE and logits are never
//! used: prefill rows), rows from `logits_from` on also get the final mixer + lm_head and their argmax.
//!
//! Every kernel reproduces the single-row MLX op it replaces bit for bit (checked against MLX), so a
//! one-row step equals the reference's `mtp_step` with S = 1 (chained drafts); several rows equal S separate
//! one-row computations (the reference batches S rows through MLX's multi-row kernels, which may differ by 1 ulp).
//! Trellis-coded projections (src/c8.rs) and a trellis base lm_head run on the engine's multi-row trellis kernels
//! (kernels/c8.metal: kC8Rot + kC8MvN / kC8MvNInject, kC8HyperMix, kC8RowsM), each preceded by a barrier (the x'
//! scratch is shared); their drafts are exact up to the C8 kernels' accumulation order (verify decides anyway).
//! Not implemented: the QSA indexer of the MTP attention (reference: sparse selection beyond 2051 keys; here dense over
//! the whole MTP cache, like the MLX reference).
use std::collections::HashMap;
use std::time::Instant;

use crate::gpu::{Arg, Buffer, Enc, Error, Gpu, Pipeline, Result};
use crate::kv::KvCache;
use crate::mlx_kernel::{Dtype, TArg};
use crate::store::LayerBank;

use super::specs::{self, b, i, mr_for, rms_tg, t, t_gemv, Instance, Kernels};
use super::weights::{Embeddings, HyperW, LmHead, MtpExperts, MtpWeights, QLin};
use crate::engine::{c8_mvn_args, c8_mvn_inj_args, t_c8mix, t_c8rot, t_c8rows_m, C8_ROWS};

pub const H: usize = 2048;
pub const HC: usize = 8192;
pub const NS: usize = 4;
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const RD: usize = 64;
pub const E: usize = 256;
pub const KE: usize = 8;
pub const I: usize = 512;
/// rows per pass (register-resident vectors of the multi-row GEMVs; also the expert dedupe bound)
pub const MAXR: usize = 8;
const BLOCK: usize = 2048;
const TOPK: usize = 64;

/// Rows per pass of kExpA / kExpB for the MTP expert store (the engine's decode values).
const EXP_RP: usize = 1;
const EXP_RB: usize = 1;

/// The routed-expert kernels running the MTP expert store (crate::specs): input rotation, gate_up + SwiGLU, down.
pub struct TrellisMoe {
    had: Pipeline,
    a: Pipeline,
    b: Pipeline,
}

impl TrellisMoe {
    /// Compiles the kernels for the part codecs `codecs` (the store's, store::codecs_of).
    pub fn build(gpu: &Gpu, codecs: &[crate::codec::Codec]) -> Result<TrellisMoe> {
        use crate::specs::{i, spec};
        let insts = [
            spec("kHadamardSin").instance(&[("RZ", crate::specs::b(false))], &[]),
            spec("kExpA").instance(&[("RP", i(EXP_RP as i64)), ("XDIV", i(KE as i64))], &[]),
            spec("kExpB").instance(&[("RB", i(EXP_RB as i64))], &[]),
        ];
        let [had, a, b] = crate::specs::build_for(gpu, &insts, codecs)?.try_into().ok().unwrap();
        Ok(TrellisMoe { had, a, b })
    }

    /// The routed experts of `rows` input rows x [rows][H] with the expert ids idx [rows][KE], as the base layers'
    /// decode MoE (engine/encode.rs): xh = H(sin * x) per row (kHadamardSin), then for every pair p = r KE + k the
    /// gate_up + SwiGLU of row p / KE (kExpA, XDIV = KE) into h [p][I] and its down projection (kExpB) into y [p][H].
    /// `xh`: [rows][H] fp16 scratch. Barriers between the stages; none after the last.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &self,
        enc: &dyn Enc,
        bk: &LayerBank,
        x: Arg,
        rows: usize,
        idx: Arg,
        xh: &Buffer,
        h: &Buffer,
        y: &Buffer,
    ) -> Result<()> {
        for r in 0..rows {
            let args = [Arg { buf: x.buf, offset: x.offset + r * H * 2 }, Arg::from(&bk.sin), at(xh, r * H * 2)];
            enc.dispatch(&self.had, &args, [128, 1, 1], [128, 1, 1])?;
        }
        enc.barrier();
        let p = rows * KE;
        let args = [Arg::from(xh), idx, Arg::from(&bk.emap), Arg::from(&bk.gv), Arg::from(&bk.gs), Arg::from(h)];
        enc.dispatch(&self.a, &args, [(I / (8 * EXP_RP)) * 256, p, 1], [256, 1, 1])?;
        enc.barrier();
        let args = [
            Arg::from(h),
            Arg::from(&bk.sdn),
            idx,
            Arg::from(&bk.dmap),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(y),
        ];
        enc.dispatch(&self.b, &args, [(H * 4 / (256 * EXP_RB)) * 256, p, 1], [256, 1, 1])
    }
}

/// The trellis dense kernels of the head (kernels/c8.metal, crate::specs), by host name (also the DFlash2 draft's
/// trellis lm_head stage).
pub(crate) struct C8Kernels {
    pipes: HashMap<String, Pipeline>,
}

impl C8Kernels {
    pub(crate) fn build(gpu: &Gpu, insts: Vec<crate::specs::Instance>) -> Result<C8Kernels> {
        let mut seen = std::collections::HashSet::new();
        let insts: Vec<_> = insts.into_iter().filter(|i| seen.insert(i.host_name.clone())).collect();
        // (the expert-codec switch of the trellis header needs one codec: the C8 tensors' own)
        let pipes = crate::specs::build_for(gpu, &insts, &[crate::c8::Tag::C8.codec()])?;
        Ok(C8Kernels { pipes: insts.into_iter().map(|i| i.host_name).zip(pipes).collect() })
    }
    pub(crate) fn get(&self, src: &str, targs: &[(&'static str, TArg)]) -> Result<&Pipeline> {
        let h = crate::specs::spec(src).instance(targs, &[]).host_name;
        self.pipes.get(&h).ok_or_else(|| Error(format!("trellis pipeline {h} not built")))
    }
}

/// tensors of a trellis projection (2: a fused pair)
fn c8_nt(l: &QLin) -> usize {
    1 + (l.c8.unwrap().n0 < l.n) as usize
}

/// The trellis kernels of projection `l` read with input transform `xf` (kC8Rot), plain or with the inject epilogue.
fn c8_lin_instances(l: &QLin, xf: usize, inject: bool) -> Vec<crate::specs::Instance> {
    let Some(c) = l.c8 else { return Vec::new() };
    let sp = crate::specs::spec;
    let mut v = vec![sp("kC8Rot").instance(&t_c8rot(l.k, c8_nt(l), xf), &[])];
    for r in 1..=C8_ROWS {
        v.push(match inject {
            true => sp("kC8MvNInject").instance(&c8_mvn_inj_args(l.k, l.n, r, 8).0, &[]),
            false => sp("kC8MvN").instance(&c8_mvn_args(l.k, l.n, c.n0, r, 0).0, &[]),
        });
    }
    v
}

/// K/V of the MTP layer, [NKV][cap][row] each (rows of `kv.row_bytes()`: HD fp16 or INT8 + scales, crate::kv); row
/// t = MTP entry of base position t.
pub struct MtpCache {
    pub kc: Buffer,
    pub vc: Buffer,
    /// rows filled
    pub offset: usize,
    /// rows of each head block (the kernels' `CAP`)
    pub cap: usize,
    pub kv: KvCache,
    /// the sequence's region of the buffers (engine/seq.rs: the base KV pool's region): rows [base, base + limit)
    pub base: usize,
    pub limit: usize,
    /// the selected sequence's KV page table (the engine's; set by the backend with the sequence)
    pub pt: Option<Buffer>,
}

impl MtpCache {
    pub fn new(gpu: &Gpu, cap: usize, kv: KvCache) -> Result<MtpCache> {
        let n = NKV * cap * kv.row_bytes();
        let st = crate::mlock::Prio::State;
        Ok(MtpCache {
            kc: gpu.buffer_prio(n, st)?,
            vc: gpu.buffer_prio(n, st)?,
            offset: 0,
            cap,
            kv,
            base: 0,
            limit: cap,
            pt: None,
        })
    }
    /// K (paged: rows through [`MtpCache::pt_arg`]).
    pub fn k_arg(&self) -> Arg<'_> {
        Arg { buf: &self.kc, offset: 0 }
    }
    /// V (paged: rows through [`MtpCache::pt_arg`]).
    pub fn v_arg(&self) -> Arg<'_> {
        Arg { buf: &self.vc, offset: 0 }
    }
    /// The sequence's KV page table (int32, logical page -> physical page).
    pub fn pt_arg(&self) -> Arg<'_> {
        Arg::from(self.pt.as_ref().expect("MTP cache without a KV page table"))
    }
    /// The page table's host view (shared storage).
    pub fn pages(&self) -> Vec<u32> {
        let Some(b) = self.pt.as_ref() else { return Vec::new() };
        let n = self.limit >> crate::kv::page_log();
        // SAFETY: shared storage; the engine writes it only between commands
        unsafe { b.as_slice::<i32>()[..n].iter().map(|&p| p as u32).collect() }
    }
    /// Drops rows >= `offset` (chained drafts, rollback). Rows are overwritten by the next append.
    pub fn rewind(&mut self, offset: usize) {
        assert!(offset <= self.offset, "MTP cache rewind forward ({offset} > {})", self.offset);
        self.offset = offset;
    }
    pub fn reset(&mut self) {
        self.offset = 0;
    }
    /// Capacity `cap` (live context resizing): rows [0, offset) kept (offset must fit), one buffer at a time
    /// ([`Gpu::regrow`]).
    pub fn resize(&mut self, gpu: &Gpu, cap: usize) -> Result<()> {
        self.resize_keep(gpu, cap, self.offset)
    }

    /// As [`MtpCache::resize`], keeping rows [0, keep) of each head (several sequences: every region's rows).
    pub fn resize_keep(&mut self, gpu: &Gpu, cap: usize, keep: usize) -> Result<()> {
        if self.offset > cap || keep > cap {
            return Err(Error(format!("MTP cache holds {} rows, more than {cap}", self.offset.max(keep))));
        }
        let row = self.kv.row_bytes();
        for b in [&mut self.kc, &mut self.vc] {
            if let Some(n) = gpu.regrow(b, NKV, cap, row, keep, crate::mlock::Prio::State)? {
                *b = n;
            }
        }
        if self.limit == self.cap {
            self.limit = cap;
        }
        self.cap = cap;
        Ok(())
    }
}

/// One row of a multi-sequence step ([`MtpHead::step_multi`]): its input bus row, position and cache region.
#[derive(Clone, Copy)]
pub(crate) struct RowAt<'a> {
    bus: Arg<'a>,
    pos: usize,
    k: Arg<'a>,
    v: Arg<'a>,
    /// the row's sequence's KV page table
    pt: Arg<'a>,
}

/// A sequence's part of [`MtpHead::step_multi`]: its rows as in [`MtpHead::step`] with `Bus::Ext(bus, offset)`,
/// cache rows from `offset` of the shared cache buffers through the sequence's KV page table `pt`, the last row full
/// (+ logits) when `draft`.
pub struct HeadGroup<'a> {
    pub bus: (&'a Buffer, usize),
    pub pt: &'a Buffer,
    pub offset: usize,
    pub limit: usize,
    pub ids: &'a [u32],
    pub draft: bool,
}

/// Where the input bus rows of a step come from.
#[derive(Clone, Copy)]
pub enum Bus<'a> {
    /// fp16 rows of 8192 (the base pre-mixer residual bus), row r at `offset + r * 16384` bytes
    Ext(&'a Buffer, usize),
    /// rows of this head's previous step output, starting at that output's row `row`
    Prev(usize),
}

/// Options of the head (fixed at construction).
#[derive(Clone, Debug)]
pub struct HeadOpts {
    /// MTP KV cache capacity (positions)
    pub cap: usize,
    /// max rows per step (prefill chunk size)
    pub max_rows: usize,
    pub vocab_a: usize,
    /// format of the MTP KV cache ([`MtpCache::kv`] must match)
    pub kv: KvCache,
    /// the lm_head passed to the steps has trellis stages ([`LmHead::s1`] / [`LmHead::c8`]): their kernels are built
    pub lm_c8: bool,
    /// bits per weight of the trellis stage 1 ([`LmHead::s1_bits`]); 4 without one
    pub lm_s1_bits: usize,
}

/// Result of one step.
#[derive(Clone, Debug, Default)]
pub struct StepOut {
    /// per logits row (rows logits_from..S): (vocabulary-A index, token id) of the argmax
    pub argmax: Vec<(u32, u32)>,
    pub gpu_s: f64,
    pub wall_s: f64,
}

struct Act {
    emb: Buffer,
    en: Buffer,
    e: Buffer,
    hb: Buffer,
    hn: Buffer,
    dn: Buffer,
    bi: Buffer,
    mixed: Buffer,
    inj: Buffer,
    kv: Buffer,
    qg: Buffer,
    q: Buffer,
    og: Buffer,
    rl: Buffer,
    idx: Buffer,
    w: Buffer,
    sgu: Buffer,
    sh: Buffer,
    sg: Buffer,
    h: Buffer,
    y: Buffer,
    logits: Buffer,
    cand: Buffer,
    exact: Buffer,
    toks: Buffer,
    /// [log2(theta), 1 / sqrt(HD)]
    fc: Buffer,
    /// int32 table t[i] = i: row counts and positions are bound as offsets into it (no per-step writes)
    ntab: Buffer,
    dummy: Buffer,
    /// rotated MoE inputs of the expert store's kernels [MAXR][H]
    xh: Buffer,
    /// trellis projections: x' rows (kC8Rot; at most NS MAXR rows of H or MAXR of HC), the hyper up output
    /// [MAXR][HC], 1/rms per stream [MAXR][NS] f32, the lm_head's x' rows [2][MAXR][H]
    c8x: Buffer,
    c8up: Buffer,
    c8inv: Buffer,
    c8l: Buffer,
}

pub struct MtpHead {
    pub w: MtpWeights,
    k: Kernels,
    /// with the expert store mtp/experts/: its kernels (compiled for the store's part codecs)
    tmoe: Option<TrellisMoe>,
    /// with trellis projections or a trellis lm_head: their kernels
    c8k: Option<C8Kernels>,
    act: Act,
    bus: [Buffer; 2],
    /// which bus buffer holds the last step's output rows
    out: usize,
    pub opts: HeadOpts,
    mpr: usize,
    /// usage statistics (crate::stats): each pass's router top-k at its first row's slot in act.idx (else slot 0)
    stats: bool,
}

fn f16b(gpu: &Gpu, n: usize) -> Result<Buffer> {
    gpu.buffer(n * 2)
}
fn at(buf: &Buffer, off: usize) -> Arg<'_> {
    Arg { buf, offset: off }
}

type TArgs = Vec<(&'static str, TArg)>;

/// KV page template argument (`LP`, crate::kv::page_log)
fn lp() -> (&'static str, TArg) {
    ("LP", i(crate::kv::page_log()))
}

/// The kernels compiled for an MTP cache capacity (`CAP` template argument).
fn cap_instances(cap: usize, kv: KvCache) -> [Instance; 2] {
    let sp = specs::spec;
    let kq = ("KQ", i(kv.kq()));
    [
        sp("kMtpAttnPrep").instance(&[
            ("NH", i(NH)),
            ("NKV", i(NKV)),
            ("HD", i(HD)),
            ("RD", i(RD)),
            ("CAP", i(cap)),
            kq,
            lp(),
        ]),
        sp("kMtpSdpa").instance(&[("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD)), ("CAP", i(cap)), kq, lp()]),
    ]
}

/// int32 table t[i] = i for a cache of `cap` rows and steps of up to `mr` rows
fn ntab(cap: usize, mr: usize) -> Vec<i32> {
    (0..(cap + mr + 2 * MAXR + 8) as i32).collect()
}

/// rows per weight pass of the head's multi-row GEMVs (kMtpQmv, kMtpHyperUp): at most 2 (more rows per pass need
/// too many registers; the extra passes re-read the weights mostly from the cache)
fn mr_gemv(rows: usize) -> usize {
    mr_for(rows).min(2)
}
fn t_qmv(k: usize, n: usize, bits: usize, mr: usize, xm: usize, epi: usize) -> TArgs {
    vec![("K", i(k)), ("N", i(n)), ("BITS", i(bits)), ("MR", i(mr)), ("XM", i(xm)), ("EPI", i(epi))]
}
fn t_rms(axis: usize, xs: usize, ys: usize, wr: usize) -> TArgs {
    vec![("AXIS", i(axis)), ("XS", i(xs)), ("YS", i(ys)), ("WR", i(wr))]
}
fn t_hup(comb: bool, mr: usize) -> TArgs {
    vec![("K", i(256)), ("H", i(H)), ("NS", i(NS)), ("COMB", b(comb)), ("MR", i(mr))]
}

impl MtpHead {
    /// Loads the INT8 MTP weights and compiles the kernels (theta: RoPE base of the MTP layer, 1e7).
    pub fn new(gpu: &Gpu, weights: &std::path::Path, opts: HeadOpts, theta: f32) -> Result<MtpHead> {
        let t0 = Instant::now();
        let w = MtpWeights::load(gpu, weights)?;
        MtpHead::with_weights(gpu, w, Some(t0.elapsed().as_secs_f64()), opts, theta)
    }

    /// As [`MtpHead::new`] with weights already loaded (`tw`: their load time, None when read along with the engine).
    pub fn with_weights(gpu: &Gpu, w: MtpWeights, tw: Option<f64>, opts: HeadOpts, theta: f32) -> Result<MtpHead> {
        let v = opts.vocab_a;
        let nb = v.div_ceil(BLOCK);
        let mpr = nb * TOPK;
        let cap = opts.cap;
        let mut insts: Vec<Instance> = Vec::new();
        let sp = specs::spec;
        let qmv_shapes = [
            (2048, 2048, 8, 0, 0),
            (2048, 2048, 8, 0, 2),
            (8192, 256, 8, 0, 0),
            (2048, 1024, 8, 0, 0),
            (2048, 8192, 8, 0, 0),
            (4096, 2048, 8, 0, 1),
            (512, 2048, 8, 1, 0),
            (2048, v, 4, 0, 0),
            (2048, v, 8, 0, 0),
        ];
        for mr in [1, 2, 4, 8] {
            for &(k, n, bits, xm, epi) in &qmv_shapes {
                insts.push(sp("kMtpQmv").instance(&t_qmv(k, n, bits, mr, xm, epi)));
            }
            insts.push(sp("kMtpHyperUp").instance(&t_hup(true, mr)));
            insts.push(sp("kMtpHyperUp").instance(&t_hup(false, mr)));
        }
        for mr in [1, 4, 8] {
            insts.push(sp("kMtpExpA").instance(&[("MR", i(mr)), ("KE", i(KE))]));
            insts.push(sp("kMtpExpB").instance(&[("MR", i(mr))]));
        }
        insts.push(sp("kMtpRms").instance(&t_rms(H, H, H, 1)));
        insts.push(sp("kMtpRms").instance(&t_rms(HC, HC, HC, 1)));
        insts.push(sp("kMtpRms").instance(&t_rms(H, H, H, NS)));
        insts.push(sp("kMtpGemv").instance(&t_gemv(E, H)));
        insts.push(sp("kMtpGemv").instance(&t_gemv(NS, HC)));
        insts.push(sp("kMtpDot").instance(&[("K", i(H)), ("OUT_SIG", b(true))]));
        insts.extend(cap_instances(cap, opts.kv));
        insts.push(sp("kMtpRouter").instance(&[("E", i(E)), ("K", i(KE))]));
        insts.push(sp("kMtpCombine").instance(&[("H", i(H)), ("NS", i(NS)), ("KE", i(KE))]));
        insts.push(sp("kBlockTopkR").instance(&[("V", i(v)), ("BLOCK", i(BLOCK)), ("TOPK", i(TOPK))]));
        insts.push(sp("kMtpScatter").instance(&[("MPR", i(mpr)), ("VP", i(v))]));
        insts.push(sp("kMtpArgmax").instance(&[("V", i(v)), ("VP", i(v))]));
        for nl in 1..=MAXR {
            insts.push(sp("kQ8Rows").instance(&[
                ("K", i(H)),
                ("M", i(nl * mpr)),
                ("MPR", i(mpr)),
                ("OutT", t(Dtype::F16)),
            ]));
        }
        // trellis projections / lm_head
        let mut ci = c8_lin_instances(&w.fc_embedding, 0, false);
        ci.extend(c8_lin_instances(&w.fc_hidden, 0, false));
        if w.fc_hidden.c8.is_some() {
            insts.push(sp("kVAddTile").instance(&[("H", i(H)), ("NS", i(NS))]));
        }
        ci.extend(c8_lin_instances(&w.q_proj, 0, false));
        ci.extend(c8_lin_instances(&w.kv_proj, 0, false));
        ci.extend(c8_lin_instances(&w.o_proj, 0, true));
        ci.extend(c8_lin_instances(&w.shared_gate_up, 0, false));
        ci.extend(c8_lin_instances(&w.shared_down, 1, false));
        for h in [&w.attn_hc, &w.mlp_hc, &w.mixer] {
            ci.extend(c8_lin_instances(&h.down, 2, false));
            ci.extend(c8_lin_instances(&h.up, 3, false));
            if h.down.c8.is_some() {
                ci.push(crate::specs::spec("kC8HyperMix").instance(&t_c8mix(h.inject.is_some()), &[]));
            }
        }
        if opts.lm_c8 {
            let sp8 = crate::specs::spec;
            ci.push(sp8("kC8Rot").instance(&t_c8rot(H, 1, 0), &[]));
            for r in 1..=C8_ROWS {
                ci.push(sp8("kC8MvN").instance(&c8_mvn_args(H, v, v, r, opts.lm_s1_bits).0, &[]));
            }
            for nl in 1..=MAXR {
                for bits in 4..=8 {
                    ci.push(sp8("kC8RowsM").instance(&t_c8rows_m(nl * mpr, mpr, H, bits).0, &[]));
                }
            }
        }
        let tk = Instant::now();
        let k = Kernels::build(gpu, &insts)?;
        let c8k = if ci.is_empty() { None } else { Some(C8Kernels::build(gpu, ci)?) };
        let tmoe = match &w.experts {
            MtpExperts::Store(s) => Some(TrellisMoe::build(gpu, &s.codecs)?),
            MtpExperts::Int8 { .. } => None,
        };
        let tw = match tw {
            Some(t) => format!("in {t:.1} s"),
            None => "read with the engine".into(),
        };
        eprintln!(
            "MTP head: weights {:.2} GB {tw}{}, {} pipelines in {:.1} s",
            w.bytes() as f64 / 1e9,
            if tmoe.is_some() { " (experts: mtp/experts/)" } else { "" },
            k.len() + if tmoe.is_some() { 3 } else { 0 } + c8k.as_ref().map_or(0, |c| c.pipes.len()),
            tk.elapsed().as_secs_f64()
        );
        let mr = opts.max_rows.max(1);
        let fc: [f32; 2] = [theta.log2(), 1.0 / (HD as f32).sqrt()];
        let ntab = ntab(cap, mr);
        let act = Act {
            emb: f16b(gpu, mr * H)?,
            en: f16b(gpu, MAXR * H)?,
            e: f16b(gpu, MAXR * H)?,
            hb: f16b(gpu, MAXR * HC)?,
            hn: f16b(gpu, MAXR * HC)?,
            dn: f16b(gpu, MAXR * 256)?,
            bi: f16b(gpu, MAXR * NS)?,
            mixed: f16b(gpu, MAXR * H)?,
            inj: f16b(gpu, MAXR * NS)?,
            kv: f16b(gpu, MAXR * 2 * NKV * HD)?,
            qg: f16b(gpu, MAXR * NH * 2 * HD)?,
            q: f16b(gpu, MAXR * NH * HD)?,
            og: f16b(gpu, MAXR * NH * HD)?,
            rl: f16b(gpu, MAXR * E)?,
            idx: gpu.buffer(if crate::stats::on() { mr.max(MAXR) } else { MAXR } * KE * 4)?,
            w: f16b(gpu, MAXR * KE)?,
            sgu: f16b(gpu, MAXR * 2 * I)?,
            sh: f16b(gpu, MAXR * H)?,
            sg: f16b(gpu, MAXR)?,
            h: f16b(gpu, MAXR * KE * I)?,
            y: f16b(gpu, MAXR * KE * H)?,
            logits: f16b(gpu, MAXR * v)?,
            cand: gpu.buffer(MAXR * mpr * 4)?,
            exact: f16b(gpu, MAXR * mpr)?,
            toks: gpu.buffer(mr * 2 * 4)?,
            fc: gpu.buffer_from(&fc)?,
            ntab: gpu.buffer_from(&ntab)?,
            dummy: gpu.buffer(256)?,
            xh: f16b(gpu, MAXR * H)?,
            c8x: f16b(gpu, MAXR * HC)?,
            c8up: f16b(gpu, MAXR * HC)?,
            c8inv: gpu.buffer(MAXR * NS * 4)?,
            c8l: f16b(gpu, 2 * MAXR * H)?,
        };
        let bus = [f16b(gpu, mr * HC)?, f16b(gpu, mr * HC)?];
        Ok(MtpHead { w, k, tmoe, c8k, act, bus, out: 1, opts, mpr, stats: crate::stats::on() })
    }

    /// Switches to MTP cache capacity `cap` (live context resizing): compiles the capacity's attention kernels (kept
    /// with the earlier ones) and resizes the position table. The cache itself: [`MtpCache::resize`].
    pub fn set_capacity(&mut self, gpu: &Gpu, cap: usize) -> Result<()> {
        self.k.extend(gpu, &cap_instances(cap, self.opts.kv))?;
        let t = ntab(cap, self.opts.max_rows.max(1));
        if self.act.ntab.len() != t.len() * 4 {
            let new = gpu.buffer_from(&t)?;
            gpu.unpin(&self.act.ntab);
            self.act.ntab = new;
        }
        self.opts.cap = cap;
        Ok(())
    }

    fn nt(&self, n: usize) -> Arg<'_> {
        at(&self.act.ntab, 4 * n)
    }
    fn wa(&self, off: usize) -> Arg<'_> {
        self.w.arg(off)
    }

    fn d(
        &self,
        enc: &dyn Enc,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.k.get(src, targs)?, args, grid, tg)
    }

    /// y = W x for `rows` input rows (kMtpQmv); a0 / a1 epilogue inputs.
    #[allow(clippy::too_many_arguments)]
    fn qmv(
        &self,
        enc: &dyn Enc,
        w: [Arg; 3],
        k: usize,
        n: usize,
        bits: usize,
        xm: usize,
        epi: usize,
        x: Arg,
        a0: Option<Arg>,
        a1: Option<Arg>,
        y: Arg,
        rows: usize,
    ) -> Result<()> {
        let mr = mr_gemv(rows);
        let dm = Arg::from(&self.act.dummy);
        let args = [w[0], w[1], w[2], x, a0.unwrap_or(dm), a1.unwrap_or(dm), self.nt(rows), y];
        self.d(enc, "kMtpQmv", &t_qmv(k, n, bits, mr, xm, epi), &args, [32, n / 4, rows.div_ceil(mr)], [32, 2, 1])
    }
    fn ql(&self, l: &QLin) -> [Arg<'_>; 3] {
        [self.wa(l.w), self.wa(l.s), self.wa(l.b)]
    }

    fn c8d(
        &self,
        enc: &dyn Enc,
        src: &str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
    ) -> Result<()> {
        let k = self.c8k.as_ref().ok_or_else(|| Error("MTP: trellis kernels not built".into()))?;
        enc.dispatch(k.get(src, targs)?, args, grid, [256, 1, 1])
    }

    /// x' of `rows` rows of `x` for the trellis projection `l` (kC8Rot, input transform `xf`; `nw` / `inv`: the hyper
    /// norm and the 1/rms output of xf 2) into act.c8x, between barriers.
    #[allow(clippy::too_many_arguments)]
    fn c8_rot(&self, enc: &dyn Enc, l: &QLin, xf: usize, x: Arg, nw: Arg, inv: Arg, rows: usize) -> Result<()> {
        let nt = c8_nt(l);
        let args = [x, self.wa(l.c8.unwrap().sg), nw, Arg::from(&self.act.c8x), inv];
        enc.barrier();
        self.c8d(enc, "kC8Rot", &t_c8rot(l.k, nt, xf), &args, [nt * 256, rows, 1])?;
        enc.barrier();
        Ok(())
    }

    /// y [rows][N] = W x' of the x' rows in act.c8x (kC8MvN in dispatches of up to C8_ROWS rows; `y` row stride N).
    fn c8_mv(&self, enc: &dyn Enc, l: &QLin, y: Arg, rows: usize) -> Result<()> {
        let c = l.c8.unwrap();
        for c0 in (0..rows).step_by(C8_ROWS) {
            let r = C8_ROWS.min(rows - c0);
            let (t, g) = c8_mvn_args(l.k, l.n, c.n0, r, 0);
            let xo = at(&self.act.c8x, c0 * c8_nt(l) * l.k * 2);
            let yo = Arg { buf: y.buf, offset: y.offset + c0 * l.n * 2 };
            self.c8d(enc, "kC8MvN", &t, &[self.wa(l.w), self.wa(l.s), xo, yo], g)?;
        }
        Ok(())
    }

    /// y = W x of `rows` input rows with kMtpQmv's input transform `xm` and epilogue `epi` (a0 / a1 its inputs): INT8
    /// kMtpQmv, or the trellis kernels (EPI 1: kC8MvNInject; EPI 2: kC8MvN, then the tile add kVAddTile).
    #[allow(clippy::too_many_arguments)]
    fn lin(
        &self,
        enc: &dyn Enc,
        l: &QLin,
        xm: usize,
        epi: usize,
        x: Arg,
        a0: Option<Arg>,
        a1: Option<Arg>,
        y: Arg,
        rows: usize,
    ) -> Result<()> {
        if l.c8.is_none() {
            return self.qmv(enc, self.ql(l), l.k, l.n, 8, xm, epi, x, a0, a1, y, rows);
        }
        let dm = Arg::from(&self.act.dummy);
        self.c8_rot(enc, l, xm, x, dm, dm, rows)?;
        match epi {
            1 => {
                let (h0, inj) = (a0.unwrap(), a1.unwrap());
                for c0 in (0..rows).step_by(C8_ROWS) {
                    let r = C8_ROWS.min(rows - c0);
                    let (t, g) = c8_mvn_inj_args(l.k, l.n, r, 8);
                    let xo = at(&self.act.c8x, c0 * l.k * 2);
                    let ho = Arg { buf: h0.buf, offset: h0.offset + c0 * NS * l.n * 2 };
                    let io = Arg { buf: inj.buf, offset: inj.offset + c0 * NS * 2 };
                    let yo = Arg { buf: y.buf, offset: y.offset + c0 * NS * l.n * 2 };
                    self.c8d(enc, "kC8MvNInject", &t, &[self.wa(l.w), self.wa(l.s), xo, ho, io, yo], g)?;
                }
                Ok(())
            }
            2 => {
                self.c8_mv(enc, l, y, rows)?;
                enc.barrier();
                let ta: TArgs = vec![("H", i(H)), ("NS", i(NS))];
                self.d(enc, "kVAddTile", &ta, &[a0.unwrap(), y], [H, rows, 1], [256, 1, 1])
            }
            _ => self.c8_mv(enc, l, y, rows),
        }
    }

    fn rms(&self, enc: &dyn Enc, x: Arg, w: usize, y: Arg, axis: usize, rows: usize, wr: usize) -> Result<()> {
        let tg = rms_tg(axis);
        self.d(enc, "kMtpRms", &t_rms(axis, axis, axis, wr), &[x, self.wa(w), y], [tg * rows, 1, 1], [tg, 1, 1])
    }

    fn gemv(&self, enc: &dyn Enc, w: Arg, n: usize, k: usize, x: Arg, y: Arg, rows: usize) -> Result<()> {
        let c = specs::gemv_cfg(n, k);
        let ntg = n.div_ceil(c[0] * c[2] * c[4]);
        self.d(enc, "kMtpGemv", &t_gemv(n, k), &[w, x, y], [ntg * 32 * rows, c[1], c[0]], [32, c[1], c[0]])
    }

    /// Hyper-connection (reference Model::hyper) of `rows` bus rows at hx -> act.mixed[0..rows]
    /// (+ act.inj when combine). Ends with a barrier.
    fn hyper(&self, enc: &dyn Enc, hw: &HyperW, hx: Arg, rows: usize) -> Result<()> {
        let a = &self.act;
        if hw.down.c8.is_some() {
            return self.hyper_c8(enc, hw, hx, rows);
        }
        self.rms(enc, hx, hw.norm, Arg::from(&a.hn), H, NS * rows, NS)?;
        enc.barrier();
        self.qmv(enc, self.ql(&hw.down), HC, 256, 8, 0, 0, Arg::from(&a.hn), None, None, Arg::from(&a.dn), rows)?;
        if let Some(inj) = hw.inject {
            self.gemv(enc, self.wa(inj), NS, HC, Arg::from(&a.hn), Arg::from(&a.bi), rows)?;
        }
        enc.barrier();
        let comb = hw.inject.is_some();
        let mr = mr_gemv(rows);
        let u = &hw.up;
        let args = [
            self.wa(u.w),
            self.wa(u.s),
            self.wa(u.b),
            Arg::from(&a.dn),
            Arg::from(&a.hn),
            Arg::from(if comb { &a.bi } else { &a.dummy }),
            self.nt(rows),
            Arg::from(&a.mixed),
            Arg::from(if comb { &a.inj } else { &a.dummy }),
        ];
        self.d(enc, "kMtpHyperUp", &t_hup(comb, mr), &args, [32, H, rows.div_ceil(mr)], [32, 2, 1])?;
        enc.barrier();
        Ok(())
    }

    /// [`MtpHead::hyper`] of a trellis down / up: x' of hn (rms per stream inside the rotation, 1/rms into act.c8inv),
    /// down, x' of the activation, up into act.c8up, then the mix (kC8HyperMix). hn itself (kMtpRms) only feeds the
    /// inject GEMV. Ends with a barrier.
    fn hyper_c8(&self, enc: &dyn Enc, hw: &HyperW, hx: Arg, rows: usize) -> Result<()> {
        let a = &self.act;
        let dm = Arg::from(&a.dummy);
        if hw.inject.is_some() {
            self.rms(enc, hx, hw.norm, Arg::from(&a.hn), H, NS * rows, NS)?;
        }
        self.c8_rot(enc, &hw.down, 2, hx, self.wa(hw.norm), Arg::from(&a.c8inv), rows)?;
        self.c8_mv(enc, &hw.down, Arg::from(&a.dn), rows)?;
        if let Some(inj) = hw.inject {
            self.gemv(enc, self.wa(inj), NS, HC, Arg::from(&a.hn), Arg::from(&a.bi), rows)?;
        }
        self.c8_rot(enc, &hw.up, 3, Arg::from(&a.dn), dm, dm, rows)?;
        self.c8_mv(enc, &hw.up, Arg::from(&a.c8up), rows)?;
        enc.barrier();
        let comb = hw.inject.is_some();
        let args = [
            Arg::from(&a.c8up),
            hx,
            self.wa(hw.norm),
            Arg::from(&a.c8inv),
            Arg::from(if comb { &a.bi } else { &a.dummy }),
            Arg::from(&a.mixed),
            Arg::from(if comb { &a.inj } else { &a.dummy }),
        ];
        self.c8d(enc, "kC8HyperMix", &t_c8mix(comb), &args, [H, rows, 1])?;
        enc.barrier();
        Ok(())
    }

    /// lm_head stage 1 of the `nl` rows of act.mixed into act.logits: the 4-bit copy, or the trellis `s1` (x' rows
    /// at act.c8l; the rows1 stage 2's own x' MAXR H halves further on unless both share the signs).
    fn lm_stage1(&self, enc: &dyn Enc, lm: &LmHead, nl: usize) -> Result<()> {
        let a = &self.act;
        let (x, dm, v) = (Arg::from(&a.mixed), Arg::from(&a.dummy), lm.vocab_a);
        if lm.s1.is_none() && lm.c8.is_none() {
            return self.qmv(enc, [lm.w4, lm.s4, lm.b4], H, v, 4, 0, 0, x, None, None, Arg::from(&a.logits), nl);
        }
        enc.barrier();
        if let Some(s1) = lm.s1 {
            self.c8d(enc, "kC8Rot", &t_c8rot(H, 1, 0), &[x, s1[2], dm, Arg::from(&a.c8l), dm], [256, nl, 1])?;
        }
        if let (Some(c8), false) = (lm.c8, lm.s1.is_some() && lm.share) {
            let x2 = at(&a.c8l, MAXR * H * 2);
            self.c8d(enc, "kC8Rot", &t_c8rot(H, 1, 0), &[x, c8[2], dm, x2, dm], [256, nl, 1])?;
        }
        enc.barrier();
        let Some(s1) = lm.s1 else {
            return self.qmv(enc, [lm.w4, lm.s4, lm.b4], H, v, 4, 0, 0, x, None, None, Arg::from(&a.logits), nl);
        };
        for c0 in (0..nl).step_by(C8_ROWS) {
            let r = C8_ROWS.min(nl - c0);
            let (t, g) = c8_mvn_args(H, v, v, r, lm.s1_bits);
            let args = [s1[0], s1[1], at(&a.c8l, c0 * H * 2), at(&a.logits, c0 * v * 2)];
            self.c8d(enc, "kC8MvN", &t, &args, g)?;
        }
        Ok(())
    }

    /// lm_head stage 2: the exact logits of the `m` candidates act.cand of act.mixed (INT8 kQ8Rows or trellis
    /// kC8RowsM) into act.exact.
    fn lm_stage2(&self, enc: &dyn Enc, lm: &LmHead, m: usize) -> Result<()> {
        let a = &self.act;
        if let Some(c8) = lm.c8 {
            let x2 = at(&a.c8l, if lm.s1.is_some() && lm.share { 0 } else { MAXR * H * 2 });
            let (t, g) = t_c8rows_m(m, self.mpr, H, lm.rescore_bits);
            return self.c8d(enc, "kC8RowsM", &t, &[c8[0], c8[1], x2, Arg::from(&a.cand), Arg::from(&a.exact)], g);
        }
        let tq: TArgs = vec![("K", i(H)), ("M", i(m)), ("MPR", i(self.mpr)), ("OutT", t(Dtype::F16))];
        let args = [Arg::from(&a.mixed), lm.w8, lm.s8, lm.b8, Arg::from(&a.cand), Arg::from(&a.exact)];
        self.d(enc, "kQ8Rows", &tq, &args, [m.div_ceil(8) * 256, 1, 1], [256, 1, 1])
    }

    /// Encodes one pass: rows [r0, r1) of the step (<= MAXR), full rows from `f`, logits rows from `l` (absolute).
    /// `plan`: rows of several sequences (one pass, r0 = 0): per row its bus row, position and cache region (the
    /// per-row stages bind them; every row's arithmetic is the single-sequence step's).
    #[allow(clippy::too_many_arguments)]
    fn encode_pass(
        &self,
        enc: &dyn Enc,
        lm: &LmHead,
        cache: &MtpCache,
        bus_in: Arg,
        out: &Buffer,
        r0: usize,
        r1: usize,
        f: usize,
        l: usize,
        plan: Option<&[RowAt]>,
    ) -> Result<()> {
        let a = &self.act;
        let w = &self.w;
        let n = r1 - r0;
        let ix = at(&a.idx, if self.stats { r0 * KE * 4 } else { 0 });
        let bin = Arg { buf: bus_in.buf, offset: bus_in.offset + r0 * HC * 2 };
        let hx = at(out, r0 * HC * 2);
        // e = fc_embedding(rms(emb)); h = rms(bus) (one RMS over the 8192-wide bus)
        self.rms(enc, at(&a.emb, r0 * H * 2), w.pre_fc_norm_embedding, Arg::from(&a.en), H, n, 1)?;
        match plan {
            None => self.rms(enc, bin, w.pre_fc_norm_hidden, Arg::from(&a.hb), HC, n, 1)?,
            Some(p) => {
                for (r, x) in p.iter().enumerate() {
                    self.rms(enc, x.bus, w.pre_fc_norm_hidden, at(&a.hb, r * HC * 2), HC, 1, 1)?;
                }
            }
        }
        enc.barrier();
        self.lin(enc, &w.fc_embedding, 0, 0, Arg::from(&a.en), None, None, Arg::from(&a.e), n)?;
        enc.barrier();
        // h = fc_hidden(h) per stream + tile(e) -> the step's output bus rows (updated in place below)
        self.lin(enc, &w.fc_hidden, 0, 2, Arg::from(&a.hb), Some(Arg::from(&a.e)), None, hx, NS * n)?;
        enc.barrier();
        // attention: K/V of all rows, queries of the full rows
        self.hyper(enc, &w.attn_hc, hx, n)?;
        let fr = f.clamp(r0, r1) - r0;
        let nf = n - fr;
        self.lin(enc, &w.kv_proj, 0, 0, Arg::from(&a.mixed), None, None, Arg::from(&a.kv), n)?;
        if nf > 0 {
            let qg = at(&a.qg, fr * NH * 2 * HD * 2);
            self.lin(enc, &w.q_proj, 0, 0, at(&a.mixed, fr * H * 2), None, None, qg, nf)?;
        }
        enc.barrier();
        let cap = cache.cap;
        let kq = ("KQ", i(cache.kv.kq()));
        let tp: TArgs = vec![("NH", i(NH)), ("NKV", i(NKV)), ("HD", i(HD)), ("RD", i(RD)), ("CAP", i(cap)), kq, lp()];
        if let Some(p) = plan {
            for (r, x) in p.iter().enumerate() {
                let args = [
                    at(&a.qg, r * NH * 2 * HD * 2),
                    at(&a.kv, r * 2 * NKV * HD * 2),
                    self.wa(w.q_norm),
                    self.wa(w.k_norm),
                    self.nt(x.pos),
                    at(&a.fc, 0),
                    x.pt,
                    at(&a.q, r * NH * HD * 2),
                    x.k,
                    x.v,
                ];
                self.d(enc, "kMtpAttnPrep", &tp, &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
            }
        } else {
            let args = [
                Arg::from(&a.qg),
                Arg::from(&a.kv),
                self.wa(w.q_norm),
                self.wa(w.k_norm),
                self.nt(cache.offset + r0),
                at(&a.fc, 0),
                cache.pt_arg(),
                Arg::from(&a.q),
                cache.k_arg(),
                cache.v_arg(),
            ];
            self.d(enc, "kMtpAttnPrep", &tp, &args, [(NH + NKV) * 64, n, 1], [64, 1, 1])?;
        }
        enc.barrier();
        if nf == 0 {
            return Ok(());
        }
        let ts: TArgs = vec![("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD)), ("CAP", i(cap)), kq, lp()];
        if let Some(p) = plan {
            for (r, x) in p.iter().enumerate().skip(fr) {
                let args = [
                    at(&a.q, r * NH * HD * 2),
                    x.k,
                    x.v,
                    at(&a.qg, r * NH * 2 * HD * 2),
                    self.nt(x.pos + 1),
                    at(&a.fc, 4),
                    x.pt,
                    at(&a.og, r * NH * HD * 2),
                ];
                self.d(enc, "kMtpSdpa", &ts, &args, [NH * 1024, 1, 1], [1024, 1, 1])?;
            }
        } else {
            let args = [
                at(&a.q, fr * NH * HD * 2),
                cache.k_arg(),
                cache.v_arg(),
                at(&a.qg, fr * NH * 2 * HD * 2),
                self.nt(cache.offset + r0 + fr + 1),
                at(&a.fc, 4),
                cache.pt_arg(),
                at(&a.og, fr * NH * HD * 2),
            ];
            self.d(enc, "kMtpSdpa", &ts, &args, [NH * 1024, nf, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        let hf = at(out, (r0 + fr) * HC * 2);
        self.lin(enc, &w.o_proj, 0, 1, at(&a.og, fr * NH * HD * 2), Some(hf), Some(at(&a.inj, fr * NS * 2)), hf, nf)?;
        enc.barrier();
        // MoE over the full rows (relative rows 0..nf from here)
        self.hyper(enc, &w.mlp_hc, hf, nf)?;
        self.gemv(enc, self.wa(w.router), E, H, Arg::from(&a.mixed), Arg::from(&a.rl), nf)?;
        self.lin(enc, &w.shared_gate_up, 0, 0, Arg::from(&a.mixed), None, None, Arg::from(&a.sgu), nf)?;
        self.d(
            enc,
            "kMtpDot",
            &[("K", i(H)), ("OUT_SIG", b(true))],
            &[Arg::from(&a.mixed), self.wa(w.shared_gate), Arg::from(&a.sg)],
            [512 * nf, 1, 1],
            [512, 1, 1],
        )?;
        enc.barrier();
        self.d(
            enc,
            "kMtpRouter",
            &[("E", i(E)), ("K", i(KE))],
            &[Arg::from(&a.rl), ix, Arg::from(&a.w)],
            [E * nf, 1, 1],
            [E, 1, 1],
        )?;
        self.lin(enc, &w.shared_down, 1, 0, Arg::from(&a.sgu), None, None, Arg::from(&a.sh), nf)?;
        enc.barrier();
        let p = nf * KE;
        match (&w.experts, &self.tmoe) {
            (MtpExperts::Int8 { gate_up: eg, down: ed }, _) => {
                let mr = mr_for(nf);
                let args = [Arg::from(&a.mixed), ix, self.wa(eg.w), self.wa(eg.s), self.wa(eg.b), Arg::from(&a.h)];
                self.d(enc, "kMtpExpA", &[("MR", i(mr)), ("KE", i(KE))], &args, [(I / 16) * 256, p, 1], [256, 1, 1])?;
                enc.barrier();
                let args = [Arg::from(&a.h), ix, self.wa(ed.w), self.wa(ed.s), self.wa(ed.b), Arg::from(&a.y)];
                self.d(enc, "kMtpExpB", &[("MR", i(mr))], &args, [(H / 32) * 256, p, 1], [256, 1, 1])?;
            }
            (MtpExperts::Store(s), Some(k)) => {
                k.encode(enc, &s.bank, Arg::from(&a.mixed), nf, ix, &a.xh, &a.h, &a.y)?;
            }
            (MtpExperts::Store(_), None) => unreachable!("expert store kernels are built with the head"),
        }
        enc.barrier();
        let args = [Arg::from(&a.y), Arg::from(&a.w), Arg::from(&a.sh), Arg::from(&a.sg), Arg::from(&a.inj), hf, hf];
        self.d(enc, "kMtpCombine", &[("H", i(H)), ("NS", i(NS)), ("KE", i(KE))], &args, [H, nf, 1], [256, 1, 1])?;
        enc.barrier();
        // final mixer + lm_head over the logits rows
        let lr = l.clamp(r0 + fr, r1) - r0;
        let nl = n - lr;
        if nl == 0 {
            return Ok(());
        }
        self.hyper(enc, &w.mixer, at(out, (r0 + lr) * HC * 2), nl)?;
        let v = lm.vocab_a;
        let toks = at(&a.toks, (r0 + lr) * 2 * 4);
        self.lm_stage1(enc, lm, nl)?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TArgs = vec![("V", i(v)), ("BLOCK", i(BLOCK)), ("TOPK", i(TOPK))];
        // radix-select top-k
        self.d(enc, "kBlockTopkR", &tb, &[Arg::from(&a.logits), Arg::from(&a.cand)], [nb * 256, nl, 1], [256, 1, 1])?;
        enc.barrier();
        let m = nl * self.mpr;
        self.lm_stage2(enc, lm, m)?;
        enc.barrier();
        let tsc: TArgs = vec![("MPR", i(self.mpr)), ("VP", i(v))];
        self.d(
            enc,
            "kMtpScatter",
            &tsc,
            &[Arg::from(&a.exact), Arg::from(&a.cand), Arg::from(&a.logits)],
            [m, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        self.d(
            enc,
            "kMtpArgmax",
            &[("V", i(v)), ("VP", i(v))],
            &[Arg::from(&a.logits), lm.vmap, toks],
            [1024, nl, 1],
            [1024, 1, 1],
        )?;
        Ok(())
    }

    /// [`MtpHead::step`] for several sequences in one pass (merged decode passes): group g's rows as its own step
    /// with `full_from = logits_from = n - 1` (draft) or `n` (K/V only), bus rows from its base pass rows, K/V
    /// appended at its cache rows (shared buffers `cache.kc / vc`, region `base`, rows from `offset`); every row's
    /// arithmetic is that of its own step. At most [`MAXR`] rows in all. Returns the draft (argmax token) of each
    /// draft group (None for the others) and the GPU time. The caller advances each group's cache offset by its
    /// rows. The output bus rows are in the pass's row order (no chained draft continues from them).
    pub fn step_multi(
        &mut self,
        gpu: &Gpu,
        lm: &LmHead,
        emb: &dyn Embeddings,
        cache: &MtpCache,
        groups: &[HeadGroup],
    ) -> Result<(Vec<Option<u32>>, f64)> {
        if groups.is_empty() || groups.iter().any(|x| x.ids.is_empty()) {
            return Err(Error("MTP step_multi: a group without rows".into()));
        }
        // rows: the K/V-only rows of every group, then the full rows (last row of each draft group)
        let mut kvr: Vec<(usize, usize)> = Vec::new();
        let mut fullr: Vec<(usize, usize)> = Vec::new();
        for (g, x) in groups.iter().enumerate() {
            let n = x.ids.len();
            if n == 0 || x.offset + n > x.limit || cache.cap != self.opts.cap || cache.kv != self.opts.kv {
                return Err(Error(format!("MTP step_multi: group {g} has {n} rows at {} of {}", x.offset, x.limit)));
            }
            let nk = if x.draft { n - 1 } else { n };
            kvr.extend((0..nk).map(|j| (g, j)));
            if x.draft {
                fullr.push((g, n - 1));
            }
        }
        let order: Vec<(usize, usize)> = kvr.iter().chain(&fullr).copied().collect();
        let s = order.len();
        if s > MAXR || s > self.opts.max_rows {
            return Err(Error(format!("MTP step_multi: {s} rows > {MAXR}")));
        }
        if lm.vocab_a != self.opts.vocab_a {
            return Err(Error("MTP head built for another vocabulary size".into()));
        }
        let ids: Vec<u32> = order.iter().map(|&(g, j)| groups[g].ids[j]).collect();
        // SAFETY: the GPU is idle between steps
        emb.embed_rows(&ids, &mut unsafe { self.act.emb.as_mut_slice::<u16>() }[..s * H])?;
        let plan: Vec<RowAt> = order
            .iter()
            .map(|&(g, j)| {
                let x = &groups[g];
                RowAt {
                    bus: Arg { buf: x.bus.0, offset: x.bus.1 + j * HC * 2 },
                    pos: x.offset + j,
                    k: Arg { buf: &cache.kc, offset: 0 },
                    v: Arg { buf: &cache.vc, offset: 0 },
                    pt: Arg::from(x.pt),
                }
            })
            .collect();
        let out_idx = 1 - self.out;
        if groups.iter().any(|x| std::ptr::eq(x.bus.0, &self.bus[out_idx])) {
            return Err(Error("MTP step_multi: input bus aliases the output bus".into()));
        }
        let out = &self.bus[out_idx];
        let f = kvr.len();
        let bin = plan.first().map(|p| p.bus).unwrap();
        let tm = gpu.run_concurrent(|enc| self.encode_pass(enc, lm, cache, bin, out, 0, s, f, f, Some(&plan)))?;
        self.out = out_idx;
        let mut drafts = vec![None; groups.len()];
        if !fullr.is_empty() {
            let tk = self.act.toks.to_vec::<i32>();
            for (i, &(g, _)) in fullr.iter().enumerate() {
                drafts[g] = Some(tk[2 * (f + i) + 1] as u32);
            }
        }
        Ok((drafts, tm.seconds))
    }

    /// One MTP pass over `ids.len()` rows: row r takes bus row r and the token `ids[r]` that entered after it (the
    /// base's next token, or the previous draft), appends its K/V at cache row `cache.offset + r`. Rows >= `full_from`
    /// run the whole layer (their output bus rows are valid afterwards), rows >= `logits_from` also the
    /// mixer + lm_head (argmax returned in row order). Advances `cache.offset` by the row count.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        gpu: &Gpu,
        lm: &LmHead,
        emb: &dyn Embeddings,
        cache: &mut MtpCache,
        bus: Bus,
        ids: &[u32],
        full_from: usize,
        logits_from: usize,
    ) -> Result<StepOut> {
        let t0 = Instant::now();
        let s = ids.len();
        if s == 0 {
            return Ok(StepOut::default());
        }
        if s > self.opts.max_rows {
            return Err(Error(format!("MTP step: {s} rows > max_rows {}", self.opts.max_rows)));
        }
        if cache.offset + s > cache.limit || cache.cap != self.opts.cap || cache.kv != self.opts.kv {
            return Err(Error(format!(
                "MTP cache full or wrong capacity / format ({} + {s} rows, cap {}, {})",
                cache.offset, cache.cap, cache.kv
            )));
        }
        if lm.vocab_a != self.opts.vocab_a {
            return Err(Error("MTP head built for another vocabulary size".into()));
        }
        let logits_from = logits_from.max(full_from);
        // SAFETY: the GPU is idle between steps
        emb.embed_rows(ids, &mut unsafe { self.act.emb.as_mut_slice::<u16>() }[..s * H])?;
        let (bin_buf, bin_off, out_idx): (&Buffer, usize, usize) = match bus {
            Bus::Ext(b, off) => (b, off, 1 - self.out),
            Bus::Prev(row) => (&self.bus[self.out], row * HC * 2, 1 - self.out),
        };
        let bin = Arg { buf: bin_buf, offset: bin_off };
        if std::ptr::eq(bin.buf, &self.bus[out_idx]) {
            return Err(Error("MTP step: input bus aliases the output bus".into()));
        }
        let out = &self.bus[out_idx];
        let mut passes = Vec::new();
        let mut r0 = 0;
        while r0 < s {
            // logits rows must stay in one pass (the logits buffer holds one pass)
            let mut r1 = (r0 + MAXR).min(s);
            if logits_from > r0 && logits_from < r1 && s - logits_from <= MAXR && r1 < s {
                r1 = logits_from;
            }
            passes.push((r0, r1));
            r0 = r1;
        }
        let encode = |enc: &dyn Enc| -> Result<()> {
            for &(r0, r1) in &passes {
                self.encode_pass(enc, lm, cache, bin, out, r0, r1, full_from, logits_from, None)?;
                enc.barrier();
            }
            Ok(())
        };
        let tm = gpu.run_concurrent(|enc| encode(enc))?;
        if self.stats {
            // the MoE ran for the full rows of each pass (relative rows 0..nf at the pass's slot)
            let ix = self.act.idx.to_vec::<i32>();
            for &(r0, r1) in &passes {
                let nf = r1 - full_from.clamp(r0, r1);
                crate::stats::mtp_experts(&ix[r0 * KE..(r0 + nf) * KE]);
            }
        }
        self.out = out_idx;
        cache.offset += s;
        let mut argmax = Vec::new();
        if logits_from < s {
            let tk = self.act.toks.to_vec::<i32>();
            for r in logits_from..s {
                argmax.push((tk[2 * r] as u32, tk[2 * r + 1] as u32));
            }
        }
        Ok(StepOut { argmax, gpu_s: tm.seconds, wall_s: t0.elapsed().as_secs_f64() })
    }
}
