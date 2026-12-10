//! Speculative verify pass of the engine: S <= 4 tokens through all 40 layers in one command buffer, every row's
//! arithmetic identical to a decode step of that token (so greedy decoding with MTP equals greedy decoding without),
//! plus the per-token state slots the commit of a prefix needs (src/mtp/rollback.rs), and [`SpecBase`] for
//! `mtp::cycle`.
//!
//! Per layer the weight-heavy parts run multi-row (weights read once for the S rows): the INT8 linears through
//! `kMtpQmv` (per row = MLX qmv_fast = the decode kQmv) and `kVQmvInjS` (out_proj / o_proj + inject, split-K), the
//! hyper-connections through `kVQmvSplitHn` (RMS + down + the up input's silu, split-K) + kGemvHn per row +
//! `kVHyperUpW` (= the decode kQmvHyperDown / kGemvHn / kQmvHyperUp, which are exact fusions of the same ops), the
//! fp16 linears through `kVGemvM` / `kMtpGemv` (MLX gemv per row; the router per row with the decode kGemvF16), the
//! DeltaNet steps of the S rows through `kVDeltaStep`, routed experts through `kVExpA` / `kVExpB` for S = 2 (one
//! trellis decode per distinct expert for both rows) or the decode kernels kExpA / kExpB over the 8 S (row, expert)
//! pairs, the two-stage lm_head through `kMtpQmv` 4-bit + `kPenTopk` + `kQ8Rows` + `kMtpScatter` + `kPenArgmax` (with the
//! presence penalty, engine/penalty.rs).
//! Everything else per token (attention, indexer, PLE conv, MoE combine, FP16 expert) uses the decode kernels row by
//! row with per-row parameters.
//!
//! State slots: the DeltaNet recurrent state of the last row S - 1 is written in place (the committed state when every
//! row is kept, the common case: no copy), row t < S - 1 writes scratch slot t; conv and PLE states: row 0 like a
//! decode step (ping-pong to parity 1 - par), rows r >= 1 scratch slot r - 1. `commit(keep)` copies (GPU blit) the
//! DeltaNet scratch slot keep - 1 when keep < S (~60 MB) and the conv / PLE scratch slot keep - 2 when keep >= 2
//! (~1.6 MB), sets the position / parity, and rewinds the n-gram context. KV / indexer rows past the kept prefix are
//! stale and overwritten later; indexer group keys completed by rejected tokens are recomputed when their 4th token is
//! consumed again.
use super::*;
use crate::mtp::cycle::{BusView, SpecBase};

#[path = "multi.rs"]
pub mod multi;
use crate::mtp::rollback;
use crate::mtp::specs::{self as ms, Kernels};

/// Max rows of a verify pass (rows of one sequence).
pub const SMAX: usize = 4;
/// Max rows of a merged decode pass (engine/multi.rs: rows of up to SMAX sequences, each at most SMAX rows).
pub const MMAX: usize = 8;
/// DeltaNet state / conv scratch slots (a verify pass of S rows uses S - 1; a merged pass sum(n - 1) over its groups)
pub const SCR: usize = 4;
/// per-row int parameter stride (bytes)
const PRM_STRIDE: usize = 256;

/// What differs between recorded verify command lists.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct VKey {
    /// sequence (engine/seq.rs)
    slot: usize,
    s: usize,
    par: usize,
    /// position of row 0 mod 4 (which rows complete an indexer group)
    pmod: usize,
    /// first row with sparse attention (s: none)
    sparse_from: usize,
}

/// Buffers and pipelines of the verify pass.
pub(crate) struct Verify {
    k: Kernels,
    emb: Buffer,
    ng: Buffer,
    prm: Buffer,
    ntab: Buffer,
    dummy: Buffer,
    hx: Buffer,
    bi: Buffer,
    mixed: Buffer,
    inj: Buffer,
    /// hyper up input rows silu(dn / 4) and per-row stream 1/rms (kVQmvSplitHn)
    hact: Buffer,
    hinv: Buffer,
    // PLE
    knr: Buffer,
    kn: Buffer,
    qn: Buffer,
    val: Buffer,
    gv: Buffer,
    gvn: Buffer,
    ple_scr: Buffer,
    // DeltaNet
    qkvz: Buffer,
    ba: Buffer,
    hout: Buffer,
    /// per linear layer: [SCR] state slots, [SCR] conv slots (None for attention layers)
    st_scr: Vec<Option<(Buffer, Buffer)>>,
    // attention
    qg: Buffer,
    kv: Buffer,
    qk: Buffer,
    q: Buffer,
    og: Buffer,
    iq: Buffer,
    sc: Buffer,
    toks: Buffer,
    // MoE
    rl: Buffer,
    idx: Buffer,
    w: Buffer,
    xh: Buffer,
    h: Buffer,
    y: Buffer,
    sgu: Buffer,
    sh: Buffer,
    sg: Buffer,
    spgu: Buffer,
    spa: Buffer,
    spy: Buffer,
    // lm_head
    logits: Buffer,
    cand: Buffer,
    exact: Buffer,
    out: Buffer,
    mpr: usize,
    lists: HashMap<VKey, Vec<Cmd>>,
    icbs: HashMap<VKey, crate::gpu::Icb>,
    /// merged passes (rows of several sequences, engine/multi.rs)
    mlists: HashMap<multi::MKey, crate::gpu::Icb>,
    /// pending merged pass per sequence (engine/multi.rs)
    mpend: Vec<Option<multi::MPending>>,
    /// rows (r0, n) of each sequence in the last merged pass (its logits / bus rows stay until the next pass)
    mlast: Vec<Option<(usize, usize)>>,
    /// embedding rows read for merged passes and their MTP head pass (token -> fp16 row)
    memb: std::sync::RwLock<HashMap<u32, Box<[u16]>>>,
    /// GPU time of the last merged pass
    mgpu_s: f64,
    mhost_s: f64,
    mhost_in_s: f64,
    /// a merged pass is being recorded (engine/multi.rs): the multi-row kernels for up to MMAX rows (kMQmv with half
    /// inputs for the INT8 linears and the 4-bit lm_head, kMGemvM, the split-K kernels with the weights converted
    /// once, in 4-row chunks, routed experts per sequence)
    merged: std::cell::Cell<bool>,
    /// groups (first row, rows) of the merged pass being recorded (per-sequence routed-expert kernels)
    mgrp: std::cell::RefCell<Vec<(usize, usize)>>,
    /// merged-pass kernel instances built
    mq_built: bool,
    /// the pending pass (between verify and commit)
    log: Option<Pending>,
    /// rows of the last verify pass (its bus rows stay valid until the next pass)
    last_rows: usize,
    last_key: Option<VKey>,
}

#[derive(Clone, Debug)]
struct Pending {
    spec: rollback::SpecLog,
    par0: usize,
}

/// Where the bus rows of the last prefill / verify call live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BusSrc {
    None,
    Chunk(usize),
    Verify(usize),
}

type TA = Vec<(&'static str, TArg)>;
fn t_mqmv(k: usize, n: usize, bits: usize, xm: usize, epi: usize, mr: usize) -> TA {
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("BITS", i(bits as i64)),
        ("MR", i(mr as i64)),
        ("XM", i(xm as i64)),
        ("EPI", i(epi as i64)),
    ]
}
fn t_mhup(comb: bool, mr: usize) -> TA {
    vec![("K", i(256)), ("H", i(H as i64)), ("NS", i(4)), ("COMB", b(comb)), ("MR", i(mr as i64))]
}
/// kVGemvM template arguments (None: the MLX tiles use BN > 1, take kMtpGemv per row)
fn t_vgemv(n: usize, k: usize, mr: usize) -> Option<TA> {
    let c = ms::gemv_cfg(n, k);
    if c[1] != 1 || !k.is_multiple_of(c[3] * c[5]) {
        return None;
    }
    Some(vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("BM", i(c[0] as i64)),
        ("SM", i(c[2] as i64)),
        ("SN", i(c[3] as i64)),
        ("TM", i(c[4] as i64)),
        ("TN", i(c[5] as i64)),
        ("MR", i(mr as i64)),
    ])
}
fn t_vdelta(nt: usize) -> TA {
    vec![("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128)), ("NT", i(nt as i64))]
}
const VSPLIT: usize = 8;
/// simdgroups per 4 output rows of the verify pass's out_proj / o_proj (kVQmvInjS)
const VISPLIT: usize = 2;
fn t_vinj(l: &QLin, split: usize, mr: usize) -> TA {
    vec![("K", i(l.k as i64)), ("N", i(l.n as i64)), ("SPLIT", i(split as i64)), ("MR", i(mr as i64))]
}
fn t_vsplit(k: usize, n: usize, mr: usize) -> TA {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(VSPLIT as i64)), ("MR", i(mr as i64))]
}
impl Engine {
    /// Allocates the verify buffers and compiles its kernels (idempotent).
    pub fn enable_verify(&mut self) -> Result<()> {
        if self.vf.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        let v = self.vocab_a;
        let nb = v.div_ceil(BLOCK);
        let mpr = nb * TOPK;
        let sp = ms::spec;
        let mut insts: Vec<ms::Instance> = Vec::new();
        let sp_inj = |l: &QLin, split: usize, m: usize| sp("kVQmvInjS").instance(&t_vinj(l, split, m));
        let qmv = |l: &QLin, xm: usize, epi: usize, insts: &mut Vec<ms::Instance>| {
            for m in 1..=SMAX {
                insts.push(sp("kMtpQmv").instance(&t_mqmv(l.k, l.n, l.bits, xm, epi, m)));
            }
        };
        let gemv = |l: &HLin, insts: &mut Vec<ms::Instance>| {
            insts.push(sp("kMtpGemv").instance(&ms::t_gemv(l.n, l.k)));
            for m in 1..=SMAX {
                if let Some(t) = t_vgemv(l.n, l.k, m) {
                    insts.push(sp("kVGemvM").instance(&t));
                }
            }
        };
        for l in &self.layers {
            if let Some(p) = &l.ple {
                gemv(&p.key, &mut insts);
                gemv(&p.val, &mut insts);
            }
            match &l.mixer {
                Mixer::Lin(w) => {
                    qmv(&w.qkvz, 0, 0, &mut insts);
                    gemv(&w.ba, &mut insts);
                    qmv(&w.out, 0, 1, &mut insts);
                    for m in 1..=SMAX {
                        insts.push(sp_inj(&w.out, VISPLIT, m));
                    }
                }
                Mixer::Attn(w) => {
                    qmv(&w.q, 0, 0, &mut insts);
                    gemv(&w.kv, &mut insts);
                    gemv(&w.iqk, &mut insts);
                    qmv(&w.o, 0, 1, &mut insts);
                    for m in 1..=SMAX {
                        insts.push(sp_inj(&w.o, VISPLIT, m));
                    }
                }
            }
            gemv(&l.moe.router, &mut insts);
            qmv(&l.moe.sgu, 0, 0, &mut insts);
            qmv(&l.moe.sdown, 1, 0, &mut insts);
        }
        let l4 = QLin { w: 0, s: 0, b: 0, n: v, k: H, bits: 4 };
        qmv(&l4, 0, 0, &mut insts);
        insts.push(sp("kMtpRouter").instance(&[("E", i(256)), ("K", i(8))]));
        for s in 1..=SMAX {
            insts.push(sp("kQ8Rows").instance(&[
                ("K", i(H as i64)),
                ("M", i((s * mpr) as i64)),
                ("MPR", i(mpr as i64)),
                ("OutT", t(Dtype::F16)),
            ]));
        }
        insts.push(sp("kBlockTopkR").instance(&[
            ("V", i(v as i64)),
            ("BLOCK", i(BLOCK as i64)),
            ("TOPK", i(TOPK as i64)),
        ]));
        insts.push(sp("kMtpScatter").instance(&[("MPR", i(mpr as i64)), ("VP", i(v as i64))]));
        insts.push(sp("kMtpArgmax").instance(&[("V", i(v as i64)), ("VP", i(v as i64))]));
        insts.push(sp("kPenTopk").instance(&[
            ("V", i(v as i64)),
            ("BLOCK", i(BLOCK as i64)),
            ("TOPK", i(TOPK as i64)),
        ]));
        insts.push(sp("kPenArgmax").instance(&[("V", i(v as i64)), ("VP", i(v as i64))]));
        for nt in 1..=SMAX {
            insts.push(sp("kVDeltaStep").instance(&t_vdelta(nt)));
        }
        if let Some(h) = self.layers.first().map(|l| &l.attn_hc) {
            for m in 1..=SMAX {
                insts.push(sp("kVQmvSplitHn").instance(&t_vsplit(h.down.k, h.down.n, m)));
                insts.push(sp("kVHyperUpW").instance(&t_mhup(true, m)));
                insts.push(sp("kVHyperUpW").instance(&t_mhup(false, m)));
            }
        }
        // MTP prefill rows through GEMMs (mtp_kv_rows)
        insts.push(sp("kMtpRms").instance(&[
            ("AXIS", i(H as i64)),
            ("XS", i(H as i64)),
            ("YS", i(H as i64)),
            ("WR", i(1)),
        ]));
        insts.push(sp("kMtpRms").instance(&[
            ("AXIS", i(HC as i64)),
            ("XS", i(HC as i64)),
            ("YS", i(HC as i64)),
            ("WR", i(1)),
        ]));
        insts.push(self.mtp_kv_prep(self.capacity));
        insts.push(sp("kVAddTile").instance(&[("H", i(H as i64)), ("NS", i(4))]));
        let k = Kernels::build(&self.gpu, &insts)?;
        let g = &self.gpu;
        let f16b = |n: usize| g.buffer(n * 2);
        let cap = self.capacity;
        let cd = 2 * self.cfg.lin_nk * self.cfg.lin_dk + self.cfg.lin_nv * self.cfg.lin_dv;
        let mut st_scr = Vec::new();
        for li in 0..self.cfg.layers {
            st_scr.push(if self.cfg.linear[li] {
                let stb = self.cfg.lin_nv * self.cfg.lin_dv * self.cfg.lin_dk * 4;
                let cb = (self.cfg.conv_k - 1) * cd * 2;
                Some((g.buffer(SCR * stb)?, g.buffer(SCR * cb)?))
            } else {
                None
            });
        }
        let ntab: Vec<i32> = (0..64).collect();
        let vf = Verify {
            emb: f16b(MMAX * H)?,
            ng: f16b(MMAX * H)?,
            prm: g.buffer(MMAX * PRM_STRIDE)?,
            ntab: g.buffer_from(&ntab)?,
            dummy: g.buffer(256)?,
            hx: f16b(MMAX * HC)?,
            hact: f16b(MMAX * 256)?,
            hinv: g.buffer(MMAX * 4 * 4)?,
            bi: f16b(MMAX * 8)?,
            mixed: f16b(MMAX * H)?,
            inj: f16b(MMAX * 8)?,
            knr: f16b(MMAX * HC)?,
            kn: f16b(MMAX * HC)?,
            qn: f16b(MMAX * HC)?,
            val: f16b(MMAX * H)?,
            gv: f16b(MMAX * HC)?,
            gvn: f16b(MMAX * HC)?,
            ple_scr: f16b((MMAX - 1) * 9 * HC)?,
            qkvz: f16b(MMAX * 12288)?,
            ba: f16b(MMAX * 64)?,
            hout: f16b(MMAX * 4096)?,
            st_scr,
            qg: f16b(MMAX * 8192)?,
            kv: f16b(MMAX * 1024)?,
            qk: f16b(MMAX * 640)?,
            q: f16b(MMAX * 4096)?,
            og: f16b(MMAX * 4096)?,
            iq: f16b(MMAX * 512)?,
            sc: g.buffer(MMAX * (cap / 4) * 4)?,
            toks: g.buffer(MMAX * (KG * 4 + 4) * 4)?,
            rl: f16b(MMAX * 256)?,
            idx: g.buffer(MMAX * 8 * 4 * if self.idx_stride > 0 { self.cfg.layers } else { 1 })?,
            w: f16b(MMAX * 8)?,
            xh: f16b(MMAX * H)?,
            h: f16b(MMAX * 8 * 512)?,
            y: f16b(MMAX * 8 * H)?,
            sgu: f16b(MMAX * 1024)?,
            sh: f16b(MMAX * H)?,
            sg: f16b(MMAX * 8)?,
            spgu: f16b(MMAX * 1024)?,
            spa: f16b(MMAX * 512)?,
            spy: f16b(MMAX * H)?,
            logits: f16b(MMAX * v)?,
            cand: g.buffer(MMAX * mpr * 4)?,
            exact: f16b(MMAX * mpr)?,
            out: g.buffer(MMAX * 2 * 4)?,
            mpr,
            k,
            lists: HashMap::new(),
            icbs: HashMap::new(),
            mlists: HashMap::new(),
            mpend: Vec::new(),
            mlast: Vec::new(),
            memb: Default::default(),
            mgpu_s: 0.0,
            mhost_s: 0.0,
            mhost_in_s: 0.0,
            merged: std::cell::Cell::new(false),
            mgrp: Default::default(),
            mq_built: false,
            log: None,
            last_rows: 0,
            last_key: None,
        };
        self.vf = Some(vf);
        eprintln!(
            "verify pass: {} pipelines + buffers in {:.1} s",
            self.vf.as_ref().unwrap().k.len(),
            t0.elapsed().as_secs_f64()
        );
        Ok(())
    }

    // ------------------------------------------------------------------ encoding
    fn vd(
        &self,
        enc: &Recorder,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.vf.as_ref().unwrap().k.get(src, targs)?, args, grid, tg)
    }

    #[allow(clippy::too_many_arguments)]
    fn vqmv(
        &self,
        enc: &Recorder,
        l: &QLin,
        w: [Arg; 3],
        xm: usize,
        epi: usize,
        x: Arg,
        a0: Option<Arg>,
        a1: Option<Arg>,
        y: Arg,
        s: usize,
    ) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let dm = Arg::from(&v.dummy);
        let args = [w[0], w[1], w[2], x, a0.unwrap_or(dm), a1.unwrap_or(dm), Arg { buf: &v.ntab, offset: 4 * s }, y];
        // merged passes (engine/multi.rs): kMQmv (4 output rows per simdgroup; 8-bit: half inputs vector-loaded, up to
        // MMAX rows per weight pass; the 4-bit lm_head: vector weight loads, up to SMAX rows per weight pass)
        let merged = v.merged.get();
        let mr = |s: usize| s.clamp(1, if merged && l.bits == 8 { MMAX } else { SMAX });
        if merged {
            let mut t = t_mqmv(l.k, l.n, l.bits, xm, epi, mr(s));
            t.push(("RS", i(4)));
            t.push(("PF", b(l.bits == 8)));
            return self.vd(enc, "kMQmv", &t, &args, [32, l.n / 4, s.div_ceil(mr(s))], [32, 2, 1]);
        }
        self.vd(
            enc,
            "kMtpQmv",
            &t_mqmv(l.k, l.n, l.bits, xm, epi, mr(s)),
            &args,
            [32, l.n / 4, s.div_ceil(mr(s))],
            [32, 2, 1],
        )
    }
    fn qw(&self, l: &QLin) -> [Arg<'_>; 3] {
        [self.wa(l.w), self.wa(l.s), self.wa(l.b)]
    }

    fn vgemv(&self, enc: &Recorder, l: &HLin, x: Arg, y: Arg, s: usize) -> Result<()> {
        let c = ms::gemv_cfg(l.n, l.k);
        let merged = self.vf.as_ref().unwrap().merged.get();
        let mr = |s: usize| s.clamp(1, if merged { MMAX } else { SMAX });
        if let Some(t) = t_vgemv(l.n, l.k, mr(s)) {
            let ntg = l.n.div_ceil(c[0] * c[2] * c[4]);
            let v = self.vf.as_ref().unwrap();
            let nr = Arg { buf: &v.ntab, offset: 4 * s };
            // merged passes (engine/multi.rs): unrolled loops
            let src = if merged && s >= 2 { "kMGemvM" } else { "kVGemvM" };
            return self.vd(
                enc,
                src,
                &t,
                &[self.wa(l.w), x, nr, y],
                [ntg * 32, 1, c[0] * s.div_ceil(mr(s))],
                [32, 1, c[0]],
            );
        }
        let ntg = l.n.div_ceil(c[0] * c[2] * c[4]);
        self.vd(
            enc,
            "kMtpGemv",
            &ms::t_gemv(l.n, l.k),
            &[self.wa(l.w), x, y],
            [ntg * 32 * s, c[1], c[0]],
            [32, c[1], c[0]],
        )
    }

    /// engine kRms over `rows` rows of H (weight rows cycle over the 4 streams)
    fn vrms(&self, enc: &Recorder, x: Arg, w: usize, y: Arg, rows: usize) -> Result<()> {
        self.d(enc, "kRms", &t_rms(H, H, H, 4), &[x, self.wa(w), y], [512 * rows, 1, 1], [512, 1, 1])
    }

    /// hyper-connection of the S bus rows -> vf.mixed (+ vf.inj)
    fn vhyper(&self, enc: &Recorder, h: &HyperW, s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        // down (RMS fused, multi-row, split-K) + inject per row with the decode kernel, all concurrent; then up + mix
        let d = &h.down;
        let args = [
            self.wa(d.w),
            self.wa(d.s),
            self.wa(d.b),
            Arg::from(&v.hx),
            self.wa(h.norm),
            Arg::from(&v.hinv),
            Arg::from(&v.hact),
        ];
        // merged passes (engine/multi.rs): weights converted once for the rows, in chunks of at most SMAX rows
        let merged = v.merged.get();
        let src = if merged && s >= 2 { "kMQmvSplitHn" } else { "kVQmvSplitHn" };
        let ch = if merged { SMAX.min(s) } else { s };
        for c0 in (0..s).step_by(ch) {
            let c = ch.min(s - c0);
            let mut a = args;
            a[3] = at(&v.hx, c0 * HC * 2);
            a[5] = at(&v.hinv, c0 * 4 * 4);
            a[6] = at(&v.hact, c0 * 256 * 2);
            let src = if c >= 2 { src } else { "kVQmvSplitHn" };
            self.vd(enc, src, &t_vsplit(d.k, d.n, c), &a, [32 * VSPLIT, d.n / 4, 1], [32 * VSPLIT, 1, 1])?;
        }
        for r in 0..s {
            let hx = at(&v.hx, r * HC * 2);
            if let Some(inj) = &h.inject {
                let c = gemv_cfg(inj.n, inj.k);
                let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
                let args = [self.wa(inj.w), hx, self.wa(h.norm), at(&v.bi, r * 8)];
                self.d(enc, "kGemvHn", &t_gemv_hn(inj.n, inj.k), &args, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])?;
            }
        }
        enc.barrier();
        let comb = h.inject.is_some();
        let u = &h.up;
        let args = [
            self.wa(u.w),
            self.wa(u.s),
            self.wa(u.b),
            Arg::from(&v.hact),
            Arg::from(&v.hx),
            self.wa(h.norm),
            Arg::from(&v.hinv),
            Arg::from(if comb { &v.bi } else { &v.dummy }),
            Arg::from(&v.mixed),
            Arg::from(if comb { &v.inj } else { &v.dummy }),
        ];
        let src = if merged && s >= 2 { "kMHyperUpW" } else { "kVHyperUpW" };
        for c0 in (0..s).step_by(ch) {
            let c = ch.min(s - c0);
            let mut a = args;
            a[3] = at(&v.hact, c0 * 256 * 2);
            a[4] = at(&v.hx, c0 * HC * 2);
            a[6] = at(&v.hinv, c0 * 4 * 4);
            if comb {
                a[7] = at(&v.bi, c0 * 8);
                a[9] = at(&v.inj, c0 * 8);
            }
            a[8] = at(&v.mixed, c0 * H * 2);
            let src = if c >= 2 { src } else { "kVHyperUpW" };
            self.vd(enc, src, &t_mhup(comb, c), &a, [32, H, 1], [32, 2, 1])?;
        }
        enc.barrier();
        Ok(())
    }

    /// hyper-connection of the S bus rows -> vf.mixed (+ vf.inj)
    /// out_proj / o_proj of the S rows + inject into the bus rows (multi-row, split-K: K = 4096 gives few simdgroups)
    fn vinject(&self, enc: &Recorder, o: &QLin, x: Arg, s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let split = VISPLIT;
        let args = [self.wa(o.w), self.wa(o.s), self.wa(o.b), x, Arg::from(&v.hx), Arg::from(&v.inj), Arg::from(&v.hx)];
        let merged = v.merged.get();
        let src = if merged && s >= 2 { "kMQmvInjS" } else { "kVQmvInjS" };
        let ch = if merged { SMAX.min(s) } else { s };
        for c0 in (0..s).step_by(ch) {
            let c = ch.min(s - c0);
            let mut a = args;
            // x [rows][K], hx / h0 [rows][4 N], inj [rows][4]
            a[3] = Arg { buf: x.buf, offset: x.offset + c0 * o.k * 2 };
            a[4] = at(&v.hx, c0 * 4 * o.n * 2);
            a[5] = at(&v.inj, c0 * 8);
            a[6] = at(&v.hx, c0 * 4 * o.n * 2);
            let src = if c >= 2 { src } else { "kVQmvInjS" };
            self.vd(enc, src, &t_vinj(o, split, c), &a, [32 * split, o.n / 4, 1], [32 * split, 1, 1])?;
        }
        Ok(())
    }

    fn vprm(&self, r: usize) -> Arg<'_> {
        Arg { buf: &self.vf.as_ref().unwrap().prm, offset: r * PRM_STRIDE }
    }

    fn vple(&self, enc: &Recorder, p: &PleW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let a = &self.act;
        let s = k.s;
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), 4 * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), 4 * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(enc, "kPleGate", &[("H", i(H as i64)), ("NS", i(4))], &args, [4 * 512, 1, 1], [512, 1, 1])?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), 4 * s)?;
        enc.barrier();
        let st = 9 * HC * 2;
        for r in 0..s {
            let cur = match r {
                0 => Arg::from(&a.ple[k.par]),
                1 => Arg::from(&a.ple[1 - k.par]),
                _ => at(&v.ple_scr, (r - 2) * st),
            };
            let nxt = if r == 0 { Arg::from(&a.ple[1 - k.par]) } else { at(&v.ple_scr, (r - 1) * st) };
            let o = r * HC * 2;
            let args = [cur, at(&v.gvn, o), at(&v.gv, o), self.wa(p.conv_w), at(&v.hx, o), at(&v.hx, o), nxt];
            self.d(enc, "kPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            enc.barrier();
        }
        Ok(())
    }

    fn vlin(&self, enc: &Recorder, li: usize, w: &LinW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        self.vqmv(enc, &w.qkvz, self.qw(&w.qkvz), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let conv = ls.conv.as_ref().unwrap();
        let st = ls.st.as_ref().unwrap();
        let (sscr, cscr) = v.st_scr[li].as_ref().unwrap();
        let args = [
            Arg::from(&v.qkvz),
            Arg::from(&v.ba),
            Arg::from(&conv[k.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&self.act.dprm),
            Arg::from(&v.hout),
            Arg::from(st),
            Arg::from(sscr),
            Arg::from(&conv[1 - k.par]),
            Arg::from(cscr),
        ];
        self.vd(enc, "kVDeltaStep", &t_vdelta(s), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        let o = &w.out;
        self.vinject(enc, o, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    fn vattn(&self, enc: &Recorder, li: usize, w: &AttnW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        let cap = self.capacity;
        self.vqmv(enc, &w.q, self.qw(&w.q), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let [kc, vc, ik, kg, pt] = self.kv_args(ls);
        let tprep = super::t_attn_prep(cap, self.kv);
        for r in 0..s {
            let args = [
                at(&v.qg, r * 8192 * 2),
                at(&v.kv, r * 1024 * 2),
                at(&v.qk, r * 640 * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                ik,
            ];
            self.d(enc, "kAttnPrep", &tprep, &args, [18 * 64, 1, 1], [64, 1, 1])?;
            if r >= k.sparse_from {
                let args = [at(&v.qk, r * 640 * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * 512 * 2)];
                self.d(enc, "kIdxQ", &[("ID", i(128)), ("RD", i(64))], &args, [4 * 32, 1, 1], [32, 1, 1])?;
            }
        }
        enc.barrier();
        let mut any = false;
        for r in 0..s {
            if (k.pmod + r + 1).is_multiple_of(4) {
                let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), pt, kg];
                self.d(enc, "kIdxGroupKey", &super::t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
                any = true;
            }
        }
        if any {
            enc.barrier();
        }
        let scs = (cap / 4) * 4;
        let tks = (KG * 4 + 4) * 4;
        if k.sparse_from < s {
            for r in k.sparse_from..s {
                let args = [at(&v.iq, r * 512 * 2), kg, self.vprm(r), self.fc(3), pt, at(&v.sc, r * scs)];
                self.d(
                    enc,
                    "kIdxScore",
                    &super::t_idx_score(),
                    &args,
                    [(cap / 4).div_ceil(8) * 256, 1, 1],
                    [256, 1, 1],
                )?;
            }
            enc.barrier();
            for r in k.sparse_from..s {
                self.d(
                    enc,
                    "kIdxTopk",
                    &super::t_topk(),
                    &[at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
            }
            enc.barrier();
        }
        for r in 0..s {
            let sparse = r >= k.sparse_from;
            let tsd = super::t_sdpa(cap, sparse, self.kv);
            let args = [
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                at(&v.qg, r * 8192 * 2),
                at(&v.toks, r * tks),
                self.vprm(r),
                self.fc(1),
                pt,
                at(&v.og, r * 4096 * 2),
            ];
            self.d(enc, "kSdpa", &tsd, &args, [16 * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        let o = &w.o;
        self.vinject(enc, o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    /// `exp`: routed-expert kernels (None: the verify pass's choice; Some(true): one decode per distinct expert,
    /// kVExpA / kVExpAN; Some(false): kExpA / kExpB over the pairs, merged passes of rows of different sequences, which
    /// share almost no experts: the dedupe kernels only cost there)
    fn vmoe(&self, enc: &Recorder, li: usize, m: &MoeW, k: VKey, exp: Option<bool>) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        let bk = &m.bank;
        // router top-k slots of this layer (crate::stats: one per layer)
        let io = li * self.idx_stride * MMAX;
        {
            // router per row through the decode GEMV (the multi-row kVGemvM has only 16 threadgroups for 256 rows: 3x
            // slower than two concurrent single-row GEMVs)
            let l = &m.router;
            let c = gemv_cfg(l.n, l.k);
            let ntg = l.n.div_ceil(c[0] * c[2] * c[4]);
            for r in 0..s {
                let args = [
                    self.wa(l.w),
                    at(&v.mixed, r * H * 2),
                    Arg::from(&self.act.idx),
                    Arg::from(&self.act.spprm),
                    at(&v.rl, r * l.n * 2),
                ];
                self.d(enc, "kGemvF16", &t_gemv(l.n, l.k, false), &args, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])?;
            }
        }
        self.vqmv(enc, &m.sgu, self.qw(&m.sgu), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.sgu), s)?;
        for r in 0..s {
            let x = at(&v.mixed, r * H * 2);
            self.d(
                enc,
                "kDot",
                &[("K", i(H as i64)), ("OUT_SIG", b(true))],
                &[x, self.wa(m.sgate), at(&v.sg, r * 16)],
                [512, 1, 1],
                [512, 1, 1],
            )?;
            self.d(enc, "kHadamardSin", &[], &[x, Arg::from(&bk.sin), at(&v.xh, r * H * 2)], [128, 1, 1], [128, 1, 1])?;
        }
        enc.barrier();
        self.vd(
            enc,
            "kMtpRouter",
            &[("E", i(256)), ("K", i(8))],
            &[Arg::from(&v.rl), at(&v.idx, io), Arg::from(&v.w)],
            [256 * s, 1, 1],
            [256, 1, 1],
        )?;
        let sd = &m.sdown;
        self.vqmv(enc, sd, self.qw(sd), 1, 0, Arg::from(&v.sgu), None, None, Arg::from(&v.sh), s)?;
        enc.barrier();
        // decode kernel over the 8 S (row, expert) pairs (XDIV 8: pair k reads input row k / 8)
        let a = &self.act;
        let args = [
            Arg::from(&v.mixed),
            Arg::from(&v.xh),
            at(&v.idx, io),
            Arg::from(&bk.tslot),
            Arg::from(&bk.t3slot),
            Arg::from(&bk.t5slot),
            Arg::from(&bk.t6slot),
            Arg::from(&a.qslot),
            Arg::from(&bk.gv),
            Arg::from(&bk.gs),
            Arg::from(&bk.gv3),
            Arg::from(&bk.gs3),
            Arg::from(&bk.gv5),
            Arg::from(&bk.gs5),
            Arg::from(&bk.gv6),
            Arg::from(&bk.gs6),
            Arg::from(&a.du),
            Arg::from(&a.dh),
            Arg::from(&a.dh),
            Arg::from(&v.h),
        ];
        // S = 2: one weight decode per distinct expert for both rows when both picked it (kVExpA / kVExpB, per row =
        // kExpA / kExpB); other S run the 8 S pairs independently
        // merged passes (exp = Some): kVExpAN / kVExpBN for S > 2, the same for R rows
        let dedupe = s == 2 && exp != Some(false);
        let dn = exp == Some(true) && s > 2;
        // merged-pass profile (engine/multi.rs): routed expert kernels left out
        // merged passes: per group (sequence) of rows, kVExpA for a group of 2 rows (one decode per expert both rows
        // picked: consecutive tokens share ~45 % of their experts), kExpA over the pairs otherwise
        let grp = v.mgrp.borrow().clone();
        fn goff<'a>(a: &[Arg<'a>], r0: usize, xi: &[(usize, usize)]) -> Vec<Arg<'a>> {
            let mut o: Vec<Arg> = a.to_vec();
            for &(ai, unit) in xi {
                o[ai] = Arg { buf: a[ai].buf, offset: a[ai].offset + r0 * unit };
            }
            o
        }
        if !grp.is_empty() {
            // args: mixed (0), xh (1), idx (2), h (19): offsets of the group's first row
            let xi = [(0, H * 2), (1, H * 2), (2, 8 * 4), (19, 8 * 512 * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(enc, "kVExpA", &[("RP", i(EXP_RP as i64))], &a, exp_a_grid(16), [256, 1, 1])?;
                } else {
                    self.d(enc, "kExpA", &t_exp_a(), &a, exp_a_grid(8 * n), [256, 1, 1])?;
                }
            }
        } else if dedupe {
            self.d(enc, "kVExpA", &[("RP", i(EXP_RP as i64))], &args, exp_a_grid(8 * s), [256, 1, 1])?;
        } else if dn {
            let ta = [("RP", i(EXP_RP as i64)), ("R", i(s as i64))];
            self.d(enc, "kVExpAN", &ta, &args, exp_a_grid(8 * s), [256, 1, 1])?;
        } else {
            self.d(enc, "kExpA", &t_exp_a(), &args, exp_a_grid(8 * s), [256, 1, 1])?;
        }
        let sprm = Arg { buf: &self.act.spprm, offset: li * 8 };
        if let Some(sp) = &m.special {
            for r in 0..s {
                self.vgemv_gated(
                    enc,
                    Arg::from(&sp.gu),
                    1024,
                    H,
                    at(&v.mixed, r * H * 2),
                    at(&v.idx, io + r * 32),
                    sprm,
                    at(&v.spgu, r * 1024 * 2),
                )?;
            }
        }
        enc.barrier();
        let a = &self.act;
        let args = [
            Arg::from(&v.h),
            Arg::from(&bk.sdn),
            at(&v.idx, io),
            Arg::from(&bk.tslot),
            Arg::from(&bk.t3slot),
            Arg::from(&bk.t5slot),
            Arg::from(&bk.t6slot),
            Arg::from(&a.qslot),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(&bk.dv3),
            Arg::from(&bk.ds3),
            Arg::from(&bk.dv5),
            Arg::from(&bk.ds5),
            Arg::from(&bk.dv6),
            Arg::from(&bk.ds6),
            Arg::from(&a.du),
            Arg::from(&a.dh),
            Arg::from(&a.dh),
            Arg::from(&v.y),
        ];
        if !grp.is_empty() {
            // args: h (0), idx (2), y (19)
            let xi = [(0, 8 * 512 * 2), (2, 8 * 4), (19, 8 * H * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(enc, "kVExpB", &[("RB", i(EXP_RB as i64))], &a, exp_b_grid(16), [256, 1, 1])?;
                } else {
                    self.d(enc, "kExpB", &t_exp_b(), &a, exp_b_grid(8 * n), [256, 1, 1])?;
                }
            }
        } else if dedupe {
            self.d(enc, "kVExpB", &[("RB", i(EXP_RB as i64))], &args, exp_b_grid(8 * s), [256, 1, 1])?;
        } else if dn {
            let tb = [("RB", i(EXP_RB as i64)), ("R", i(s as i64))];
            self.d(enc, "kVExpBN", &tb, &args, exp_b_grid(8 * s), [256, 1, 1])?;
        } else {
            self.d(enc, "kExpB", &t_exp_b(), &args, exp_b_grid(8 * s), [256, 1, 1])?;
        }
        if let Some(sp) = &m.special {
            for r in 0..s {
                let args = [at(&v.spgu, r * 1024 * 2), at(&v.idx, io + r * 32), sprm, at(&v.spa, r * 512 * 2)];
                self.d(enc, "kSwiglu", &[("I", i(512))], &args, [512, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
            for r in 0..s {
                self.vgemv_gated(
                    enc,
                    Arg::from(&sp.dn),
                    H,
                    512,
                    at(&v.spa, r * 512 * 2),
                    at(&v.idx, io + r * 32),
                    sprm,
                    at(&v.spy, r * H * 2),
                )?;
            }
        }
        enc.barrier();
        let sp = m.special.is_some();
        for r in 0..s {
            let hx = at(&v.hx, r * HC * 2);
            let args = [
                at(&v.y, r * 8 * H * 2),
                at(&v.w, r * 16),
                at(&v.sh, r * H * 2),
                at(&v.sg, r * 16),
                at(&v.inj, r * 8),
                hx,
                at(&v.spy, r * H * 2),
                at(&v.idx, io + r * 32),
                sprm,
                hx,
            ];
            self.d(
                enc,
                "kMoeCombine",
                &[("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(sp))],
                &args,
                [H, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        Ok(())
    }

    /// decode kGemvF16 with GATE (FP16 routed expert) for one row
    #[allow(clippy::too_many_arguments)]
    fn vgemv_gated(
        &self,
        enc: &Recorder,
        w: Arg,
        n: usize,
        k: usize,
        x: Arg,
        idx: Arg,
        prm: Arg,
        y: Arg,
    ) -> Result<()> {
        let c = gemv_cfg(n, k);
        let ntg = n.div_ceil(c[0] * c[2] * c[4]);
        self.d(enc, "kGemvF16", &t_gemv(n, k, true), &[w, x, idx, prm, y], [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
    }

    fn vlm(&self, enc: &Recorder, s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let v = self.vocab_a;
        let l4 = QLin { w: 0, s: 0, b: 0, n: v, k: H, bits: 4 };
        let w4 = [Arg::from(&self.lm4[0]), Arg::from(&self.lm4[1]), Arg::from(&self.lm4[2])];
        self.vqmv(enc, &l4, w4, 0, 0, Arg::from(&vf.mixed), None, None, Arg::from(&vf.logits), s)?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TA = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        self.vd(
            enc,
            "kPenTopk",
            &tb,
            &[Arg::from(&vf.logits), Arg::from(&self.pen.buf), Arg::from(&vf.cand)],
            [nb * 256, s, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let m = s * vf.mpr;
        let l8 = self.lm8;
        let tq: TA = vec![("K", i(H as i64)), ("M", i(m as i64)), ("MPR", i(vf.mpr as i64)), ("OutT", t(Dtype::F16))];
        let args = [
            Arg::from(&vf.mixed),
            self.wa(l8.w),
            self.wa(l8.s),
            self.wa(l8.b),
            Arg::from(&vf.cand),
            Arg::from(&vf.exact),
        ];
        self.vd(enc, "kQ8Rows", &tq, &args, [m.div_ceil(8) * 256, 1, 1], [256, 1, 1])?;
        enc.barrier();
        let tsc: TA = vec![("MPR", i(vf.mpr as i64)), ("VP", i(v as i64))];
        self.vd(
            enc,
            "kMtpScatter",
            &tsc,
            &[Arg::from(&vf.exact), Arg::from(&vf.cand), Arg::from(&vf.logits)],
            [m, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let ta: TA = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        let args = [Arg::from(&self.act.vmap), Arg::from(&self.pen.buf), Arg::from(&vf.logits), Arg::from(&vf.out)];
        self.vd(enc, "kPenArgmax", &ta, &args, [1024, s, 1], [1024, 1, 1])
    }

    fn encode_verify(&self, enc: &Recorder, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        for r in 0..s {
            self.d(
                enc,
                "kEmbed",
                &[("H", i(H as i64)), ("NS", i(4))],
                &[at(&v.emb, r * H * 2), at(&v.hx, r * HC * 2)],
                [H, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.vple(enc, p, k)?;
            }
            self.vhyper(enc, &l.attn_hc, s)?;
            match &l.mixer {
                Mixer::Lin(w) => self.vlin(enc, li, w, k)?,
                Mixer::Attn(w) => self.vattn(enc, li, w, k)?,
            }
            self.vhyper(enc, &l.mlp_hc, s)?;
            self.vmoe(enc, li, &l.moe, k, None)?;
        }
        self.vhyper(enc, &self.mixer, s)?;
        self.vlm(enc, s)
    }

    // ------------------------------------------------------------------ verify / commit
    /// Speculative verify: consumes `ids` (1..=4 tokens) at positions pos.. in one pass; returns the greedy token after
    /// each row. The engine position does not move until [`Engine::spec_commit`].
    pub fn spec_verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        self.enable_verify()?;
        let s = ids.len();
        if s == 0 || s > SMAX {
            return Err(Error(format!("verify of {s} rows (1..={SMAX})")));
        }
        if self.vf.as_ref().unwrap().log.is_some() {
            return Err(Error("verify without commit".into()));
        }
        let pos0 = self.pos;
        if pos0 + s > self.mapped(self.slot) {
            return Err(Error(format!("context full ({} tokens)", self.mapped(self.slot))));
        }
        if let Some(&t) = ids.iter().find(|&&t| t as usize >= self.cfg.vocab) {
            return Err(Error(format!("token {t} out of range")));
        }
        if self.ngram.ctx.is_empty() {
            self.ngram.ctx = vec![self.cfg.eos; self.cfg.ngram - 1];
        }
        let ctx0 = self.ngram.ctx.clone();
        let has_ple = self.layers.iter().any(|l| l.ple.is_some());
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: the GPU is idle between passes
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            for (r, &t) in ids.iter().enumerate() {
                weights::read_embedding(&self.st, t as usize, H, &mut emb[r * H..(r + 1) * H])?;
            }
        }
        if has_ple {
            let e = self.ngram.embed_batch(ids)?;
            let v = self.vf.as_ref().unwrap();
            // SAFETY: GPU idle
            let dst = unsafe { v.ng.as_mut_slice::<u16>() };
            for (d, x) in dst.iter_mut().zip(e) {
                *d = f32_to_f16(x);
            }
        }
        let mut sparse_from = s;
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: GPU idle
            let prm = unsafe { v.prm.as_mut_slice::<i32>() };
            for r in 0..s {
                let pos = pos0 + r;
                let t_ = pos + 1;
                let ng = t_ / 4;
                let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
                let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
                let o = r * PRM_STRIDE / 4;
                prm[o..o + 8].copy_from_slice(&[pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0]);
                if ng > KG && sparse_from == s {
                    sparse_from = r;
                }
            }
        }
        let key = VKey { slot: self.selected(), s, par: self.par, pmod: pos0 % 4, sparse_from };
        if !self.vf.as_ref().unwrap().lists.contains_key(&key) {
            let rec = Recorder::default();
            self.encode_verify(&rec, key)?;
            let cmds = rec.finish();
            let icb = self.gpu.make_icb(&cmds)?;
            let v = self.vf.as_mut().unwrap();
            v.icbs.insert(key, icb);
            v.lists.insert(key, cmds);
        }
        let v = self.vf.as_ref().unwrap();
        let list = &v.lists[&key];
        let icb = v.icbs.get(&key);
        self.gpu.run_concurrent(|enc| {
            match icb {
                Some(i) => enc.execute_icb(i),
                None => enc.replay(list),
            }
            Ok(())
        })?;
        let v = self.vf.as_ref().unwrap();
        let out = v.out.to_vec::<i32>();
        let toks: Vec<u32> = (0..s).map(|r| out[2 * r + 1] as u32).collect();
        let v = self.vf.as_mut().unwrap();
        v.last_rows = s;
        v.last_key = Some(key);
        v.log = Some(Pending { spec: rollback::SpecLog::begin(pos0, &ctx0, 0, ids), par0: self.par });
        self.bus_src = BusSrc::Verify(s);
        Ok(toks)
    }

    /// Keeps the first `keep` tokens of the pending verify pass (1..=S).
    pub fn spec_commit(&mut self, ids: &[u32], keep: usize) -> Result<()> {
        let p = self.vf.as_mut().and_then(|v| v.log.take()).ok_or_else(|| Error("commit without verify".into()))?;
        if p.spec.ids != ids || keep == 0 || keep > ids.len() {
            return Err(Error(format!("commit: ids mismatch or keep {keep} out of 1..={}", p.spec.ids.len())));
        }
        let (off, ctx, _) = p.spec.commit(keep, self.cfg.ngram - 1, 4, 0);
        if self.idx_stride > 0 {
            // routing of the rows kept (the pass ran: its slots are final)
            let ix = self.vf.as_ref().unwrap().idx.to_vec::<i32>();
            crate::stats::experts(&ix, self.layers.len(), MMAX * self.idx_stride / 4, keep);
        }
        let par = p.par0 ^ (keep & 1);
        let s = ids.len();
        if keep >= 2 || keep < s {
            let v = self.vf.as_ref().unwrap();
            let mut copies: Vec<(Arg, Arg, usize)> = Vec::new();
            for (li, ls) in self.state.iter().enumerate() {
                if let (Some(st), Some(conv), Some((sscr, cscr))) = (&ls.st, &ls.conv, &v.st_scr[li]) {
                    // kVDeltaStep wrote the last token's state in place and token t's to scratch slot t
                    if keep < s {
                        copies.push((at(sscr, (keep - 1) * st.len()), Arg::from(st), st.len()));
                    }
                    if keep >= 2 {
                        copies.push((at(cscr, (keep - 2) * conv[0].len()), Arg::from(&conv[par]), conv[0].len()));
                    }
                }
            }
            let j = keep.max(2) - 2;
            if keep >= 2 && self.layers.iter().any(|l| l.ple.is_some()) {
                let n = 9 * HC * 2;
                copies.push((at(&v.ple_scr, j * n), Arg::from(&self.act.ple[par]), n));
            }
            // not waited for: the queue orders it before the next pass; CPU readers call settle()
            let p = self.gpu.copy_submit(&copies)?;
            self.settle()?;
            *self.pending_copy.borrow_mut() = Some(p);
        }
        self.pos = off;
        self.par = par;
        self.ngram.ctx = ctx;
        Ok(())
    }

    /// Waits for an outstanding commit copy (before the CPU reads or writes state buffers).
    pub fn settle(&self) -> Result<()> {
        if let Some(p) = self.pending_copy.borrow_mut().take() {
            p.wait()?;
        }
        Ok(())
    }

    /// Logits (vocabulary A, f32) of row `row` of the last verify pass, or of the last prefill row after a chunked
    /// prefill / decode step.
    pub fn spec_logits(&self, row: usize) -> Vec<f32> {
        match self.bus_src {
            BusSrc::Verify(_) => {
                let v = self.vf.as_ref().unwrap();
                let n = self.vocab_a;
                // SAFETY: GPU idle between passes
                let l = unsafe { v.logits.as_slice::<u16>() };
                l[row * n..(row + 1) * n].iter().map(|&h| crate::npy::f16_to_f32(h)).collect()
            }
            _ => self.logits(),
        }
    }

    /// Prefill for speculative decoding (<= one chunk): chunked prefill for > 4 tokens, otherwise a verify pass kept
    /// whole. Keeps the pre-mixer bus of every row ([`SpecBase::bus`]). Returns the greedy token after the last id.
    pub fn spec_prefill(&mut self, ids: &[u32]) -> Result<u32> {
        let rows = self.pf.as_ref().map(|p| p.c.rows).unwrap_or(0);
        if ids.len() > SMAX && rows >= ids.len() {
            let st = self.prefill(ids, &mut |_, _| {})?;
            self.bus_src = BusSrc::Chunk(ids.len());
            Ok(st.step.token)
        } else if ids.len() <= SMAX {
            // prompt rows: no drafts to penalize
            self.penalty_drafts(&[]);
            let t = self.spec_verify(ids)?;
            self.spec_commit(ids, ids.len())?;
            Ok(*t.last().unwrap())
        } else {
            Err(Error(format!("spec prefill of {} tokens (chunk {})", ids.len(), self.spec_chunk())))
        }
    }

    /// Rows per [`Engine::spec_prefill`] call.
    pub fn spec_chunk(&self) -> usize {
        self.pf.as_ref().map(|p| p.c.rows).unwrap_or(SMAX).max(SMAX)
    }

    /// Bus rows of the last prefill / verify call.
    pub fn spec_bus(&self) -> Option<BusView<'_>> {
        match self.bus_src {
            BusSrc::None => None,
            BusSrc::Chunk(n) => Some(BusView { buf: &self.pf.as_ref().unwrap().c.hx, offset: 0, rows: n }),
            BusSrc::Verify(n) => Some(BusView { buf: &self.vf.as_ref().unwrap().hx, offset: 0, rows: n }),
        }
    }
}

impl Verify {
    pub(crate) fn clear(&mut self) {
        self.log = None;
        self.last_rows = 0;
    }
}

impl Engine {
    /// `kMtpKvPrep` for KV capacity `cap`
    fn mtp_kv_prep(&self, cap: usize) -> ms::Instance {
        ms::spec("kMtpKvPrep").instance(&[
            ("NKV", i(2)),
            ("HD", i(256)),
            ("RD", i(64)),
            ("CAP", i(cap as i64)),
            self.kq(),
            super::t_lp(),
        ])
    }

    /// The verify pass at KV capacity `cap` (engine/resize.rs): the capacity's kernel, the score rows; the recorded
    /// lists are dropped (they hold the old buffers).
    /// Drops the recorded verify / merged lists (they bind the KV buffers).
    pub(super) fn verify_drop_lists(&mut self) {
        if let Some(v) = self.vf.as_mut() {
            v.lists.clear();
            v.icbs.clear();
            v.mlists.clear();
        }
    }

    pub(super) fn verify_set_capacity(&mut self, cap: usize) -> Result<()> {
        let inst = self.mtp_kv_prep(cap);
        let Some(v) = self.vf.as_mut() else { return Ok(()) };
        v.k.extend(&self.gpu, &[inst])?;
        v.lists.clear();
        v.icbs.clear();
        v.mlists.clear();
        if let Some(n) = self.gpu.regrow(&v.sc, MMAX, cap / 4, 4, 0, crate::mlock::Prio::Hot)? {
            v.sc = n;
        }
        Ok(())
    }
}

fn at(buf: &Buffer, offset: usize) -> Arg<'_> {
    Arg { buf, offset }
}

impl SpecBase for Engine {
    fn is_eos(&self, token: u32) -> bool {
        token == self.cfg.eos as u32 || token == 248046
    }
    fn chunk(&self) -> usize {
        self.spec_chunk()
    }
    fn prefill(&mut self, ids: &[u32], last: bool) -> Result<Option<u32>> {
        let t = self.spec_prefill(ids)?;
        Ok(last.then_some(t))
    }
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        // row m is conditioned on the drafts ids[1..=m] (generated tokens not yet emitted): presence penalty
        self.penalty_drafts(ids.get(1..).unwrap_or(&[]));
        self.spec_verify(ids)
    }
    fn commit(&mut self, ids: &[u32], keep: usize) -> Result<()> {
        self.spec_commit(ids, keep)
    }
    fn bus(&self) -> Option<BusView<'_>> {
        self.spec_bus()
    }
    fn mtp_kv_rows(
        &self,
        head: &crate::mtp::MtpHead,
        cache: &mut crate::mtp::MtpCache,
        emb: &dyn crate::mtp::Embeddings,
        ids: &[u32],
    ) -> Result<bool> {
        self.mtp_kv_rows_gemm(head, cache, emb, ids)
    }
}

impl Engine {
    /// K/V rows of the MTP cache for the first `ids.len()` rows of the last prefill chunk through the prefill GEMMs
    /// (the chunk buffers are idle after the chunk; c.hx rows are overwritten with the MTP layer's bus, rows past
    /// ids.len() stay). Same op sequence as `MtpHead::step`'s K/V part, with GEMM instead of GEMV rounding.
    fn mtp_kv_rows_gemm(
        &self,
        head: &crate::mtp::MtpHead,
        cache: &mut crate::mtp::MtpCache,
        emb: &dyn crate::mtp::Embeddings,
        ids: &[u32],
    ) -> Result<bool> {
        use crate::prefill::{HyperArgs, FW as PFW, QW as PQW};
        let n = match self.bus_src {
            BusSrc::Chunk(n) => n,
            _ => return Ok(false),
        };
        let s = ids.len();
        let (Some(pf), Some(vf)) = (self.pf.as_ref(), self.vf.as_ref()) else { return Ok(false) };
        if s == 0 || s > n || cache.cap != self.capacity || cache.kv != self.kv {
            return Ok(false);
        }
        if cache.offset + s > cache.limit {
            return Err(Error("MTP cache full".into()));
        }
        let (c, pre) = (&pf.c, &pf.pre);
        // SAFETY: the GPU is idle (the chunk's command buffers were waited for)
        unsafe {
            emb.embed_rows(ids, &mut c.emb.as_mut_slice::<u16>()[..s * H])?;
            let p = c.prm.as_mut_slice::<i32>();
            p[0] = s as i32;
            p[32] = (4 * s) as i32;
            p[36] = cache.offset as i32;
        }
        let w = &head.w;
        let q = |l: &crate::mtp::weights::QLin| PQW { w: [w.arg(l.w), w.arg(l.s), w.arg(l.b)], k: l.k, n: l.n };
        let pa = |i: usize| Arg { buf: &c.prm, offset: 4 * i };
        let rms = |enc: &crate::gpu::Encoder, axis: usize, x: &Buffer, wo: usize, y: &Buffer| -> Result<()> {
            let tg = ms::rms_tg(axis);
            let t: TA = vec![("AXIS", i(axis as i64)), ("XS", i(axis as i64)), ("YS", i(axis as i64)), ("WR", i(1))];
            enc.dispatch(vf.k.get("kMtpRms", &t)?, &[Arg::from(x), w.arg(wo), Arg::from(y)], [tg * s, 1, 1], [tg, 1, 1])
        };
        let ah = &w.attn_hc;
        let hyper = HyperArgs {
            norm: w.arg(ah.norm),
            down: q(&ah.down),
            up: q(&ah.up),
            inject: ah.inject.map(|o| PFW { w: w.arg(o), k: HC, n: 4 }),
        };
        self.gpu.run_concurrent(|enc| {
            rms(enc, H, &c.emb, w.pre_fc_norm_embedding, &c.y)?;
            rms(enc, HC, &c.hx, w.pre_fc_norm_hidden, &c.hn)?;
            enc.barrier();
            pre.linear_q8_rows(enc, s, pa(0), Arg::from(&c.y), q(&w.fc_embedding), Arg::from(&c.m))?;
            pre.linear_q8_rows(enc, 4 * s, pa(32), Arg::from(&c.hn), q(&w.fc_hidden), Arg::from(&c.hx))?;
            enc.barrier();
            let ta: TA = vec![("H", i(H as i64)), ("NS", i(4))];
            enc.dispatch(
                vf.k.get("kVAddTile", &ta)?,
                &[Arg::from(&c.m), Arg::from(&c.hx)],
                [H, 4 * s, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            pre.hyper(enc, c, s, &hyper, Arg::from(&c.m))?;
            pre.linear_q8_rows(enc, s, pa(0), Arg::from(&c.m), q(&w.kv_proj), Arg::from(&c.kv))?;
            enc.barrier();
            let tk: TA = vec![
                ("NKV", i(2)),
                ("HD", i(256)),
                ("RD", i(64)),
                ("CAP", i(self.capacity as i64)),
                self.kq(),
                super::t_lp(),
            ];
            let args =
                [Arg::from(&c.kv), w.arg(w.k_norm), pa(36), self.fc(0), cache.pt_arg(), cache.k_arg(), cache.v_arg()];
            enc.dispatch(vf.k.get("kMtpKvPrep", &tk)?, &args, [2 * 64, s, 1], [64, 1, 1])
        })?;
        cache.offset += s;
        Ok(true)
    }
}

/// The engine's lm_head INT8, its 4-bit copy and the vocabulary map as shared buffer handles: the MTP head uses them
/// without a second copy (0.47 GB).
pub struct SharedHead {
    arena: Buffer,
    lm8: QLin,
    lm4: [Buffer; 3],
    vmap: Buffer,
    vocab_a: usize,
}

impl SharedHead {
    pub fn lm_head(&self) -> crate::mtp::LmHead<'_> {
        let a = |o: usize| Arg { buf: &self.arena, offset: o };
        crate::mtp::LmHead {
            w8: a(self.lm8.w),
            s8: a(self.lm8.s),
            b8: a(self.lm8.b),
            w4: Arg::from(&self.lm4[0]),
            s4: Arg::from(&self.lm4[1]),
            b4: Arg::from(&self.lm4[2]),
            vmap: Arg::from(&self.vmap),
            vocab_a: self.vocab_a,
        }
    }
}

/// Rows of the embedding table read from dense-remote.safetensors (an independent file handle).
pub struct EmbTable {
    file: std::fs::File,
    begin: u64,
    end: u64,
}

impl crate::mtp::Embeddings for EmbTable {
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let row = 2 * H;
        if out.len() < ids.len() * H {
            return Err(Error("embed_rows: output too small".into()));
        }
        for (j, &id) in ids.iter().enumerate() {
            let o = self.begin + (id as usize * row) as u64;
            if o + row as u64 > self.end {
                return Err(Error(format!("token {id} out of the embedding table")));
            }
            // SAFETY: u16 slice viewed as bytes
            let dst = unsafe { std::slice::from_raw_parts_mut(out[j * H..].as_mut_ptr() as *mut u8, row) };
            self.file.read_exact_at(dst, o)?;
        }
        Ok(())
    }
}

impl Engine {
    /// Shared handles of the lm_head buffers (see [`SharedHead`]).
    pub fn shared_head(&self) -> SharedHead {
        SharedHead {
            arena: self.arena.buf.clone(),
            lm8: self.lm8,
            lm4: self.lm4.clone(),
            vmap: self.act.vmap.clone(),
            vocab_a: self.vocab_a,
        }
    }

    /// The embedding table behind its own file handle.
    pub fn embedding_table(&self) -> Result<EmbTable> {
        let t = self.st.info("model.embed_tokens.weight")?;
        if t.shape.get(1) != Some(&H) {
            return Err(Error("embedding table width".into()));
        }
        Ok(EmbTable { file: self.st.file.try_clone()?, begin: t.begin, end: t.end })
    }
}
