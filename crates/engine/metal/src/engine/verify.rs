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
use super::trellis_dense::{t_c8mix, t_c8rot, t_c8rows_m};
use super::*;
use crate::mtp::cycle::{BusView, SpecBase};

#[path = "multi.rs"]
pub mod multi;
#[path = "tree.rs"]
pub mod tree;
use crate::mtp::rollback;
use crate::mtp::specs::{self as ms, Kernels};

/// Max rows of an MTP verify pass, of one sequence in a merged pass, and of one multi-row kernel chunk.
pub const SMAX: usize = 4;
/// Max rows of a block verify pass (one sequence: a DFlash2 block, the anchor + 7 drafts; [`Engine::set_verify_rows`]).
/// Its multi-row kernels run in chunks of at most [`SMAX`] rows (every row's arithmetic is a decode step's as before).
pub const VMAX: usize = crate::dflash::MAX_BLOCK;
/// Smallest verify pass whose routed experts run grouped by expert (kVExpAG / kVHad / kVExpBG; [`Engine::set_grouped_min`])
pub const GROUPED_MIN: usize = 3;
/// Grouped verify passes of at least this many rows run their routed experts as expert tiles (kXGroup) instead of
/// kVExpAG / kVExpBG: the picks grouped by expert on the GPU, column tiles of at most 8 rows (one decode per tile, per
/// row bit-identical with kExpA / kExpB: only real tiles do work). M5 Air, synthetic 3.8bit routing, gate/up ms per
/// layer kVExpAG -> column tiles: 8 rows 0.358 -> 0.339, 16 rows 0.674 -> 0.577.
pub const XTILE_MIN: usize = 6;

/// Expert tile configuration of a pass: experts with at least `smin` rows on canonical NAX tiles of at most `cap` rows,
/// the others on column tiles.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct XCfg {
    pub smin: usize,
    pub cap: usize,
    /// the kernels of the staged tiles
    pub kind: XKind,
}

/// Kernels of the staged expert tiles of a pass
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum XKind {
    /// column tiles only (no expert reaches `smin`)
    Col,
    /// exact: the neural accelerators in the A1 canonical order (kXCanA / kXCanB, tiles of at most 16 rows), per row
    /// bit-identical with kExpA / kExpB
    Can,
}

/// A1 expert tiles of exact grouped passes: (on, smallest expert rows); MICRINF_A1NAX (0 / 1, default 1),
/// MICRINF_A1NAX_SMIN (default 3). Experts picked by at least SMIN rows of the pass run on kXCanA / kXCanB, the others
/// on column tiles; both in the A1 canonical order, so the split changes no bits.
pub(super) fn a1nax() -> (bool, usize) {
    static X: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    *X.get_or_init(|| {
        let v = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        // the NAX twins form the canonical order: off when the routed experts take the half2 order
        (crate::store::a1_experts() && v("MICRINF_A1NAX", 1) != 0, v("MICRINF_A1NAX_SMIN", 3).max(1))
    })
}

/// The expert tiles of a grouped pass of `s` rows (None: kVExpAG / kVExpBG). Exact passes: A1 canonical NAX tiles for
/// experts of [`a1nax`]'s SMIN+ rows (from GROUPED_MIN rows), column tiles otherwise.
pub(super) fn xcfg(s: usize) -> Option<XCfg> {
    let (can, csmin) = a1nax();
    Some(if can && s >= GROUPED_MIN {
        XCfg { smin: csmin, cap: 16, kind: XKind::Can }
    } else if s >= XTILE_MIN {
        XCfg { smin: TMAX + 1, cap: 16, kind: XKind::Col }
    } else {
        return None;
    })
}
/// Max rows of a merged decode pass (engine/multi.rs: rows of up to SMAX sequences, each at most SMAX rows).
pub const MMAX: usize = 8;
/// Max rows of a tree verify pass (engine/tree.rs); the per-row buffers of the verify pass have TMAX rows. At most the
/// rows the lm_head penalty kernels keep per-row guards for (engine/penalty.rs FLAGS: script switch, the once token,
/// DRY, the drafts' presence penalty); the tree kernels also take up to 64 (kTDeltaStep: device tape past 16).
pub const TMAX: usize = 16;

/// DeltaNet state / conv scratch slots (a verify pass of S rows uses S - 1; a merged pass sum(n - 1) over its groups);
/// block verify passes of up to [`VMAX`] rows allocate VMAX - 1
pub const SCR: usize = 4;
/// per-row int parameter stride (bytes)
const PRM_STRIDE: usize = 256;
/// kXGroup tiles of a pass (uint4 each, staged and column lists): an expert with n of the 8 TMAX picks has
/// ceil(n / c) <= 1 + (n - 1) / 8 tiles (c = CAP or 8, both >= 8), so all 256 experts have at most 256 + 8 TMAX / 8
const XTILES: usize = 256 + 8 * TMAX / 8;

/// What differs between recorded verify command lists.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct VKey {
    /// sequence (engine/seq.rs)
    slot: usize,
    pub(super) s: usize,
    par: usize,
    /// position of row 0 mod 4 (which rows complete an indexer group)
    pmod: usize,
    /// first row with sparse attention (s: none)
    sparse_from: usize,
    /// run on the merged multi-row kernels
    block: bool,
    /// routed experts grouped by expert (kVExpAG / kVExpBG)
    grouped: bool,
}

/// Buffers and pipelines of the verify pass.
pub(crate) struct Verify {
    k: Kernels,
    emb: Buffer,
    ng: Buffer,
    prm: Buffer,
    ntab: Buffer,
    pub(super) dummy: Buffer,
    /// trellis projections (engine/trellis_dense.rs): x' of the rows [MMAX][2][8192] and the hyper up rows
    /// [MMAX][8192] (fp16)
    c8x: Buffer,
    c8y: Buffer,
    hx: Buffer,
    bi: Buffer,
    mixed: Buffer,
    inj: Buffer,
    /// hyper up input rows silu(dn / 4) and per-row stream 1/rms (kVQmvSplitHn)
    hact: Buffer,
    /// the bus rows' hyper-connection hn (kVHnRows) [TMAX][4 H]
    hn: Buffer,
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
    /// the parts of the attention sums (kAttnKeys) per row
    part: Buffer,
    iq: Buffer,
    sc: Buffer,
    toks: Buffer,
    // MoE
    rl: Buffer,
    idx: Buffer,
    w: Buffer,
    xh: Buffer,
    h: Buffer,
    /// down-projection inputs of the grouped expert kernels (kVHad)
    hs: Buffer,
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
    icbs: HashMap<VKey, crate::gpu::Icb>,
    /// merged passes (rows of several sequences, engine/multi.rs)
    mlists: HashMap<multi::MKey, crate::gpu::Icb>,
    /// tree passes (engine/tree.rs)
    pub(super) tlists: HashMap<tree::TKey, crate::gpu::Icb>,
    /// pending merged pass per sequence (engine/multi.rs)
    mpend: Vec<Option<multi::MPending>>,
    /// rows (r0, n) of each sequence in the last merged pass (its logits / bus rows stay until the next pass)
    mlast: Vec<Option<(usize, usize)>>,
    /// embedding rows read for merged passes and their MTP head pass (token -> fp16 row)
    memb: weights::EmbCache,
    /// a merged pass is being recorded (engine/multi.rs): the multi-row kernels for up to MMAX rows (kMQmv with half
    /// inputs for the INT8 linears and the 4-bit lm_head, kMGemvM, the split-K kernels with the weights converted
    /// once, in 4-row chunks, routed experts per sequence)
    merged: std::cell::Cell<bool>,
    /// expert tiles (kXGroup): grouped picks, staged / column tiles, their counts, grouped input rows (gate/up,
    /// down; 32 rows of padding)
    xgp: Buffer,
    xst: Buffer,
    xct: Buffer,
    xcnt: Buffer,
    xgx: Buffer,
    xghs: Buffer,
    /// groups (first row, rows) of the merged pass being recorded (per-sequence routed-expert kernels)
    mgrp: std::cell::RefCell<Vec<(usize, usize)>>,
    /// merged-pass kernel instances built
    mq_built: bool,
    /// rows a verify pass may have (SMAX, or up to VMAX: [`Engine::set_verify_rows`]; max(SCR, rows - 1) scratch
    /// slots are allocated)
    rows: usize,
    /// target feature rows captured by verify passes (DFlash2: [`Engine::set_capture`]), fp16 [TMAX][5][H]
    feat: Option<Buffer>,
    /// the pending pass (between verify and commit)
    log: Option<Pending>,
    /// rows of the last verify pass (its bus rows stay valid until the next pass)
    last_rows: usize,
    last_key: Option<VKey>,
    /// tree verify buffers and the pending tree pass (engine/tree.rs; None until [`Engine::enable_tree`])
    tree: Option<tree::Tree>,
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
pub(super) fn t_xgroup(rows: usize, c: XCfg) -> TA {
    vec![("R", i(rows as i64)), ("SMIN", i(c.smin as i64)), ("CAP", i(c.cap as i64))]
}
pub(super) fn t_xgather(w: usize, div: usize) -> TA {
    vec![("W", i(w as i64)), ("DIV", i(div as i64))]
}
fn t_vsplit(k: usize, n: usize, mr: usize, hnb: bool) -> TA {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(VSPLIT as i64)), ("MR", i(mr as i64)), ("HNB", b(hnb))]
}
/// Verify passes of at least this many rows form the hyper-connections' normalized rows once per row (kVHnRows)
/// instead of in every threadgroup of the down projection (M5 Air, 3.8bit: 2 rows -1 %, 8 rows -3 %, 16 rows -3 %).
const HN_MIN: usize = 2;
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
            if a1q8_fits(l) {
                for mb in A1_MBS {
                    insts.push(sp("kA1Q8").instance(&t_a1q8(l, xm, epi, mb)));
                }
                for nr in 1..=2 {
                    insts.push(sp("kA1Q8A").instance(&t_a1q8a(l, xm, epi, nr)));
                }
            }
            for m in 1..=SMAX {
                insts.push(sp("kMtpQmv").instance(&t_mqmv(l.k, l.n, l.bits, xm, epi, m)));
            }
        };
        let gemv = |l: &HLin, insts: &mut Vec<ms::Instance>| {
            if a1f16_fits(l.k, l.n) {
                for mb in A1_MBS {
                    insts.push(sp("kA1Q8").instance(&t_a1q8_kn(l.k, l.n, 0, 0, mb, true)));
                }
                if a1f16_alu(1) {
                    insts.push(sp("kA1Q8A").instance(&t_a1q8a_kn(l.k, l.n, 0, 0, 1, true)));
                }
            }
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
        let l4 = QLin::lm4(v);
        if a1lm_on() {
            for mb in A1_MBS {
                insts.push(sp("kDfLm4N").instance(&t_a1lm(v, mb)));
            }
            insts.push(sp("kDfLm4A").instance(&t_a1lma(v)));
        }
        qmv(&l4, 0, 0, &mut insts);
        insts.push(sp("kMtpRouter").instance(&[("E", i(256)), ("K", i(8))]));
        let rows = self.verify_rows.clamp(SMAX, VMAX);
        let scr = SCR.max(rows - 1);
        for s in 1..=rows {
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
        for nt in 1..=rows {
            insts.push(sp("kVDeltaStep").instance(&t_vdelta(nt)));
        }
        if self.capture.is_some() {
            insts.push(sp("kDfCapture").instance(&t_capture()));
        }
        if let Some(h) = self.layers.first().map(|l| &l.attn_hc) {
            insts.push(sp("kVHnRows").instance(&[("K", i(h.down.k as i64))]));
            if a1h_fits(h) {
                for mb in A1_MBS {
                    if mb <= 2 {
                        insts.push(sp("kA1HDown").instance(&t_a1hdown(h, false, mb)));
                    }
                    insts.push(sp("kA1HUp").instance(&t_a1hup(true, false, mb)));
                    insts.push(sp("kA1HUp").instance(&t_a1hup(false, false, mb)));
                }
            }
            for m in 1..=SMAX {
                for hnb in [false, true] {
                    insts.push(sp("kVQmvSplitHn").instance(&t_vsplit(h.down.k, h.down.n, m, hnb)));
                }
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
                Some((g.buffer(scr * stb)?, g.buffer(scr * cb)?))
            } else {
                None
            });
        }
        let ntab: Vec<i32> = (0..=TMAX as i32).collect();
        let vf = Verify {
            emb: f16b(TMAX * H)?,
            ng: f16b(TMAX * H)?,
            prm: g.buffer(TMAX * PRM_STRIDE)?,
            ntab: g.buffer_from(&ntab)?,
            dummy: g.buffer(256)?,
            c8x: f16b(TMAX * 2 * HC)?,
            c8y: f16b(TMAX * HC)?,
            hx: f16b(TMAX * HC)?,
            hact: f16b(TMAX * 256)?,
            hn: f16b(TMAX * HC)?,
            hinv: g.buffer(TMAX * 4 * 4)?,
            bi: f16b(TMAX * 8)?,
            mixed: f16b(TMAX * H)?,
            inj: f16b(TMAX * 8)?,
            knr: f16b(TMAX * HC)?,
            kn: f16b(TMAX * HC)?,
            qn: f16b(TMAX * HC)?,
            val: f16b(TMAX * H)?,
            gv: f16b(TMAX * HC)?,
            gvn: f16b(TMAX * HC)?,
            ple_scr: f16b(TMAX * 9 * HC)?,
            qkvz: f16b(TMAX * 12288)?,
            ba: f16b(TMAX * 64)?,
            hout: f16b(TMAX * 4096)?,
            st_scr,
            qg: f16b(TMAX * 8192)?,
            kv: f16b(TMAX * 1024)?,
            qk: f16b(TMAX * 640)?,
            q: f16b(TMAX * 4096)?,
            og: f16b(TMAX * 4096)?,
            part: g.buffer(TMAX * ATTN_PART_BYTES)?,
            // (a score dispatch reads whole groups of rows)
            iq: f16b((TMAX + SCORE_ROWS) * 512)?,
            sc: g.buffer(TMAX * (cap / 4) * 4)?,
            toks: g.buffer(TMAX * (KG * 4 + 4) * 4)?,
            rl: f16b(TMAX * 256)?,
            idx: g.buffer(TMAX * 8 * 4 * if self.idx_stride > 0 { self.cfg.layers } else { 1 })?,
            w: f16b(TMAX * 8)?,
            xh: f16b(TMAX * H)?,
            h: f16b(TMAX * 8 * 512)?,
            hs: f16b(TMAX * 8 * 512)?,
            y: f16b(TMAX * 8 * H)?,
            sgu: f16b(TMAX * 1024)?,
            sh: f16b(TMAX * H)?,
            sg: f16b(TMAX * 8)?,
            spgu: f16b(TMAX * 1024)?,
            spa: f16b(TMAX * 512)?,
            spy: f16b(TMAX * H)?,
            logits: f16b(TMAX * v)?,
            cand: g.buffer(TMAX * mpr * 4)?,
            exact: f16b(TMAX * mpr)?,
            out: g.buffer(TMAX * 2 * 4)?,
            mpr,
            k,
            icbs: HashMap::new(),
            mlists: HashMap::new(),
            tlists: HashMap::new(),
            mpend: Vec::new(),
            mlast: Vec::new(),
            memb: Default::default(),
            merged: std::cell::Cell::new(false),
            xgp: g.buffer(8 * TMAX * 4)?,
            xst: g.buffer(XTILES * 16)?,
            xct: g.buffer(XTILES * 16)?,
            xcnt: g.buffer(16)?,
            xgx: f16b((8 * TMAX + 32) * H)?,
            xghs: f16b((8 * TMAX + 32) * 512)?,
            mgrp: Default::default(),
            mq_built: false,
            rows,
            feat: match self.capture {
                Some(_) => Some(f16b(TMAX * crate::dflash::FEAT)?),
                None => None,
            },
            log: None,
            last_rows: 0,
            last_key: None,
            tree: None,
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

    /// The row-count argument (one i32 = `s`) of a pass of `s` rows.
    pub(super) fn vrows(&self, s: usize) -> Arg<'_> {
        Arg { buf: &self.vf.as_ref().unwrap().ntab, offset: 4 * s }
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
        if l.c8.is_some() {
            if epi != 0 {
                return Err(Error("trellis projection with a GEMV epilogue in a multi-row pass".into()));
            }
            // (the barrier first: the x' scratch is shared by every trellis projection of the pass)
            enc.barrier();
            let xr = Arg::from(&v.c8x);
            self.c8_rot_rows(enc, l, xm, x, xr, s)?;
            return self.c8_mv_rows(enc, l, xr, y, s);
        }
        let dm = Arg::from(&v.dummy);
        let args = [w[0], w[1], w[2], x, a0.unwrap_or(dm), a1.unwrap_or(dm), Arg { buf: &v.ntab, offset: 4 * s }, y];
        if l.bits == 4 && xm == 0 && epi == 0 && a1lm_on() {
            // A1: the 4-bit lm_head stage, every row in the decode step's order
            let a4 = [w[0], w[1], w[2], x, Arg { buf: &v.ntab, offset: 4 * s }, y];
            if s == 1 && a1lm_alu() {
                return self.vd(enc, "kDfLm4A", &t_a1lma(l.n), &a4, [128, l.n.div_ceil(8), 1], [128, 1, 1]);
            }
            let mb = a1_mb(s);
            let grid = [128, l.n.div_ceil(64), s.div_ceil(16 * mb)];
            return self.vd(enc, "kDfLm4N", &t_a1lm(l.n, mb), &a4, grid, [128, 1, 1]);
        }
        if a1q8_fits(l) {
            // A1: every row in the canonical order (decode steps run the same kernel)
            if a1q8_use_alu(l, s) {
                let (grid, tg) = a1q8a_grid(l);
                return self.vd(enc, "kA1Q8A", &t_a1q8a(l, xm, epi, s), &args, grid, tg);
            }
            let mb = a1_mb(s);
            let (grid, tg) = a1q8_grid(l, s, mb);
            return self.vd(enc, "kA1Q8", &t_a1q8(l, xm, epi, mb), &args, grid, tg);
        }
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
        if a1f16_fits(l.k, l.n) {
            // A1: every row in the canonical order (decode steps run the same kernel)
            let v = self.vf.as_ref().unwrap();
            let w = self.wa(l.w);
            let args = [w, w, w, x, x, x, Arg { buf: &v.ntab, offset: 4 * s }, y];
            if a1f16_alu(s) {
                let (grid, tg) = a1q8a_grid_kn(l.k, l.n);
                return self.vd(enc, "kA1Q8A", &t_a1q8a_kn(l.k, l.n, 0, 0, 1, true), &args, grid, tg);
            }
            let mb = a1_mb(s);
            let (grid, tg) = a1q8_grid_kn(l.k, l.n, s, mb);
            return self.vd(enc, "kA1Q8", &t_a1q8_kn(l.k, l.n, 0, 0, mb, true), &args, grid, tg);
        }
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
        if a1h_fits(h) {
            // A1: hn rows, then down (split-K, chunk partials in chunk order) + inject per row, then up + mix, every row
            // in the decode step's order
            let a = [Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.hinv), Arg::from(&v.hn)];
            self.vd(enc, "kVHnRows", &[("K", i(h.down.k as i64))], &a, [256, s, 1], [256, 1, 1])?;
            enc.barrier();
            let nr = Arg { buf: &v.ntab, offset: 4 * s };
            let d = &h.down;
            let dm = Arg::from(&v.dummy);
            let a = [self.wa(d.w), self.wa(d.s), self.wa(d.b), Arg::from(&v.hn), dm, nr, Arg::from(&v.hact), dm];
            let mb = a1_mb(s).min(2);
            let grid = [32 * A1_HSPLIT, d.n / 16, s.div_ceil(16 * mb)];
            self.vd(enc, "kA1HDown", &t_a1hdown(h, false, mb), &a, grid, [32 * A1_HSPLIT, 1, 1])?;
            if let Some(inj) = &h.inject {
                // the rows' inject GEMVs in one dispatch (grid z = rows; per row the decode kernel)
                let c = gemv_cfg(inj.n, inj.k);
                let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
                let args = [self.wa(inj.w), Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.bi)];
                let (g, t) = ([ntg * 32, c[1], c[0] * s], [32, c[1], c[0]]);
                self.d(enc, "kGemvHn", &t_gemv_hn(inj.n, inj.k, true), &args, g, t)?;
            }
            enc.barrier();
            let comb = h.inject.is_some();
            let u = &h.up;
            let a = [
                self.wa(u.w),
                self.wa(u.s),
                self.wa(u.b),
                Arg::from(&v.hact),
                Arg::from(&v.hn),
                Arg::from(if comb { &v.bi } else { &v.dummy }),
                Arg::from(&v.dummy),
                Arg::from(&v.dummy),
                nr,
                Arg::from(&v.mixed),
                Arg::from(if comb { &v.inj } else { &v.dummy }),
            ];
            let mb = a1_mb(s);
            self.vd(enc, "kA1HUp", &t_a1hup(comb, false, mb), &a, [128, H / 16, s.div_ceil(16 * mb)], [128, 1, 1])?;
            enc.barrier();
            return Ok(());
        }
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
        // the rows' normalized hn and 1/rms once (kVHnRows) for passes of HN_MIN+ rows, else formed on the fly in every
        // threadgroup of the down projection; the inject GEMVs (decode kernel per row) run beside it
        let hnb = s >= HN_MIN && d.c8.is_none();
        if hnb {
            let a = [Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.hinv), Arg::from(&v.hn)];
            self.vd(enc, "kVHnRows", &[("K", i(d.k as i64))], &a, [256, s, 1], [256, 1, 1])?;
        }
        if let Some(inj) = &h.inject {
            // the rows' inject GEMVs in one dispatch (grid z = rows; per row the decode kernel)
            let c = gemv_cfg(inj.n, inj.k);
            let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
            let args = [self.wa(inj.w), Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.bi)];
            let (g, t) = ([ntg * 32, c[1], c[0] * s], [32, c[1], c[0]]);
            self.d(enc, "kGemvHn", &t_gemv_hn(inj.n, inj.k, true), &args, g, t)?;
        }
        if hnb {
            enc.barrier();
        }
        // merged passes (engine/multi.rs): weights converted once for the rows, in chunks of at most SMAX rows
        let merged = v.merged.get();
        let src = if merged && s >= 2 { "kMQmvSplitHn" } else { "kVQmvSplitHn" };
        // chunks of at most SMAX rows (a block verify pass has up to VMAX)
        let ch = SMAX.min(s);
        if d.c8.is_some() {
            // (x' and 1/rms of every row, beside the inject GEMVs; the x' scratch is free since the caller's barrier)
            let xr = Arg::from(&v.c8x);
            self.c8_hyper_x(enc, d, Arg::from(&v.hx), self.wa(h.norm), xr, Arg::from(&v.hinv), s)?;
            enc.barrier();
            self.c8_mv_rows(enc, d, xr, Arg::from(&v.hact), s)?;
        }
        for c0 in (0..s).step_by(ch).filter(|_| d.c8.is_none()) {
            let c = ch.min(s - c0);
            let mut a = args;
            a[3] = if hnb { at(&v.hn, c0 * HC * 2) } else { at(&v.hx, c0 * HC * 2) };
            a[5] = at(&v.hinv, c0 * 4 * 4);
            a[6] = at(&v.hact, c0 * 256 * 2);
            let src = if c >= 2 { src } else { "kVQmvSplitHn" };
            self.vd(enc, src, &t_vsplit(d.k, d.n, c, hnb), &a, [32 * VSPLIT, d.n / 4, 1], [32 * VSPLIT, 1, 1])?;
        }
        enc.barrier();
        let comb = h.inject.is_some();
        let u = &h.up;
        if u.c8.is_some() {
            let (xr, up) = (Arg::from(&v.c8x), Arg::from(&v.c8y));
            self.c8_rot_rows(enc, u, 3, Arg::from(&v.hact), xr, s)?;
            self.c8_mv_rows(enc, u, xr, up, s)?;
            enc.barrier();
            let a = [
                up,
                Arg::from(&v.hx),
                self.wa(h.norm),
                Arg::from(&v.hinv),
                Arg::from(if comb { &v.bi } else { &v.dummy }),
            ];
            let o = [Arg::from(&v.mixed), Arg::from(if comb { &v.inj } else { &v.dummy })];
            self.d(
                enc,
                "kC8HyperMix",
                &t_c8mix(comb),
                &[a[0], a[1], a[2], a[3], a[4], o[0], o[1]],
                [H, s, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            return Ok(());
        }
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
        if o.c8.is_some() {
            enc.barrier();
            let xr = Arg::from(&v.c8x);
            self.c8_rot_rows(enc, o, 0, x, xr, s)?;
            return self.c8_inject_rows(enc, o, xr, Arg::from(&v.hx), Arg::from(&v.inj), s);
        }
        if a1q8_fits(o) {
            let (hx, inj) = (Arg::from(&v.hx), Arg::from(&v.inj));
            let args = [self.wa(o.w), self.wa(o.s), self.wa(o.b), x, hx, inj, Arg { buf: &v.ntab, offset: 4 * s }, hx];
            if a1q8_use_alu(o, s) {
                let (grid, tg) = a1q8a_grid(o);
                return self.vd(enc, "kA1Q8A", &t_a1q8a(o, 0, 1, s), &args, grid, tg);
            }
            let mb = a1_mb(s);
            let (grid, tg) = a1q8_grid(o, s, mb);
            return self.vd(enc, "kA1Q8", &t_a1q8(o, 0, 1, mb), &args, grid, tg);
        }
        let split = VISPLIT;
        let args = [self.wa(o.w), self.wa(o.s), self.wa(o.b), x, Arg::from(&v.hx), Arg::from(&v.inj), Arg::from(&v.hx)];
        let merged = v.merged.get();
        let src = if merged && s >= 2 { "kMQmvInjS" } else { "kVQmvInjS" };
        // merged passes: up to MMAX rows per weight pass (8 rows on the M5 Air: 5.3 -> 4.4 ms of the 40 layers; the
        // hyper-connection down kernel stays at SMAX: 4.9 -> 7.7 ms at MR 8)
        let ch = if merged { MMAX } else { SMAX }.min(s);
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
            let r = k.sparse_from;
            let (iq, sc) = (at(&v.iq, r * 512 * 2), at(&v.sc, r * scs));
            self.idx_scores(enc, cap, s - r, iq, [kg, pt], None, (self.vprm(r), PRM_STRIDE / 4), sc)?;
            enc.barrier();
            for r in k.sparse_from..s {
                self.d(
                    enc,
                    "kIdxSel",
                    &super::t_idx_sel(false),
                    &[at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
            }
            enc.barrier();
        }
        let rows: Vec<AttnRow> = (0..s)
            .map(|r| AttnRow {
                q: at(&v.q, r * 4096 * 2),
                kv: [kc, vc],
                pt,
                sparse: r >= k.sparse_from,
                toks: at(&v.toks, r * tks),
                prm: self.vprm(r),
                qg: at(&v.qg, r * 8192 * 2),
                part: at(&v.part, r * ATTN_PART_BYTES),
                og: at(&v.og, r * 4096 * 2),
            })
            .collect();
        self.attn_rows(enc, &rows)?;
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
        let io = li * self.idx_stride * TMAX;
        {
            // router per row through the decode GEMV (the multi-row kVGemvM has only 16 threadgroups for 256 rows: 3x
            // slower than two concurrent single-row GEMVs)
            let l = &m.router;
            let c = gemv_cfg(l.n, l.k);
            let ntg = l.n.div_ceil(c[0] * c[2] * c[4]);
            if a1f16_fits(l.k, l.n) {
                self.vgemv(enc, l, Arg::from(&v.mixed), Arg::from(&v.rl), s)?;
            } else {
                // the rows in one dispatch (grid z = rows; per row the decode GEMV)
                let args = [
                    self.wa(l.w),
                    Arg::from(&v.mixed),
                    Arg::from(&self.act.idx),
                    Arg::from(&self.act.spprm),
                    Arg::from(&v.rl),
                ];
                self.d(enc, "kGemvF16", &t_gemv_rz(l.n, l.k), &args, [ntg * 32, c[1], c[0] * s], [32, c[1], c[0]])?;
            }
        }
        self.vqmv(enc, &m.sgu, self.qw(&m.sgu), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.sgu), s)?;
        // the rows' shared-expert gates and expert inputs in one dispatch each (per row the decode kernels)
        let args = [Arg::from(&v.mixed), self.wa(m.sgate), Arg::from(&v.sg)];
        self.d(enc, "kDot", &t_dot(8), &args, [512, s, 1], [512, 1, 1])?;
        let args = [Arg::from(&v.mixed), Arg::from(&bk.sin), Arg::from(&v.xh)];
        self.d(enc, "kHadamardSin", &[("RZ", b(true))], &args, [128, s, 1], [128, 1, 1])?;
        enc.barrier();
        self.vd(
            enc,
            "kMtpRouter",
            &[("E", i(256)), ("K", i(8))],
            &[Arg::from(&v.rl), at(&v.idx, io), Arg::from(&v.w)],
            [256 * s, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        // decode kernel over the 8 S (row, expert) pairs (XDIV 8: pair k reads input row k / 8)
        let args = [
            Arg::from(&v.xh),
            at(&v.idx, io),
            Arg::from(&bk.emap),
            Arg::from(&bk.gv),
            Arg::from(&bk.gs),
            Arg::from(&v.h),
        ];
        // S = 2: one weight decode per distinct expert for both rows when both picked it (kVExpA / kVExpB, per row =
        // kExpA / kExpB); other S run the 8 S pairs independently
        // merged passes (exp = Some): kVExpAN / kVExpBN for S > 2, the same for R rows
        // verify passes of grouped_min+ rows (exp = None / Some(true)): grouped by expert (kVExpAG / kVExpBG)
        let grouped = k.grouped && exp != Some(false);
        let xc = if grouped && v.mgrp.borrow().is_empty() { xcfg(s) } else { None };
        let dedupe = s == 2 && exp != Some(false) && !grouped;
        let dn = exp == Some(true) && s > 2 && !grouped;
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
            // args: xh (0), idx (1), h (last): offsets of the group's first row
            let xi = [(0, H * 2), (1, 8 * 4), (args.len() - 1, 8 * 512 * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(enc, "kVExpA", &[("RP", i(EXP_RP as i64))], &a, exp_a_grid(16), [256, 1, 1])?;
                } else {
                    self.d(enc, "kExpA", &t_exp_a(), &a, exp_a_grid(8 * n), [256, 1, 1])?;
                }
            }
        } else if let Some(c) = xc {
            // expert tiles: column tiles, A1 canonical NAX tiles for experts of c.smin+ rows
            let a = [at(&v.idx, io), Arg::from(&v.xgp), Arg::from(&v.xst), Arg::from(&v.xct), Arg::from(&v.xcnt)];
            self.d(enc, "kXGroup", &t_xgroup(s, c), &a, [256, 1, 1], [256, 1, 1])?;
            enc.barrier();
            let (gp, cnt) = (Arg::from(&v.xgp), Arg::from(&v.xcnt));
            let bank = [Arg::from(&bk.emap), Arg::from(&bk.gv), Arg::from(&bk.gs), Arg::from(&v.h)];
            if c.smin <= s {
                let a = [Arg::from(&v.xh), gp, Arg::from(&v.xgx)];
                self.d(enc, "kXGather", &t_xgather(H, 8), &a, [H / 8, 8 * s, 1], [H / 8, 1, 1])?;
                enc.barrier();
                let stg = [&[Arg::from(&v.xgx), gp, Arg::from(&v.xst), cnt][..], &bank].concat();
                // (an XKind::Col configuration never reaches its smin)
                self.d(enc, "kXCanA", &[], &stg, [64 * 512, 8 * s, 1], [512, 1, 1])?;
            }
            let col = [&[Arg::from(&v.xh), gp, Arg::from(&v.xct), cnt][..], &bank].concat();
            self.d(enc, "kXColA", &[("RP", i(EXP_RP as i64))], &col, exp_a_grid(8 * s), [256, 1, 1])?;
        } else if grouped {
            self.d(enc, "kVExpAG", &t_exp_ag(s), &args, exp_a_grid(8 * s), [256, 1, 1])?;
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
        // the shared expert's down projection: beside the routed experts' second half, which are the pass's longest
        // stages, instead of before their first (2 to 8 rows about 2 % faster)
        let sd = &m.sdown;
        self.vqmv(enc, sd, self.qw(sd), 1, 0, Arg::from(&v.sgu), None, None, Arg::from(&v.sh), s)?;
        let args = [
            Arg::from(&v.h),
            Arg::from(&bk.sdn),
            at(&v.idx, io),
            Arg::from(&bk.dmap),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(&v.y),
        ];
        if !grp.is_empty() {
            // args: h (0), idx (2), y (last)
            let xi = [(0, 8 * 512 * 2), (2, 8 * 4), (args.len() - 1, 8 * H * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(enc, "kVExpB", &[("RB", i(EXP_RB as i64))], &a, exp_b_grid(16), [256, 1, 1])?;
                } else {
                    self.d(enc, "kExpB", &t_exp_b(), &a, exp_b_grid(8 * n), [256, 1, 1])?;
                }
            }
        } else if grouped {
            self.d(
                enc,
                "kVHad",
                &[],
                &[Arg::from(&v.h), Arg::from(&bk.sdn), Arg::from(&v.hs)],
                [256, s, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            if let Some(c) = xc {
                let (gp, cnt) = (Arg::from(&v.xgp), Arg::from(&v.xcnt));
                let bank = [Arg::from(&bk.dmap), Arg::from(&bk.dv), Arg::from(&bk.ds), Arg::from(&v.y)];
                if c.smin <= s {
                    let a = [Arg::from(&v.hs), gp, Arg::from(&v.xghs)];
                    self.d(enc, "kXGather", &t_xgather(512, 1), &a, [512 / 8, 8 * s, 1], [512 / 8, 1, 1])?;
                    enc.barrier();
                    let stg = [&[Arg::from(&v.xghs), gp, Arg::from(&v.xst), cnt][..], &bank].concat();
                    self.d(enc, "kXCanB", &[], &stg, [32 * 512, 8 * s, 1], [512, 1, 1])?;
                }
                let col = [&[Arg::from(&v.hs), gp, Arg::from(&v.xct), cnt][..], &bank].concat();
                self.d(enc, "kXColB", &[("RB", i(EXP_RB as i64))], &col, exp_b_grid(8 * s), [256, 1, 1])?;
            } else {
                let args = [
                    Arg::from(&v.hs),
                    at(&v.idx, io),
                    Arg::from(&bk.dmap),
                    Arg::from(&bk.dv),
                    Arg::from(&bk.ds),
                    Arg::from(&v.y),
                ];
                self.d(enc, "kVExpBG", &t_exp_bg(s), &args, exp_b_grid(8 * s), [256, 1, 1])?;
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

    /// lm_head stage 1 of the `s` rows of vf.mixed -> vf.logits: the 4-bit copy, or the trellis `s1` (x' rows at
    /// vf.c8x; stage 2's own x' MMAX H halves further on when its signs differ)
    pub(super) fn lm_stage1_rows(&self, enc: &Recorder, s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let Some(s1) = &self.lm_s1 else {
            let l4 = QLin::lm4(self.vocab_a);
            let w4 = [Arg::from(&self.lm4[0]), Arg::from(&self.lm4[1]), Arg::from(&self.lm4[2])];
            return self.vqmv(enc, &l4, w4, 0, 0, Arg::from(&vf.mixed), None, None, Arg::from(&vf.logits), s);
        };
        enc.barrier();
        let (xr, dm, x) = (Arg::from(&vf.c8x), Arg::from(&vf.dummy), Arg::from(&vf.mixed));
        if let (Some(c), false) = (self.lm8.c8, self.lm_share) {
            let x2 = Arg { buf: &vf.c8x, offset: TMAX * H * 2 };
            self.d(enc, "kC8Rot", &t_c8rot(H, 1, 0), &[x, self.wa(c.sg), x, x2, dm], [256, s, 1], [256, 1, 1])?;
        }
        self.c8_rot_rows(enc, s1, 0, x, xr, s)?;
        self.c8_mv_rows(enc, s1, xr, Arg::from(&vf.logits), s)
    }

    /// lm_head stage 2: the exact logits of the `m` candidates vf.cand (MPR per row) of the rows into vf.exact
    pub(super) fn lm_stage2_rows(&self, enc: &Recorder, m: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let l8 = self.lm8;
        if l8.c8.is_some() {
            let x2 = Arg { buf: &vf.c8x, offset: if self.lm_share { 0 } else { TMAX * H * 2 } };
            let (t, g) = t_c8rows_m(m, vf.mpr, H, l8.bits);
            let args = [self.wa(l8.w), self.wa(l8.s), x2, Arg::from(&vf.cand), Arg::from(&vf.exact)];
            return self.d(enc, "kC8RowsM", &t, &args, g, [256, 1, 1]);
        }
        let tq: TA = vec![("K", i(H as i64)), ("M", i(m as i64)), ("MPR", i(vf.mpr as i64)), ("OutT", t(Dtype::F16))];
        let args = [
            Arg::from(&vf.mixed),
            self.wa(l8.w),
            self.wa(l8.s),
            self.wa(l8.b),
            Arg::from(&vf.cand),
            Arg::from(&vf.exact),
        ];
        self.vd(enc, "kQ8Rows", &tq, &args, [m.div_ceil(8) * 256, 1, 1], [256, 1, 1])
    }

    /// The lm_head over the pass's `s` rows; `pens`: (first row, rows, guards) of each sequence.
    pub(super) fn vlm(&self, enc: &Recorder, pens: &[(usize, usize, &penalty::Penalty)], s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let v = self.vocab_a;
        self.lm_stage1_rows(enc, s)?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TA = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        for &(r0, n, pen) in pens {
            let args = [at(&vf.logits, r0 * v * 2), Arg::from(&pen.buf), at(&vf.cand, r0 * vf.mpr * 4)];
            self.vd(enc, "kPenTopk", &tb, &args, [nb * 256, n, 1], [256, 1, 1])?;
        }
        enc.barrier();
        let m = s * vf.mpr;
        self.lm_stage2_rows(enc, m)?;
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
        for &(r0, n, pen) in pens {
            let args =
                [Arg::from(&self.act.vmap), Arg::from(&pen.buf), at(&vf.logits, r0 * v * 2), at(&vf.out, r0 * 8)];
            self.vd(enc, "kPenArgmax", &ta, &args, [1024, n, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    fn encode_verify(&self, enc: &Recorder, k: VKey) -> Result<()> {
        self.encode_rows(enc, k, &[(0, k.s, &self.pen)], &|p| self.vple(enc, p, k), &|li, m| match m {
            Mixer::Lin(w) => self.vlin(enc, li, w, k),
            Mixer::Attn(w) => self.vattn(enc, li, w, k),
        })
    }

    /// A pass of `k.s` rows with the stages that depend on the rows' sequences and paths given: the PLE, the mixer of
    /// a layer, the guards (`pens`, as [`Engine::vlm`]).
    pub(super) fn encode_rows(
        &self,
        enc: &Recorder,
        k: VKey,
        pens: &[(usize, usize, &penalty::Penalty)],
        ple: &dyn Fn(&PleW) -> Result<()>,
        mixer: &dyn Fn(usize, &Mixer) -> Result<()>,
    ) -> Result<()> {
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
                // (the first reader of the n-gram rows, which the pass's caller may still be reading)
                enc.cut();
                ple(p)?;
            }
            self.vhyper(enc, &l.attn_hc, s)?;
            if let Some(j) = self.capture_slot(li) {
                // the layer's attention input rows (DFlash2 target features), read beside the mixer's reads
                let dst = Arg { buf: v.feat.as_ref().unwrap(), offset: j * H * 2 };
                self.vd(enc, "kDfCapture", &t_capture(), &[Arg::from(&v.mixed), dst], [H, s, 1], [256, 1, 1])?;
            }
            mixer(li, &l.mixer)?;
            self.vhyper(enc, &l.mlp_hc, s)?;
            // routed experts of GROUPED_MIN+ rows grouped by expert (kVExpAG / kVHad / kVExpBG: one decode per chunk
            // of up to 8 rows that picked an expert, inputs read from device memory, so the occupancy of the pairs
            // kernels); consecutive tokens share many experts (17.8 distinct of 32 pairs at 4 rows, 28.6 of 64 at 8
            // on an English answer). M5 Air, 3.8bit, interleaved medians vs kVExpAN (3-4 rows) / pairs (5+): 3 rows
            // 35.8 -> 34.1, 4 rows 42.7 -> 39.5, 6 rows 68.7 -> 58.6, 8 rows 87.8 -> 74.1 ms; 2 rows unchanged
            // (kVExpA stays). kVExpAN / kVExpBN below GROUPED_MIN only ([`Engine::set_grouped_min`]).
            let dedupe = (3..=SMAX).contains(&k.s);
            self.vmoe(enc, li, &l.moe, k, if dedupe { Some(true) } else { None })?;
        }
        self.vhyper(enc, &self.mixer, s)?;
        self.vlm(enc, pens, s)
    }

    /// Verify passes of at least `rows` rows run their routed experts grouped by expert (kVExpAG / kVExpBG: one
    /// weight decode per chunk of up to 8 rows that picked the expert); default [`GROUPED_MIN`].
    pub fn set_grouped_min(&mut self, rows: usize) {
        self.grouped_min = rows;
    }

    // ------------------------------------------------------------------ verify / commit
    /// Speculative verify: consumes `ids` (1..=4 tokens, up to [`VMAX`] after [`Engine::set_verify_rows`]) at
    /// positions pos.. in one pass; returns the greedy token after each row. The engine position does not move until
    /// [`Engine::spec_commit`].
    pub fn spec_verify(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        self.enable_verify()?;
        let s = ids.len();
        let max = self.vf.as_ref().unwrap().rows;
        if s == 0 || s > max {
            return Err(Error(format!("verify of {s} rows (1..={max})")));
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
        {
            let v = self.vf.as_ref().unwrap();
            // SAFETY: the GPU is idle between passes
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            v.memb.rows(ids, H, emb, |m, o| weights::read_embeddings(&self.st, m, H, o))?;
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
        let block = s > SMAX || s >= self.block_min;
        let grouped = s >= self.grouped_min.max(2);
        let key = VKey { slot: self.selected(), s, par: self.par, pmod: pos0 % 4, sparse_from, block, grouped };
        if !self.vf.as_ref().unwrap().icbs.contains_key(&key) {
            // a block verify pass (3+ rows, `Engine::set_block_min`) runs the merged passes' multi-row kernels
            // (engine/multi.rs: the INT8 linears over up to MMAX rows per weight pass, per row bit-identical to a
            // decode step): beyond SMAX rows instead of SMAX-row chunks that read every weight twice, at 3-4 rows
            // because they scale better than the kMtpQmv / kVQmv* kernels (M5 Air, 3.8bit, interleaved medians:
            // 3 rows 38.8 -> 37.2 ms, 4 rows 51.6 -> 45.1 ms; 2 rows unchanged)
            if block {
                self.build_mqmv()?;
            }
            let rec = Recorder::default();
            let v = self.vf.as_ref().unwrap();
            v.merged.set(block);
            let r = self.encode_verify(&rec, key);
            self.vf.as_ref().unwrap().merged.set(false);
            r?;
            let icb = self.gpu.make_icb(&rec.finish())?;
            self.vf.as_mut().unwrap().icbs.insert(key, icb);
        }
        let v = self.vf.as_ref().unwrap();
        let (has_ple, ngram) = (self.has_ple(), &mut self.ngram);
        let r = self.gpu.run_icb(&v.icbs[&key], || {
            if has_ple {
                ngram_rows(&v.ng, ngram.embed_batch(ids)?);
            }
            Ok(())
        });
        self.or_lost(r)?;
        let v = self.vf.as_ref().unwrap();
        let out = v.out.to_vec::<i32>();
        let toks: Vec<u32> = (0..s).map(|r| out[2 * r + 1] as u32).collect();
        let v = self.vf.as_mut().unwrap();
        v.last_rows = s;
        v.last_key = Some(key);
        v.log = Some(Pending { spec: rollback::SpecLog::begin(pos0, &ctx0, 0, ids), par0: self.par });
        self.bus_src = BusSrc::Verify(s);
        self.bus_pos = pos0;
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
            crate::stats::experts(&ix, self.layers.len(), TMAX * self.idx_stride / 4, keep);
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
            self.pending_copy.borrow_mut().push(p);
        }
        self.pos = off;
        self.par = par;
        self.ngram.ctx = ctx;
        Ok(())
    }

    /// Waits for an outstanding commit copy (before the CPU reads or writes state buffers).
    pub fn settle(&self) -> Result<()> {
        self.forest_commit_states()?;
        let ps: Vec<crate::gpu::Pending> = self.pending_copy.borrow_mut().drain(..).collect();
        for p in ps {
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
            let pos0 = self.pos;
            let st = self.prefill(ids, &mut |_, _| {})?;
            self.bus_src = BusSrc::Chunk(ids.len());
            self.bus_pos = pos0;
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

    /// Captured target features (DFlash2) of the last prefill / verify call's rows (None: capture off, or the last call
    /// was another kind of pass).
    pub fn spec_features(&self) -> Option<crate::mtp::Features<'_>> {
        let (buf, rows) = match self.bus_src {
            BusSrc::Chunk(n) => (self.capture.as_ref()?.prefill.as_ref()?, n),
            BusSrc::Verify(n) => (self.vf.as_ref()?.feat.as_ref()?, n),
            BusSrc::None => return None,
        };
        Some(crate::mtp::Features { buf, offset: 0, rows, pos0: self.bus_pos })
    }

    /// Copies `rows` rows of H (fp16, at `src`) into feature slot `j` of the prefill feature buffer.
    pub(super) fn capture_rows(&self, enc: &crate::gpu::Encoder, src: Arg, j: usize, rows: usize) -> Result<()> {
        let (Some(c), Some(v)) = (self.capture.as_ref(), self.vf.as_ref()) else {
            return Err(Error("capture: verify pass not built".into()));
        };
        let dst = Arg {
            buf: c.prefill.as_ref().ok_or_else(|| Error("capture: no prefill buffer".into()))?,
            offset: j * H * 2,
        };
        enc.dispatch(v.k.get("kDfCapture", &t_capture())?, &[src, dst], [H, rows, 1], [256, 1, 1])
    }

    /// The feature slot (0..5) of layer `li` when its attention input is captured.
    pub(super) fn capture_slot(&self, li: usize) -> Option<usize> {
        self.capture.as_ref()?.layers.iter().position(|&l| l == li)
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
    /// Forgets the pending passes of sequence `slot` (the selected one): a verify (`log`), a tree pass and its row of a
    /// merged pass. (A pass left without its commit by an error would otherwise refuse every later verify pass of the
    /// sequence: "verify without commit".)
    pub(crate) fn clear(&mut self, slot: usize) {
        self.log = None;
        self.last_rows = 0;
        if let Some(t) = self.tree.as_mut() {
            t.forget();
        }
        if let Some(p) = self.mpend.get_mut(slot) {
            *p = None;
        }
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

    /// Drops the recorded verify and merged passes (they bind the KV buffers); re-recorded on first use.
    pub(super) fn forget_lists(&mut self) {
        if let Some(v) = self.vf.as_mut() {
            v.icbs.clear();
            v.mlists.clear();
            v.tlists.clear();
        }
    }

    /// The verify pass at KV capacity `cap` (engine/resize.rs): the capacity's kernel, the score rows; the recorded
    /// passes are dropped.
    pub(super) fn verify_set_capacity(&mut self, cap: usize) -> Result<()> {
        let mut insts = vec![self.mtp_kv_prep(cap)];
        if self.vf.as_ref().is_some_and(|v| v.tree.is_some()) {
            insts.push(ms::spec("kTAttnPrep").instance(&self.t_tprep(cap)));
        }
        let Some(v) = self.vf.as_mut() else { return Ok(()) };
        v.k.extend(&self.gpu, &insts)?;
        self.forget_lists();
        let v = self.vf.as_mut().unwrap();
        if let Some(n) = self.gpu.regrow(&v.sc, TMAX, cap / 4, 4, 0, crate::mlock::Prio::Hot)? {
            v.sc = n;
        }
        Ok(())
    }
}

/// kDfCapture template arguments (rows of H into a [rows][5][H] feature buffer)
pub(super) fn t_capture() -> TA {
    vec![("H", i(H as i64)), ("STRIDE", i(crate::dflash::FEAT as i64))]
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
    fn features(&self) -> Option<crate::mtp::Features<'_>> {
        self.spec_features()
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
        let q = |l: &crate::mtp::weights::QLin| match l.c8 {
            Some(c) => PQW {
                w: [w.arg(l.w), w.arg(l.s), w.arg(c.sg)],
                k: l.k,
                n: l.n,
                bits: 8,
                c8: Some(c.n0),
                one_x: c.one_x,
            },
            None => PQW { w: [w.arg(l.w), w.arg(l.s), w.arg(l.b)], k: l.k, n: l.n, bits: 8, c8: None, one_x: false },
        };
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
    lm_s1: Option<QLin>,
    lm_share: bool,
    lm4: [Buffer; 3],
    vmap: Buffer,
    vocab_a: usize,
}

impl SharedHead {
    pub fn lm_head(&self) -> crate::mtp::LmHead<'_> {
        let a = |o: usize| Arg { buf: &self.arena, offset: o };
        let tr = |l: &QLin| l.c8.map(|c| [a(l.w), a(l.s), a(c.sg)]);
        crate::mtp::LmHead {
            s1: self.lm_s1.as_ref().and_then(tr),
            c8: tr(&self.lm8),
            rescore_bits: self.lm8.bits,
            s1_bits: self.lm_s1.map_or(4, |l| l.bits),
            share: self.lm_share,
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

/// Rows of the embedding table read from dense-remote.safetensors (an independent file handle; F16 or INT8 rows,
/// [`weights::EmbedTable`]).
pub struct EmbTable {
    file: std::fs::File,
    table: weights::EmbedTable,
}

impl EmbTable {
    pub(super) fn of(st: &SafeTensors) -> Result<EmbTable> {
        Ok(EmbTable { file: st.file.try_clone()?, table: weights::embed_table(st, H)? })
    }
}

impl crate::mtp::Embeddings for EmbTable {
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        if out.len() < ids.len() * H {
            return Err(Error("embed_rows: output too small".into()));
        }
        weights::read_rows(&self.table, &self.file, ids, out)
    }
}

impl Engine {
    /// Shared handles of the lm_head buffers (see [`SharedHead`]).
    pub fn shared_head(&self) -> SharedHead {
        SharedHead {
            arena: self.arena.buf.clone(),
            lm8: self.lm8,
            lm_s1: self.lm_s1,
            lm_share: self.lm_share,
            lm4: self.lm4.clone(),
            vmap: self.act.vmap.clone(),
            vocab_a: self.vocab_a,
        }
    }

    /// The embedding table behind its own file handle.
    pub fn embedding_table(&self) -> Result<EmbTable> {
        EmbTable::of(&self.st)
    }
}

/// The n-gram rows `e` into the buffer `ng` of a pass as fp16.
pub(super) fn ngram_rows(ng: &Buffer, e: Vec<f32>) {
    // SAFETY: no GPU work that reads the buffer is submitted (Gpu::run_icb hands over its readers afterwards, and the
    // pending commit command buffers do not touch it); the only view
    let dst = unsafe { ng.as_mut_slice::<u16>() };
    for (d, x) in dst.iter_mut().zip(e) {
        *d = f32_to_f16(x);
    }
}
