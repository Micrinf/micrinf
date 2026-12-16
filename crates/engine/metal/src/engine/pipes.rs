//! Pipeline keys and the template arguments of the decode kernels.

use super::*;

// ------------------------------------------------------------------ pipelines
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct PKey {
    src: &'static str,
    a: [i64; 12],
}

pub(super) type TArgs = Vec<(&'static str, TArg)>;

pub(super) fn pkey(src: &'static str, targs: &[(&'static str, TArg)]) -> PKey {
    let mut a = [i64::MIN; 12];
    for (j, (_, v)) in targs.iter().enumerate() {
        a[j] = match v {
            TArg::Int(x) => *x,
            TArg::Bool(x) => *x as i64,
            TArg::Type(d) => *d as i64 + 1_000_000,
        };
    }
    PKey { src, a }
}

#[derive(Default)]
pub(super) struct Reg {
    pub(super) insts: Vec<Instance>,
    pub(super) index: HashMap<PKey, usize>,
}

impl Reg {
    pub(super) fn add(&mut self, src: &'static str, targs: TArgs, constant: &[&'static str]) {
        let k = pkey(src, &targs);
        if self.index.contains_key(&k) {
            return;
        }
        self.index.insert(k, self.insts.len());
        self.insts.push(spec(src).instance(&targs, constant));
    }
}

// template argument lists (shared by registration and dispatch)
pub(super) fn t_qmv(k: usize, n: usize, bits: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("BITS", i(bits as i64))]
}
/// A1: the INT8 linears (8-bit, K % 128 == 0, N % 16 == 0) of decode steps and verify / merged passes on kA1Q8 (the
/// neural accelerators in the canonical order: a row's bits do not depend on the rows of its pass); MICRINF_A1Q8 (0 /
/// 1, default 0: opt-in; the default decode is the pre-A1 arithmetic, see `trellis_dense::c8_fa`)
pub(crate) fn a1q8_fits(l: &QLin) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let g = l.k / 128;
    *ON.get_or_init(|| std::env::var("MICRINF_A1Q8").is_ok_and(|v| v == "1"))
        && l.bits == 8
        && l.c8.is_none()
        && l.k.is_multiple_of(128)
        && l.n.is_multiple_of(16)
        && (g <= 32 || g.is_multiple_of(32))
}
/// A1: the 4-bit lm_head stage of decode steps and verify / merged passes on kDfLm4N (the neural accelerators, every
/// row in one order); MICRINF_A1LM (0 / 1, default 0: opt-in)
pub(crate) fn a1lm_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_A1LM").is_ok_and(|v| v == "1"))
}
pub(crate) fn t_a1lm(v: usize, mb: usize) -> TArgs {
    vec![("K", i(H as i64)), ("N", i(v as i64)), ("MB", i(mb as i64)), ("ORD", i(a1lm_alu() as i64))]
}
/// A1 4-bit lm_head stage in the group-partials order (kDfLm4N ORD 1) with its ALU twin kDfLm4A for one row;
/// MICRINF_A1LM_ALU (0 / 1, default 1)
pub(crate) fn a1lm_alu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_A1LM_ALU").map(|v| v != "0").unwrap_or(true))
}
pub(crate) fn t_a1lma(v: usize) -> TArgs {
    vec![("K", i(H as i64)), ("N", i(v as i64))]
}
/// A1 hyper-connection kernels (kVHnRows, kA1HDown, kA1HUp) for this hyper-connection
/// (MICRINF_A1H 0 / 1, default 0: opt-in)
pub(crate) fn a1h_fits(h: &HyperW) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let q8 = |l: &QLin| l.bits == 8 && l.c8.is_none() && l.k.is_multiple_of(128) && l.n.is_multiple_of(16);
    *ON.get_or_init(|| std::env::var("MICRINF_A1H").is_ok_and(|v| v == "1"))
        && q8(&h.down)
        && q8(&h.up)
        && h.up.k == 256
        && h.down.k.is_multiple_of(128 * A1_HSPLIT)
}
/// K chunks of kA1HDown (simdgroups per threadgroup)
pub(crate) const A1_HSPLIT: usize = 8;
/// `hnf`: one row with hn formed on the fly (decode steps: no kVHnRows stage)
/// (MB blocks of 16 rows: at most 2, threadgroup memory)
pub(crate) fn t_a1hdown(h: &HyperW, hnf: bool, mb: usize) -> TArgs {
    let (k, n, sp) = (h.down.k as i64, h.down.n as i64, A1_HSPLIT as i64);
    let ord = a1h_alu() as i64;
    vec![("K", i(k)), ("N", i(n)), ("SPLIT", i(sp)), ("HNF", b(hnf)), ("MB", i(mb as i64)), ("ORD", i(ord))]
}
/// A1 hyper-connection down projection in the group-partials order inside its K chunks (kA1HDown ORD 1) with the ALU
/// twin kA1HDownA for decode steps; MICRINF_A1H_ALU (0 / 1, default 0: 23.2 -> 23.7 ms per step, 2-bit Mac model)
pub(crate) fn a1h_alu() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_A1H_ALU").map(|v| v == "1").unwrap_or(false))
}
pub(crate) fn t_a1hdowna(h: &HyperW) -> TArgs {
    vec![("K", i(h.down.k as i64)), ("N", i(h.down.n as i64)), ("SPLIT", i(A1_HSPLIT as i64))]
}
pub(crate) fn t_a1hup(comb: bool, hnf: bool, mb: usize) -> TArgs {
    vec![("K", i(256)), ("H", i(2048)), ("COMB", b(comb)), ("HNF", b(hnf)), ("MB", i(mb as i64))]
}
/// kA1Q8 (input transform XM, epilogue EPI: kMtpQmv's; MB blocks of 16 rows per threadgroup; the K split of
/// [`a1q8_split`])
pub(crate) fn t_a1q8(l: &QLin, xm: usize, epi: usize, mb: usize) -> TArgs {
    t_a1q8_kn(l.k, l.n, xm, epi, mb, false)
}
/// kA1Q8 for a K x N matrix, `w16`: fp16 weights (W16)
pub(crate) fn t_a1q8_kn(k: usize, n: usize, xm: usize, epi: usize, mb: usize, w16: bool) -> TArgs {
    let sp = a1q8_split(k, n) as i64;
    let (xm, epi, mb) = (xm as i64, epi as i64, mb as i64);
    let ord = a1q8_alu().0 as i64;
    let sp = if ord == 1 { 1 } else { sp };
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("XM", i(xm)),
        ("EPI", i(epi)),
        ("MB", i(mb)),
        ("SPLIT", i(sp)),
        ("ORD", i(ord)),
        ("W16", b(w16)),
    ]
}
/// A1 INT8 linears in the group-partials order (kA1Q8 ORD 1) with the ALU twin kA1Q8A for passes of at most the
/// given rows: (on, max ALU rows); MICRINF_A1Q8_ALU (0: off, 1 / 2: rows; default 1)
pub(crate) fn a1q8_alu() -> (bool, usize) {
    static X: std::sync::OnceLock<(bool, usize)> = std::sync::OnceLock::new();
    *X.get_or_init(|| {
        let v = std::env::var("MICRINF_A1Q8_ALU").ok().and_then(|v| v.parse().ok()).unwrap_or(1usize);
        (v > 0, v.min(2))
    })
}
/// kA1Q8A for a pass of `s` rows through `l`: ALU twin on, s within its rows, and a large matrix (K and N >=
/// MICRINF_A1Q8_ALU_MIN, default 2048: the shared expert's small linears run beside the routed experts' ALU kernels and
/// stay on the neural accelerators)
pub(crate) fn a1q8_use_alu(l: &QLin, s: usize) -> bool {
    static MIN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let min =
        *MIN.get_or_init(|| std::env::var("MICRINF_A1Q8_ALU_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(2048));
    let (on, rows) = a1q8_alu();
    on && s <= rows && l.k >= min && l.n >= min
}
/// kA1Q8A (NR rows)
pub(crate) fn t_a1q8a(l: &QLin, xm: usize, epi: usize, nr: usize) -> TArgs {
    t_a1q8a_kn(l.k, l.n, xm, epi, nr, false)
}
pub(crate) fn t_a1q8a_kn(k: usize, n: usize, xm: usize, epi: usize, nr: usize, w16: bool) -> TArgs {
    let (xm, epi, nr) = (xm as i64, epi as i64, nr as i64);
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("XM", i(xm)), ("EPI", i(epi)), ("NR", i(nr)), ("W16", b(w16))]
}
/// kA1Q8A's grid and threadgroup
pub(crate) fn a1q8a_grid(l: &QLin) -> ([usize; 3], [usize; 3]) {
    a1q8a_grid_kn(l.k, l.n)
}
pub(crate) fn a1q8a_grid_kn(k: usize, n: usize) -> ([usize; 3], [usize; 3]) {
    let g = k / 128;
    let rs = 32 / g.min(32);
    ([128, n.div_ceil(4 * rs), 1], [128, 1, 1])
}
/// A1: the fp16 linears (HLin: PLE key / value, ba, kv, indexer q, router; K % 128 == 0, N % 16 == 0) of decode steps
/// and verify / merged / tree passes on kA1Q8 W16 (the neural accelerators in the canonical order; 1 row: its ALU twin
/// kA1Q8A W16, see [`a1f16_alu`]). Default: those of 640 outputs or more; the router (256) and ba (64) are faster on
/// their old kernels up to 8 rows. With the plain cores' setting (sums.rs): none. MICRINF_A1F16: 0 none, 1 all.
pub(crate) fn a1f16_fits(k: usize, n: usize) -> bool {
    static MIN: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let g = k / 128;
    let forced = *MIN.get_or_init(|| match std::env::var("MICRINF_A1F16").as_deref() {
        Ok("0") => Some(usize::MAX),
        Ok("1") => Some(0),
        _ => None,
    });
    let min = forced.unwrap_or(match sums::sums() {
        sums::Sums::Mixed => 640,
        sums::Sums::Cores => usize::MAX,
    });
    n >= min && k.is_multiple_of(128) && n.is_multiple_of(16) && (g <= 32 || g.is_multiple_of(32))
}
/// kA1Q8A W16 for a 1-row pass of an fp16 linear (MICRINF_A1F16_ALU: 0 / 1, default 1: 2-bit step 23.4-23.6 ms with
/// the neural accelerators at 1 row, 23.0-23.4 with the ALU twin)
pub(crate) fn a1f16_alu(s: usize) -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    s == 1 && a1q8_alu().0 && *ON.get_or_init(|| std::env::var("MICRINF_A1F16_ALU").map(|v| v != "0").unwrap_or(true))
}
/// K chunks of kA1Q8 for a K x N matrix (part of the canonical order: a function of the shape only): the smallest power
/// of two (<= 8, whole 128-groups per chunk) that gives at least MICRINF_A1Q8_SG simdgroups (default 0: no split; 512
/// measured slower at 1 row)
pub(crate) fn a1q8_split(k: usize, n: usize) -> usize {
    static SG: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let sg = *SG.get_or_init(|| std::env::var("MICRINF_A1Q8_SG").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    let mut sp = 1;
    while sp < 8 && (n / 16) * sp < sg && k.is_multiple_of(128 * sp * 2) {
        sp *= 2;
    }
    sp
}
/// kA1Q8's grid and threadgroup for `s` rows (MB `mb`)
pub(crate) fn a1q8_grid(l: &QLin, s: usize, mb: usize) -> ([usize; 3], [usize; 3]) {
    a1q8_grid_kn(l.k, l.n, s, mb)
}
pub(crate) fn a1q8_grid_kn(k: usize, n: usize, s: usize, mb: usize) -> ([usize; 3], [usize; 3]) {
    let sp = if a1q8_alu().0 { 1 } else { a1q8_split(k, n) };
    let t = if sp >= 4 { 1 } else { 4 / sp };
    ([32 * sp * t, n.div_ceil(16 * t), s.div_ceil(16 * mb)], [32 * sp * t, 1, 1])
}
/// Blocks of 16 rows per threadgroup of the A1 NAX kernels for a pass of `s` rows (one weight decode for up to 64
/// rows; the block count changes no bits): 1 / 2 / 4; MICRINF_A1MB caps it (default 4)
pub(crate) fn a1_mb(s: usize) -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("MICRINF_A1MB").ok().and_then(|v| v.parse().ok()).unwrap_or(4));
    let b = s.div_ceil(16);
    (if b <= 1 {
        1
    } else if b <= 2 {
        2
    } else {
        4
    })
    .min(cap.max(1))
}
/// The MB values of [`a1_mb`]
pub(crate) const A1_MBS: [usize; 3] = [1, 2, 4];
pub(super) fn t_inject(k: usize, n: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("NS", i(4))]
}
pub(super) fn t_hup(comb: bool) -> TArgs {
    vec![("K", i(256)), ("H", i(2048)), ("NS", i(4)), ("COMB", b(comb))]
}
pub(super) fn t_swiglu_qmv() -> TArgs {
    vec![("K", i(512)), ("N", i(2048))]
}
/// MLX gemv_axbpy tile choice (non-transposed kernel) for y[N] = W[N, K] x
pub(super) fn gemv_cfg(n: usize, k: usize) -> [usize; 6] {
    let (tn, mut sm, mut sn, mut bn) = (4, 1, 32, 1);
    let mut bm = if n >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n {
        bm = 1;
        bn = 8;
    }
    let tm = if n < 4 { 1 } else { 4 };
    [bm, bn, sm, sn, tm, tn]
}
pub(super) fn t_gemv(n: usize, k: usize, gate: bool) -> TArgs {
    let c = gemv_cfg(n, k);
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("BM", i(c[0] as i64)),
        ("BN", i(c[1] as i64)),
        ("SM", i(c[2] as i64)),
        ("SN", i(c[3] as i64)),
        ("TM", i(c[4] as i64)),
        ("TN", i(c[5] as i64)),
        ("GATE", b(gate)),
        ("RZ", b(false)),
    ]
}
/// kGemvF16 over the rows of a pass in one dispatch (grid z = BM rows; per row the decode GEMV)
pub(super) fn t_gemv_rz(n: usize, k: usize) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v.push(("RZ", b(true)));
    v
}
/// simdgroups per 4-row group of the hyper down projection (K split, bit-identical)
pub(super) const HSPLIT: usize = 8;
pub(super) fn t_hdown(k: usize, n: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(HSPLIT as i64))]
}
pub(super) fn t_gemv_hn(n: usize, k: usize, rz: bool) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v.pop();
    v.push(("RZ", b(rz)));
    v
}
pub(super) fn t_dot(ys: usize) -> TArgs {
    vec![("K", i(2048)), ("OUT_SIG", b(true)), ("YS", i(ys as i64))]
}
pub(super) fn t_rms(axis: usize, xs: usize, ys: usize, wr: usize) -> TArgs {
    vec![("AXIS", i(axis as i64)), ("XS", i(xs as i64)), ("YS", i(ys as i64)), ("WR", i(wr as i64))]
}
/// routed experts: row pairs per simdgroup of kExpA and passes per threadgroup of kExpB. One each: the most
/// threadgroups (the trellis decode is ALU-bound and a decode token's 8 experts give few threadgroups otherwise:
/// RP = RB = 4 left the GPU under-occupied, -15 % expert time at 1)
pub(super) const EXP_RP: usize = 1;
pub(super) const EXP_RB: usize = 1;
pub(super) fn t_exp_a() -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("XDIV", i(8))]
}
/// decode gate/up rows per lane (kExpAW for 2 / 4, kExpA for 1); MICRINF_EXP_MW (default 1)
pub(super) fn exp_mw() -> usize {
    static MW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MW.get_or_init(|| match std::env::var("MICRINF_EXP_MW").ok().and_then(|v| v.parse().ok()) {
        Some(2) => 2,
        Some(4) => 4,
        _ => 1,
    })
}
pub(super) fn t_exp_aw() -> TArgs {
    vec![("MW", i(exp_mw() as i64)), ("XDIV", i(8))]
}
/// decode down rows per thread (kExpBW for 2 / 4, kExpB for 1); MICRINF_EXP_MWB (default 1)
pub(super) fn exp_mwb() -> usize {
    static MW: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MW.get_or_init(|| match std::env::var("MICRINF_EXP_MWB").ok().and_then(|v| v.parse().ok()) {
        Some(2) => 2,
        Some(4) => 4,
        _ => 1,
    })
}
pub(super) fn t_exp_b() -> TArgs {
    vec![("RB", i(EXP_RB as i64))]
}
/// kVExpAG / kVExpBG of a verify pass of `rows` rows (at most 8 rows per weight decode, inputs read from device memory)
pub(super) fn t_exp_ag(rows: usize) -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("R", i(rows as i64))]
}
pub(super) fn t_exp_bg(rows: usize) -> TArgs {
    vec![("RB", i(EXP_RB as i64)), ("R", i(rows as i64))]
}
/// grid of kExpA / kExpB (and the verify pass's kVExpA / kVExpB) for `pairs` (row, expert) pairs
pub(super) fn exp_a_grid(pairs: usize) -> [usize; 3] {
    [(512 / (8 * EXP_RP)) * 256, pairs, 1]
}
pub(super) fn exp_b_grid(pairs: usize) -> [usize; 3] {
    [(2048 * 4 / (256 * EXP_RB)) * 256, pairs, 1]
}
pub(super) fn t_delta() -> TArgs {
    vec![("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))]
}
pub(super) fn t_router() -> TArgs {
    vec![("E", i(256)), ("K", i(8)), ("OutT", t(Dtype::F16))]
}
pub(super) fn t_attn_prep(cap: usize, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![
        ("NH", i(16)),
        ("NKV", i(2)),
        ("HD", i(256)),
        ("RD", i(64)),
        ("CAP", i(cap as i64)),
        ("ID", i(128)),
        ("IH", i(4)),
        kq,
        t_lp(),
        ("WR", b(false)),
    ]
}
/// Parts of a KV head's keys in the decode attention (kAttnKeys, one threadgroup each)
const ATTN_PARTS: usize = 5;
/// Bytes of the parts of one query row (kAttnKeys -> kAttnJoin)
pub(super) const ATTN_PART_BYTES: usize = 2 * ATTN_PARTS * (16 + 8 * 256) * 4;

fn t_attn_keys(cap: usize, sparse: bool, kv: KvCache) -> TArgs {
    vec![
        ("NH", i(16)),
        ("NKV", i(2)),
        ("D", i(256)),
        ("CAP", i(cap as i64)),
        ("SPARSE", b(sparse)),
        ("KQ", i(kv.kq() as i64)),
        t_lp(),
        ("SEG", i(ATTN_PARTS as i64)),
    ]
}
/// kAttnJoin template arguments
pub(super) fn t_attn_join() -> TArgs {
    vec![("D", i(256)), ("SEG", i(ATTN_PARTS as i64))]
}

/// One query row of the decode attention ([`Engine::attn_rows`]): q after the prep, its keys (`toks` with `sparse`),
/// the gate input `qg`, the output `og` and [`ATTN_PART_BYTES`] of scratch.
pub(super) struct AttnRow<'a> {
    pub q: Arg<'a>,
    pub kv: [Arg<'a>; 2],
    pub pt: Arg<'a>,
    pub sparse: bool,
    pub toks: Arg<'a>,
    pub prm: Arg<'a>,
    pub qg: Arg<'a>,
    pub part: Arg<'a>,
    pub og: Arg<'a>,
}

impl Engine {
    /// The decode attention of `rows` (kAttnKeys, kAttnJoin); ends with a barrier.
    pub(super) fn attn_rows(&self, enc: &Recorder, rows: &[AttnRow]) -> Result<()> {
        for r in rows {
            let args = [r.q, r.kv[0], r.kv[1], r.toks, r.prm, self.fc(1), r.pt, r.part];
            let t = t_attn_keys(self.capacity, r.sparse, self.kv);
            self.d(enc, "kAttnKeys", &t, &args, [ATTN_PARTS * 256, 2, 1], [256, 1, 1])?;
        }
        enc.barrier();
        for r in rows {
            self.d(enc, "kAttnJoin", &t_attn_join(), &[r.part, r.qg, r.og], [16 * 64, 1, 1], [64, 1, 1])?;
        }
        enc.barrier();
        Ok(())
    }
}
/// KV page template argument (`LP` = log2 of the page size, crate::kv::page_log)
pub(crate) fn t_lp() -> (&'static str, TArg) {
    ("LP", i(crate::kv::page_log() as i64))
}
/// kIdxGroupKey template arguments
pub(crate) fn t_group_key() -> TArgs {
    vec![("ID", i(128)), ("RD", i(64)), t_lp()]
}
/// kIdxSel template arguments (it writes the physical rows of a query row's keys; `tree`: a row of a tree pass)
pub(crate) fn t_idx_sel(tree: bool) -> TArgs {
    vec![("KG", i(KG as i64)), t_lp(), ("TREE", b(tree))]
}
/// kIdxScores template arguments for score rows of `cap` / 4 groups and parameter rows `ps` ints apart (`tree`: rows
/// of a tree pass)
pub(crate) fn t_idx_scores(cap: usize, ps: usize, tree: bool) -> TArgs {
    let (ss, ps) = (i(cap as i64 / 4), i(ps as i64));
    vec![("ID", i(128)), ("KG", i(KG as i64)), ("PS", ps), ("SS", ss), t_lp(), ("TREE", b(tree))]
}
/// Query rows of one kIdxScores dispatch.
pub(crate) const SCORE_ROWS: usize = 8;

/// `a` moved on by `bytes`.
fn moved(a: Arg<'_>, bytes: usize) -> Arg<'_> {
    Arg { offset: a.offset + bytes, ..a }
}

impl Engine {
    /// Indexer scores of `rows` query rows (kIdxScores) for contexts of up to `cap` tokens: the queries `iq` [rows][512] (buffer rows up to a multiple of
    /// [`SCORE_ROWS`]), the parameter rows `prm` `ps` ints apart, the keys `kg` (in a tree pass also `kgt`) -> `sc`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn idx_scores(
        &self,
        enc: &Recorder,
        cap: usize,
        rows: usize,
        iq: Arg,
        [kg, pt]: [Arg; 2],
        kgt: Option<Arg>,
        (prm, ps): (Arg, usize),
        sc: Arg,
    ) -> Result<()> {
        let t = t_idx_scores(cap, ps, kgt.is_some());
        for r0 in (0..rows).step_by(SCORE_ROWS) {
            let nr = Arg { buf: &self.act.counts, offset: 4 * SCORE_ROWS.min(rows - r0) };
            let args = [
                moved(iq, r0 * 1024),
                kg,
                kgt.unwrap_or(kg),
                moved(prm, r0 * 4 * ps),
                nr,
                self.fc(3),
                pt,
                moved(sc, r0 * cap),
            ];
            // (the capacity's groups; threadgroups past the rows' groups exit at once: replayable at any length)
            self.d(enc, "kIdxScores", &t, &args, [(cap / 4).next_multiple_of(32), 1, 1], [32, 1, 1])?;
        }
        Ok(())
    }
}
/// The decode kernels compiled for a KV capacity (`CAP` template argument; engine/resize.rs adds them for a new one)
pub(super) fn cap_kernels(cap: usize, kv: KvCache) -> [(&'static str, TArgs); 6] {
    [
        ("kAttnPrep", t_attn_prep(cap, kv)),
        ("kAttnKeys", t_attn_keys(cap, false, kv)),
        ("kAttnKeys", t_attn_keys(cap, true, kv)),
        ("kIdxScores", t_idx_scores(cap, 8, false)),
        ("kIdxScores", t_idx_scores(cap, 64, false)),
        ("kIdxScores", t_idx_scores(cap, 64, true)),
    ]
}
