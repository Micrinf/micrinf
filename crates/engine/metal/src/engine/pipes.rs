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
    ]
}
/// simdgroups per 4-row group of the hyper down projection (K split, bit-identical)
pub(super) const HSPLIT: usize = 8;
pub(super) fn t_hdown(k: usize, n: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(HSPLIT as i64))]
}
pub(super) fn t_gemv_hn(n: usize, k: usize) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v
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
    vec![("RP", i(EXP_RP as i64)), ("HAS_Q8", b(false)), ("XDIV", i(8))]
}
pub(super) fn t_exp_b() -> TArgs {
    vec![("RB", i(EXP_RB as i64)), ("HAS_Q8", b(false))]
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
pub(super) fn t_sdpa(cap: usize, sparse: bool, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![("NH", i(16)), ("NKV", i(2)), ("D", i(256)), ("CAP", i(cap as i64)), ("SPARSE", b(sparse)), kq, t_lp()]
}
/// KV page template argument (`LP` = log2 of the page size, crate::kv::page_log)
pub(crate) fn t_lp() -> (&'static str, TArg) {
    ("LP", i(crate::kv::page_log() as i64))
}
/// kIdxGroupKey template arguments
pub(crate) fn t_group_key() -> TArgs {
    vec![("ID", i(128)), ("RD", i(64)), t_lp()]
}
/// kIdxTopk template arguments (it writes the selected tokens' physical rows)
pub(crate) fn t_topk() -> TArgs {
    vec![("KG", i(KG as i64)), t_lp()]
}
/// kIdxScore template arguments
pub(crate) fn t_idx_score() -> TArgs {
    vec![("ID", i(128)), ("IH", i(4)), t_lp()]
}
/// The decode kernels compiled for a KV capacity (`CAP` template argument; engine/resize.rs adds them for a new one)
pub(super) fn cap_kernels(cap: usize, kv: KvCache) -> [(&'static str, TArgs); 3] {
    [("kAttnPrep", t_attn_prep(cap, kv)), ("kSdpa", t_sdpa(cap, false, kv)), ("kSdpa", t_sdpa(cap, true, kv))]
}
