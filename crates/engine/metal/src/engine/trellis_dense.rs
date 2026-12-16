//! Trellis-coded dense projections (src/c8.rs, kernels/c8.metal) in the decode step: template arguments, grids and
//! the encoders that replace the INT8 GEMVs of a [`QLin`] with a trellis tensor (`QLin::c8`).
//!
//! Every decode kernel rotates its input per threadgroup (x' = H (signs * x)); the lm_head rotates the final hidden
//! state once into `act.xlm` (shared by both stages when their signs agree) for the stage-1 scan (kC8MvN, 4-bit
//! codec) and the stage-2 rows (kC8Rows).

use super::sums::Sums;
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Accumulation of the trellis GEMVs (kernels/c8.metal `FA`): 0 fp16 blocks of 8 (as the routed experts), 1 f32 in
/// value order, 2 the A1 canonical order (seg_canon: the multi-row passes may run on the neural accelerators, kC8Can),
/// 3 f32 in two chains (even / odd values), 4 f32 blocks of 8. Default: 1 or 2 by tensor ([`c8_fa_of`]) and by the
/// machine's setting (sums.rs); `MICRINF_C8_FA` overrides it for all tensors (read once), [`set_c8_fa`] for tests
/// (before an engine is built: its pipelines carry the value).
static C8_FA: AtomicUsize = AtomicUsize::new(usize::MAX);
const C8_FA_DEFAULT: usize = BY_TENSOR;
/// [`c8_fa`]: [`c8_fa_of`] chooses.
const BY_TENSOR: usize = 5;

/// The accumulation variant of the trellis GEMVs.
pub(crate) fn c8_fa() -> usize {
    let v = C8_FA.load(Ordering::Relaxed);
    if v != usize::MAX {
        return v;
    }
    let v =
        std::env::var("MICRINF_C8_FA").ok().and_then(|s| s.parse().ok()).filter(|&v| v <= 5).unwrap_or(C8_FA_DEFAULT);
    C8_FA.store(v, Ordering::Relaxed);
    v
}
/// Sets the accumulation variant (0..=5: [`C8_FA`], 5 by tensor) for engines built from now on (tests / experiments).
pub fn set_c8_fa(v: usize) {
    assert!(v <= 5, "C8 accumulation variant {v}");
    C8_FA.store(v, Ordering::Relaxed);
}

/// Passes of at least this many rows compute the trellis projections that sum in the canonical order (FA 2) on the
/// matrix units of the GPU (kC8Can), with the same result as on its plain cores; MICRINF_C8_NAX (rows; 0: never),
/// default 3.
pub(crate) fn c8_nax_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MICRINF_C8_NAX").ok().and_then(|v| v.parse().ok()).unwrap_or(3))
}
fn c8_nax(l: &QLin, s: usize) -> bool {
    c8_nax_fits(l.k, l.n, s)
}
/// Whether `s` rows of a K x N trellis projection run on kC8Can.
pub(crate) fn c8_nax_fits(k: usize, n: usize, s: usize) -> bool {
    c8_fa_of(k, n) == 2 && c8_nax_min() > 0 && s >= c8_nax_min()
}
/// The accumulation of a K x N tensor, the same for every row count (a decode step and a verify row give the same
/// numbers). The wide projections of the hidden state (qkvz, query, the lm_head's stage 1) take the canonical order:
/// from 3 rows on the neural accelerators compute them in the time of the weights' read. The other tensors are faster
/// in value order up to 8 rows, the size of the draft's trees. M5 Air, 3.8-bit model, GPU ms of a verify pass of 1 / 3
/// / 4 / 8 / 16 rows: value order 24.6 / 30.6 / 34.2 / 51.7 / 91.9, canonical 25.5 / 33.4 / 35.9 / 46.1 / 63.9, this
/// choice (with the fp16 linears', pipes.rs a1f16_fits) 24.7 / 30.4 / 32.9 / 44.9 / 74.2.
pub(crate) fn c8_fa_of(k: usize, n: usize) -> usize {
    match c8_fa() {
        BY_TENSOR if k == H && n >= 4 * H && super::sums::sums() == Sums::Mixed => 2,
        BY_TENSOR => 1,
        fa => fa,
    }
}
/// kC8Can of a K-column tensor of N rows (split at N0; `ck`: bits per weight, 0 and 1 are the legacy 8- and 4-bit selectors), EPI 0 plain / 1 inject, for `s`
/// rows: template arguments, grid, threadgroup
pub(crate) fn t_c8can(
    k: usize,
    n: usize,
    n0: usize,
    ck: usize,
    epi: usize,
    s: usize,
) -> (TArgs, [usize; 3], [usize; 3]) {
    let nsg = lanes(k).min(8);
    let t = ta(&[("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", epi), ("NS", 4)]);
    (t, [32 * nsg, n.div_ceil(16), s.div_ceil(16)], [32 * nsg, 1, 1])
}

/// lanes per row of a K-column tensor (one per segment, at most 32)
fn lanes(k: usize) -> usize {
    (k / 128).min(32)
}

/// Simdgroup passes per threadgroup (`RP`) for `units` rows (or channels) of `per_sg` per simdgroup pass: as many as
/// keep >= 128 threadgroups, 1..4; `split` rows (a tensor boundary) must fall on a threadgroup boundary.
pub(super) fn c8_rp(units: usize, per_sg: usize, split: usize) -> usize {
    let mut rp = (units / (8 * per_sg * 128)).clamp(1, 4);
    while rp > 1 && !split.is_multiple_of(8 * rp * per_sg) {
        rp -= 1;
    }
    rp
}

/// The accumulation of the lm_head's rescored rows (kC8Rows, kC8RowsM)
fn c8_fa_rows() -> usize {
    match c8_fa() {
        BY_TENSOR => 1,
        fa => fa,
    }
}

fn ta(v: &[(&'static str, usize)]) -> TArgs {
    v.iter().map(|&(n, x)| (n, i(x as i64))).collect()
}

/// kC8Mv of `l` (XF 0 plain, 1 swiglu input)
pub(super) fn t_c8mv(l: &QLin, xf: usize) -> (TArgs, [usize; 3]) {
    let c = l.c8.unwrap();
    let rps = 32 / lanes(l.k);
    let rp = c8_rp(l.n, rps, c.n0);
    let t =
        ta(&[("K", l.k), ("N", l.n), ("N0", c.n0), ("XF", xf), ("RP", rp), ("CK", l.ck()), ("FA", c8_fa_of(l.k, l.n))]);
    (t, [l.n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
/// kC8MvInject of `l`
pub(super) fn t_c8inj(l: &QLin) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(l.k);
    let rp = c8_rp(l.n, rps, l.n);
    (
        ta(&[("K", l.k), ("N", l.n), ("NS", 4), ("RP", rp), ("CK", l.bits), ("FA", c8_fa_of(l.k, l.n))]),
        [l.n.div_ceil(8 * rp * rps) * 256, 1, 1],
    )
}
/// kC8HyperUp of `l` (K = 256 inputs, H channels of NS = 4 rows)
pub(super) fn t_c8hup(l: &QLin, comb: bool) -> (TArgs, [usize; 3]) {
    let cps = 32 / lanes(l.k) / 4;
    let rp = c8_rp(H, cps, H);
    let t = vec![
        ("K", i(l.k as i64)),
        ("H", i(H as i64)),
        ("NS", i(4)),
        ("COMB", b(comb)),
        ("RP", i(rp as i64)),
        ("CK", i(l.bits as i64)),
        ("FA", i(c8_fa_of(l.k, 4 * H) as i64)),
    ];
    (t, [H.div_ceil(8 * rp * cps) * 256, 1, 1])
}
/// kC8Rot of one input row of K values for `nt` tensors
pub(crate) fn t_c8rot(k: usize, nt: usize, xf: usize) -> TArgs {
    ta(&[("K", k), ("NT", nt), ("XF", xf)])
}
/// kC8MvN of `l` for `r` rows of x'
pub(super) fn t_c8mvn(l: &QLin, r: usize) -> (TArgs, [usize; 3]) {
    let c = l.c8.unwrap();
    c8_mvn_args(l.k, l.n, c.n0, r, l.ck())
}
/// kC8MvN of a K-column tensor of N rows (fused pair: split at N0; `ck`: bits per weight, 0 and 1 are the legacy 8- and 4-bit selectors) for `r` rows of x'
pub(crate) fn c8_mvn_args(k: usize, n: usize, n0: usize, r: usize, ck: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(k);
    let rp = c8_rp(n, rps, n0);
    let t = ta(&[("K", k), ("N", n), ("N0", n0), ("R", r), ("RP", rp), ("CK", ck), ("FA", c8_fa_of(k, n))]);
    (t, [n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
/// kC8Rows of `m` candidate rows (K = H)
pub(super) fn t_c8rows(m: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(H);
    (ta(&[("K", H), ("M", m), ("CK", bits), ("FA", c8_fa_rows())]), [m.div_ceil(8 * rps) * 256, 1, 1])
}

/// kC8MvNInject of `l` for `r` rows
pub(super) fn t_c8mvn_inj(l: &QLin, r: usize) -> (TArgs, [usize; 3]) {
    c8_mvn_inj_args(l.k, l.n, r, l.bits)
}
/// kC8MvNInject of a K-column tensor of N rows for `r` rows of x'
pub(crate) fn c8_mvn_inj_args(k: usize, n: usize, r: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(k);
    let rp = c8_rp(n, rps, n);
    let t = ta(&[("K", k), ("N", n), ("NS", 4), ("R", r), ("RP", rp), ("CK", bits), ("FA", c8_fa_of(k, n))]);
    (t, [n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
pub(crate) fn t_c8mix(comb: bool) -> TArgs {
    vec![("H", i(H as i64)), ("NS", i(4)), ("COMB", b(comb))]
}
/// kC8RowsM of `m` candidates, `mpr` per row, x' rows `xs` halves apart
pub(crate) fn t_c8rows_m(m: usize, mpr: usize, xs: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(H);
    (
        ta(&[("K", H), ("M", m), ("MPR", mpr), ("XS", xs), ("CK", bits), ("FA", c8_fa_rows())]),
        [m.div_ceil(8 * rps) * 256, 1, 1],
    )
}
/// tensors of a trellis [`QLin`] (2: a fused pair)
fn nt(l: &QLin) -> usize {
    1 + (l.c8.unwrap().n0 < l.n) as usize
}
/// rows of one kC8MvN dispatch of the MTP head
pub(crate) const C8_ROWS: usize = 4;

/// Most rows of one kC8MvN / kC8MvNInject dispatch of the verify / merged passes and the DFlash2 draft's lm_head
/// stage (one weight decode for all its rows; any row count gives the same arithmetic per row):
/// MICRINF_C8_ROWS (1..=16), default 8. M5 Air, GPU ms of a verify pass with 8 / 16 rows per dispatch: 3.8-bit model
/// 12 rows 57.8 / 57.6, 16 rows 71.2 / 75.9; 1.9-bit model 12 rows 55.1 / 58.9, 16 rows 65.1 / 68.1; 1 to 8 rows the same.
pub(crate) fn c8_chunk() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("MICRINF_C8_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 16))
}

/// `s` rows in dispatches of at most [`c8_chunk`] rows, sizes as even as possible: (first row, rows) per dispatch.
pub(crate) fn c8_chunks(s: usize) -> impl Iterator<Item = (usize, usize)> {
    let n = s.div_ceil(c8_chunk()).max(1);
    let (q, rem) = (s / n, s % n);
    (0..n).scan(0, move |r0, j| {
        let r = q + (j < rem) as usize;
        let c = (*r0, r);
        *r0 += r;
        Some(c)
    })
}

impl Reg {
    /// The decode kernels of a projection `l` read plainly (INT8 kQmv or kC8Mv XF 0).
    pub(super) fn add_ql(&mut self, l: &QLin) {
        match l.c8 {
            Some(_) => self.add("kC8Mv", t_c8mv(l, 0).0, &[]),
            None => self.add("kQmv", t_qmv(l.k, l.n, l.bits), &[]),
        }
    }
    /// out_proj / o_proj + inject
    pub(super) fn add_inject(&mut self, l: &QLin) {
        match l.c8 {
            Some(_) => self.add("kC8MvInject", t_c8inj(l).0, &[]),
            None => self.add("kQmvInject", t_inject(l.k, l.n), &[]),
        }
    }
    /// a hyper-connection's down and up (both inject variants of up)
    pub(super) fn add_hyper(&mut self, h: &HyperW) {
        match h.down.c8 {
            Some(_) => {
                self.add("kC8HyperX", vec![], &[]);
                self.add("kC8MvN", t_c8mvn(&h.down, 1).0, &[]);
            }
            None => self.add("kQmvHyperDown", t_hdown(h.down.k, h.down.n), &[]),
        }
        for comb in [true, false] {
            match h.up.c8 {
                Some(_) => self.add("kC8HyperUp", t_c8hup(&h.up, comb).0, &[]),
                None => self.add("kQmvHyperUp", t_hup(comb), &[]),
            }
        }
    }
    /// the shared expert's down projection (swiglu input)
    pub(super) fn add_swiglu(&mut self, l: &QLin) {
        match l.c8 {
            Some(_) => self.add("kC8Mv", t_c8mv(l, 1).0, &[]),
            None => self.add("kQmvSwiglu", t_swiglu_qmv(), &[]),
        }
    }
    /// The multi-row (verify / merged) kernels of a trellis projection read with input transform `xf` (0 plain, 1
    /// swiglu; 2 hyper down, 3 hyper up), `inject`: out_proj / o_proj.
    pub(super) fn add_multi(&mut self, l: &QLin, xf: usize, inject: bool) {
        if l.c8.is_none() {
            return;
        }
        match xf {
            2 => self.add("kC8HyperX", vec![], &[]),
            _ => self.add("kC8Rot", t_c8rot(l.k, nt(l), xf), &[]),
        }
        if c8_fa_of(l.k, l.n) == 2 && c8_nax_min() > 0 {
            let c = l.c8.unwrap();
            self.add("kC8Can", t_c8can(l.k, l.n, c.n0, l.ck(), inject as usize, 1).0, &[]);
        }
        for r in 1..=c8_chunk() {
            match inject {
                true => self.add("kC8MvNInject", t_c8mvn_inj(l, r).0, &[]),
                false => self.add("kC8MvN", t_c8mvn(l, r).0, &[]),
            }
        }
        if xf == 3 {
            for comb in [true, false] {
                self.add("kC8HyperMix", t_c8mix(comb), &[]);
            }
        }
    }
    /// the multi-row trellis lm_head kernels for up to `rows` rows (`mpr` candidates per row; x' rows `xs` apart)
    pub(super) fn add_multi_lm(&mut self, s1: &QLin, lm8: &QLin, rows: usize, mpr: usize, xs: usize) {
        if c8_fa_of(s1.k, s1.n) == 2 && c8_nax_min() > 0 {
            self.add("kC8Can", t_c8can(s1.k, s1.n, s1.n, s1.bits, 0, 1).0, &[]);
        }
        for r in 1..=c8_chunk() {
            self.add("kC8MvN", t_c8mvn(s1, r).0, &[]);
        }
        if lm8.c8.is_some() {
            for s in 1..=rows {
                self.add("kC8RowsM", t_c8rows_m(s * mpr, mpr, xs, lm8.bits).0, &[]);
            }
        }
    }
    /// the trellis lm_head kernels (stage 1 `s1`, stage 2 rows of `lm8`, `m` candidates)
    pub(super) fn add_lm(&mut self, s1: &QLin, lm8: &QLin, m: usize) {
        self.add("kC8Rot", t_c8rot(H, 1, 0), &[]);
        self.add("kC8MvN", t_c8mvn(s1, 1).0, &[]);
        match lm8.c8 {
            Some(_) => self.add("kC8Rows", t_c8rows(m, lm8.bits).0, &[]),
            None => self.add("kQ8RowsScatter", vec![("K", i(H as i64)), ("M", i(m as i64))], &[]),
        }
    }
}

impl Engine {
    /// Whether the lm_head is trellis-coded (stage 1 or stage 2).
    pub fn has_trellis_lm(&self) -> bool {
        self.lm_s1.is_some() || self.lm8.c8.is_some()
    }

    /// Bits per weight of the trellis stage-1 head (3 or 4; 4 without one): the `CK` of its kernels, for the MTP head
    /// and the DFlash 2 draft that read it.
    pub fn lm_s1_bits(&self) -> usize {
        self.lm_s1.map_or(4, |l| l.bits)
    }

    /// x' of `s` rows of `x` for the trellis projection `l` (input transform `xf`, kC8Rot) into `xr` ([s][NT][K]); ends
    /// with a barrier.
    pub(super) fn c8_rot_rows(&self, enc: &Recorder, l: &QLin, xf: usize, x: Arg, xr: Arg, s: usize) -> Result<()> {
        // (the norm weights and the inverse rms belong to the kernel's rms input, which no caller here has)
        let (sg, dm) = (self.wa(l.c8.unwrap().sg), Arg::from(&self.vf.as_ref().unwrap().dummy));
        self.d(enc, "kC8Rot", &t_c8rot(l.k, nt(l), xf), &[x, sg, dm, xr, dm], [nt(l) * 256, s, 1], [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    /// y [s][N] = W x'_r for the `s` rows of x' in `xr` (kC8Rot output), in dispatches of up to [`c8_chunk`] rows
    pub(super) fn c8_mv_rows(&self, enc: &Recorder, l: &QLin, xr: Arg, y: Arg, s: usize) -> Result<()> {
        if c8_nax(l, s) {
            let (t, g, tg) = t_c8can(l.k, l.n, l.c8.unwrap().n0, l.ck(), 0, s);
            let dm = self.vrows(0);
            return self.d(enc, "kC8Can", &t, &[self.wa(l.w), self.wa(l.s), xr, self.vrows(s), dm, dm, y], g, tg);
        }
        for (c0, r) in c8_chunks(s) {
            let (t, g) = t_c8mvn(l, r);
            let xo = Arg { buf: xr.buf, offset: xr.offset + c0 * nt(l) * l.k * 2 };
            let yo = Arg { buf: y.buf, offset: y.offset + c0 * l.n * 2 };
            self.d(enc, "kC8MvN", &t, &[self.wa(l.w), self.wa(l.s), xo, yo], g, [256, 1, 1])?;
        }
        Ok(())
    }

    /// out_proj / o_proj of `s` rows of x' + inject into the bus rows hx [s][4 N] with inj [s][4]
    pub(super) fn c8_inject_rows(&self, enc: &Recorder, l: &QLin, xr: Arg, hx: Arg, inj: Arg, s: usize) -> Result<()> {
        if c8_nax(l, s) {
            let (t, g, tg) = t_c8can(l.k, l.n, l.n, l.bits, 1, s);
            return self.d(enc, "kC8Can", &t, &[self.wa(l.w), self.wa(l.s), xr, self.vrows(s), hx, inj, hx], g, tg);
        }
        for (c0, r) in c8_chunks(s) {
            let (t, g) = t_c8mvn_inj(l, r);
            let xo = Arg { buf: xr.buf, offset: xr.offset + c0 * l.k * 2 };
            let ho = Arg { buf: hx.buf, offset: hx.offset + c0 * 4 * l.n * 2 };
            let io = Arg { buf: inj.buf, offset: inj.offset + c0 * 8 };
            self.d(enc, "kC8MvNInject", &t, &[self.wa(l.w), self.wa(l.s), xo, ho, io, ho], g, [256, 1, 1])?;
        }
        Ok(())
    }

    /// The trellis projections of the layers as the prefill binds them: (K, N, the first tensor's rows, CK).
    pub(super) fn trellis_dense(&self) -> Vec<[usize; 4]> {
        let mut all = vec![self.mixer.down, self.mixer.up];
        for l in &self.layers {
            all.extend([l.attn_hc.down, l.attn_hc.up, l.mlp_hc.down, l.mlp_hc.up, l.moe.sgu, l.moe.sdown]);
            match &l.mixer {
                Mixer::Lin(w) => all.extend([w.qkvz, w.out]),
                Mixer::Attn(w) => all.extend([w.q, w.o]),
            }
        }
        all.iter().filter_map(|l| l.c8.map(|c| [l.k, l.n, c.n0, l.ck()])).collect()
    }

    /// Whether any dense projection or the lm_head is a trellis tensor.
    pub(super) fn has_trellis_dense(&self) -> bool {
        let hyper = |h: &HyperW| h.down.c8.is_some() || h.up.c8.is_some();
        hyper(&self.mixer)
            || self.lm8.c8.is_some()
            || self.lm_s1.is_some()
            || self.layers.iter().any(|l| {
                let mix = match &l.mixer {
                    Mixer::Lin(w) => w.qkvz.c8.is_some() || w.out.c8.is_some(),
                    Mixer::Attn(w) => w.q.c8.is_some() || w.o.c8.is_some(),
                };
                mix || hyper(&l.attn_hc) || hyper(&l.mlp_hc) || l.moe.sgu.c8.is_some() || l.moe.sdown.c8.is_some()
            })
    }

    fn c8w<'a>(&'a self, l: &QLin) -> [Arg<'a>; 3] {
        [self.wa(l.w), self.wa(l.s), self.wa(l.c8.unwrap().sg)]
    }

    /// y = W x of a trellis projection (XF 0 plain, 1 swiglu of x = [g, u])
    pub(super) fn c8_mv(&self, enc: &Recorder, l: &QLin, xf: usize, x: Arg, y: Arg) -> Result<()> {
        let (t, g) = t_c8mv(l, xf);
        let [w, s, sg] = self.c8w(l);
        self.d(enc, "kC8Mv", &t, &[w, s, sg, x, y], g, [256, 1, 1])
    }

    /// out_proj / o_proj + inject: hx = h0 + fp16(y) * inj per stream
    pub(super) fn c8_inject(&self, enc: &Recorder, l: &QLin, x: Arg, h0: Arg, inj: Arg, hx: Arg) -> Result<()> {
        let (t, g) = t_c8inj(l);
        let [w, s, sg] = self.c8w(l);
        self.d(enc, "kC8MvInject", &t, &[w, s, sg, x, h0, inj, hx], g, [256, 1, 1])
    }

    /// x' of the hyper-connection down `l` for `s` rows hx [s][4 H] (rms with `norm`) into `xr` [s][K], 1/rms into `inv` [s][4]
    /// (kC8HyperX). A barrier before their readers is the caller's.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn c8_hyper_x(
        &self,
        enc: &Recorder,
        l: &QLin,
        hx: Arg,
        norm: Arg,
        xr: Arg,
        inv: Arg,
        s: usize,
    ) -> Result<()> {
        let sg = self.wa(l.c8.unwrap().sg);
        self.d(enc, "kC8HyperX", &[], &[sg, hx, norm, xr, inv], [4 * 256, s, 1], [256, 1, 1])
    }

    /// hyper-connection down (rms of hx with `norm`): dn, 1/rms -> inv; `between`: encoded beside the first of the two
    /// steps (the inject GEMV reading hx).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn c8_hdown(
        &self,
        enc: &Recorder,
        l: &QLin,
        hx: Arg,
        norm: Arg,
        dn: Arg,
        inv: Arg,
        between: impl FnOnce(&Recorder) -> Result<()>,
    ) -> Result<()> {
        let xr = Arg::from(&self.act.c8h);
        self.c8_hyper_x(enc, l, hx, norm, xr, inv, 1)?;
        between(enc)?;
        enc.barrier();
        let (t, g) = t_c8mvn(l, 1);
        self.d(enc, "kC8MvN", &t, &[self.wa(l.w), self.wa(l.s), xr, dn], g, [256, 1, 1])
    }

    /// hyper-connection up + mix (+ inj)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn c8_hup(
        &self,
        enc: &Recorder,
        l: &QLin,
        comb: bool,
        io: [Arg; 5],
        mixed: Arg,
        inj: Arg,
    ) -> Result<()> {
        let (t, g) = t_c8hup(l, comb);
        let [w, s, sg] = self.c8w(l);
        let [dn, hx, norm, inv, bi] = io;
        self.d(enc, "kC8HyperUp", &t, &[w, s, sg, dn, hx, norm, inv, bi, mixed, inj], g, [256, 1, 1])
    }

    /// The trellis lm_head stages 1 (`s1` scan of every row -> logits) and 2 (exact rows of the candidates `cand`
    /// into the logits), with the candidate selection `select` (encoded between them by the caller) in between.
    pub(super) fn c8_lm(
        &self,
        enc: &Recorder,
        x: Arg,
        logits: Arg,
        cand: Arg,
        m: usize,
        select: impl FnOnce(&Recorder) -> Result<()>,
    ) -> Result<()> {
        let s1 = self.lm_s1.as_ref().unwrap();
        let a = &self.act;
        let rot = t_c8rot(H, 1, 0);
        let xr = |j: usize| Arg { buf: &a.xlm, offset: j * H * 2 };
        let inv = Arg::from(&a.inv);
        self.d(enc, "kC8Rot", &rot, &[x, self.wa(s1.c8.unwrap().sg), x, xr(0), inv], [256, 1, 1], [256, 1, 1])?;
        let second = self.lm8.c8.filter(|_| !self.lm_share);
        if let Some(c) = second {
            self.d(enc, "kC8Rot", &rot, &[x, self.wa(c.sg), x, xr(1), inv], [256, 1, 1], [256, 1, 1])?;
        }
        enc.barrier();
        let (t, g) = t_c8mvn(s1, 1);
        self.d(enc, "kC8MvN", &t, &[self.wa(s1.w), self.wa(s1.s), xr(0), logits], g, [256, 1, 1])?;
        enc.barrier();
        select(enc)?;
        let l8 = &self.lm8;
        match l8.c8 {
            Some(_) => {
                let (t, g) = t_c8rows(m, l8.bits);
                let x2 = xr(second.is_some() as usize);
                self.d(enc, "kC8Rows", &t, &[self.wa(l8.w), self.wa(l8.s), x2, cand, logits], g, [256, 1, 1])?
            }
            None => self.d(
                enc,
                "kQ8RowsScatter",
                &[("K", i(H as i64)), ("M", i(m as i64))],
                &[x, self.wa(l8.w), self.wa(l8.s), self.wa(l8.b), cand, logits],
                [m.div_ceil(8) * 256, 1, 1],
                [256, 1, 1],
            )?,
        }
        enc.barrier();
        Ok(())
    }
}
