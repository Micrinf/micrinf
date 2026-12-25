//! Dense projections: the trellis linears (template arguments, grids, encoders) and the fp16 linears, for one row,
//! several rows, merged rows and prefill rows.

use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;
use crate::qwen4::specs::mtp as ms;

fn c8_can(l: &QLin, s: usize) -> bool {
    c8_can_fits(l.k, l.n, s)
}
/// dense_trellis_matvec_rows_nax of a K-column tensor of N rows (split at N0; `ck`: bits per weight, 0 and 1 are the legacy 8- and 4-bit selectors), EPI 0 plain / 1 inject, for `s`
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
    let t = ta(&[("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", epi), ("NS", NS)]);
    (t, [32 * nsg, n.div_ceil(16), s.div_ceil(16)], [32 * nsg, 1, 1])
}

/// lanes per row of a K-column tensor (one per segment, at most 32)
fn lanes(k: usize) -> usize {
    (k / 128).min(32)
}

/// Simdgroup passes per threadgroup (`RP`) for `units` rows (or channels) of `per_sg` per simdgroup pass: as many as
/// keep >= 128 threadgroups, 1..4; `split` rows (a tensor boundary) must fall on a threadgroup boundary.
pub(crate) fn c8_rp(units: usize, per_sg: usize, split: usize) -> usize {
    let mut rp = (units / (8 * per_sg * 128)).clamp(1, 4);
    while rp > 1 && !split.is_multiple_of(8 * rp * per_sg) {
        rp -= 1;
    }
    rp
}

fn ta(v: &[(&'static str, usize)]) -> TArgs {
    v.iter().map(|&(n, x)| (n, i(x as i64))).collect()
}

/// Trellis-coded dense projections (weights/trellis.rs, kernels/dense.metal) in the decode step: template arguments, grids and
/// the encoders of the trellis linears ([`QLin`]).
///
/// Every decode kernel rotates its input per threadgroup (x' = H (signs * x)); the lm_head rotates the final hidden
/// state once into `act.xlm` (shared by both stages when their signs agree) for the stage-1 scan
/// (dense_trellis_matvec_rows, 4-bit codec) and the stage-2 rows (head_rescore).
///
/// dense_trellis_matvec of `l` (XF 0 plain, 1 swiglu input)
pub(crate) fn t_c8mv(l: &QLin, xf: usize) -> (TArgs, [usize; 3]) {
    let c = l.c8;
    let rps = 32 / lanes(l.k);
    let rp = c8_rp(l.n, rps, c.n0);
    let t =
        ta(&[("K", l.k), ("N", l.n), ("N0", c.n0), ("XF", xf), ("RP", rp), ("CK", l.ck()), ("FA", c8_fa_of(l.k, l.n))]);
    (t, [l.n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
/// dense_trellis_matvec_inject of `l`
pub(crate) fn t_c8inj(l: &QLin) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(l.k);
    let rp = c8_rp(l.n, rps, l.n);
    (
        ta(&[("K", l.k), ("N", l.n), ("NS", NS), ("RP", rp), ("CK", l.bits), ("FA", c8_fa_of(l.k, l.n))]),
        [l.n.div_ceil(8 * rp * rps) * 256, 1, 1],
    )
}
/// hyper_up_mix of `l` (K = 256 inputs, H channels of NS = 4 rows)
pub(crate) fn t_c8hup(l: &QLin, comb: bool) -> (TArgs, [usize; 3]) {
    let cps = 32 / lanes(l.k) / NS;
    let rp = c8_rp(H, cps, H);
    let t = vec![
        ("K", i(l.k as i64)),
        ("H", i(H as i64)),
        ("NS", i(NS as i64)),
        ("COMB", b(comb)),
        ("RP", i(rp as i64)),
        ("CK", i(l.bits as i64)),
        ("FA", i(c8_fa_of(l.k, HC) as i64)),
    ];
    (t, [H.div_ceil(8 * rp * cps) * 256, 1, 1])
}
/// dense_trellis_rotate of one input row of K values for `nt` tensors
pub(crate) fn t_c8rot(k: usize, nt: usize, xf: usize) -> TArgs {
    ta(&[("K", k), ("NT", nt), ("XF", xf)])
}
/// dense_trellis_matvec_rows of `l` for `r` rows of x'
pub(crate) fn t_c8mvn(l: &QLin, r: usize) -> (TArgs, [usize; 3]) {
    let c = l.c8;
    c8_mvn_args(l.k, l.n, c.n0, r, l.ck())
}
/// dense_trellis_matvec_rows of a K-column tensor of N rows (fused pair: split at N0; `ck`: bits per weight, 0 and 1 are the legacy 8- and 4-bit selectors) for `r` rows of x'
pub(crate) fn c8_mvn_args(k: usize, n: usize, n0: usize, r: usize, ck: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(k);
    let rp = c8_rp(n, rps, n0);
    let t = ta(&[("K", k), ("N", n), ("N0", n0), ("R", r), ("RP", rp), ("CK", ck), ("FA", c8_fa_of(k, n))]);
    (t, [n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
/// head_rescore of `m` candidate rows (K = H)
pub(crate) fn t_c8rows(m: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(H);
    (ta(&[("K", H), ("M", m), ("CK", bits), ("FA", c8_fa_rows())]), [m.div_ceil(8 * rps) * 256, 1, 1])
}

/// dense_trellis_matvec_rows_inject of `l` for `r` rows
pub(crate) fn t_c8mvn_inj(l: &QLin, r: usize) -> (TArgs, [usize; 3]) {
    c8_mvn_inj_args(l.k, l.n, r, l.bits)
}
/// dense_trellis_matvec_rows_inject of a K-column tensor of N rows for `r` rows of x'
pub(crate) fn c8_mvn_inj_args(k: usize, n: usize, r: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(k);
    let rp = c8_rp(n, rps, n);
    let t = ta(&[("K", k), ("N", n), ("NS", NS), ("R", r), ("RP", rp), ("CK", bits), ("FA", c8_fa_of(k, n))]);
    (t, [n.div_ceil(8 * rp * rps) * 256, 1, 1])
}
pub(crate) fn t_c8mix(comb: bool) -> TArgs {
    vec![("H", i(H as i64)), ("NS", i(NS as i64)), ("COMB", b(comb))]
}
/// head_rescore_rows of `m` candidates, `mpr` per row, x' rows `xs` halves apart
pub(crate) fn t_c8rows_m(m: usize, mpr: usize, xs: usize, bits: usize) -> (TArgs, [usize; 3]) {
    let rps = 32 / lanes(H);
    (
        ta(&[("K", H), ("M", m), ("MPR", mpr), ("XS", xs), ("CK", bits), ("FA", c8_fa_rows())]),
        [m.div_ceil(8 * rps) * 256, 1, 1],
    )
}
/// tensors of a trellis [`QLin`] (2: a fused pair)
fn nt(l: &QLin) -> usize {
    1 + (l.c8.n0 < l.n) as usize
}
/// rows of one dense_trellis_matvec_rows dispatch of the MTP head
pub(crate) const C8_ROWS: usize = 4;

impl Reg {
    /// The decode kernels of a projection `l` read plainly (dense_trellis_matvec XF 0).
    pub(crate) fn add_ql(&mut self, l: &QLin) {
        self.add("dense_trellis_matvec", t_c8mv(l, 0).0, &[]);
    }
    /// out_proj / o_proj + inject
    pub(crate) fn add_inject(&mut self, l: &QLin) {
        self.add("dense_trellis_matvec_inject", t_c8inj(l).0, &[]);
    }
    /// a hyper-connection's down and up (both inject variants of up)
    pub(crate) fn add_hyper(&mut self, h: &HyperW) {
        self.add("hyper_down_rotate", vec![], &[]);
        self.add("dense_trellis_matvec_rows", t_c8mvn(&h.down, 1).0, &[]);
        for comb in [true, false] {
            self.add("hyper_up_mix", t_c8hup(&h.up, comb).0, &[]);
        }
    }
    /// the shared expert's down projection (swiglu input)
    pub(crate) fn add_swiglu(&mut self, l: &QLin) {
        self.add("dense_trellis_matvec", t_c8mv(l, 1).0, &[]);
    }
    /// The multi-row (verify / merged) kernels of a trellis projection read with input transform `xf` (0 plain, 1
    /// swiglu; 2 hyper down, 3 hyper up), `inject`: out_proj / o_proj.
    pub(crate) fn add_multi(&mut self, l: &QLin, xf: usize, inject: bool) {
        match xf {
            2 => self.add("hyper_down_rotate", vec![], &[]),
            _ => self.add("dense_trellis_rotate", t_c8rot(l.k, nt(l), xf), &[]),
        }
        if c8_fa_of(l.k, l.n) == 2 && c8_nax_min() > 0 {
            self.add("dense_trellis_matvec_rows_nax", t_c8can(l.k, l.n, l.c8.n0, l.ck(), inject as usize, 1).0, &[]);
        }
        for r in 1..=c8_chunk() {
            match inject {
                true => self.add("dense_trellis_matvec_rows_inject", t_c8mvn_inj(l, r).0, &[]),
                false => self.add("dense_trellis_matvec_rows", t_c8mvn(l, r).0, &[]),
            }
        }
        if xf == 3 {
            for comb in [true, false] {
                self.add("hyper_mix_rows", t_c8mix(comb), &[]);
            }
        }
    }
    /// the multi-row trellis lm_head kernels for up to `rows` rows (`mpr` candidates per row; x' rows `xs` apart)
    pub(crate) fn add_multi_lm(&mut self, s1: &QLin, lm8: &QLin, rows: usize, mpr: usize, xs: usize) {
        if c8_fa_of(s1.k, s1.n) == 2 && c8_nax_min() > 0 {
            self.add("dense_trellis_matvec_rows_nax", t_c8can(s1.k, s1.n, s1.n, s1.bits, 0, 1).0, &[]);
        }
        for r in 1..=c8_chunk() {
            self.add("dense_trellis_matvec_rows", t_c8mvn(s1, r).0, &[]);
        }
        for s in 1..=rows {
            self.add("head_rescore_rows", t_c8rows_m(s * mpr, mpr, xs, lm8.bits).0, &[]);
        }
    }
    /// the trellis lm_head kernels (stage 1 `s1`, stage 2 rows of `lm8`, `m` candidates)
    pub(crate) fn add_lm(&mut self, s1: &QLin, lm8: &QLin, m: usize) {
        self.add("dense_trellis_rotate", t_c8rot(H, 1, 0), &[]);
        self.add("dense_trellis_matvec_rows", t_c8mvn(s1, 1).0, &[]);
        self.add("head_rescore", t_c8rows(m, lm8.bits).0, &[]);
    }
}

impl Engine {
    /// x' of `s` rows of `x` for the trellis projection `l` (input transform `xf`, dense_trellis_rotate) into `xr`
    /// ([s][NT][K]); ends with a barrier.
    pub(crate) fn c8_rot_rows(&self, enc: &Recorder, l: &QLin, xf: usize, x: Arg, xr: Arg, s: usize) -> Result<()> {
        // (the norm weights and the inverse rms belong to the kernel's rms input, which no caller here has)
        let (sg, dm) = (self.wa(l.c8.sg), Arg::from(&self.vf.as_ref().unwrap().dummy));
        self.d(
            enc,
            "dense_trellis_rotate",
            &t_c8rot(l.k, nt(l), xf),
            &[x, sg, dm, xr, dm],
            [nt(l) * 256, s, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        Ok(())
    }

    /// y [s][N] = W x'_r for the `s` rows of x' in `xr` (dense_trellis_rotate output), in dispatches of up to
    /// [`c8_chunk`] rows
    pub(crate) fn c8_mv_rows(&self, enc: &Recorder, l: &QLin, xr: Arg, y: Arg, s: usize) -> Result<()> {
        if c8_can(l, s) {
            let (t, g, tg) = t_c8can(l.k, l.n, l.c8.n0, l.ck(), 0, s);
            let dm = self.vrows(0);
            return self.d(
                enc,
                "dense_trellis_matvec_rows_nax",
                &t,
                &[self.wa(l.w), self.wa(l.s), xr, self.vrows(s), dm, dm, y],
                g,
                tg,
            );
        }
        for (c0, r) in c8_chunks(s) {
            let (t, g) = t_c8mvn(l, r);
            let xo = Arg { buf: xr.buf, offset: xr.offset + c0 * nt(l) * l.k * 2 };
            let yo = Arg { buf: y.buf, offset: y.offset + c0 * l.n * 2 };
            self.d(enc, "dense_trellis_matvec_rows", &t, &[self.wa(l.w), self.wa(l.s), xo, yo], g, [256, 1, 1])?;
        }
        Ok(())
    }

    /// out_proj / o_proj of `s` rows of x' + inject into the bus rows hx [s][4 N] with inj [s][4]
    pub(crate) fn c8_inject_rows(&self, enc: &Recorder, l: &QLin, xr: Arg, hx: Arg, inj: Arg, s: usize) -> Result<()> {
        if c8_can(l, s) {
            let (t, g, tg) = t_c8can(l.k, l.n, l.n, l.bits, 1, s);
            return self.d(
                enc,
                "dense_trellis_matvec_rows_nax",
                &t,
                &[self.wa(l.w), self.wa(l.s), xr, self.vrows(s), hx, inj, hx],
                g,
                tg,
            );
        }
        for (c0, r) in c8_chunks(s) {
            let (t, g) = t_c8mvn_inj(l, r);
            let xo = Arg { buf: xr.buf, offset: xr.offset + c0 * l.k * 2 };
            let ho = Arg { buf: hx.buf, offset: hx.offset + c0 * NS * l.n * 2 };
            let io = Arg { buf: inj.buf, offset: inj.offset + c0 * NS * 2 };
            self.d(
                enc,
                "dense_trellis_matvec_rows_inject",
                &t,
                &[self.wa(l.w), self.wa(l.s), xo, ho, io, ho],
                g,
                [256, 1, 1],
            )?;
        }
        Ok(())
    }

    /// The trellis projections of the layers as the prefill binds them: (K, N, the first tensor's rows, CK).
    pub(crate) fn trellis_dense(&self) -> Vec<[usize; 4]> {
        let mut all = vec![self.mixer.down, self.mixer.up];
        for l in &self.layers {
            all.extend([l.attn_hc.down, l.attn_hc.up, l.mlp_hc.down, l.mlp_hc.up, l.moe.sgu, l.moe.sdown]);
            match &l.mixer {
                Mixer::Lin(w) => all.extend([w.qkvz, w.out]),
                Mixer::Attn(w) => all.extend([w.q, w.o]),
            }
        }
        all.iter().map(|l| [l.k, l.n, l.c8.n0, l.ck()]).collect()
    }

    pub(crate) fn c8w<'a>(&'a self, l: &QLin) -> [Arg<'a>; 3] {
        [self.wa(l.w), self.wa(l.s), self.wa(l.c8.sg)]
    }

    /// y = W x of a trellis projection (XF 0 plain, 1 swiglu of x = [g, u])
    pub(crate) fn c8_mv(&self, enc: &Recorder, l: &QLin, xf: usize, x: Arg, y: Arg) -> Result<()> {
        let (t, g) = t_c8mv(l, xf);
        let [w, s, sg] = self.c8w(l);
        self.d(enc, "dense_trellis_matvec", &t, &[w, s, sg, x, y], g, [256, 1, 1])
    }

    /// out_proj / o_proj + inject: hx = h0 + fp16(y) * inj per stream
    pub(crate) fn c8_inject(&self, enc: &Recorder, l: &QLin, x: Arg, h0: Arg, inj: Arg, hx: Arg) -> Result<()> {
        let (t, g) = t_c8inj(l);
        let [w, s, sg] = self.c8w(l);
        self.d(enc, "dense_trellis_matvec_inject", &t, &[w, s, sg, x, h0, inj, hx], g, [256, 1, 1])
    }
}

impl Engine {
    pub(crate) fn qmv(&self, enc: &Recorder, l: &QLin, x: &Buffer, y: Arg) -> Result<()> {
        self.c8_mv(enc, l, 0, Arg::from(x), y)
    }

    /// out_proj / o_proj of a decode step from `x` with the hyper-connection inject into act.hx
    pub(crate) fn qmv_inject(&self, enc: &Recorder, o: &QLin, x: Arg) -> Result<()> {
        let a = &self.act;
        let [hx, inj] = [&a.hx, &a.inj].map(Arg::from);
        self.c8_inject(enc, o, x, hx, inj, hx)
    }

    pub(crate) fn gemv(
        &self,
        enc: &Recorder,
        w: Arg,
        n: usize,
        k: usize,
        x: &Buffer,
        y: &Buffer,
        gate: Option<usize>,
    ) -> Result<()> {
        let c = gemv_cfg(n, k);
        let block_m = c[0] * c[2] * c[4];
        let ntg = n.div_ceil(block_m);
        let prm = match gate {
            Some(li) => Arg { buf: &self.act.spprm, offset: li * 8 },
            None => Arg { buf: &self.act.spprm, offset: 0 },
        };
        let ix = Arg { buf: &self.act.idx, offset: gate.map_or(0, |li| li * self.idx_stride) };
        let a = [w, Arg::from(x), ix, prm, Arg::from(y)];
        self.d(enc, "dense_fp16_matvec", &t_gemv(n, k, gate.is_some()), &a, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
    }

    pub(crate) fn hl(&self, enc: &Recorder, l: &HLin, x: &Buffer, y: &Buffer) -> Result<()> {
        if a1f16_fits(l.k, l.n) {
            // A1: the fp16 linear in the canonical order (verify / merged / tree passes run the same kernel)
            let w = self.wa(l.w);
            let (x, y) = (Arg::from(x), Arg::from(y));
            let a = [w, w, w, x, x, x, Arg::from(&self.act.one), y];
            if a1f16_alu(1) {
                let (g, tg) = a1q8a_grid_kn(l.k, l.n);
                return self.d(enc, "dense_int8_matvec_rows", &t_a1q8a_kn(l.k, l.n, 0, 0, 1), &a, g, tg);
            }
            let (g, tg) = a1q8_grid_kn(l.k, l.n, 1, 1);
            return self.d(enc, "dense_int8_matvec_rows_nax", &t_a1q8_kn(l.k, l.n, 0, 0, 1), &a, g, tg);
        }
        self.gemv(enc, self.wa(l.w), l.n, l.k, x, y, None)
    }

    /// y = W x of `s` rows through the trellis projection `l` (input transform `xm`)
    pub(crate) fn vqmv(&self, enc: &Recorder, l: &QLin, xm: usize, x: Arg, y: Arg, s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        // (the barrier first: the x' scratch is shared by every trellis projection of the pass)
        enc.barrier();
        let xr = Arg::from(&v.c8x);
        self.c8_rot_rows(enc, l, xm, x, xr, s)?;
        self.c8_mv_rows(enc, l, xr, y, s)
    }

    pub(crate) fn vgemv(&self, enc: &Recorder, l: &HLin, x: Arg, y: Arg, s: usize) -> Result<()> {
        if a1f16_fits(l.k, l.n) {
            // A1: every row in the canonical order (decode steps run the same kernel)
            let v = self.vf.as_ref().unwrap();
            let w = self.wa(l.w);
            let args = [w, w, w, x, x, x, Arg { buf: &v.ntab, offset: 4 * s }, y];
            if a1f16_alu(s) {
                let (grid, tg) = a1q8a_grid_kn(l.k, l.n);
                return self.vd(enc, "dense_int8_matvec_rows", &t_a1q8a_kn(l.k, l.n, 0, 0, 1), &args, grid, tg);
            }
            let mb = a1_mb(s);
            let (grid, tg) = a1q8_grid_kn(l.k, l.n, s, mb);
            return self.vd(enc, "dense_int8_matvec_rows_nax", &t_a1q8_kn(l.k, l.n, 0, 0, mb), &args, grid, tg);
        }
        let c = ms::gemv_cfg(l.n, l.k);
        let merged = self.vf.as_ref().unwrap().merged.get();
        let mr = |s: usize| s.clamp(1, if merged { MMAX } else { SMAX });
        if let Some(t) = t_vgemv(l.n, l.k, mr(s)) {
            let ntg = l.n.div_ceil(c[0] * c[2] * c[4]);
            let v = self.vf.as_ref().unwrap();
            let nr = Arg { buf: &v.ntab, offset: 4 * s };
            // merged passes (run/merged.rs): unrolled loops
            let src = if merged && s >= 2 { "dense_fp16_matvec_rows_merged" } else { "dense_fp16_matvec_rows" };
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
            "draft_mtp_matvec",
            &ms::t_gemv(l.n, l.k),
            &[self.wa(l.w), x, y],
            [ntg * 32 * s, c[1], c[0]],
            [32, c[1], c[0]],
        )
    }

    /// out_proj / o_proj of the S rows + inject into the bus rows
    pub(crate) fn vinject(&self, enc: &Recorder, o: &QLin, x: Arg, s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        enc.barrier();
        let xr = Arg::from(&v.c8x);
        self.c8_rot_rows(enc, o, 0, x, xr, s)?;
        self.c8_inject_rows(enc, o, xr, Arg::from(&v.hx), Arg::from(&v.inj), s)
    }

    /// decode dense_fp16_matvec with GATE (FP16 routed expert) for one row
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vgemv_gated(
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
        self.d(
            enc,
            "dense_fp16_matvec",
            &t_gemv(n, k, true),
            &[w, x, idx, prm, y],
            [ntg * 32, c[1], c[0]],
            [32, c[1], c[0]],
        )
    }
}

/// dense_fp16_matvec_rows template arguments (None: the MLX tiles use BN > 1, take draft_mtp_matvec per row)
pub(crate) fn t_vgemv(n: usize, k: usize, mr: usize) -> Option<TA> {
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

/// The same operation for the rows of a prefill chunk ([`Prefill`](crate::qwen4::run::chunk::Prefill)).
pub(crate) mod prefill {

    use crate::device::choose::prefill::*;
    use crate::device::gpu::{Arg, Result};
    use crate::qwen4::run::chunk::dims::*;
    use crate::qwen4::run::chunk::*;
    use crate::qwen4::specs::prefill::*;

    impl Prefill {
        /// y = x W^T of a trellis projection (route [`C8Route`]): natively x' of the rows (dense_trellis_rotate_prefill
        /// into the scratch) and dense_trellis_matmul_prefill_nax per tensor, or its fp16 copy
        /// (dense_trellis_decode_prefill into the scratch) and the fp16 GEMM of [`Self::linear_f16`]'s choice; between
        /// barriers (the scratch is free once the barrier before it passed). `prm_m`: the row count (one i32) for the
        /// GEMM.
        pub(crate) fn linear_c8(&self, enc: &dyn Enc, s: usize, prm_m: Arg, x: Arg, w: QW, y: Arg) -> Result<()> {
            let scratch = self.c8.as_ref().expect("Prefill::enable_c8");
            let n0 = w.c8;
            enc.barrier();
            // rotations of the chunk's rows: 1 for one tensor or a pair with shared signs, else 2
            let nt = if n0 < w.n && !w.one_x { 2 } else { 1 };
            // (every codec: dense_trellis_matmul_prefill_nax decodes the tensor's own codec into its tile)
            let native = c8_nax_fits(w.k, w.n, n0)
                && s * nt * w.k * 2 <= scratch.len()
                && match self.c8_route {
                    C8Route::Deq => false,
                    C8Route::Nax => true,
                    C8Route::Auto => s * nt < w.n && s * nt <= NATIVE_ROWS,
                };
            if native {
                // x' of the rows (once, or per tensor of a pair) into the scratch, then one NAX GEMM per tensor
                let xr = Arg::from(scratch);
                let p = self.pipe(&DENSE_TRELLIS_ROTATE_PREFILL, &[w.k as i64, nt as i64]);
                enc.dispatch(p, &[x, w.w[2], prm_m, xr], [nt * 256, s, 1], [256, 1, 1])?;
                enc.barrier();
                let mut r0 = 0;
                let (cks, bits0) = ck_parts(w.bits);
                for (t, part) in [n0, w.n - n0].into_iter().filter(|&p| p > 0).enumerate() {
                    let p =
                        self.pipe(&DENSE_TRELLIS_MATMUL_PREFILL_NAX, &c8_nax_targs(w.k, part, w.n, nt * w.k, cks[t]));
                    // rows4 words of rows r0.. (r0 % 4 == 0): r0 K bits0 / 8 bytes on; scales r0 4 bytes on
                    let wa = Arg { buf: w.w[0].buf, offset: w.w[0].offset + r0 * w.k * bits0 / 8 };
                    let sa = Arg { buf: w.w[1].buf, offset: w.w[1].offset + r0 * 4 };
                    let xa = Arg { buf: scratch, offset: (t % nt) * w.k * 2 };
                    let ya = Arg { buf: y.buf, offset: y.offset + r0 * 2 };
                    let [bm, bn, nsg] = C8_NAX;
                    let tg = 32 * nsg;
                    enc.dispatch(p, &[xa, wa, sa, prm_m, ya], [(part / bn) * tg, s.div_ceil(bm), 1], [tg, 1, 1])?;
                    r0 += part;
                }
                return Ok(());
            }
            let p = self.pipe(&DENSE_TRELLIS_DECODE_PREFILL, &[w.k as i64, w.n as i64, n0 as i64, w.bits as i64]);
            enc.dispatch(p, &[w.w[0], w.w[1], w.w[2], Arg::from(scratch)], [w.n * 256, 1, 1], [256, 1, 1])?;
            enc.barrier();
            let ws = Arg::from(scratch);
            if w.n <= 64 || s <= 64 {
                let (sn, ks) = thin_split(s);
                let p = self.pipe(&DENSE_MATMUL_THIN_PREFILL_NAX, &[w.k as i64, w.n as i64, sn as i64, ks as i64]);
                let tiles = s.div_ceil(32) * w.n.div_ceil(32 * sn);
                let t = 32 * sn * ks;
                return enc.dispatch(p, &[x, ws, prm_m, y], [tiles * t, 1, 1], [t, 1, 1]);
            }
            if self.is_large(s) && mm_fits(w.k, w.n) {
                return enc.dispatch(
                    self.pipe(&DENSE_MATMUL_PREFILL_NAX, &[w.k as i64, w.n as i64]),
                    &[x, ws, y],
                    [w.n, s.div_ceil(64), 1],
                    [128, 1, 1],
                );
            }
            let p = self.pipe(
                &DENSE_MATMUL_STAGED_PREFILL_NAX,
                &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64],
            );
            f16_gemm(enc, p, self.gemm, s, w.n, x, ws, prm_m, y)
        }

        /// y[m, n] = x[m, k] W^T (trellis) with the row count read from `prm` (one i32), for the shapes of Q8_SHAPES.
        pub fn linear_q8_rows(&self, enc: &dyn Enc, m: usize, prm_m: Arg, x: Arg, w: QW, y: Arg) -> Result<()> {
            self.linear_c8(enc, m, prm_m, x, w, y)
        }

        /// y[s, n] = x[s, k] W^T (trellis).
        pub fn linear_q8(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, x: Arg, w: QW, y: Arg) -> Result<()> {
            self.linear_c8(enc, s, prm(c, slot::S), x, w, y)
        }

        /// y[s, n] = x[s, k] W^T (fp16 W), with MLX's kernel choice: thin for N <= 64 or M <= 64, else the regular GEMM.
        pub fn linear_f16(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, x: Arg, w: FW, y: Arg) -> Result<()> {
            if w.n <= 64 || s <= 64 {
                return self.linear_f16_thin(enc, s, prm(c, slot::S), x, w, y);
            }
            assert!(F16_SHAPES.contains(&(w.k, w.n)), "no fp16 GEMM for {}x{}", w.k, w.n);
            if self.is_large(s) && mm_fits(w.k, w.n) {
                return enc.dispatch(
                    self.pipe(&DENSE_MATMUL_PREFILL_NAX, &[w.k as i64, w.n as i64]),
                    &[x, w.w, y],
                    [w.n, s.div_ceil(64), 1],
                    [128, 1, 1],
                );
            }
            let p = self.pipe(
                &DENSE_MATMUL_STAGED_PREFILL_NAX,
                &[w.k as i64, w.n as i64, self.gemm.bm as i64, self.gemm.wm as i64],
            );
            f16_gemm(enc, p, self.gemm, s, w.n, x, w.w, prm(c, slot::S), y)
        }

        /// y[m, n] = x[m, k] W^T (fp16 W) through the thin NAX kernel, the row count read from `prm_m` (one i32).
        pub fn linear_f16_thin(&self, enc: &dyn Enc, m: usize, prm_m: Arg, x: Arg, w: FW, y: Arg) -> Result<()> {
            let (sn, ks) = thin_split(m);
            let p = self.pipe(&DENSE_MATMUL_THIN_PREFILL_NAX, &[w.k as i64, w.n as i64, sn as i64, ks as i64]);
            let tiles = m.div_ceil(32) * w.n.div_ceil(32 * sn);
            let t = 32 * sn * ks;
            enc.dispatch(p, &[x, w.w, prm_m, y], [tiles * t, 1, 1], [t, 1, 1])
        }

        /// y[r] = mat[r, :H] . vec for rows r < s (MLX gemv with the activations as the matrix: `mx::matmul(x, W^T)`, W
        /// [1, H]).
        pub fn gemv_rows(&self, enc: &dyn Enc, s: usize, mat: Arg, vec: Arg, y: Arg) -> Result<()> {
            let n = if s <= 128 { 128 } else { self.rows.max(129) };
            let c = gemv_cfg(n, H);
            assert_eq!(c[1..], gemv_cfg(s.max(4), H)[1..], "gemv tile class");
            let block_m = c[0] * c[2] * c[4];
            let ntg = s.div_ceil(block_m);
            let p = self.pipe(&DENSE_FP16_MATVEC_PREFILL, &Self::gemv_targs(n, H));
            enc.dispatch(p, &[mat, vec, vec, vec, y], [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
        }
    }
}
