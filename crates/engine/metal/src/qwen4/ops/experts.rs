//! Routed and shared experts of the MoE layer: one row (decode step) and several rows (verify, merged and tree passes).

use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;

pub(crate) fn t_xgroup(rows: usize, c: XCfg) -> TA {
    vec![("R", i(rows as i64)), ("SMIN", i(c.smin as i64)), ("CAP", i(c.cap as i64))]
}

impl Engine {
    pub(crate) fn enc_moe(&self, enc: &Recorder, li: usize, m: &MoeW) -> Result<()> {
        let a = &self.act;
        let bk = &m.bank;
        let ix = Arg { buf: &a.idx, offset: li * self.idx_stride };
        self.hl(enc, &m.router, &a.mixed, &a.rl)?;
        self.qmv(enc, &m.sgu, &a.mixed, Arg::from(&a.sgu))?;
        self.d(
            enc,
            "experts_shared_gate_dot",
            &t_dot(0),
            &[Arg::from(&a.mixed), self.wa(m.sgate), Arg::from(&a.sg)],
            [512, 1, 1],
            [512, 1, 1],
        )?;
        self.d(
            enc,
            "experts_hadamard_sin",
            &[("RZ", b(false))],
            &[Arg::from(&a.mixed), Arg::from(&bk.sin), Arg::from(&a.xh)],
            [128, 1, 1],
            [128, 1, 1],
        )?;
        enc.barrier();
        self.d(
            enc,
            "experts_router_topk",
            &t_router(),
            &[Arg::from(&a.rl), ix, Arg::from(&a.w)],
            [256, 1, 1],
            [256, 1, 1],
        )?;
        self.c8_mv(enc, &m.sdown, 1, Arg::from(&a.sgu), Arg::from(&a.sh))?;
        enc.barrier();
        let args = [Arg::from(&a.xh), ix, Arg::from(&bk.emap), Arg::from(&bk.gv), Arg::from(&bk.gs), Arg::from(&a.h)];
        self.d(enc, "experts_up", &t_exp_a(), &args, exp_a_grid(PER_TOKEN), [256, 1, 1])?;
        if let Some(sp) = &m.special {
            self.gemv(enc, Arg::from(&sp.gu), 2 * INTER, H, &a.mixed, &a.spgu, Some(li))?;
        }
        enc.barrier();
        let args = [
            Arg::from(&a.h),
            Arg::from(&bk.sdn),
            ix,
            Arg::from(&bk.dmap),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(&a.y),
        ];
        self.d(enc, "experts_down", &t_exp_b(), &args, exp_b_grid(PER_TOKEN), [256, 1, 1])?;
        if let Some(sp) = &m.special {
            let sprm = Arg { buf: &a.spprm, offset: li * 8 };
            self.d(
                enc,
                "experts_swiglu_fp16",
                &[("I", i(INTER as i64))],
                &[Arg::from(&a.spgu), ix, sprm, Arg::from(&a.spa)],
                [INTER, 1, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            self.gemv(enc, Arg::from(&sp.dn), H, INTER, &a.spa, &a.spy, Some(li))?;
        }
        enc.barrier();
        let sp = m.special.is_some();
        let args = [
            Arg::from(&a.y),
            Arg::from(&a.w),
            Arg::from(&a.sh),
            Arg::from(&a.sg),
            Arg::from(&a.inj),
            Arg::from(&a.hx),
            Arg::from(&a.spy),
            ix,
            Arg { buf: &a.spprm, offset: li * 8 },
            Arg::from(&a.hx),
        ];
        self.d(
            enc,
            "experts_combine",
            &[("H", i(H as i64)), ("NS", i(NS as i64)), ("KE", i(PER_TOKEN as i64)), ("SP", b(sp))],
            &args,
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        Ok(())
    }

    /// `exp`: routed-expert kernels (None: the verify pass's choice; Some(true): one decode per distinct expert,
    /// experts_up_verify; Some(false): experts_up / experts_down over the pairs, merged passes of rows of different
    /// sequences, which share almost no experts: the dedupe kernels only cost there)
    pub(crate) fn vmoe(&self, enc: &Recorder, li: usize, m: &MoeW, k: VKey, exp: Option<bool>) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        let bk = &m.bank;
        // router top-k slots of this layer (crate::stats: one per layer)
        let io = li * self.idx_stride * TMAX;
        {
            // router per row through the decode GEMV (the multi-row dense_fp16_matvec_rows has only 16 threadgroups for
            // 256 rows: 3x slower than two concurrent single-row GEMVs)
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
                self.d(
                    enc,
                    "dense_fp16_matvec",
                    &t_gemv_rz(l.n, l.k),
                    &args,
                    [ntg * 32, c[1], c[0] * s],
                    [32, c[1], c[0]],
                )?;
            }
        }
        self.vqmv(enc, &m.sgu, 0, Arg::from(&v.mixed), Arg::from(&v.sgu), s)?;
        // the rows' shared-expert gates and expert inputs in one dispatch each (per row the decode kernels)
        let args = [Arg::from(&v.mixed), self.wa(m.sgate), Arg::from(&v.sg)];
        self.d(enc, "experts_shared_gate_dot", &t_dot(8), &args, [512, s, 1], [512, 1, 1])?;
        let args = [Arg::from(&v.mixed), Arg::from(&bk.sin), Arg::from(&v.xh)];
        self.d(enc, "experts_hadamard_sin", &[("RZ", b(true))], &args, [128, s, 1], [128, 1, 1])?;
        enc.barrier();
        self.vd(
            enc,
            "draft_mtp_router_topk",
            &[("E", i(EXPERTS as i64)), ("K", i(PER_TOKEN as i64))],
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
        // S = 2: one weight decode per distinct expert for both rows when both picked it (experts_up_verify /
        // experts_down_verify, per row = experts_up / experts_down); other S run the 8 S pairs independently
        // verify passes of GROUPED_MIN+ rows (exp = None / Some(true)): grouped by expert (experts_up_grouped_verify /
        // experts_down_grouped_verify)
        let grouped = k.grouped && exp != Some(false);
        let xc = if grouped && v.mgrp.borrow().is_empty() { xcfg(s) } else { None };
        let dedupe = s == 2 && exp != Some(false) && !grouped;
        // merged-pass profile (run/merged.rs): routed expert kernels left out
        // merged passes: per group (sequence) of rows, experts_up_verify for a group of 2 rows (one decode per expert
        // both rows picked: consecutive tokens share ~45 % of their experts), experts_up over the pairs otherwise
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
            let xi = [(0, H * 2), (1, PER_TOKEN * 4), (args.len() - 1, PER_TOKEN * INTER * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(
                        enc,
                        "experts_up_verify",
                        &[("RP", i(EXP_RP as i64))],
                        &a,
                        exp_a_grid(2 * PER_TOKEN),
                        [256, 1, 1],
                    )?;
                } else {
                    self.d(enc, "experts_up", &t_exp_a(), &a, exp_a_grid(PER_TOKEN * n), [256, 1, 1])?;
                }
            }
        } else if let Some(c) = xc {
            // expert tiles: column tiles
            let a = [at(&v.idx, io), Arg::from(&v.xgp), Arg::from(&v.xst), Arg::from(&v.xct), Arg::from(&v.xcnt)];
            self.d(enc, "experts_tiles_verify", &t_xgroup(s, c), &a, [256, 1, 1], [256, 1, 1])?;
            enc.barrier();
            let (gp, cnt) = (Arg::from(&v.xgp), Arg::from(&v.xcnt));
            let bank = [Arg::from(&bk.emap), Arg::from(&bk.gv), Arg::from(&bk.gs), Arg::from(&v.h)];
            let col = [&[Arg::from(&v.xh), gp, Arg::from(&v.xct), cnt][..], &bank].concat();
            self.d(
                enc,
                "experts_up_tiles_verify",
                &[("RP", i(EXP_RP as i64))],
                &col,
                exp_a_grid(PER_TOKEN * s),
                [256, 1, 1],
            )?;
        } else if grouped {
            self.d(enc, "experts_up_grouped_verify", &t_exp_ag(s), &args, exp_a_grid(PER_TOKEN * s), [256, 1, 1])?;
        } else if dedupe {
            self.d(
                enc,
                "experts_up_verify",
                &[("RP", i(EXP_RP as i64))],
                &args,
                exp_a_grid(PER_TOKEN * s),
                [256, 1, 1],
            )?;
        } else {
            self.d(enc, "experts_up", &t_exp_a(), &args, exp_a_grid(PER_TOKEN * s), [256, 1, 1])?;
        }
        let sprm = Arg { buf: &self.act.spprm, offset: li * 8 };
        if let Some(sp) = &m.special {
            for r in 0..s {
                self.vgemv_gated(
                    enc,
                    Arg::from(&sp.gu),
                    2 * INTER,
                    H,
                    at(&v.mixed, r * H * 2),
                    at(&v.idx, io + r * PER_TOKEN * 4),
                    sprm,
                    at(&v.spgu, r * 2 * INTER * 2),
                )?;
            }
        }
        enc.barrier();
        // the shared expert's down projection: beside the routed experts' second half, which are the pass's longest
        // stages, instead of before their first (2 to 8 rows about 2 % faster)
        let sd = &m.sdown;
        self.vqmv(enc, sd, 1, Arg::from(&v.sgu), Arg::from(&v.sh), s)?;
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
            let xi = [(0, PER_TOKEN * INTER * 2), (2, PER_TOKEN * 4), (args.len() - 1, PER_TOKEN * H * 2)];
            for &(r0, n) in &grp {
                let a = goff(&args, r0, &xi);
                if n == 2 {
                    self.d(
                        enc,
                        "experts_down_verify",
                        &[("RB", i(EXP_RB as i64))],
                        &a,
                        exp_b_grid(2 * PER_TOKEN),
                        [256, 1, 1],
                    )?;
                } else {
                    self.d(enc, "experts_down", &t_exp_b(), &a, exp_b_grid(PER_TOKEN * n), [256, 1, 1])?;
                }
            }
        } else if grouped {
            self.d(
                enc,
                "experts_down_input_verify",
                &[],
                &[Arg::from(&v.h), Arg::from(&bk.sdn), Arg::from(&v.hs)],
                [256, s, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            if xc.is_some() {
                let (gp, cnt) = (Arg::from(&v.xgp), Arg::from(&v.xcnt));
                let bank = [Arg::from(&bk.dmap), Arg::from(&bk.dv), Arg::from(&bk.ds), Arg::from(&v.y)];
                let col = [&[Arg::from(&v.hs), gp, Arg::from(&v.xct), cnt][..], &bank].concat();
                self.d(
                    enc,
                    "experts_down_tiles_verify",
                    &[("RB", i(EXP_RB as i64))],
                    &col,
                    exp_b_grid(PER_TOKEN * s),
                    [256, 1, 1],
                )?;
            } else {
                let args = [
                    Arg::from(&v.hs),
                    at(&v.idx, io),
                    Arg::from(&bk.dmap),
                    Arg::from(&bk.dv),
                    Arg::from(&bk.ds),
                    Arg::from(&v.y),
                ];
                self.d(
                    enc,
                    "experts_down_grouped_verify",
                    &t_exp_bg(s),
                    &args,
                    exp_b_grid(PER_TOKEN * s),
                    [256, 1, 1],
                )?;
            }
        } else if dedupe {
            self.d(
                enc,
                "experts_down_verify",
                &[("RB", i(EXP_RB as i64))],
                &args,
                exp_b_grid(PER_TOKEN * s),
                [256, 1, 1],
            )?;
        } else {
            self.d(enc, "experts_down", &t_exp_b(), &args, exp_b_grid(PER_TOKEN * s), [256, 1, 1])?;
        }
        if let Some(sp) = &m.special {
            for r in 0..s {
                let args = [
                    at(&v.spgu, r * 2 * INTER * 2),
                    at(&v.idx, io + r * PER_TOKEN * 4),
                    sprm,
                    at(&v.spa, r * INTER * 2),
                ];
                self.d(enc, "experts_swiglu_fp16", &[("I", i(INTER as i64))], &args, [INTER, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
            for r in 0..s {
                self.vgemv_gated(
                    enc,
                    Arg::from(&sp.dn),
                    H,
                    INTER,
                    at(&v.spa, r * INTER * 2),
                    at(&v.idx, io + r * PER_TOKEN * 4),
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
                at(&v.y, r * PER_TOKEN * H * 2),
                at(&v.w, r * PER_TOKEN * 2),
                at(&v.sh, r * H * 2),
                at(&v.sg, r * 16),
                at(&v.inj, r * NS * 2),
                hx,
                at(&v.spy, r * H * 2),
                at(&v.idx, io + r * PER_TOKEN * 4),
                sprm,
                hx,
            ];
            self.d(
                enc,
                "experts_combine",
                &[("H", i(H as i64)), ("NS", i(NS as i64)), ("KE", i(PER_TOKEN as i64)), ("SP", b(sp))],
                &args,
                [H, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        Ok(())
    }
}

/// The same operation for the rows of a prefill chunk ([`Prefill`](crate::qwen4::run::chunk::Prefill)).
pub mod prefill {

    use crate::device::choose::prefill::*;
    use crate::device::gpu::{Arg, Result};
    use crate::qwen4::run::chunk::dims::*;
    use crate::qwen4::run::chunk::*;
    use crate::qwen4::specs::prefill::*;

    pub mod int8 {
        //! Routed experts with INT8 x INT8 products: the matrix units of the M5 multiply INT8 about twice as fast as fp16, and
        //! exactly. Experts whose weights have few bits anyway run the tile of experts_grouped_prefill_nax with other types: the trellis
        //! values rounded to INT8 as they are decoded, the rotated input rows as INT8 with one scale per row, INT32 sums. The
        //! rest stays fp16.
        use super::*;
        use crate::qwen4::weights::codec::Codec;
        use crate::qwen4::weights::store::codec_index;
        use crate::weights::npy::f16_to_f32;

        /// The most bits a weight of an INT8 tile may have: the rounding to INT8 (about 1 % of a tile's result) is small
        /// against what the trellis code of so few bits has lost already.
        const BITS: usize = 5;
        /// Where the INT8 rows lie in the projections' scratch: behind the shared expert's down projection, the only one that
        /// runs beside the experts.
        const AT: usize = 8 << 20;

        /// Whether a part codec's large tiles run in INT8.
        pub fn fits(c: Codec) -> bool {
            c.nb <= 128 * BITS
        }
        /// Template arguments of experts_grouped_prefill_nax's INT8 form for the Gate/Up (`gate`) or Down tiles of a
        /// codec.
        pub fn targs(gate: bool, c: Codec) -> Vec<i64> {
            let (k, r) = if gate { (H, 2 * I) } else { (I, H) };
            let mut t = Prefill::nax2_targs(k, r, TILE_ROWS, codec_index(c) as i64);
            t.push(peak(c).to_bits() as i64);
            t
        }
        /// The largest absolute value of a codec's codebook.
        pub fn peak(c: Codec) -> f32 {
            (0..=u16::MAX as u32).map(|s| f16_to_f32(c.value(s)).abs()).fold(0., f32::max)
        }

        /// The INT8 tiles of a store: per codec its index and the template arguments for Gate/Up and Down.
        pub(crate) struct Int8(Vec<(i64, [Vec<i64>; 2])>);

        impl Int8 {
            pub(crate) fn new(codecs: &[Codec]) -> Int8 {
                let of = |&c: &Codec| (codec_index(c) as i64, [targs(true, c), targs(false, c)]);
                Int8(codecs.iter().filter(|&&c| fits(c)).map(of).collect())
            }
            pub(crate) fn instances(&self) -> Vec<PfInstance> {
                let mut v: Vec<_> = self
                    .0
                    .iter()
                    .flat_map(|f| f.1.each_ref().map(|t| EXPERTS_GROUPED_INT8_PREFILL_NAX.instance(t)))
                    .collect();
                v.extend([H, I].map(|k| EXPERTS_ROWS_INT8_PREFILL.instance(&[k as i64])));
                v
            }
        }
        impl Prefill {
            /// The codecs whose tiles run in INT8 for a chunk of `s` rows, and the INT8 rows with their scales in the scratch.
            fn int8(&self, gate: bool, s: usize) -> Option<(Arg<'_>, Arg<'_>)> {
                let rows = if gate { s } else { s * TOPK };
                let len = (rows * if gate { H } else { I }).next_multiple_of(256);
                let buf = self
                    .c8
                    .as_ref()
                    .filter(|b| self.is_large(s) && !self.int8.0.is_empty() && AT + len + rows * 4 <= b.len())?;
                Some((Arg { buf, offset: AT }, Arg { buf, offset: AT + len }))
            }
            /// The input rows of the experts' tiles as INT8 (`x`: c.xs for Gate/Up, c.hh for Down), between barriers.
            pub(crate) fn int8_rows(&self, enc: &dyn Enc, gate: bool, x: Arg, s: usize) -> Result<()> {
                let Some((q, ts)) = self.int8(gate, s) else { return Ok(()) };
                let (k, rows) = if gate { (H, s) } else { (I, s * TOPK) };
                enc.dispatch(
                    self.pipe(&EXPERTS_ROWS_INT8_PREFILL, &[k as i64]),
                    &[x, q, ts],
                    [k / 8, rows, 1],
                    [k / 8, 1, 1],
                )?;
                enc.barrier();
                Ok(())
            }
            /// The tiles of codec `f`, if they run in INT8.
            pub(crate) fn grouped_int8(
                &self,
                enc: &dyn Enc,
                gate: bool,
                f: i64,
                s: usize,
                args: &[Arg; 7],
                grid: [usize; 3],
            ) -> Result<bool> {
                let Some((_, targs)) = self.int8.0.iter().find(|c| c.0 == f) else { return Ok(false) };
                let Some((q, ts)) = self.int8(gate, s) else { return Ok(false) };
                let p = self.pipe(&EXPERTS_GROUPED_INT8_PREFILL_NAX, &targs[!gate as usize]);
                enc.dispatch(p, &[q, args[1], args[2], args[3], args[4], args[5], ts, args[6]], grid, [256, 1, 1])?;
                Ok(true)
            }
        }
    }

    impl Prefill {
        /// a[m, i] = silu(gu[m, i]) * gu[m, I + i] for rows 0..m (I = `i`: the shared expert's or an FP16 expert's).
        pub fn swiglu_rows(&self, enc: &dyn Enc, m: usize, i: usize, gu: Arg, a: Arg) -> Result<()> {
            enc.dispatch(self.pipe(&EXPERTS_SWIGLU_PREFILL, &[i as i64]), &[gu, a], [i, m, 1], [256, 1, 1])
        }

        /// [`Self::moe`]; with `next_norm` the combine also writes c.hn = rms(hx) with that weight (the next
        /// hyper-connection's norm, experts_combine_rms_prefill).
        pub(crate) fn moe_fused(
            &self,
            enc: &dyn Enc,
            c: &ChunkBuffers,
            s: usize,
            layer: usize,
            m: &MoeArgs,
            next_norm: Option<Arg>,
        ) -> Result<()> {
            let ix = Arg { buf: &c.idx, offset: layer * c.idx_stride };
            let b = &m.bank;
            self.linear_f16(enc, c, s, a(&c.m), m.router, a(&c.rl))?;
            self.linear_q8(enc, c, s, a(&c.m), m.sgu, a(&c.sgu))?;
            self.gemv_rows(enc, s, a(&c.m), m.sgate, a(&c.sg))?;
            // H(x * sin) of every token row (read per tile through c.tok by the gate_up GEMM)
            enc.dispatch(
                self.pipe(&EXPERTS_HADAMARD_PREFILL, &[]),
                &[a(&c.m), a(b.sin), prm(c, slot::S), a(&c.xs)],
                [128, s.div_ceil(4), 1],
                [128, 1, 1],
            )?;
            if let Some((gu, _)) = m.special {
                self.linear_f16(enc, c, s, a(&c.m), gu, a(&c.spgu))?;
            }
            enc.barrier();
            enc.dispatch(
                self.pipe(&EXPERTS_ROUTER_PREFILL, &[E as i64, TOPK as i64]),
                &[a(&c.rl), ix, a(&c.w)],
                [64, s, 1],
                [64, 1, 1],
            )?;
            self.swiglu_rows(enc, s, SI, a(&c.sgu), a(&c.sa))?;
            if m.special.is_some() {
                self.swiglu_rows(enc, s, I, a(&c.spgu), a(&c.spa))?;
            }
            enc.barrier();
            let (ts, _) = self.tile_cfg(s);
            let pt = self.pipe(&EXPERTS_TILES_PREFILL, &[TOPK as i64, max_tiles(self.rows) as i64, ts as i64]);
            let args = [ix, a(b.emap), prm(c, slot::S), a(&c.tiles), a(&c.tok), a(&c.pw), a(&c.src), a(&c.cnt)];
            enc.dispatch(pt, &args, [1024, 1, 1], [1024, 1, 1])?;
            enc.barrier();
            self.int8_rows(enc, true, a(&c.xs), s)?;
            let nr = s * TOPK;
            self.grouped(enc, H, 2 * I, a(&c.xs), b, true, a(&c.tiles), a(&c.tok), s, a(&c.gu))?;
            // shared expert (and FP16 expert) down projection alongside the gate_up GEMM (fills its tail; measured
            // -2.7 ms per 2048-row chunk vs alongside experts_tiles_prefill, -9 ms vs alongside
            // experts_swiglu_hadamard_prefill)
            self.linear_q8(enc, c, s, a(&c.sa), m.sdown, a(&c.sh))?;
            if let Some((_, dn)) = m.special {
                self.linear_f16(enc, c, s, a(&c.spa), dn, a(&c.spy))?;
            }
            enc.barrier();
            enc.dispatch(
                self.pipe(&EXPERTS_SWIGLU_HADAMARD_PREFILL, &[I as i64]),
                &[a(&c.gu), a(b.sdn), a(&c.cnt), a(&c.hh)],
                [128, nr.div_ceil(4), 1],
                [128, 1, 1],
            )?;
            enc.barrier();
            self.int8_rows(enc, false, a(&c.hh), s)?;
            self.grouped(enc, I, H, a(&c.hh), b, false, a(&c.tiles), a(&c.tok), s, a(&c.ye))?;
            enc.barrier();
            let sp = m.special.is_some() as i64;
            if let Some(nw) = next_norm {
                let pc = self.pipe(&EXPERTS_COMBINE_RMS_PREFILL, &[H as i64, NS as i64, TOPK as i64, sp]);
                let args = [
                    a(&c.ye),
                    a(&c.src),
                    a(&c.w),
                    a(&c.spy),
                    ix,
                    m.spe,
                    a(&c.sg),
                    a(&c.sh),
                    a(&c.inj),
                    nw,
                    a(&c.hx),
                    a(&c.hn),
                ];
                enc.dispatch(pc, &args, [512, s, 1], [512, 1, 1])?;
            } else {
                let pc = self.pipe(&EXPERTS_COMBINE_PREFILL, &[H as i64, NS as i64, TOPK as i64, sp]);
                let args =
                    [a(&c.ye), a(&c.src), a(&c.w), a(&c.spy), ix, m.spe, a(&c.sg), a(&c.sh), a(&c.inj), a(&c.hx)];
                enc.dispatch(pc, &args, [H, s, 1], [256, 1, 1])?;
            }
            enc.barrier();
            Ok(())
        }

        /// Routed-expert grouped GEMM y [rows, r] = x [rows, c] W_e^T over the tile list (experts_grouped_prefill_nax), with the gate_up
        /// (`gate`) or down projection of the layer's bank.
        #[allow(clippy::too_many_arguments)]
        pub(crate) fn grouped(
            &self,
            enc: &dyn Enc,
            c: usize,
            r: usize,
            x: Arg,
            b: &BankArgs,
            gate: bool,
            tiles: Arg,
            xi: Arg,
            s: usize,
            y: Arg,
        ) -> Result<()> {
            let (m, v, sc) = if gate { (b.emap, b.gv, b.gs) } else { (b.dmap, b.dv, b.ds) };
            let args = [x, a(m), a(v), a(sc), tiles, xi, y];
            let (ts, nt) = self.tile_cfg(s);
            // the codecs' tiles side by side: an instance's threadgroups return at once on another codec's tile
            let codecs = b.codecs[!gate as usize];
            for &f in self.fmts.iter().filter(|&&f| codecs >> f & 1 == 1) {
                let grid = [(r / 128) * 256, nt, 1];
                if self.grouped_int8(enc, gate, f, s, &args, grid)? {
                    continue;
                }
                enc.dispatch(
                    self.pipe(&EXPERTS_GROUPED_PREFILL_NAX, &Self::nax2_targs(c, r, ts, f)),
                    &args,
                    grid,
                    [256, 1, 1],
                )?;
            }
            if col_min() > 1 {
                // the experts with fewer than col_min() rows: column tiles on the ALU beside the NAX tiles
                if gate {
                    enc.dispatch(
                        self.pipe(&EXPERTS_UP_TILES_PREFILL, &[col_min() as i64, col_fast() as i64]),
                        &args,
                        [64 * 256, nt, 1],
                        [256, 1, 1],
                    )?;
                } else {
                    enc.dispatch(
                        self.pipe(&EXPERTS_DOWN_TILES_PREFILL, &[col_min() as i64, col_fast() as i64]),
                        &args,
                        [32 * 256, nt, 1],
                        [256, 1, 1],
                    )?;
                }
            }
            Ok(())
        }

        /// (tile rows, worst-case tile count of a chunk of `s` rows = grid) of the routed experts (experts_tiles_prefill clears the
        /// tile list up to the buffer's worst case, `max_tiles(rows)`)
        pub(crate) fn tile_cfg(&self, s: usize) -> (usize, usize) {
            (TILE_ROWS, max_tiles(s))
        }

        /// MoE of rows 0..s (reference `Model::moe` + `routed_prefill_banks`): c.m -> hx += inject(z) with the mlp hyper's
        /// c.inj. Ends with a barrier.
        pub fn moe(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, m: &MoeArgs) -> Result<()> {
            self.moe_fused(enc, c, s, 0, m, None)
        }
    }
}
