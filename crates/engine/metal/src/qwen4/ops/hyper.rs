//! Hyper-connections, their RMS norms, the trellis hyper kernels and the per-layer embedding (PLE) step: one row, several
//! rows, merged rows and tree rows.

use crate::qwen4::ops::dense::*;
use crate::qwen4::run::merged::*;
use crate::qwen4::run::tree::*;
use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;

impl Engine {
    /// hyper-connection (reference Model::hyper): hx -> mixed (+ inj); the RMS is recomputed inside the
    /// down / inject kernels (bit-identical, one stage less)
    pub(crate) fn enc_hyper(&self, enc: &Recorder, h: &HyperW) -> Result<()> {
        let a = &self.act;
        let d = &h.down;
        let inject = |enc: &Recorder| -> Result<()> {
            if let Some(inj) = &h.inject {
                let c = gemv_cfg(inj.n, inj.k);
                let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
                let args = [self.wa(inj.w), Arg::from(&a.hx), self.wa(h.norm), Arg::from(&a.bi)];
                let (g, t) = ([ntg * 32, c[1], c[0]], [32, c[1], c[0]]);
                self.d(enc, "hyper_inject_matvec", &t_gemv_hn(inj.n, inj.k, false), &args, g, t)?;
            }
            Ok(())
        };
        let io = [&a.hx, &a.dn, &a.inv].map(Arg::from);
        self.c8_hdown(enc, d, io[0], self.wa(h.norm), io[1], io[2], inject)?;
        enc.barrier();
        let comb = h.inject.is_some();
        let io = [&a.dn, &a.hx].map(Arg::from);
        let io = [io[0], io[1], self.wa(h.norm), Arg::from(&a.inv), Arg::from(if comb { &a.bi } else { &a.dh })];
        self.c8_hup(enc, &h.up, comb, io, Arg::from(&a.mixed), Arg::from(if comb { &a.inj } else { &a.dh }))?;
        enc.barrier();
        Ok(())
    }

    pub(crate) fn rms4(&self, enc: &Recorder, x: &Buffer, w: usize, y: &Buffer) -> Result<()> {
        self.d(
            enc,
            "hyper_rms",
            &t_rms(H, H, H, NS),
            &[Arg::from(x), self.wa(w), Arg::from(y)],
            [512 * NS, 1, 1],
            [512, 1, 1],
        )
    }

    pub(crate) fn enc_ple(&self, enc: &Recorder, p: &PleW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.hl(enc, &p.key, &a.emb, &a.knr)?;
        self.hl(enc, &p.val, &a.emb, &a.val)?;
        self.rms4(enc, &a.hx, p.norm_query, &a.qn)?;
        enc.barrier();
        self.rms4(enc, &a.knr, p.norm_key, &a.kn)?;
        enc.barrier();
        let args = [Arg::from(&a.kn), Arg::from(&a.qn), Arg::from(&a.val), self.fc(2), Arg::from(&a.gv)];
        self.d(
            enc,
            "hyper_ple_gate",
            &[("H", i(H as i64)), ("NS", i(NS as i64))],
            &args,
            [NS * 512, 1, 1],
            [512, 1, 1],
        )?;
        enc.barrier();
        self.rms4(enc, &a.gv, p.norm_conv, &a.gvn)?;
        enc.barrier();
        let (cur, nxt) = (&a.ple[v.par], &a.ple[1 - v.par]);
        let args = [
            Arg::from(cur),
            Arg::from(&a.gvn),
            Arg::from(&a.gv),
            self.wa(p.conv_w),
            Arg::from(&a.hx),
            Arg::from(&a.hx),
            Arg::from(nxt),
        ];
        self.d(enc, "hyper_ple_conv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    /// hyper-connection of the S bus rows -> vf.mixed (+ vf.inj)
    pub(crate) fn vhyper(&self, enc: &Recorder, h: &HyperW, s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        // down (x' and 1/rms of every row) + the inject GEMVs per row with the decode kernel, all concurrent; then up + mix
        let d = &h.down;
        if let Some(inj) = &h.inject {
            // the rows' inject GEMVs in one dispatch (grid z = rows; per row the decode kernel)
            let c = gemv_cfg(inj.n, inj.k);
            let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
            let args = [self.wa(inj.w), Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.bi)];
            let (g, t) = ([ntg * 32, c[1], c[0] * s], [32, c[1], c[0]]);
            self.d(enc, "hyper_inject_matvec", &t_gemv_hn(inj.n, inj.k, true), &args, g, t)?;
        }
        // (x' and 1/rms of every row, beside the inject GEMVs; the x' scratch is free since the caller's barrier)
        let xr = Arg::from(&v.c8x);
        self.c8_hyper_x(enc, d, Arg::from(&v.hx), self.wa(h.norm), xr, Arg::from(&v.hinv), s)?;
        enc.barrier();
        self.c8_mv_rows(enc, d, xr, Arg::from(&v.hact), s)?;
        enc.barrier();
        let comb = h.inject.is_some();
        let u = &h.up;
        let (xr, up) = (Arg::from(&v.c8x), Arg::from(&v.c8y));
        self.c8_rot_rows(enc, u, 3, Arg::from(&v.hact), xr, s)?;
        self.c8_mv_rows(enc, u, xr, up, s)?;
        enc.barrier();
        let a =
            [up, Arg::from(&v.hx), self.wa(h.norm), Arg::from(&v.hinv), Arg::from(if comb { &v.bi } else { &v.dummy })];
        let o = [Arg::from(&v.mixed), Arg::from(if comb { &v.inj } else { &v.dummy })];
        self.d(
            enc,
            "hyper_mix_rows",
            &t_c8mix(comb),
            &[a[0], a[1], a[2], a[3], a[4], o[0], o[1]],
            [H, s, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        Ok(())
    }

    /// engine hyper_rms over `rows` rows of H (weight rows cycle over the 4 streams)
    pub(crate) fn vrms(&self, enc: &Recorder, x: Arg, w: usize, y: Arg, rows: usize) -> Result<()> {
        self.d(enc, "hyper_rms", &t_rms(H, H, H, NS), &[x, self.wa(w), y], [512 * rows, 1, 1], [512, 1, 1])
    }

    pub(crate) fn vple(&self, enc: &Recorder, p: &PleW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let a = &self.act;
        let s = k.s;
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), NS * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), NS * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(
                enc,
                "hyper_ple_gate",
                &[("H", i(H as i64)), ("NS", i(NS as i64))],
                &args,
                [NS * 512, 1, 1],
                [512, 1, 1],
            )?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), NS * s)?;
        enc.barrier();
        let st = PLE_STATE_ROWS * HC * 2;
        for r in 0..s {
            let cur = match r {
                0 => Arg::from(&a.ple[k.par]),
                1 => Arg::from(&a.ple[1 - k.par]),
                _ => at(&v.ple_scr, (r - 2) * st),
            };
            let nxt = if r == 0 { Arg::from(&a.ple[1 - k.par]) } else { at(&v.ple_scr, (r - 1) * st) };
            let o = r * HC * 2;
            let args = [cur, at(&v.gvn, o), at(&v.gv, o), self.wa(p.conv_w), at(&v.hx, o), at(&v.hx, o), nxt];
            self.d(enc, "hyper_ple_conv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            enc.barrier();
        }
        Ok(())
    }

    pub(crate) fn mple(&self, enc: &Recorder, p: &PleW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), NS * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), NS * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(
                enc,
                "hyper_ple_gate",
                &[("H", i(H as i64)), ("NS", i(NS as i64))],
                &args,
                [NS * 512, 1, 1],
                [512, 1, 1],
            )?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), NS * s)?;
        enc.barrier();
        let st = PLE_STATE_ROWS * HC * 2;
        let nmax = gs.iter().map(|g| g.n).max().unwrap_or(0);
        for t in 0..nmax {
            for g in gs.iter().filter(|g| t < g.n) {
                let ple = &g.seq.ple;
                let cur = match t {
                    0 => Arg::from(&ple[g.par]),
                    1 => Arg::from(&ple[1 - g.par]),
                    _ => at(&v.ple_scr, (g.r0 + t - 2) * st),
                };
                let nxt = if t == 0 { Arg::from(&ple[1 - g.par]) } else { at(&v.ple_scr, (g.r0 + t - 1) * st) };
                let r = g.r0 + t;
                let o = r * HC * 2;
                let args = [cur, at(&v.gvn, o), at(&v.gv, o), self.wa(p.conv_w), at(&v.hx, o), at(&v.hx, o), nxt];
                self.d(enc, "hyper_ple_conv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
        }
        Ok(())
    }

    /// PLE of the tree rows: as `vple` with hyper_ple_conv_tree (input state = the parent's output state)
    pub(crate) fn tple(&self, enc: &Recorder, p: &PleW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), NS * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), NS * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(
                enc,
                "hyper_ple_gate",
                &[("H", i(H as i64)), ("NS", i(NS as i64))],
                &args,
                [NS * 512, 1, 1],
                [512, 1, 1],
            )?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), NS * s)?;
        enc.barrier();
        let st = PLE_STATE_ROWS * HC * 2;
        for t in 0..gs.iter().map(|g| g.n).max().unwrap_or(0) {
            for g in gs.iter().filter(|g| t < g.n) {
                let (r, scr) = (g.r0 + t, g.r0 * st);
                let o = r * HC * 2;
                let args = [
                    Arg::from(&g.seq.ple[g.par]),
                    at(&tr.ple, scr),
                    at(&v.gvn, o),
                    at(&v.gv, o),
                    self.wa(p.conv_w),
                    at(&v.hx, o),
                    self.vprm(r),
                    at(&v.hx, o),
                    at(&tr.ple, r * st),
                ];
                self.vd(enc, "hyper_ple_conv_tree", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
        }
        Ok(())
    }

    /// x' of the hyper-connection down `l` for `s` rows hx [s][4 H] (rms with `norm`) into `xr` [s][K], 1/rms into `inv` [s][4]
    /// (hyper_down_rotate). A barrier before their readers is the caller's.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn c8_hyper_x(
        &self,
        enc: &Recorder,
        l: &QLin,
        hx: Arg,
        norm: Arg,
        xr: Arg,
        inv: Arg,
        s: usize,
    ) -> Result<()> {
        let sg = self.wa(l.c8.sg);
        self.d(enc, "hyper_down_rotate", &[], &[sg, hx, norm, xr, inv], [NS * 256, s, 1], [256, 1, 1])
    }

    /// hyper-connection down (rms of hx with `norm`): dn, 1/rms -> inv; `between`: encoded beside the first of the two
    /// steps (the inject GEMV reading hx).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn c8_hdown(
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
        self.d(enc, "dense_trellis_matvec_rows", &t, &[self.wa(l.w), self.wa(l.s), xr, dn], g, [256, 1, 1])
    }

    /// hyper-connection up + mix (+ inj)
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn c8_hup(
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
        self.d(enc, "hyper_up_mix", &t, &[w, s, sg, dn, hx, norm, inv, bi, mixed, inj], g, [256, 1, 1])
    }
}

/// The same operation for the rows of a prefill chunk ([`Prefill`](crate::qwen4::run::chunk::Prefill)).
pub(crate) mod prefill {

    use crate::device::gpu::{Arg, Result};
    use crate::qwen4::run::chunk::dims::*;
    use crate::qwen4::run::chunk::*;
    use crate::qwen4::specs::prefill::*;

    impl Prefill {
        /// The hyper-connection's up-projection input of rows 0..m: a = silu(dn / NS) (hyper_act_prefill).
        pub fn hyper_act_rows(&self, enc: &dyn Enc, m: usize, dn: Arg, a: Arg) -> Result<()> {
            enc.dispatch(self.pipe(&HYPER_ACT_PREFILL, &[HL as i64, NS as i64]), &[dn, a], [HL, m, 1], [HL, 1, 1])
        }

        /// The hyper-connection's mix of rows 0..m (hyper_mix_prefill): mixed from up and hn; `bi_inj`: (bi, inj) with
        /// an inject weight.
        pub fn hyper_mix_rows(
            &self,
            enc: &dyn Enc,
            m: usize,
            up: Arg,
            hn: Arg,
            mixed: Arg,
            bi_inj: Option<(Arg, Arg)>,
        ) -> Result<()> {
            let p = self.pipe(&HYPER_MIX_PREFILL, &[H as i64, NS as i64, bi_inj.is_some() as i64]);
            let (bi, inj) = bi_inj.unwrap_or((up, up));
            enc.dispatch(p, &[up, hn, bi, mixed, inj], [H, m, 1], [256, 1, 1])
        }

        /// Model::rms over `rows` rows of H values (weights indexed by row % NS: a [rows / NS, NS H] tensor with group H).
        pub(crate) fn rms(&self, enc: &dyn Enc, rows: usize, x: Arg, w: Arg, y: Arg) -> Result<()> {
            let p = self.pipe(&HYPER_RMS_PREFILL, &[H as i64, H as i64, H as i64, NS as i64]);
            enc.dispatch(p, &[x, w, y], [512 * rows, 1, 1], [512, 1, 1])
        }

        /// Hyper-connection of rows 0..s (reference `Model::hyper`): c.hx -> `out` [s, H] (mixed); with an inject
        /// weight also c.inj [s, NS]. Ends with a barrier.
        pub fn hyper(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, h: &HyperArgs, out: Arg) -> Result<()> {
            self.hyper_from(enc, c, s, h, out, false)
        }

        /// [`Self::hyper`]; `normed`: c.hn already holds rms(c.hx) with this hyper's norm (fused into the kernel that last
        /// wrote c.hx: hyper_inject_rms_prefill / experts_combine_rms_prefill).
        pub(crate) fn hyper_from(
            &self,
            enc: &dyn Enc,
            c: &ChunkBuffers,
            s: usize,
            h: &HyperArgs,
            out: Arg,
            normed: bool,
        ) -> Result<()> {
            if !normed {
                self.rms(enc, s * NS, a(&c.hx), h.norm, a(&c.hn))?;
                enc.barrier();
            }
            if let (Some(scratch), true) = (&self.c8, self.is_large(s)) {
                let (dn, un) = (h.down.c8, h.up.c8);
                // both projections with the steps after them in one pass each
                let deq = |w: QW, n0: usize| {
                    let p =
                        self.pipe(&DENSE_TRELLIS_DECODE_PREFILL, &[w.k as i64, w.n as i64, n0 as i64, w.bits as i64]);
                    enc.dispatch(p, &[w.w[0], w.w[1], w.w[2], a(scratch)], [w.n * 256, 1, 1], [256, 1, 1])
                };
                enc.barrier();
                deq(h.down, dn)?;
                if let Some(inj) = h.inject {
                    self.linear_f16(enc, c, s, a(&c.hn), inj, a(&c.bi))?;
                }
                enc.barrier();
                let p = self.pipe(&DENSE_MATMUL_DOWN_PREFILL_NAX, &[HC as i64, HL as i64]);
                enc.dispatch(p, &[a(&c.hn), a(scratch), a(&c.wa)], [HL, s.div_ceil(64), 1], [128, 1, 1])?;
                enc.barrier();
                deq(h.up, un)?;
                enc.barrier();
                let p = self.pipe(&DENSE_MATMUL_MIX_PREFILL_NAX, &[HL as i64, h.inject.is_some() as i64]);
                let args = [a(&c.wa), a(scratch), a(&c.hn), a(&c.bi), out, a(&c.inj)];
                enc.dispatch(p, &args, [H, s.div_ceil(32), 1], [128, 1, 1])?;
                enc.barrier();
                return Ok(());
            }
            self.linear_q8(enc, c, s, a(&c.hn), h.down, a(&c.dn))?;
            if let Some(inj) = h.inject {
                self.linear_f16(enc, c, s, a(&c.hn), inj, a(&c.bi))?;
            }
            enc.barrier();
            self.hyper_act_rows(enc, s, a(&c.dn), a(&c.wa))?;
            enc.barrier();
            self.linear_q8(enc, c, s, a(&c.wa), h.up, a(&c.up))?;
            enc.barrier();
            let bi_inj = h.inject.map(|_| (a(&c.bi), a(&c.inj)));
            self.hyper_mix_rows(enc, s, a(&c.up), a(&c.hn), out, bi_inj)?;
            enc.barrier();
            Ok(())
        }

        /// hx += y * inj (rows 0..s). Ends with a barrier.
        /// hx += y * inj and c.hn = rms(hx) with `norm` (the next hyper-connection's weight) in one pass. Ends with a barrier.
        pub(crate) fn inject_rms(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, norm: Arg) -> Result<()> {
            let p = self.pipe(&HYPER_INJECT_RMS_PREFILL, &[H as i64, NS as i64]);
            enc.dispatch(p, &[a(&c.y), a(&c.inj), norm, a(&c.hx), a(&c.hn)], [512 * s * NS, 1, 1], [512, 1, 1])?;
            enc.barrier();
            Ok(())
        }

        /// PLE (reference `Model::ple`): hx += gv + silu(conv(rms(gv))) from the n-gram embeddings in c.emb. Ends with a barrier.
        pub fn ple(&self, enc: &dyn Enc, c: &ChunkBuffers, s: usize, p: &PleArgs) -> Result<()> {
            self.linear_f16(enc, c, s, a(&c.emb), p.key, a(&c.knr))?;
            self.linear_f16(enc, c, s, a(&c.emb), p.val, a(&c.val))?;
            self.rms(enc, s * NS, a(&c.hx), p.norm_query, a(&c.qn))?;
            enc.barrier();
            self.rms(enc, s * NS, a(&c.knr), p.norm_key, a(&c.kn))?;
            enc.barrier();
            let fp7 = Arg { buf: &c.fprm, offset: 7 * 4 };
            let pg = self.pipe(&HYPER_PLE_GATE_PREFILL, &[H as i64, NS as i64]);
            enc.dispatch(pg, &[a(&c.kn), a(&c.qn), a(&c.val), fp7, a(&c.gv)], [NS * 512, s, 1], [512, 1, 1])?;
            enc.barrier();
            self.rms(enc, s * NS, a(&c.gv), p.norm_conv, a(&c.gvn))?;
            enc.barrier();
            let pc = self.pipe(&HYPER_PLE_CONV_PREFILL, &[HC as i64]);
            let args = [a(p.st_in), a(&c.gvn), a(&c.gv), p.conv_w, prm(c, slot::S), a(&c.hx), a(p.st_out)];
            enc.dispatch(pc, &args, [HC, s, 1], [256, 1, 1])?;
            enc.barrier();
            Ok(())
        }
    }
}
