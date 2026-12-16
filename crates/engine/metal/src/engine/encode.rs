//! Encoding of a decode step: the per-stage encoders and the step itself.

use super::*;

impl Engine {
    // ---------------------------------------------------------------- encoding helpers
    pub(super) fn d(
        &self,
        enc: &Recorder,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.pipe(src, targs), args, grid, tg)
    }

    pub(super) fn qmv(&self, enc: &Recorder, l: &QLin, x: &Buffer, y: Arg) -> Result<()> {
        if l.c8.is_some() {
            return self.c8_mv(enc, l, 0, Arg::from(x), y);
        }
        if a1q8_fits(l) {
            return self.a1q8(enc, l, 0, 0, Arg::from(x), Arg::from(x), Arg::from(x), y);
        }
        let a = [self.wa(l.w), self.wa(l.s), self.wa(l.b), Arg::from(x), y];
        self.d(enc, "kQmv", &t_qmv(l.k, l.n, l.bits), &a, [32, l.n / 4, 1], [32, 2, 1])
    }

    /// kA1Q8 for the one row of a decode step (XM / EPI: kMtpQmv's)
    #[allow(clippy::too_many_arguments)]
    pub(super) fn a1q8(
        &self,
        enc: &Recorder,
        l: &QLin,
        xm: usize,
        epi: usize,
        x: Arg,
        a0: Arg,
        a1: Arg,
        y: Arg,
    ) -> Result<()> {
        let a = [self.wa(l.w), self.wa(l.s), self.wa(l.b), x, a0, a1, Arg::from(&self.act.one), y];
        if a1q8_use_alu(l, 1) {
            let (g, tg) = a1q8a_grid(l);
            return self.d(enc, "kA1Q8A", &t_a1q8a(l, xm, epi, 1), &a, g, tg);
        }
        let (g, tg) = a1q8_grid(l, 1, 1);
        self.d(enc, "kA1Q8", &t_a1q8(l, xm, epi, 1), &a, g, tg)
    }

    /// out_proj / o_proj of a decode step from `x` with the hyper-connection inject into act.hx
    pub(super) fn qmv_inject(&self, enc: &Recorder, o: &QLin, x: Arg) -> Result<()> {
        let a = &self.act;
        if o.c8.is_some() {
            let [hx, inj] = [&a.hx, &a.inj].map(Arg::from);
            return self.c8_inject(enc, o, x, hx, inj, hx);
        }
        if a1q8_fits(o) {
            return self.a1q8(enc, o, 0, 1, x, Arg::from(&a.hx), Arg::from(&a.inj), Arg::from(&a.hx));
        }
        let args = [self.wa(o.w), self.wa(o.s), self.wa(o.b), x, Arg::from(&a.hx), Arg::from(&a.inj), Arg::from(&a.hx)];
        self.d(enc, "kQmvInject", &t_inject(o.k, o.n), &args, [32, o.n / 4, 1], [32, 2, 1])
    }

    fn gemv(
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
        self.d(enc, "kGemvF16", &t_gemv(n, k, gate.is_some()), &a, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
    }

    pub(super) fn hl(&self, enc: &Recorder, l: &HLin, x: &Buffer, y: &Buffer) -> Result<()> {
        if a1f16_fits(l.k, l.n) {
            // A1: the fp16 linear in the canonical order (verify / merged / tree passes run the same kernel)
            let w = self.wa(l.w);
            let (x, y) = (Arg::from(x), Arg::from(y));
            let a = [w, w, w, x, x, x, Arg::from(&self.act.one), y];
            if a1f16_alu(1) {
                let (g, tg) = a1q8a_grid_kn(l.k, l.n);
                return self.d(enc, "kA1Q8A", &t_a1q8a_kn(l.k, l.n, 0, 0, 1, true), &a, g, tg);
            }
            let (g, tg) = a1q8_grid_kn(l.k, l.n, 1, 1);
            return self.d(enc, "kA1Q8", &t_a1q8_kn(l.k, l.n, 0, 0, 1, true), &a, g, tg);
        }
        self.gemv(enc, self.wa(l.w), l.n, l.k, x, y, None)
    }

    fn rms4(&self, enc: &Recorder, x: &Buffer, w: usize, y: &Buffer) -> Result<()> {
        self.d(enc, "kRms", &t_rms(H, H, H, 4), &[Arg::from(x), self.wa(w), Arg::from(y)], [512 * 4, 1, 1], [512, 1, 1])
    }

    pub(super) fn fc(&self, i: usize) -> Arg<'_> {
        Arg { buf: &self.act.fc, offset: 4 * i }
    }

    /// `KQ` template argument of the KV cache kernels
    pub(super) fn kq(&self) -> (&'static str, TArg) {
        ("KQ", i(self.kv.kq() as i64))
    }

    /// hyper-connection (reference Model::hyper): hx -> mixed (+ inj); the RMS is recomputed inside the
    /// down / inject kernels (bit-identical, one stage less)
    fn enc_hyper(&self, enc: &Recorder, h: &HyperW) -> Result<()> {
        let a = &self.act;
        if a1h_fits(h) {
            // A1: the down projection with hn formed on the fly (+ the inject GEMV), then up + mix (the verify passes'
            // kernels and arithmetic; their kVHnRows stage folded in)
            let d = &h.down;
            let (one, nw, inv) = (Arg::from(&a.one), self.wa(h.norm), Arg::from(&a.inv));
            let args = [self.wa(d.w), self.wa(d.s), self.wa(d.b), Arg::from(&a.hx), nw, one, Arg::from(&a.dn), inv];
            let tg = [32 * A1_HSPLIT, 1, 1];
            if a1h_alu() {
                let g = [32 * A1_HSPLIT, d.n / A1_HSPLIT, 1];
                self.d(enc, "kA1HDownA", &t_a1hdowna(h), &args, g, tg)?;
            } else {
                self.d(enc, "kA1HDown", &t_a1hdown(h, true, 1), &args, [32 * A1_HSPLIT, d.n / 16, 1], tg)?;
            }
            if let Some(inj) = &h.inject {
                let c = gemv_cfg(inj.n, inj.k);
                let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
                let args = [self.wa(inj.w), Arg::from(&a.hx), self.wa(h.norm), Arg::from(&a.bi)];
                self.d(
                    enc,
                    "kGemvHn",
                    &t_gemv_hn(inj.n, inj.k, false),
                    &args,
                    [ntg * 32, c[1], c[0]],
                    [32, c[1], c[0]],
                )?;
            }
            enc.barrier();
            let comb = h.inject.is_some();
            let args = [
                self.wa(h.up.w),
                self.wa(h.up.s),
                self.wa(h.up.b),
                Arg::from(&a.dn),
                Arg::from(&a.hx),
                Arg::from(if comb { &a.bi } else { &a.dh }),
                nw,
                inv,
                one,
                Arg::from(&a.mixed),
                Arg::from(if comb { &a.inj } else { &a.dh }),
            ];
            self.d(enc, "kA1HUp", &t_a1hup(comb, true, 1), &args, [128, H / 16, 1], [128, 1, 1])?;
            enc.barrier();
            return Ok(());
        }
        let d = &h.down;
        let inject = |enc: &Recorder| -> Result<()> {
            if let Some(inj) = &h.inject {
                let c = gemv_cfg(inj.n, inj.k);
                let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
                let args = [self.wa(inj.w), Arg::from(&a.hx), self.wa(h.norm), Arg::from(&a.bi)];
                let (g, t) = ([ntg * 32, c[1], c[0]], [32, c[1], c[0]]);
                self.d(enc, "kGemvHn", &t_gemv_hn(inj.n, inj.k, false), &args, g, t)?;
            }
            Ok(())
        };
        if d.c8.is_some() {
            let io = [&a.hx, &a.dn, &a.inv].map(Arg::from);
            self.c8_hdown(enc, d, io[0], self.wa(h.norm), io[1], io[2], inject)?;
        } else {
            let args = [
                self.wa(d.w),
                self.wa(d.s),
                self.wa(d.b),
                Arg::from(&a.hx),
                self.wa(h.norm),
                Arg::from(&a.dn),
                Arg::from(&a.inv),
            ];
            self.d(enc, "kQmvHyperDown", &t_hdown(d.k, d.n), &args, [32 * HSPLIT, d.n / 4, 1], [32 * HSPLIT, 1, 1])?;
            inject(enc)?;
        }
        enc.barrier();
        let comb = h.inject.is_some();
        if h.up.c8.is_some() {
            let io = [&a.dn, &a.hx].map(Arg::from);
            let io = [io[0], io[1], self.wa(h.norm), Arg::from(&a.inv), Arg::from(if comb { &a.bi } else { &a.dh })];
            self.c8_hup(enc, &h.up, comb, io, Arg::from(&a.mixed), Arg::from(if comb { &a.inj } else { &a.dh }))?;
            enc.barrier();
            return Ok(());
        }
        let args = [
            self.wa(h.up.w),
            self.wa(h.up.s),
            self.wa(h.up.b),
            Arg::from(&a.dn),
            Arg::from(&a.hx),
            self.wa(h.norm),
            Arg::from(&a.inv),
            Arg::from(if comb { &a.bi } else { &a.dh }),
            Arg::from(&a.mixed),
            Arg::from(if comb { &a.inj } else { &a.dh }),
        ];
        self.d(enc, "kQmvHyperUp", &t_hup(comb), &args, [32, H, 1], [32, 2, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_ple(&self, enc: &Recorder, p: &PleW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.hl(enc, &p.key, &a.emb, &a.knr)?;
        self.hl(enc, &p.val, &a.emb, &a.val)?;
        self.rms4(enc, &a.hx, p.norm_query, &a.qn)?;
        enc.barrier();
        self.rms4(enc, &a.knr, p.norm_key, &a.kn)?;
        enc.barrier();
        let args = [Arg::from(&a.kn), Arg::from(&a.qn), Arg::from(&a.val), self.fc(2), Arg::from(&a.gv)];
        self.d(enc, "kPleGate", &[("H", i(H as i64)), ("NS", i(4))], &args, [4 * 512, 1, 1], [512, 1, 1])?;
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
        self.d(enc, "kPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_lin(&self, enc: &Recorder, s: &LayerState, w: &LinW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.qmv(enc, &w.qkvz, &a.mixed, Arg::from(&a.qkvz))?;
        self.hl(enc, &w.ba, &a.mixed, &a.ba)?;
        enc.barrier();
        let conv = s.conv.as_ref().unwrap();
        let st = s.st.as_ref().unwrap();
        let args = [
            Arg::from(&a.qkvz),
            Arg::from(&a.ba),
            Arg::from(&conv[v.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&a.dprm),
            Arg::from(&a.hout),
            Arg::from(st),
            Arg::from(&conv[1 - v.par]),
        ];
        self.d(enc, "kDeltaStep", &t_delta(), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        self.qmv_inject(enc, &w.out, Arg::from(&a.hout))?;
        enc.barrier();
        Ok(())
    }

    fn enc_attn(&self, enc: &Recorder, s: &LayerState, w: &AttnW, v: Variant, ai: usize) -> Result<()> {
        if v.tier {
            return self.enc_attn_tier(enc, s, w, v, ai);
        }
        let a = &self.act;
        let cap = self.capacity;
        let sparse = v.sparse;
        self.qmv(enc, &w.q, &a.mixed, Arg::from(&a.qg))?;
        self.hl(enc, &w.kv, &a.mixed, &a.kv)?;
        self.hl(enc, &w.iqk, &a.mixed, &a.qk)?;
        enc.barrier();
        let [kc, vc, ik, kg, pt] = self.kv_args(s);
        let tprep = t_attn_prep(cap, self.kv);
        let args = [
            Arg::from(&a.qg),
            Arg::from(&a.kv),
            Arg::from(&a.qk),
            self.wa(w.qn),
            self.wa(w.kn),
            Arg::from(&a.prm),
            self.fc(0),
            pt,
            Arg::from(&a.q),
            kc,
            vc,
            ik,
        ];
        self.d(enc, "kAttnPrep", &tprep, &args, [18 * 64, 1, 1], [64, 1, 1])?;
        if sparse {
            let args = [Arg::from(&a.qk), self.wa(w.iqn), Arg::from(&a.prm), self.fc(0), Arg::from(&a.iq)];
            self.d(enc, "kIdxQ", &[("ID", i(128)), ("RD", i(64))], &args, [4 * 32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        if v.group_done {
            let args = [ik, self.wa(w.ikn), Arg::from(&a.prm), self.fc(4), pt, kg];
            self.d(enc, "kIdxGroupKey", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
            enc.barrier();
        }
        if sparse {
            self.idx_scores(enc, cap, 1, Arg::from(&a.iq), [kg, pt], None, (Arg::from(&a.prm), 8), Arg::from(&a.sc))?;
            enc.barrier();
            self.d(
                enc,
                "kIdxSel",
                &t_idx_sel(false),
                &[Arg::from(&a.sc), Arg::from(&a.prm), pt, Arg::from(&a.toks)],
                [1024, 1, 1],
                [1024, 1, 1],
            )?;
            enc.barrier();
        }
        let row = AttnRow {
            q: Arg::from(&a.q),
            kv: [kc, vc],
            pt,
            sparse,
            toks: Arg::from(&a.toks),
            prm: Arg::from(&a.prm),
            qg: Arg::from(&a.qg),
            part: Arg::from(&a.part),
            og: Arg::from(&a.og),
        };
        self.attn_rows(enc, &[row])?;
        self.qmv_inject(enc, &w.o, Arg::from(&a.og))?;
        enc.barrier();
        Ok(())
    }

    fn enc_moe(&self, enc: &Recorder, li: usize, m: &MoeW) -> Result<()> {
        let a = &self.act;
        let bk = &m.bank;
        let ix = Arg { buf: &a.idx, offset: li * self.idx_stride };
        self.hl(enc, &m.router, &a.mixed, &a.rl)?;
        self.qmv(enc, &m.sgu, &a.mixed, Arg::from(&a.sgu))?;
        self.d(
            enc,
            "kDot",
            &t_dot(0),
            &[Arg::from(&a.mixed), self.wa(m.sgate), Arg::from(&a.sg)],
            [512, 1, 1],
            [512, 1, 1],
        )?;
        self.d(
            enc,
            "kHadamardSin",
            &[("RZ", b(false))],
            &[Arg::from(&a.mixed), Arg::from(&bk.sin), Arg::from(&a.xh)],
            [128, 1, 1],
            [128, 1, 1],
        )?;
        enc.barrier();
        self.d(enc, "kRouterTopK", &t_router(), &[Arg::from(&a.rl), ix, Arg::from(&a.w)], [256, 1, 1], [256, 1, 1])?;
        let sd = &m.sdown;
        if sd.c8.is_some() {
            self.c8_mv(enc, sd, 1, Arg::from(&a.sgu), Arg::from(&a.sh))?;
        } else if a1q8_fits(sd) {
            self.a1q8(enc, sd, 1, 0, Arg::from(&a.sgu), Arg::from(&a.sgu), Arg::from(&a.sgu), Arg::from(&a.sh))?;
        } else {
            self.d(
                enc,
                "kQmvSwiglu",
                &t_swiglu_qmv(),
                &[self.wa(sd.w), self.wa(sd.s), self.wa(sd.b), Arg::from(&a.sgu), Arg::from(&a.sh)],
                [32, sd.n / 4, 1],
                [32, 2, 1],
            )?;
        }
        enc.barrier();
        let args = [Arg::from(&a.xh), ix, Arg::from(&bk.emap), Arg::from(&bk.gv), Arg::from(&bk.gs), Arg::from(&a.h)];
        if exp_mw() > 1 {
            let g = [(512 / (8 * exp_mw())) * 256, 8, 1];
            self.d(enc, "kExpAW", &t_exp_aw(), &args, g, [256, 1, 1])?;
        } else {
            self.d(enc, "kExpA", &t_exp_a(), &args, exp_a_grid(8), [256, 1, 1])?;
        }
        if let Some(sp) = &m.special {
            self.gemv(enc, Arg::from(&sp.gu), 1024, H, &a.mixed, &a.spgu, Some(li))?;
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
        if exp_mwb() > 1 {
            let g = [(2048 * 4 / (256 * exp_mwb())) * 256, 8, 1];
            self.d(enc, "kExpBW", &[("MW", i(exp_mwb() as i64))], &args, g, [256, 1, 1])?;
        } else {
            self.d(enc, "kExpB", &t_exp_b(), &args, exp_b_grid(8), [256, 1, 1])?;
        }
        if let Some(sp) = &m.special {
            let sprm = Arg { buf: &a.spprm, offset: li * 8 };
            self.d(
                enc,
                "kSwiglu",
                &[("I", i(512))],
                &[Arg::from(&a.spgu), ix, sprm, Arg::from(&a.spa)],
                [512, 1, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            self.gemv(enc, Arg::from(&sp.dn), H, 512, &a.spa, &a.spy, Some(li))?;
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
            "kMoeCombine",
            &[("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(sp))],
            &args,
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        Ok(())
    }

    fn enc_head(&self, enc: &Recorder) -> Result<()> {
        self.enc_hyper(enc, &self.mixer)?;
        self.enc_lm(enc)
    }

    /// two-stage lm_head of act.mixed -> act.logits with the presence penalty (engine/penalty.rs), greedy pick -> act.out
    pub(super) fn enc_lm(&self, enc: &Recorder) -> Result<()> {
        let a = &self.act;
        let v = self.vocab_a;
        let nb = v.div_ceil(BLOCK);
        if self.lm_s1.is_some() {
            let tb: TArgs = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
            let select = |enc: &Recorder| -> Result<()> {
                let args = [Arg::from(&a.logits), Arg::from(&self.pen.buf), Arg::from(&a.cand)];
                self.d(enc, "kPenTopk", &tb, &args, [nb * 256, 1, 1], [256, 1, 1])?;
                enc.barrier();
                Ok(())
            };
            let [x, lg, cd] = [&a.mixed, &a.logits, &a.cand].map(Arg::from);
            self.c8_lm(enc, x, lg, cd, nb * TOPK, select)?;
            let ta: TArgs = vec![("V", i(v as i64)), ("VP", i(v as i64))];
            let args = [Arg::from(&a.vmap), Arg::from(&self.pen.buf), Arg::from(&a.logits), Arg::from(&a.out)];
            return self.d(enc, "kPenArgmax", &ta, &args, [1024, 1, 1], [1024, 1, 1]);
        }
        let args = [
            Arg::from(&self.lm4[0]),
            Arg::from(&self.lm4[1]),
            Arg::from(&self.lm4[2]),
            Arg::from(&a.mixed),
            Arg::from(&a.logits),
        ];
        if a1lm_on() {
            let a4 = [args[0], args[1], args[2], args[3], Arg::from(&a.one), args[4]];
            if a1lm_alu() {
                self.d(enc, "kDfLm4A", &t_a1lma(v), &a4, [128, v.div_ceil(8), 1], [128, 1, 1])?;
            } else {
                self.d(enc, "kDfLm4N", &t_a1lm(v, 1), &a4, [128, v.div_ceil(64), 1], [128, 1, 1])?;
            }
        } else {
            self.d(enc, "kQmv", &t_qmv(H, v, 4), &args, [32, v / 4, 1], [32, 2, 1])?;
        }
        enc.barrier();
        let tb: TArgs = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        self.d(
            enc,
            "kPenTopk",
            &tb,
            &[Arg::from(&a.logits), Arg::from(&self.pen.buf), Arg::from(&a.cand)],
            [nb * 256, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let m = nb * TOPK;
        let l8 = self.lm8;
        let args = [
            Arg::from(&a.mixed),
            self.wa(l8.w),
            self.wa(l8.s),
            self.wa(l8.b),
            Arg::from(&a.cand),
            Arg::from(&a.logits),
        ];
        self.d(
            enc,
            "kQ8RowsScatter",
            &[("K", i(H as i64)), ("M", i(m as i64))],
            &args,
            [m.div_ceil(8) * 256, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let ta: TArgs = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        self.d(
            enc,
            "kPenArgmax",
            &ta,
            &[Arg::from(&a.vmap), Arg::from(&self.pen.buf), Arg::from(&a.logits), Arg::from(&a.out)],
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        Ok(())
    }

    fn encode(&self, enc: &Recorder, v: Variant) -> Result<()> {
        let a = &self.act;
        self.d(
            enc,
            "kEmbed",
            &[("H", i(H as i64)), ("NS", i(4))],
            &[Arg::from(&a.emb_row), Arg::from(&a.hx)],
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let mut ai = 0;
        for (li, l) in self.layers.iter().enumerate() {
            let s = &self.state[li];
            if let Some(p) = &l.ple {
                // (the first reader of the n-gram rows, which the step may still be reading)
                enc.cut();
                self.enc_ple(enc, p, v)?;
            }
            self.enc_hyper(enc, &l.attn_hc)?;
            match &l.mixer {
                Mixer::Lin(w) => self.enc_lin(enc, s, w, v)?,
                Mixer::Attn(w) => {
                    self.enc_attn(enc, s, w, v, ai)?;
                    ai += 1;
                }
            }
            self.enc_hyper(enc, &l.mlp_hc)?;
            self.enc_moe(enc, li, &l.moe)?;
        }
        self.enc_head(enc)
    }

    /// Consumes `token` at position `pos` (appends it to the context) and returns the greedy next token. After an error
    /// the context is empty.
    pub fn step(&mut self, token: u32) -> Result<Step> {
        if self.long.is_some() {
            return self.long_step(token);
        }
        let t0 = Instant::now();
        let v = self.prep_step(token)?;
        let (has_ple, ngram, dst) = (self.has_ple(), &mut self.ngram, &self.act.emb);
        let r = self.gpu.run_icb(&self.icbs[&v], || if has_ple { ngram_row(ngram, token, dst) } else { Ok(()) });
        let tm = self.or_lost(r)?;
        self.pos += 1;
        self.par ^= 1;
        if self.idx_stride > 0 {
            crate::stats::experts(&self.act.idx.to_vec::<i32>(), self.layers.len(), self.idx_stride / 4, 1);
        }
        let out = self.act.out.to_vec::<i32>();
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: tm.seconds, wall_s: t0.elapsed().as_secs_f64() })
    }

    /// Whether a layer reads the n-gram rows.
    pub(super) fn has_ple(&self) -> bool {
        self.layers.iter().any(|l| l.ple.is_some())
    }

    /// Host side of a decode step without the n-gram row (embedding row and parameters written, the variant's command
    /// list recorded once); returns the variant to run (for [`Engine::step`]).
    fn prep_step(&mut self, token: u32) -> Result<Variant> {
        self.prep_step_v(token, false)
    }

    /// [`Engine::prep_step`]; `tier`: the tiered variant (engine/tiered.rs; sparse steps only).
    pub(super) fn prep_step_v(&mut self, token: u32, tier: bool) -> Result<Variant> {
        self.bus_src = verify::BusSrc::None;
        let pos = self.pos;
        let limit = match (&self.tier, tier) {
            (Some(t), true) => t.lcap,
            _ => self.mapped(self.slot),
        };
        if pos >= limit {
            return Err(Error(format!("context full ({limit} tokens)")));
        }
        if token as usize >= self.cfg.vocab {
            return Err(Error(format!("token {token} out of range")));
        }
        // SAFETY: GPU idle between steps (see `pending_copy`; the commit copy does not touch emb_row); the only view
        unsafe {
            weights::read_embedding(&self.st, token as usize, H, self.act.emb_row.as_mut_slice::<u16>())?;
        }
        let t_ = pos + 1;
        let ng = t_ / 4;
        let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
        let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
        let prm: [i32; 8] = [pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0];
        // SAFETY: as above (prm)
        unsafe { self.act.prm.as_mut_slice::<i32>() }.copy_from_slice(&prm);
        let v = Variant {
            slot: self.slot,
            par: self.par,
            sparse: ng > KG,
            group_done: t_.is_multiple_of(4),
            tier: tier && ng > KG,
        };
        if !self.icbs.contains_key(&v) {
            let rec = Recorder::default();
            self.encode(&rec, v)?;
            self.icbs.insert(v, self.gpu.make_icb(&rec.finish())?);
        }
        Ok(v)
    }
}

/// The n-gram row of `token` (which joins the context) into `dst` as fp16.
pub(super) fn ngram_row(ngram: &mut NGram, token: u32, dst: &Buffer) -> Result<()> {
    let e = ngram.embed(token as i64)?;
    // SAFETY: no GPU work that reads the buffer is submitted (Gpu::run_icb hands over its readers afterwards); the only
    // view
    let dst = unsafe { dst.as_mut_slice::<u16>() };
    for (d, v) in dst.iter_mut().zip(e) {
        *d = f32_to_f16(v);
    }
    Ok(())
}
