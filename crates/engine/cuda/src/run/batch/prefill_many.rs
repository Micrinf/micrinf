// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Prompt prefill of several sequences in one chunk ([`Engine::seq_prefill_many`]), on the slots of the parent module.
use super::*;

impl Engine {
    /// Rows one [`Engine::seq_prefill_many`] call can take in all (the prefill chunk rows; 0 without cuBLAS).
    pub fn batch_prefill_rows(&self) -> usize {
        self.pf.as_ref().map(|p| p.rows).unwrap_or(0)
    }

    /// Prompt prefill of several sequences in one chunk: item i's `ids` follow the context of its sequence (distinct
    /// sequences, at most [`BM`] items, at most [`Engine::batch_prefill_rows`] ids in all). The dense projections and
    /// the routed experts run once over all rows (the weights and the experts' union read once); DeltaNet, conv, PLE and
    /// attention run per sequence, directly on its slot. Returns the step of each item's last id (greedy token, its
    /// penalties applied); until the next pass, [`Engine::candidates_row`] / [`Engine::logits_row`] (row i) give item
    /// i's next-token distribution, as after [`Engine::seq_step`]. The single-stream state is not used.
    pub fn seq_prefill_many(&mut self, items: &[(SeqId, &[u32])]) -> Result<Vec<Step>> {
        let pf = self.pf.take().ok_or_else(|| Error("prefill needs cuBLAS".into()))?;
        let r = self.prefill_many_with(&pf, items);
        self.pf = Some(pf);
        r
    }

    fn prefill_many_with(&mut self, pf: &prefill::Pf, items: &[(SeqId, &[u32])]) -> Result<Vec<Step>> {
        let k = items.len();
        let total: usize = items.iter().map(|i| i.1.len()).sum();
        if k == 0 || k > BM || total > pf.rows || items.iter().any(|i| i.1.is_empty()) {
            return Err(Error(format!(
                "seq_prefill_many: {k} items (1..={BM}), {total} ids (1 per item at least, {} in all at most)",
                pf.rows
            )));
        }
        let mtp = self.mtp.take();
        let r = self.prefill_many_inner(pf, items, total);
        self.mtp = mtp;
        r
    }

    fn prefill_many_inner(&mut self, pf: &prefill::Pf, items: &[(SeqId, &[u32])], s: usize) -> Result<Vec<Step>> {
        let k = items.len();
        // segments: (sequence, first row, rows, first position, parity)
        let mut segs: Vec<(SeqId, usize, usize, usize, usize)> = Vec::with_capacity(k);
        {
            let bt = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
            let mut r0 = 0;
            for (i, &(sid, ids)) in items.iter().enumerate() {
                if items[..i].iter().any(|x| x.0 == sid) {
                    return Err(Error(format!("sequence {sid} twice in one prefill")));
                }
                let q = bt.seq(sid)?;
                if q.pos + ids.len() > bt.slot_cap {
                    return Err(Error(format!(
                        "context full: {} + {} > {} (sequence slot)",
                        q.pos,
                        ids.len(),
                        bt.slot_cap
                    )));
                }
                segs.push((sid, r0, ids.len(), q.pos, q.par));
                r0 += ids.len();
            }
        }
        let b = &pf.b;
        let su = s as u32;
        // ---- inputs: embedding rows and n-gram rows (each sequence's n-gram context)
        {
            let rows = pf.inp_h.slice::<u16>(0, s * H);
            let mut r = 0;
            for &(_, ids) in items {
                for &id in ids {
                    if id as usize >= self.cfg.vocab {
                        return Err(Error(format!("token {id} out of range")));
                    }
                    read_embedding(&self.st, id as usize, &mut rows[r * H..(r + 1) * H])?;
                    r += 1;
                }
            }
            if self.layers.iter().any(|l| l.ple.is_some()) {
                let ng = pf.inp_h.slice::<u16>(s * H * 2, s * H);
                for (&(sid, ids), seg) in items.iter().zip(&segs) {
                    let mut ctx = std::mem::take(&mut self.batch.as_mut().unwrap().seq_mut(sid)?.ctx);
                    std::mem::swap(&mut self.ngram.ctx, &mut ctx);
                    let e = self.ngram.embed_batch_f16(ids, &mut ng[seg.1 * H..(seg.1 + seg.2) * H]);
                    std::mem::swap(&mut self.ngram.ctx, &mut ctx);
                    self.batch.as_mut().unwrap().seq_mut(sid)?.ctx = ctx;
                    e?;
                }
            }
            let st = &self.cuda.stream;
            st.h2d(b.emb_rows.ptr, pf.inp_h.ptr, s * H * 2)?;
            // SAFETY: inp_h holds the embedding rows and then the n-gram rows of a chunk of s rows
            st.h2d(b.emb_ng.ptr, unsafe { pf.inp_h.ptr.add(s * H * 2) }, s * H * 2)?;
        }
        let bt = self.batch.as_ref().unwrap();
        let cap = bt.slot_cap;
        let eps = self.cfg.eps;
        let q8 = self.kv.kq() != 0;
        let rb = self.cfg.rope_theta.log2();
        self.k(
            "pf_embed",
            [(H / 256) as u32, su, 1],
            [256, 1, 1],
            0,
            &PfEmbedP { rows: b.emb_rows.ptr, hx: b.hx.ptr },
        )?;
        let st = &self.cuda.stream;
        for li in 0..self.layers.len() {
            let l = &self.layers[li];
            if let Some(p) = &l.ple {
                self.gh(pf, b.emb_ng.ptr, &p.key, b.knr.ptr, s, p.key.n)?;
                self.gh(pf, b.emb_ng.ptr, &p.val, b.val.ptr, s, p.val.n)?;
                self.rms(b.hx.ptr, p.norm_query, b.qn.ptr, 4 * s, H, 4)?;
                self.rms(b.knr.ptr, p.norm_key, b.kn.ptr, 4 * s, H, 4)?;
                let g = PfPleGateP { kn: b.kn.ptr, qn: b.qn.ptr, val: b.val.ptr, gv: b.gv.ptr, sq: (H as f32).sqrt() };
                self.k("pf_ple_gate", [4, su, 1], [512, 1, 1], 0, &g)?;
                for &(sid, r0, n, _, par) in &segs {
                    let sb = &bt.bufs[sid];
                    st.d2d(b.ext.ptr, sb.ple[par].ptr, 9 * HC * 2)?;
                    self.rms(b.gv.at(r0 * HC * 2), p.norm_conv, b.ext.at(9 * HC * 2), 4 * n, H, 4)?;
                    let c =
                        PfPleConvP { ext: b.ext.ptr, gv: b.gv.at(r0 * HC * 2), cw: p.conv_w, hx: b.hx.at(r0 * HC * 2) };
                    self.k("pf_ple_conv", [(HC / 256) as u32, n as u32, 1], [256, 1, 1], 0, &c)?;
                    st.d2d(sb.ple[1 - par].ptr, b.ext.at(n * HC * 2), 9 * HC * 2)?;
                }
            }
            self.pf_hyper(pf, &l.attn_hc, s)?;
            match &l.mixer {
                Mixer::Lin(w) => {
                    self.g(pf, b.mixed.ptr, &w.qkvz, b.qkvz.ptr, s)?;
                    self.gh(pf, b.mixed.ptr, &w.ba, b.ba.ptr, s, DN_BA)?;
                    for &(sid, r0, n, _, par) in &segs {
                        let c = bt.bufs[sid].conv[li].as_ref().unwrap();
                        let p = PfDeltaConvP {
                            qkvz: b.qkvz.at(r0 * DN_QKVZ * 2),
                            cst: c[par].ptr,
                            cw: w.conv_w,
                            cv: b.cv.at(r0 * DN_CONV * 2),
                        };
                        self.k("pf_delta_conv", [(DN_CONV / 256) as u32, n as u32, 1], [256, 1, 1], 0, &p)?;
                        let p = PfConvStateP {
                            qkvz: b.qkvz.at(r0 * DN_QKVZ * 2),
                            cst: c[par].ptr,
                            nst: c[1 - par].ptr,
                            s: n as i32,
                        };
                        self.k("pf_conv_state", [(DN_CONV / 256) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                    }
                    let p = PfDeltaQkP {
                        cv: b.cv.ptr,
                        ba: b.ba.ptr,
                        alog: w.alog,
                        dtb: w.dtb,
                        q: b.dq.ptr,
                        k: b.dk.ptr,
                        bg: b.bg.ptr,
                        eps,
                    };
                    self.k("pf_delta_qk", [su, 1, 1], [1024, 1, 1], 0, &p)?;
                    for &(sid, r0, n, _, _) in &segs {
                        let sd = bt.bufs[sid].st[li].as_ref().unwrap();
                        let p = PfDeltaScanP {
                            q: b.dq.at(r0 * DN_QK * 4),
                            k: b.dk.at(r0 * DN_QK * 4),
                            cv: b.cv.at(r0 * DN_CONV * 2),
                            bg: b.bg.at(r0 * DN_BA * 4),
                            st: sd.ptr,
                            o: b.o.at(r0 * DN_V * 4),
                            s: n as i32,
                        };
                        // (as prefill_chunk: 32 state rows per block)
                        self.k("pf_delta_scan32", [(NV * DV / 32) as u32, 1, 1], [(4 * 32) as u32, 1, 1], 0, &p)?;
                    }
                    let p = PfGatedNormP { o: b.o.ptr, qkvz: b.qkvz.ptr, nw: w.nw, xg: b.xg.ptr, eps };
                    self.k("pf_gated_norm", [su, 1, 1], [256, 1, 1], 0, &p)?;
                    self.g(pf, b.xg.ptr, &w.out, b.y.ptr, s)?;
                    self.k(
                        "pf_inject",
                        [(H / 256) as u32, su, 1],
                        [256, 1, 1],
                        0,
                        &PfInjectP { y: b.y.ptr, inj: b.inj.ptr, hx: b.hx.ptr },
                    )?;
                }
                Mixer::Attn(w) => {
                    self.g(pf, b.mixed.ptr, &w.q, b.qg.ptr, s)?;
                    self.gh(pf, b.mixed.ptr, &w.kv, b.kv.ptr, s, w.kv.n)?;
                    self.gh(pf, b.mixed.ptr, &w.iqk, b.qk.ptr, s, w.iqk.n)?;
                    for &(sid, r0, n, p0, _) in &segs {
                        let kv = bt.bufs[sid].kv[li].as_ref().unwrap();
                        self.pf_attn_seg(pf, w, kv, cap, r0, n, p0, q8, rb)?;
                    }
                    self.g(pf, b.og.ptr, &w.o, b.y.ptr, s)?;
                    self.k(
                        "pf_inject",
                        [(H / 256) as u32, su, 1],
                        [256, 1, 1],
                        0,
                        &PfInjectP { y: b.y.ptr, inj: b.inj.ptr, hx: b.hx.ptr },
                    )?;
                }
            }
            self.pf_hyper(pf, &l.mlp_hc, s)?;
            self.pf_moe(pf, &l.moe, s, li)?;
        }
        // the last row of each item through the decode head, row i = item i, with its sequence's penalty words
        for (i, &(_, r0, n, _, _)) in segs.iter().enumerate() {
            st.d2d(self.act.hx.at(i * HC * 2), b.hx.at((r0 + n - 1) * HC * 2), HC * 2)?;
        }
        let sids: Vec<SeqId> = segs.iter().map(|x| x.0).collect();
        self.upload_words(&sids)?;
        self.enc_hyper(&self.mixer, k)?;
        self.enc_lm_batch(k)?;
        let st = &self.cuda.stream;
        st.d2h(self.out_h.ptr, self.act.out.ptr, 8 * k)?;
        st.sync()?;
        self.prof_collect()?;
        let bm = self.batch.as_mut().unwrap();
        for &(sid, _, n, _, _) in &segs {
            let q = bm.seqs[sid].as_mut().unwrap();
            q.pos += n;
            q.par = 1 - q.par;
        }
        let out = self.out_h.slice::<i32>(0, 2 * k);
        Ok((0..k)
            .map(|r| Step { token: out[2 * r + 1] as u32, index: out[2 * r] as u32, gpu_s: 0.0, wall_s: 0.0 })
            .collect())
    }

    /// Attention of one item of a multi-sequence prefill chunk (rows r0 .. r0 + n at positions p0 ..), on its slot's
    /// caches: prefill_chunk's attention (run/prefill.rs pf_attn) with the buffers offset to the item's rows.
    #[allow(clippy::too_many_arguments)]
    fn pf_attn_seg(
        &self,
        pf: &prefill::Pf,
        w: &AttnW,
        kv: &[DevBuf; 4],
        cap: usize,
        r0: usize,
        n: usize,
        p0: usize,
        q8: bool,
        rb: f32,
    ) -> Result<()> {
        let b = &pf.b;
        let (kc, vc, ik, kg) = (&kv[0], &kv[1], &kv[2], &kv[3]);
        let a = AttnPrepP {
            qg: b.qg.at(r0 * QG_DIM * 2),
            kv: b.kv.at(r0 * KV_DIM * 2),
            qk: b.qk.at(r0 * IQK_DIM * 2),
            qn: w.qn,
            kn: w.kn,
            prm: 0,
            q: b.q.at(r0 * Q_DIM * 2),
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb,
            eps: self.cfg.eps,
            cap: cap as i32,
            tab: 0,
        };
        self.k(
            if q8 { "pf_attn_prep_q8" } else { "pf_attn_prep_f16" },
            [18, n as u32, 1],
            [64, 1, 1],
            0,
            &PfAttnPrepP { a, p0: p0 as i32, pt: 0 },
        )?;
        let g0 = p0.div_ceil(RATIO);
        let g1 = (p0 + n) / RATIO;
        if g1 > g0 {
            let a = IdxGroupP {
                ik: ik.ptr,
                w: w.ikn,
                prm: 0,
                kg: kg.ptr,
                theta: self.cfg.rope_theta,
                eps: self.cfg.eps,
                tab: 0,
            };
            self.k("pf_group_key", [(g1 - g0) as u32, 1, 1], [32, 1, 1], 0, &PfGroupP { a, g0: g0 as i32, pt: 0 })?;
        }
        let toks = b.toks.at(r0 * (KG * RATIO + 4) * 4);
        if (p0 + n) / RATIO > KG {
            let a = IdxQP {
                qk: b.qk.at(r0 * IQK_DIM * 2),
                w: w.iqn,
                prm: 0,
                iq: b.iq.at(r0 * IQ_DIM * 2),
                rb,
                eps: self.cfg.eps,
            };
            self.k("pf_idx_q", [IDX_HEADS as u32, n as u32, 1], [32, 1, 1], 0, &PfIdxQP { a, p0: p0 as i32 })?;
            let mut j = 0;
            while j < n {
                let rn = prefill::SC_ROWS.min(n - j);
                let ngr = (p0 + j + rn) / RATIO;
                if ngr > KG {
                    self.timed("gemm_indexer", &|| {
                        pf.blas.gemm(
                            b.iq.at((r0 + j) * IQ_DIM * 2),
                            kg.ptr,
                            b.sc4.ptr,
                            rn * IDX_HEADS,
                            ngr,
                            ID,
                            ngr,
                            true,
                        )
                    })?;
                    let p = PfSelectP {
                        sc4: b.sc4.ptr,
                        toks: b.toks.at((r0 + j) * (KG * RATIO + 4) * 4),
                        sc: b.sc4.ptr,
                        ldg: ngr as i32,
                        p0: (p0 + j) as i32,
                        isq: (ID as f32).sqrt(),
                    };
                    self.k("pf_idx_select", [rn as u32, 1, 1], [1024, 1, 1], 0, &p)?;
                }
                j += rn;
            }
        }
        let p = PfAttnP {
            q: b.q.at(r0 * Q_DIM * 2),
            kc: kc.ptr,
            vc: vc.ptr,
            toks,
            qg: b.qg.at(r0 * QG_DIM * 2),
            og: b.og.at(r0 * Q_DIM * 2),
            scale: 1.0 / (HD as f32).sqrt(),
            cap: cap as i32,
            p0: p0 as i32,
            s: n as i32,
            pt: 0,
            ctx: 0,
        };
        // tensor-core attention, 2 rows per block (prefill_chunk's default)
        let r = 2usize;
        let small = self.cuda.max_smem < 160 * 1024;
        let smem_r = prefill::pf_attn_smem(cap, r, small) as u32;
        let name = match (small, q8) {
            (true, true) => "pf_attn_tc2s_q8",
            (true, false) => "pf_attn_tc2s_f16",
            (false, true) => "pf_attn_tc2_q8",
            (false, false) => "pf_attn_tc2_f16",
        };
        self.k(name, [2, n.div_ceil(r) as u32, 1], [(32 * r * 2).max(128) as u32, 1, 1], smem_r, &p)
    }
}
