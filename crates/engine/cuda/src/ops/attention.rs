// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The attention layers of a decode pass: one row, several rows of one sequence, one row per sequence.
use crate::run::*;

impl Engine {
    pub(crate) fn enc_attn(&self, li: usize, s: &LayerState, w: &AttnW, v: Variant) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        let cap = self.kv_cap;
        let q8 = self.kv.kq() != 0;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.q,
                    QmvP { x: a.mixed.ptr, y: a.qg.ptr, xrs: H as i32, yrs: QG_DIM as i32, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.kv, a.mixed.ptr, a.kv.ptr, None, n, H, KV_DIM),
            &|| self.gemv(&w.iqk, a.mixed.ptr, a.qk.ptr, None, n, H, IQK_DIM),
        ])?;
        if v.batch {
            return self.enc_attn_batch(li, w, n);
        }
        let (kc, vc, ik, kg) = (
            s.kc.as_ref().unwrap().ptr,
            s.vc.as_ref().unwrap().ptr,
            s.ik.as_ref().unwrap().ptr,
            s.kg.as_ref().unwrap().ptr,
        );
        let rb = self.cfg.rope_theta.log2();
        for r in 0..n {
            let prm = self.prm_at(r);
            // the cache pointers from the row's table entry (prep_rows): no sequence's buffers in the graph
            let tab = if table_kv() { self.tab_at(r, li) } else { 0 };
            let sparse = r >= v.sparse_from;
            let p = AttnPrepP {
                qg: a.qg.at(r * QG_DIM * 2),
                kv: a.kv.at(r * KV_DIM * 2),
                qk: a.qk.at(r * IQK_DIM * 2),
                qn: w.qn,
                kn: w.kn,
                prm,
                q: a.q.at(r * Q_DIM * 2),
                kc,
                vc,
                ik,
                rb,
                eps: self.cfg.eps,
                cap: cap as i32,
                tab,
            };
            self.k(if q8 { "attn_prep_q8" } else { "attn_prep_f16" }, [18, 1, 1], [64, 1, 1], 0, &p)?;
            if sparse {
                let p = IdxQP { qk: a.qk.at(r * IQK_DIM * 2), w: w.iqn, prm, iq: a.iq.ptr, rb, eps: self.cfg.eps };
                self.k("idx_q", [IDX_HEADS as u32, 1, 1], [32, 1, 1], 0, &p)?;
            }
            if v.group {
                let p = IdxGroupP { ik, w: w.ikn, prm, kg, theta: self.cfg.rope_theta, eps: self.cfg.eps, tab };
                self.k("idx_group_key", [1, 1, 1], [32, 1, 1], 0, &p)?;
            }
            if sparse {
                let p = IdxScoreP { iq: a.iq.ptr, kg, prm, sc: a.sc.ptr, isq: (ID as f32).sqrt(), tab };
                self.k("idx_score", [(cap / RATIO).div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                let p = IdxTopkP { sc: a.sc.ptr, prm, toks: a.toks.ptr };
                self.k("idx_topk", [1, 1, 1], [1024, 1, 1], 0, &p)?;
            }
            self.sdpa_t(
                a.q.at(r * Q_DIM * 2),
                kc,
                vc,
                prm,
                sparse,
                a.qg.at(r * QG_DIM * 2),
                a.og.at(r * Q_DIM * 2),
                cap,
                tab,
            )?;
        }
        self.qmv(
            "inject",
            &w.o,
            QmvP { x: a.og.ptr, inj: a.inj.ptr, y: a.hx.ptr, xrs: Q_DIM as i32, yrs: HC as i32, ..Default::default() },
            n,
        )
    }

    /// Attention of a batched pass: every row against its own cache (pointers from its table entry), the kernels over
    /// all rows in one launch each; per row the single-stream kernels' arithmetic (run/batch.rs).
    pub(crate) fn enc_attn_batch(&self, li: usize, w: &AttnW, n: usize) -> Result<()> {
        let a = &self.act;
        let b = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
        let cap = b.slot_cap;
        // the caches' head stride: a slot's, or (merged passes over the sequences) the engine's KV buffers'
        let stride = if b.has_slots() { cap } else { self.kv_cap };
        let q8 = self.kv.kq() != 0;
        let nu = n as u32;
        let ts = (TAB_ROW / 8) as i32;
        let tab = self.tab_at(0, li);
        let prm = self.prm_at(0);
        let rb = self.cfg.rope_theta.log2();
        let scs = (cap / RATIO) as i32;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.q,
                    QmvP { x: a.mixed.ptr, y: a.qg.ptr, xrs: H as i32, yrs: QG_DIM as i32, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.kv, a.mixed.ptr, a.kv.ptr, None, n, H, KV_DIM),
            &|| self.gemv(&w.iqk, a.mixed.ptr, a.qk.ptr, None, n, H, IQK_DIM),
        ])?;
        let p = AttnPrepP {
            qg: a.qg.ptr,
            kv: a.kv.ptr,
            qk: a.qk.ptr,
            qn: w.qn,
            kn: w.kn,
            prm,
            q: a.q.ptr,
            kc: 0,
            vc: 0,
            ik: 0,
            rb,
            eps: self.cfg.eps,
            cap: stride as i32,
            tab,
        };
        self.k(
            if q8 { "attn_prep_b_q8" } else { "attn_prep_b_f16" },
            [18, nu, 1],
            [64, 1, 1],
            0,
            &AttnPrepBP { a: p, ts },
        )?;
        let p = IdxQP { qk: a.qk.ptr, w: w.iqn, prm, iq: b.iq.ptr, rb, eps: self.cfg.eps };
        self.k("idx_q_b", [IDX_HEADS as u32, nu, 1], [32, 1, 1], 0, &p)?;
        let p = IdxGroupP { ik: 0, w: w.ikn, prm, kg: 0, theta: self.cfg.rope_theta, eps: self.cfg.eps, tab };
        self.k("idx_group_key_b", [1, nu, 1], [32, 1, 1], 0, &IdxGroupBP { a: p, ts })?;
        let p = IdxScoreP { iq: b.iq.ptr, kg: 0, prm, sc: b.sc.ptr, isq: (ID as f32).sqrt(), tab };
        self.k(
            "idx_score_b",
            [(cap / RATIO).div_ceil(8) as u32, nu, 1],
            [256, 1, 1],
            0,
            &IdxScoreBP { a: p, ts, scs },
        )?;
        let p = IdxTopkP { sc: b.sc.ptr, prm, toks: b.toks.ptr };
        self.k("idx_topk_b", [1, nu, 1], [1024, 1, 1], 0, &IdxTopkBP { a: p, scs })?;
        let p = SdpaP {
            q: a.q.ptr,
            kc: 0,
            vc: 0,
            toks: b.toks.ptr,
            prm,
            part: b.part.ptr,
            scale: 1.0 / (HD as f32).sqrt(),
            cap: stride as i32,
            tab,
        };
        self.k(
            if q8 { "sdpa_part_b_q8" } else { "sdpa_part_b_f16" },
            [NH as u32, SDPA_SPLITS as u32, nu],
            [256, 1, 1],
            0,
            &SdpaBP { a: p, ts },
        )?;
        self.k(
            "sdpa_combine_b",
            [NH as u32, nu, 1],
            [256, 1, 1],
            0,
            &SdpaCombP { part: b.part.ptr, qg: a.qg.ptr, og: a.og.ptr },
        )?;
        self.qmv(
            "inject",
            &w.o,
            QmvP { x: a.og.ptr, inj: a.inj.ptr, y: a.hx.ptr, xrs: Q_DIM as i32, yrs: HC as i32, ..Default::default() },
            n,
        )
    }

    /// One-query attention of the NH heads at `q` over the cache (keys / selection from `prm`), gated by qg -> og;
    /// `tab` non-zero: the cache pointers from the row's table entry.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sdpa_t(
        &self,
        q: u64,
        kc: u64,
        vc: u64,
        prm: u64,
        sparse: bool,
        qg: u64,
        og: u64,
        cap: usize,
        tab: u64,
    ) -> Result<()> {
        let a = &self.act;
        let q8 = self.kv.kq() != 0;
        let p = SdpaP {
            q,
            kc,
            vc,
            toks: a.toks.ptr,
            prm,
            part: a.part.ptr,
            scale: 1.0 / (HD as f32).sqrt(),
            cap: cap as i32,
            tab,
        };
        let name = match (q8, sparse) {
            (false, false) => "sdpa_part_f16",
            (false, true) => "sdpa_part_f16_sparse",
            (true, false) => "sdpa_part_q8",
            (true, true) => "sdpa_part_q8_sparse",
        };
        self.k(name, [NH as u32, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &p)?;
        let p = SdpaCombP { part: a.part.ptr, qg, og };
        self.k("sdpa_combine", [NH as u32, 1, 1], [256, 1, 1], 0, &p)
    }
}
