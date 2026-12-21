//! Attention layers: the decode step's attention for one row and the multi-row, merged and tree passes' per-row
//! attention, the indexer scores and the query rows of the decode attention.

use crate::qwen4::run::merged::*;
use crate::qwen4::run::tree::*;
use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;

/// One query row of the decode attention ([`Engine::attn_rows`]): q after the prep, its keys (`toks` with `sparse`),
/// the gate input `qg`, the output `og` and [`ATTN_PART_BYTES`] of scratch.
pub(crate) struct AttnRow<'a> {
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

/// `a` moved on by `bytes`.
pub(crate) fn moved(a: Arg<'_>, bytes: usize) -> Arg<'_> {
    Arg { offset: a.offset + bytes, ..a }
}

impl Engine {
    /// The decode attention of `rows` (attention_keys_nax, attention_join_gate); ends with a barrier.
    pub(crate) fn attn_rows(&self, enc: &Recorder, rows: &[AttnRow]) -> Result<()> {
        for r in rows {
            let args = [r.q, r.kv[0], r.kv[1], r.toks, r.prm, self.fc(1), r.pt, r.part];
            let t = t_attn_keys(self.capacity, r.sparse, self.kv);
            self.d(enc, "attention_keys_nax", &t, &args, [ATTN_PARTS * 256, 2, 1], [256, 1, 1])?;
        }
        enc.barrier();
        for r in rows {
            self.d(
                enc,
                "attention_join_gate",
                &t_attn_join(),
                &[r.part, r.qg, r.og],
                [NH * (HD / 4), 1, 1],
                [HD / 4, 1, 1],
            )?;
        }
        enc.barrier();
        Ok(())
    }
}

impl Engine {
    /// Indexer scores of `rows` query rows (attention_indexer_scores_nax) for contexts of up to `cap` tokens: the queries `iq` [rows][512] (buffer rows up to a multiple of
    /// [`SCORE_ROWS`]), the parameter rows `prm` `ps` ints apart, the keys `kg` (in a tree pass also `kgt`) -> `sc`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn idx_scores(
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
                moved(iq, r0 * IQ_ROW * 2),
                kg,
                kgt.unwrap_or(kg),
                moved(prm, r0 * 4 * ps),
                nr,
                self.fc(3),
                pt,
                moved(sc, r0 * cap),
            ];
            // (the capacity's groups; threadgroups past the rows' groups exit at once: replayable at any length)
            self.d(
                enc,
                "attention_indexer_scores_nax",
                &t,
                &args,
                [(cap / RATIO).next_multiple_of(32), 1, 1],
                [32, 1, 1],
            )?;
        }
        Ok(())
    }
}

impl Engine {
    pub(crate) fn enc_attn(&self, enc: &Recorder, s: &LayerState, w: &AttnW, v: Variant, ai: usize) -> Result<()> {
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
        self.d(enc, "attention_prep", &tprep, &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
        if sparse {
            let args = [Arg::from(&a.qk), self.wa(w.iqn), Arg::from(&a.prm), self.fc(0), Arg::from(&a.iq)];
            self.d(
                enc,
                "attention_indexer_query",
                &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
                &args,
                [4 * 32, 1, 1],
                [32, 1, 1],
            )?;
        }
        enc.barrier();
        if v.group_done {
            let args = [ik, self.wa(w.ikn), Arg::from(&a.prm), self.fc(4), pt, kg];
            self.d(enc, "attention_indexer_group_key", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
            enc.barrier();
        }
        if sparse {
            self.idx_scores(enc, cap, 1, Arg::from(&a.iq), [kg, pt], None, (Arg::from(&a.prm), 8), Arg::from(&a.sc))?;
            enc.barrier();
            self.d(
                enc,
                "attention_indexer_select",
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

    pub(crate) fn vattn(&self, enc: &Recorder, li: usize, w: &AttnW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        let cap = self.capacity;
        self.vqmv(enc, &w.q, 0, Arg::from(&v.mixed), Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let [kc, vc, ik, kg, pt] = self.kv_args(ls);
        let tprep = t_attn_prep(cap, self.kv);
        for r in 0..s {
            let args = [
                at(&v.qg, r * QG_ROW * 2),
                at(&v.kv, r * KV_ROW * 2),
                at(&v.qk, r * QK_ROW * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * Q_ROW * 2),
                kc,
                vc,
                ik,
            ];
            self.d(enc, "attention_prep", &tprep, &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
            if r >= k.sparse_from {
                let args =
                    [at(&v.qk, r * QK_ROW * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * IQ_ROW * 2)];
                self.d(
                    enc,
                    "attention_indexer_query",
                    &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
                    &args,
                    [4 * 32, 1, 1],
                    [32, 1, 1],
                )?;
            }
        }
        enc.barrier();
        let mut any = false;
        for r in 0..s {
            if (k.pmod + r + 1).is_multiple_of(4) {
                let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), pt, kg];
                self.d(enc, "attention_indexer_group_key", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
                any = true;
            }
        }
        if any {
            enc.barrier();
        }
        let scs = (cap / RATIO) * 4;
        let tks = RATIO * (KG + 1) * 4;
        if k.sparse_from < s {
            let r = k.sparse_from;
            let (iq, sc) = (at(&v.iq, r * IQ_ROW * 2), at(&v.sc, r * scs));
            self.idx_scores(enc, cap, s - r, iq, [kg, pt], None, (self.vprm(r), PRM_STRIDE / 4), sc)?;
            enc.barrier();
            for r in k.sparse_from..s {
                self.d(
                    enc,
                    "attention_indexer_select",
                    &t_idx_sel(false),
                    &[at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
            }
            enc.barrier();
        }
        let rows: Vec<AttnRow> = (0..s)
            .map(|r| AttnRow {
                q: at(&v.q, r * Q_ROW * 2),
                kv: [kc, vc],
                pt,
                sparse: r >= k.sparse_from,
                toks: at(&v.toks, r * tks),
                prm: self.vprm(r),
                qg: at(&v.qg, r * QG_ROW * 2),
                part: at(&v.part, r * ATTN_PART_BYTES),
                og: at(&v.og, r * Q_ROW * 2),
            })
            .collect();
        self.attn_rows(enc, &rows)?;
        let o = &w.o;
        self.vinject(enc, o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    pub(crate) fn mattn(&self, enc: &Recorder, li: usize, w: &AttnW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let cap = self.capacity;
        self.vqmv(enc, &w.q, 0, Arg::from(&v.mixed), Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        // (row, sparse, its sequence)
        let rows: Vec<(usize, bool, usize)> =
            gs.iter().flat_map(|g| (0..g.n).map(move |t| (g.r0 + t, t >= g.sparse_from, g.seq.slot))).collect();
        let tprep = t_attn_prep(cap, self.kv);
        for &(r, sparse, slot) in &rows {
            let [kc, vc, ik, _, pt] = self.kv_at(li, slot);
            let args = [
                at(&v.qg, r * QG_ROW * 2),
                at(&v.kv, r * KV_ROW * 2),
                at(&v.qk, r * QK_ROW * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * Q_ROW * 2),
                kc,
                vc,
                ik,
            ];
            self.d(enc, "attention_prep", &tprep, &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
            if sparse {
                let args =
                    [at(&v.qk, r * QK_ROW * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * IQ_ROW * 2)];
                self.d(
                    enc,
                    "attention_indexer_query",
                    &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
                    &args,
                    [4 * 32, 1, 1],
                    [32, 1, 1],
                )?;
            }
        }
        enc.barrier();
        // group keys: every row (the kernel exits when the row completes no group, prm[2] < 0), so the list does not
        // depend on the positions mod 4
        for &(r, _, slot) in &rows {
            let [_, _, ik, kg, pt] = self.kv_at(li, slot);
            let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), pt, kg];
            self.d(enc, "attention_indexer_group_key", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        let scs = (cap / RATIO) * 4;
        let tks = RATIO * (KG + 1) * 4;
        if rows.iter().any(|x| x.1) {
            for &(r, _, slot) in rows.iter().filter(|x| x.1) {
                let [_, _, _, kg, pt] = self.kv_at(li, slot);
                let (iq, sc) = (at(&v.iq, r * IQ_ROW * 2), at(&v.sc, r * scs));
                self.idx_scores(enc, cap, 1, iq, [kg, pt], None, (self.vprm(r), PRM_STRIDE / 4), sc)?;
            }
            enc.barrier();
            for &(r, _, slot) in rows.iter().filter(|x| x.1) {
                let [_, _, _, _, pt] = self.kv_at(li, slot);
                self.d(
                    enc,
                    "attention_indexer_select",
                    &t_idx_sel(false),
                    &[at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
            }
            enc.barrier();
        }
        let rows: Vec<AttnRow> = rows
            .iter()
            .map(|&(r, sparse, slot)| {
                let [kc, vc, _, _, pt] = self.kv_at(li, slot);
                AttnRow {
                    q: at(&v.q, r * Q_ROW * 2),
                    kv: [kc, vc],
                    pt,
                    sparse,
                    toks: at(&v.toks, r * tks),
                    prm: self.vprm(r),
                    qg: at(&v.qg, r * QG_ROW * 2),
                    part: at(&v.part, r * ATTN_PART_BYTES),
                    og: at(&v.og, r * Q_ROW * 2),
                }
            })
            .collect();
        self.attn_rows(enc, &rows)?;
        self.vinject(enc, &w.o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    /// Attention layer `li` of the tree rows: every row's keys through its token list (attention_indexer_select, SPARSE
    /// attention_keys_nax)
    pub(crate) fn tattn(&self, enc: &Recorder, li: usize, w: &AttnW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        let cap = self.capacity;
        self.vqmv(enc, &w.q, 0, Arg::from(&v.mixed), Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        let kgt = tr.kgt[li].as_ref().unwrap();
        // (row, its tree)
        let rows = || gs.iter().flat_map(|g| (g.r0..g.r0 + g.n).map(move |r| (r, g)));
        let tprep = self.t_tprep(cap);
        for (r, g) in rows() {
            let [kc, vc, ik, _, pt] = self.kv_at(li, g.seq.slot);
            let args = [
                at(&v.qg, r * QG_ROW * 2),
                at(&v.kv, r * KV_ROW * 2),
                at(&v.qk, r * QK_ROW * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * Q_ROW * 2),
                kc,
                vc,
                ik,
            ];
            self.vd(enc, "attention_prep_tree", &tprep, &args, [(NH + NKV) * 64, 1, 1], [64, 1, 1])?;
            let args = [at(&v.qk, r * QK_ROW * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * IQ_ROW * 2)];
            self.d(
                enc,
                "attention_indexer_query",
                &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
                &args,
                [4 * 32, 1, 1],
                [32, 1, 1],
            )?;
        }
        enc.barrier();
        for (r, g) in rows() {
            let [_, _, ik, _, _] = self.kv_at(li, g.seq.slot);
            let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), at(kgt, g.r0 * ID * 2)];
            self.vd(
                enc,
                "attention_indexer_group_key_tree",
                &[("ID", i(ID as i64)), ("RD", i(RD as i64))],
                &args,
                [32, 1, 1],
                [32, 1, 1],
            )?;
        }
        enc.barrier();
        let scs = (cap / RATIO) * 4;
        let tks = RATIO * (KG + 1) * 4;
        for g in gs {
            let [_, _, _, kg, pt] = self.kv_at(li, g.seq.slot);
            let (iq, sc) = (at(&v.iq, g.r0 * IQ_ROW * 2), at(&v.sc, g.r0 * scs));
            self.idx_scores(enc, cap, g.n, iq, [kg, pt], Some(at(kgt, g.r0 * ID * 2)), (self.vprm(g.r0), PI), sc)?;
        }
        enc.barrier();
        for (r, g) in rows() {
            let [_, _, _, _, pt] = self.kv_at(li, g.seq.slot);
            let args = [at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)];
            self.d(enc, "attention_indexer_select", &t_idx_sel(true), &args, [1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        let rows: Vec<AttnRow> = rows()
            .map(|(r, g)| {
                let [kc, vc, _, _, pt] = self.kv_at(li, g.seq.slot);
                AttnRow {
                    q: at(&v.q, r * Q_ROW * 2),
                    kv: [kc, vc],
                    pt,
                    sparse: true,
                    toks: at(&v.toks, r * tks),
                    prm: self.vprm(r),
                    qg: at(&v.qg, r * QG_ROW * 2),
                    part: at(&v.part, r * ATTN_PART_BYTES),
                    og: at(&v.og, r * Q_ROW * 2),
                }
            })
            .collect();
        self.attn_rows(enc, &rows)?;
        self.vinject(enc, &w.o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }
}

/// The same operation for the rows of a prefill chunk ([`Prefill`](crate::qwen4::run::chunk::Prefill)).
pub(crate) mod prefill {

    use crate::device::gpu::{Arg, Buffer, Result};
    use crate::qwen4::run::chunk::dims::*;
    use crate::qwen4::run::chunk::*;
    use crate::qwen4::specs::prefill::*;

    impl Prefill {
        /// Attention of rows 0..s (positions t - s .. t) to the groups that their indexer queries c.iq score best among the
        /// group keys `kg`, and to their own unfinished group: c.qa, the cache (`kc`, `vc`, `pt`), the gate in c.qg -> c.og.
        pub fn sparse_attention(
            &self,
            enc: &dyn Enc,
            [kc, vc, pt]: [Arg; 3],
            kg: Arg,
            s: usize,
            t: usize,
            c: &ChunkBuffers,
        ) -> Result<()> {
            let (nh, nkv, hd, cap, kq) = (NH as i64, NKV as i64, HD as i64, self.cap as i64, self.kv.kq() as i64);
            let (ng, lp) = (t / RATIO, a(&c.lp));
            let blocks = s.div_ceil(RATIO);
            let (counts, rows) = (blocks * UNION * 4, (blocks * (UNION + 1) * 4).next_multiple_of(256));
            // (whole blocks of 4 rows are read)
            let query = blocks * RATIO * NH * HD * 2;
            let room = |b: &&Buffer| self.is_large(s) && rows + query <= b.len() && ng * ID * 2 <= query;
            if let Some(buf) = self.c8.as_ref().filter(room) {
                // the projections' scratch is free until the output projection: the blocks' groups, their number, and the
                // group keys in order, then in their place the query rows by KV head
                let (un, cnt, qr) = (a(buf), Arg { buf, offset: counts }, Arg { buf, offset: rows });
                let (prm, lim) = (prm(c, slot::ATT), a(&c.rsel));
                enc.dispatch(
                    self.pipe(&ATTENTION_KEY_COPY_PREFILL, &[LPG()]),
                    &[kg, pt, qr],
                    [ID / 4, ng, 1],
                    [ID / 4, 1, 1],
                )?;
                enc.barrier();
                let grid = [ng.div_ceil(128) * 128, s.div_ceil(16), 1];
                enc.dispatch(
                    self.pipe(&ATTENTION_INDEXER_SCORES_PREFILL_NAX, &[]),
                    &[a(&c.iq), qr, lp, a(&c.lsc)],
                    grid,
                    [128, 1, 1],
                )?;
                enc.barrier();
                let p = self.pipe(&ATTENTION_SELECT_LIMITS_PREFILL, &[KG as i64]);
                enc.dispatch(p, &[a(&c.lsc), lp, lim], [s * 1024, 1, 1], [1024, 1, 1])?;
                enc.dispatch(
                    self.pipe(&ATTENTION_QUERY_ROWS_PREFILL, &[nh, nkv, hd]),
                    &[a(&c.qa), prm, qr],
                    [HD / 4, NH, s],
                    [HD / 4, NH, 1],
                )?;
                enc.barrier();
                let p = self.pipe(&ATTENTION_BLOCK_GROUPS_PREFILL, &[UNION as i64]);
                enc.dispatch(p, &[a(&c.lsc), lim, lp, un, cnt], [blocks * 1024, 1, 1], [1024, 1, 1])?;
                enc.barrier();
                let p = self.pipe(&ATTENTION_BLOCKED_SPARSE_PREFILL_NAX, &[nh, nkv, hd, cap, UNION as i64, kq, LPG()]);
                let args = [qr, kc, vc, a(&c.qg), un, cnt, prm, Arg { buf: &c.fprm, offset: 6 * 4 }, pt, a(&c.og)];
                return enc.dispatch(p, &args, [blocks * 256, NKV, 1], [256, 1, 1]);
            }
            enc.dispatch(
                self.pipe(&ATTENTION_INDEXER_SCORES_PER_QUERY_PREFILL_NAX, &[LPG()]),
                &[a(&c.iq), kg, lp, pt, a(&c.lsc)],
                [ng.div_ceil(128) * 256, s.div_ceil(16), 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            let psl = self.pipe(&ATTENTION_SELECT_PER_QUERY_PREFILL, &[KG as i64, 16, MAXG as i64, 1]);
            enc.dispatch(psl, &[a(&c.lsc), lp, a(&c.words), a(&c.rsel)], [s * 1024, 1, 1], [1024, 1, 1])?;
            enc.barrier();
            let nsg = crate::qwen4::specs::prefill::longctx::GATHER_NSG;
            let p = self.pipe(&ATTENTION_PER_QUERY_GATHER_PREFILL, &Self::gather_targs(kq));
            let args = [a(&c.qa), kc, vc, a(&c.qg), a(&c.rsel), lp, pt, a(&c.og)];
            enc.dispatch(p, &args, [s * nsg * 32, NKV, 1], [nsg * 32, 1, 1])
        }

        /// Causal attention of rows 0..s (positions t - s .. t) to every earlier position: c.qa, the cache (`kc`, `vc`,
        /// `pt`), the gate in c.qg -> c.og.
        pub fn dense_attention(
            &self,
            enc: &dyn Enc,
            [kc, vc, pt]: [Arg; 3],
            s: usize,
            t: usize,
            c: &ChunkBuffers,
        ) -> Result<()> {
            let (nh, nkv, hd, cap, kq) = (NH as i64, NKV as i64, HD as i64, self.cap as i64, self.kv.kq() as i64);
            let scale = Arg { buf: &c.fprm, offset: 6 * 4 };
            if let Some(kv) =
                self.c8.as_ref().filter(|b| self.is_large(s) && t <= DENSE && b.len() >= 4 * NKV * DENSE * HD)
            {
                // (the projections' scratch is free until the output projection)
                let p = self.pipe(&ATTENTION_KV_COPY_PREFILL, &[nkv, hd, cap, DENSE as i64, kq, LPG()]);
                let grid = [HD / 8, t.next_multiple_of(128), 2 * NKV];
                enc.dispatch(p, &[kc, vc, prm(c, slot::ATT), pt, a(kv)], grid, [HD / 8, 1, 1])?;
                enc.barrier();
                let p = self.pipe(&ATTENTION_TILE_PREFILL_NAX, &[nh, nkv, hd, DENSE as i64]);
                let args = [a(&c.qa), a(kv), a(&c.qg), prm(c, slot::ATT), scale, a(&c.og)];
                return enc.dispatch(p, &args, [s.div_ceil(64) * 256, NH, 1], [256, 1, 1]);
            }
            let [bq, bk, wm, wn] = ATT_TILE;
            let p = self.pipe(&ATTENTION_SPLIT_DIM_PREFILL_NAX, &[nh, nkv, hd, cap, bq, bk, wm, wn, 1, 0, kq, LPG()]);
            let args = [a(&c.qa), kc, vc, a(&c.qg), a(&c.mask), prm(c, slot::ATT), scale, pt, a(&c.og)];
            let tg = (wm * wn) as usize * 32;
            enc.dispatch(p, &args, [s.div_ceil(bq as usize) * tg, NH, 1], [tg, 1, 1])
        }

        /// Full-attention mixer of rows 0..s at positions off..off+s: c.m -> c.y (caches appended). `new_groups` = (g0, g1):
        /// indexer group keys completed since the last call (computed every chunk, so the decode steps that follow find
        /// all of them). QSA when (off + s) / 4 > 512: per-row gather attention.
        pub fn attention(
            &self,
            enc: &dyn Enc,
            l: &AttnLayer,
            s: usize,
            off: usize,
            new_groups: (usize, usize),
            c: &ChunkBuffers,
        ) -> Result<()> {
            let fp = |i: usize| Arg { buf: &c.fprm, offset: i * 4 };
            let t = off + s;
            let qsa = t / RATIO > KG;
            let (nh, nkv, hd, rd, id, ih) = (NH as i64, NKV as i64, HD as i64, RD as i64, ID as i64, IH as i64);
            let cap = self.cap as i64;
            let kq = self.kv.kq() as i64;
            self.linear_q8(enc, c, s, a(&c.m), l.q, a(&c.qg))?;
            self.linear_f16(enc, c, s, a(&c.m), l.kv, a(&c.kv))?;
            self.linear_f16(enc, c, s, a(&c.m), l.iqk, a(&c.qk))?;
            enc.barrier();
            enc.dispatch(
                self.pipe(&ATTENTION_PREP_PREFILL, &[nh, nkv, hd, rd, cap, id, ih, kq, LPG()]),
                &[
                    a(&c.qg),
                    a(&c.kv),
                    a(&c.qk),
                    l.qn,
                    l.kn,
                    prm(c, slot::S_OFF),
                    fp(3),
                    l.pt,
                    Arg { buf: &c.rp, offset: 0 },
                    a(&c.qa),
                    l.kc,
                    l.vc,
                    l.ik,
                ],
                [HD / 4 * (NH + NKV), s, 1],
                [HD / 4, 1, 1],
            )?;
            if qsa {
                enc.dispatch(
                    self.pipe(&ATTENTION_INDEXER_QUERY_PREFILL, &[id, rd, ih]),
                    &[a(&c.qk), l.iqn, prm(c, slot::S_OFF), fp(3), Arg { buf: &c.rp, offset: 0 }, a(&c.iq)],
                    [32, IH, s],
                    [32, 1, 1],
                )?;
            }
            enc.barrier(); // raw indexer keys appended
            let (g0, g1) = new_groups;
            if g1 > g0 {
                let pg = self.pipe(&ATTENTION_INDEXER_GROUP_KEYS_PREFILL, &[rd, LPG()]);
                enc.dispatch(
                    pg,
                    &[l.ik, l.ikn, prm(c, slot::GK), fp(4), l.pt, Arg { buf: &c.rp, offset: c.rg_offset() }, l.kg],
                    [(g1 - g0).div_ceil(8) * 256, 1, 1],
                    [256, 1, 1],
                )?;
                enc.barrier();
            }
            if !qsa {
                self.dense_attention(enc, [l.kc, l.vc, l.pt], s, t, c)?;
            } else {
                self.sparse_attention(enc, [l.kc, l.vc, l.pt], l.kg, s, t, c)?;
            }
            enc.barrier();
            self.linear_q8(enc, c, s, a(&c.og), l.o, a(&c.y))
        }
    }
}
