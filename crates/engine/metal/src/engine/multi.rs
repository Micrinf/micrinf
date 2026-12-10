//! Merged decode batching (v0.2 track C2): one forward pass of up to [`MMAX`] rows that belong to up to [`SMAX`]
//! different sequences, each sequence contributing one or more consecutive rows (its next token plus MTP drafts).
//!
//! The pass is the verify pass (engine/verify.rs) with per-row sequence addressing:
//! - rows are grouped by sequence: group g = rows [r0, r0 + n) of sequence `seqs[g]`;
//! - everything weight-bound runs over all rows at once exactly as in the verify pass (INT8 / fp16 linears, hyper
//!   connections, router, shared expert, routed experts over the 8 x rows (row, expert) pairs, lm_head stage 1 / 2);
//! - per-row stages bind the row's sequence: the attention kernels (KV append + RoPE at the row's position, indexer
//!   query / group key / scores / top-k, SDPA) get the sequence's K / V / indexer buffers and the row's parameters;
//! - DeltaNet: one `kVDeltaStep` per sequence over its rows (NT = n, the rows of one sequence stay sequential inside
//!   the kernel, as in the verify pass; different sequences run concurrently), on the sequence's recurrent and conv
//!   state; the scratch slots for the states after rows < n - 1 are the verify pass's, from the group's first slot
//!   (sb + t, sb = sum of n - 1 over the groups before: at most [`SCR`] in all, so groups never overlap);
//! - PLE conv: a chain per sequence (row t reads the state after row t - 1), rounds over t across sequences;
//! - lm_head penalties: `kPenTopk` / `kPenArgmax` per sequence with its penalty buffer (row m of the group = draft
//!   row m of that sequence).
//!
//! Host per row: embedding row, n-gram row from the sequence's n-gram context, parameters (position etc.).
//! A pass with one sequence of n rows computes, row for row, exactly the verify pass's arithmetic (same kernels, same
//! reduction order), so its tokens equal decode steps of that sequence; with several sequences every row's
//! arithmetic is still that of its own decode step (no kernel reduces across rows), so the outputs are
//! bit-identical to running the sequences one after another.
//!
//! Sequences are engine/seq.rs's: the selected one's state lives in the engine fields, the others are parked; every
//! row binds its sequence's KV pool region (byte offsets, as `kv_args`), DeltaNet / conv / PLE state and penalty
//! buffer. Recorded lists are keyed by (sequence, region base, rows, parity, sparse_from) per group and dropped
//! with the sequence's other lists when its region moves.
use super::*;
use std::mem::swap;

/// Embedding rows kept for merged passes (4 KB each: 32 MB).
const MCACHE_EMB_ROWS: usize = 8192;

/// Embedding rows through the merged passes' row cache ([`Engine::multi_embeddings`]).
pub struct MergedEmb<'a> {
    table: &'a EmbTable,
    cache: &'a std::sync::RwLock<HashMap<u32, Box<[u16]>>>,
}

impl crate::mtp::Embeddings for MergedEmb<'_> {
    fn embed_rows(&self, ids: &[u32], out: &mut [u16]) -> Result<()> {
        let mut miss = Vec::new();
        {
            let c = self.cache.read().unwrap();
            for (j, &t) in ids.iter().enumerate() {
                match c.get(&t) {
                    Some(r) => out[j * H..(j + 1) * H].copy_from_slice(r),
                    None => miss.push(j),
                }
            }
        }
        if miss.is_empty() {
            return Ok(());
        }
        // uncached SSD reads: in parallel
        let mid: Vec<u32> = miss.iter().map(|&j| ids[j]).collect();
        let mut rows = vec![0u16; mid.len() * H];
        std::thread::scope(|sc| {
            let hs: Vec<_> =
                mid.iter().zip(rows.chunks_mut(H)).map(|(t, o)| sc.spawn(|| self.table.embed_rows(&[*t], o))).collect();
            hs.into_iter().try_for_each(|h| h.join().unwrap_or_else(|_| Err(Error("embedding thread".into()))))
        })?;
        let mut c = self.cache.write().unwrap();
        if c.len() + mid.len() > MCACHE_EMB_ROWS {
            c.clear();
        }
        for (k, &j) in miss.iter().enumerate() {
            let r = &rows[k * H..(k + 1) * H];
            out[j * H..(j + 1) * H].copy_from_slice(r);
            c.insert(ids[j], r.to_vec().into_boxed_slice());
        }
        Ok(())
    }
}

/// Per-group part of the recorded-list key.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GKey {
    /// sequence (engine/seq.rs) and its KV region base (the list binds the region's offsets)
    slot: u8,
    base: u32,
    n: u8,
    par: u8,
    /// first local row with sparse attention (n: none)
    sparse_from: u8,
}
/// What differs between recorded merged passes (position, lengths, groups to finish live in the row parameters): the
/// groups.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct MKey {
    groups: [Option<GKey>; MMAX],
}

/// A sequence's part of a pending merged pass.
#[derive(Clone, Debug)]
pub(crate) struct MPending {
    spec: rollback::SpecLog,
    par0: usize,
    r0: usize,
    /// first DeltaNet state / conv scratch slot of the group (slots sb .. sb + n - 2)
    sb: usize,
}

/// A sequence's per-sequence buffers (the selected one's live in the engine fields, the others are parked).
struct SeqView<'a> {
    /// DeltaNet + conv state per layer (attention layers: see `kv`)
    state: &'a [LayerState],
    ple: &'a [Buffer; 2],
    pen: &'a penalty::Penalty,
    /// region base (token rows) in the KV pool
    base: usize,
    /// sequence slot (its raw indexer key ring)
    slot: usize,
}

/// One group of a merged pass.
struct G<'a> {
    r0: usize,
    n: usize,
    /// first DeltaNet state / conv scratch slot (sum of n - 1 over the groups before)
    sb: usize,
    par: usize,
    sparse_from: usize,
    seq: SeqView<'a>,
}

impl Engine {
    fn seq_view(&self, slot: usize) -> Result<SeqView<'_>> {
        // (paged KV: rows are reached through the sequence's page table; no base offset)
        let base = 0;
        if slot == self.slot {
            return Ok(SeqView { state: &self.state, ple: &self.act.ple, pen: &self.pen, base, slot });
        }
        let p =
            self.parked[slot].as_ref().ok_or_else(|| Error(format!("merged pass: sequence {slot} has no state")))?;
        Ok(SeqView { state: &p.state, ple: &p.ple, pen: &p.pen, base, slot })
    }

    /// (position, parity) of sequence `slot`.
    pub fn slot_pos(&self, slot: usize) -> usize {
        if slot == self.slot {
            self.pos
        } else {
            self.parked[slot].as_ref().map_or(0, |p| p.pos)
        }
    }

    fn slot_par(&self, slot: usize) -> usize {
        if slot == self.slot {
            self.par
        } else {
            self.parked[slot].as_ref().map_or(0, |p| p.par)
        }
    }

    /// K, V, indexer keys, group keys of attention layer `li` (pool buffers), raw indexer keys in sequence `slot`'s
    /// ring, sequence `slot`'s page table.
    fn kv_at(&self, li: usize, _base: usize, slot: usize) -> [Arg<'_>; 5] {
        let s = &self.state[li];
        [
            Arg { buf: s.kc.as_ref().unwrap(), offset: 0 },
            Arg { buf: s.vc.as_ref().unwrap(), offset: 0 },
            Arg { buf: s.ik.as_ref().unwrap(), offset: slot * crate::kv::IK_RING * 256 },
            Arg { buf: s.kg.as_ref().unwrap(), offset: 0 },
            Arg::from(self.page_table(slot)),
        ]
    }

    // ------------------------------------------------------------------ encoding
    fn mple(&self, enc: &Recorder, p: &PleW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        self.vgemv(enc, &p.key, Arg::from(&v.ng), Arg::from(&v.knr), s)?;
        self.vgemv(enc, &p.val, Arg::from(&v.ng), Arg::from(&v.val), s)?;
        self.vrms(enc, Arg::from(&v.hx), p.norm_query, Arg::from(&v.qn), 4 * s)?;
        enc.barrier();
        self.vrms(enc, Arg::from(&v.knr), p.norm_key, Arg::from(&v.kn), 4 * s)?;
        enc.barrier();
        for r in 0..s {
            let o = r * HC * 2;
            let args = [at(&v.kn, o), at(&v.qn, o), at(&v.val, r * H * 2), self.fc(2), at(&v.gv, o)];
            self.d(enc, "kPleGate", &[("H", i(H as i64)), ("NS", i(4))], &args, [4 * 512, 1, 1], [512, 1, 1])?;
        }
        enc.barrier();
        self.vrms(enc, Arg::from(&v.gv), p.norm_conv, Arg::from(&v.gvn), 4 * s)?;
        enc.barrier();
        let st = 9 * HC * 2;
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
                self.d(enc, "kPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
            }
            enc.barrier();
        }
        Ok(())
    }

    fn mlin(&self, enc: &Recorder, li: usize, w: &LinW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        self.vqmv(enc, &w.qkvz, self.qw(&w.qkvz), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let (sscr, cscr) = v.st_scr[li].as_ref().unwrap();
        let cfg = &self.cfg;
        let nvdv = cfg.lin_nv * cfg.lin_dv;
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + nvdv;
        let stb = nvdv * cfg.lin_dk * 4;
        let cb = (cfg.conv_k - 1) * cd * 2;
        for g in gs {
            let ls = &g.seq.state[li];
            let conv = ls.conv.as_ref().unwrap();
            let st = ls.st.as_ref().unwrap();
            let r0 = g.r0;
            // scratch slots sb .. sb + n - 2 (none for one row: any valid offset)
            let sr = if g.n > 1 { g.sb } else { 0 };
            let args = [
                at(&v.qkvz, r0 * (cd + nvdv) * 2),
                at(&v.ba, r0 * 2 * cfg.lin_nv * 2),
                Arg::from(&conv[g.par]),
                self.wa(w.conv_w),
                self.wa(w.alog),
                self.wa(w.dtb),
                self.wa(w.nw),
                Arg::from(st),
                Arg::from(&self.act.dprm),
                at(&v.hout, r0 * nvdv * 2),
                Arg::from(st),
                at(sscr, sr * stb),
                Arg::from(&conv[1 - g.par]),
                at(cscr, sr * cb),
            ];
            self.vd(enc, "kVDeltaStep", &t_vdelta(g.n), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.out, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    fn mattn(&self, enc: &Recorder, li: usize, w: &AttnW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let cap = self.capacity;
        self.vqmv(enc, &w.q, self.qw(&w.q), 0, 0, Arg::from(&v.mixed), None, None, Arg::from(&v.qg), s)?;
        self.vgemv(enc, &w.kv, Arg::from(&v.mixed), Arg::from(&v.kv), s)?;
        self.vgemv(enc, &w.iqk, Arg::from(&v.mixed), Arg::from(&v.qk), s)?;
        enc.barrier();
        // (row, its sequence's region base, sparse, its slot)
        let rows: Vec<(usize, usize, bool, usize)> = gs
            .iter()
            .flat_map(|g| (0..g.n).map(move |t| (g.r0 + t, g.seq.base, t >= g.sparse_from, g.seq.slot)))
            .collect();
        let tprep = super::t_attn_prep(cap, self.kv);
        for &(r, base, sparse, slot) in &rows {
            let [kc, vc, ik, _, pt] = self.kv_at(li, base, slot);
            let args = [
                at(&v.qg, r * 8192 * 2),
                at(&v.kv, r * 1024 * 2),
                at(&v.qk, r * 640 * 2),
                self.wa(w.qn),
                self.wa(w.kn),
                self.vprm(r),
                self.fc(0),
                pt,
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                ik,
            ];
            self.d(enc, "kAttnPrep", &tprep, &args, [18 * 64, 1, 1], [64, 1, 1])?;
            if sparse {
                let args = [at(&v.qk, r * 640 * 2), self.wa(w.iqn), self.vprm(r), self.fc(0), at(&v.iq, r * 512 * 2)];
                self.d(enc, "kIdxQ", &[("ID", i(128)), ("RD", i(64))], &args, [4 * 32, 1, 1], [32, 1, 1])?;
            }
        }
        enc.barrier();
        // group keys: every row (the kernel exits when the row completes no group, prm[2] < 0), so the list does not
        // depend on the positions mod 4
        for &(r, base, _, slot) in &rows {
            let [_, _, ik, kg, pt] = self.kv_at(li, base, slot);
            let args = [ik, self.wa(w.ikn), self.vprm(r), self.fc(4), pt, kg];
            self.d(enc, "kIdxGroupKey", &super::t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        let scs = (cap / 4) * 4;
        let tks = (KG * 4 + 4) * 4;
        if rows.iter().any(|x| x.2) {
            for &(r, base, _, slot) in rows.iter().filter(|x| x.2) {
                let [_, _, _, kg, pt] = self.kv_at(li, base, slot);
                let args = [at(&v.iq, r * 512 * 2), kg, self.vprm(r), self.fc(3), pt, at(&v.sc, r * scs)];
                self.d(
                    enc,
                    "kIdxScore",
                    &super::t_idx_score(),
                    &args,
                    [(cap / 4).div_ceil(8) * 256, 1, 1],
                    [256, 1, 1],
                )?;
            }
            enc.barrier();
            for &(r, base, _, slot) in rows.iter().filter(|x| x.2) {
                let [_, _, _, _, pt] = self.kv_at(li, base, slot);
                self.d(
                    enc,
                    "kIdxTopk",
                    &super::t_topk(),
                    &[at(&v.sc, r * scs), self.vprm(r), pt, at(&v.toks, r * tks)],
                    [1024, 1, 1],
                    [1024, 1, 1],
                )?;
            }
            enc.barrier();
        }
        for &(r, base, sparse, slot) in &rows {
            let [kc, vc, _, _, pt] = self.kv_at(li, base, slot);
            let tsd = super::t_sdpa(cap, sparse, self.kv);
            let args = [
                at(&v.q, r * 4096 * 2),
                kc,
                vc,
                at(&v.qg, r * 8192 * 2),
                at(&v.toks, r * tks),
                self.vprm(r),
                self.fc(1),
                pt,
                at(&v.og, r * 4096 * 2),
            ];
            self.d(enc, "kSdpa", &tsd, &args, [16 * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.o, Arg::from(&v.og), s)?;
        enc.barrier();
        Ok(())
    }

    fn mlm(&self, enc: &Recorder, gs: &[G], s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let v = self.vocab_a;
        let l4 = QLin { w: 0, s: 0, b: 0, n: v, k: H, bits: 4 };
        let w4 = [Arg::from(&self.lm4[0]), Arg::from(&self.lm4[1]), Arg::from(&self.lm4[2])];
        self.vqmv(enc, &l4, w4, 0, 0, Arg::from(&vf.mixed), None, None, Arg::from(&vf.logits), s)?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TA = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        for g in gs {
            let args = [at(&vf.logits, g.r0 * v * 2), Arg::from(&g.seq.pen.buf), at(&vf.cand, g.r0 * vf.mpr * 4)];
            self.vd(enc, "kPenTopk", &tb, &args, [nb * 256, g.n, 1], [256, 1, 1])?;
        }
        enc.barrier();
        let m = s * vf.mpr;
        let l8 = self.lm8;
        let tq: TA = vec![("K", i(H as i64)), ("M", i(m as i64)), ("MPR", i(vf.mpr as i64)), ("OutT", t(Dtype::F16))];
        let args = [
            Arg::from(&vf.mixed),
            self.wa(l8.w),
            self.wa(l8.s),
            self.wa(l8.b),
            Arg::from(&vf.cand),
            Arg::from(&vf.exact),
        ];
        self.vd(enc, "kQ8Rows", &tq, &args, [m.div_ceil(8) * 256, 1, 1], [256, 1, 1])?;
        enc.barrier();
        let tsc: TA = vec![("MPR", i(vf.mpr as i64)), ("VP", i(v as i64))];
        self.vd(
            enc,
            "kMtpScatter",
            &tsc,
            &[Arg::from(&vf.exact), Arg::from(&vf.cand), Arg::from(&vf.logits)],
            [m, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let ta: TA = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        for g in gs {
            let args = [
                Arg::from(&self.act.vmap),
                Arg::from(&g.seq.pen.buf),
                at(&vf.logits, g.r0 * v * 2),
                at(&vf.out, g.r0 * 8),
            ];
            self.vd(enc, "kPenArgmax", &ta, &args, [1024, g.n, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    fn encode_multi(&self, enc: &Recorder, gs: &[G]) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s: usize = gs.iter().map(|g| g.n).sum();
        for r in 0..s {
            self.d(
                enc,
                "kEmbed",
                &[("H", i(H as i64)), ("NS", i(4))],
                &[at(&v.emb, r * H * 2), at(&v.hx, r * HC * 2)],
                [H, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        // the MoE stage only depends on the number of rows; routed experts per sequence (vmoe with the groups set):
        // kVExpA / kVExpB for a sequence of 2 rows (consecutive tokens share ~45 % of their experts), the (row, expert)
        // pairs otherwise (different sequences share ~2 %, v0.2 A1b; kVExpAN / kVExpBN for 3-4 rows lost to the pairs,
        // v0.2 C2, and are not built)
        let vk = VKey { slot: 0, s, par: 0, pmod: 0, sparse_from: s };
        *v.mgrp.borrow_mut() = gs.iter().map(|g| (g.r0, g.n)).collect();
        for (li, l) in self.layers.iter().enumerate() {
            if let Some(p) = &l.ple {
                self.mple(enc, p, gs, s)?;
            }
            self.vhyper(enc, &l.attn_hc, s)?;
            match &l.mixer {
                Mixer::Lin(w) => self.mlin(enc, li, w, gs, s)?,
                Mixer::Attn(w) => self.mattn(enc, li, w, gs, s)?,
            }
            self.vhyper(enc, &l.mlp_hc, s)?;
            self.vmoe(enc, li, &l.moe, vk, Some(false))?;
        }
        self.vhyper(enc, &self.mixer, s)?;
        v.mgrp.borrow_mut().clear();
        self.mlm(enc, gs, s)
    }

    /// n-gram context of sequence `slot` (selected: the engine's, else its parked one).
    fn slot_ctx_mut(&mut self, slot: usize) -> &mut Vec<i64> {
        if slot == self.slot {
            &mut self.ngram.ctx
        } else {
            &mut self.parked[slot].as_mut().unwrap().ctx
        }
    }

    /// Runs `f` with sequence `slot`'s penalty state as the engine's.
    fn with_slot_pen<R>(&mut self, slot: usize, f: impl FnOnce(&mut Engine) -> R) -> R {
        if slot == self.slot {
            return f(self);
        }
        swap(&mut self.pen, &mut self.parked[slot].as_mut().unwrap().pen);
        let r = f(self);
        swap(&mut self.pen, &mut self.parked[slot].as_mut().unwrap().pen);
        r
    }

    /// [`Engine::penalty_add`] on sequence `slot`'s penalty state (selected or parked): the host-side record of an
    /// emitted token after a merged pass.
    pub fn penalty_add_slot(&mut self, slot: usize, token: u32) {
        self.with_slot_pen(slot, |e| e.penalty_add(token));
    }

    /// [`Engine::looped`] of sequence `slot`.
    pub fn looped_slot(&mut self, slot: usize) -> Option<String> {
        self.with_slot_pen(slot, |e| e.looped())
    }

    // ------------------------------------------------------------------ pass / commit
    /// Merged pass: sequence `slots[g]` (engine/seq.rs; the selected one or a parked one) consumes `ids[g]` (its next
    /// token, then its drafts) at its positions; returns the greedy token after every row, per sequence. At most
    /// [`MMAX`] rows in all (at most [`SMAX`] per sequence, at most [`SCR`] beyond the first row of each), distinct
    /// sequences. No sequence moves until [`Engine::multi_commit`]. Row m >= 1 of a
    /// sequence is penalized with its drafts ids[g][1..=m] (as `SpecBase::verify`). Every sequence's region must hold
    /// its rows ([`Engine::reserve`] while it is selected).
    pub fn multi_verify(&mut self, slots: &[usize], ids: &[&[u32]]) -> Result<Vec<Vec<u32>>> {
        self.enable_verify()?;
        let s: usize = ids.iter().map(|x| x.len()).sum();
        let extra: usize = ids.iter().map(|x| x.len().saturating_sub(1)).sum();
        if slots.len() != ids.len()
            || slots.is_empty()
            || s > MMAX
            || extra > SCR
            || ids.iter().any(|x| x.is_empty() || x.len() > SMAX)
        {
            return Err(Error(format!(
                "merged pass of {} sequences / {s} rows (1..={MMAX}, 1..={SMAX} per sequence, {SCR} extra)",
                slots.len()
            )));
        }
        if self.vf.as_ref().unwrap().log.is_some() {
            return Err(Error("merged pass during a pending verify".into()));
        }
        self.settle()?;
        let th = Instant::now();
        let has_ple = self.layers.iter().any(|l| l.ple.is_some());
        {
            let nseq = self.seqs();
            let v = self.vf.as_mut().unwrap();
            if v.mpend.len() < nseq {
                v.mpend.resize(nseq, None);
            }
            v.mlast.clear();
            v.mlast.resize(nseq, None);
        }
        for (j, (&q, &x)) in slots.iter().zip(ids).enumerate() {
            if q >= self.seqs() || slots[..j].contains(&q) {
                return Err(Error(format!("merged pass: sequence {q} invalid or repeated")));
            }
            if q != self.slot && self.parked[q].is_none() {
                return Err(Error(format!("merged pass: sequence {q} has no state")));
            }
            if self.vf.as_ref().unwrap().mpend[q].is_some() {
                return Err(Error("merged pass without commit".into()));
            }
            if self.slot_pos(q) + x.len() > self.mapped(q) {
                return Err(Error(format!("context full ({} tokens)", self.mapped(q))));
            }
            if let Some(&t) = x.iter().find(|&&t| t as usize >= self.cfg.vocab) {
                return Err(Error(format!("token {t} out of range")));
            }
            let eos = self.cfg.eos;
            let n1 = self.cfg.ngram - 1;
            let c = self.slot_ctx_mut(q);
            if c.is_empty() {
                *c = vec![eos; n1];
            }
        }
        let ctxs: Vec<Vec<i64>> = slots.iter().map(|&q| self.slot_ctx_mut(q).clone()).collect();
        // host inputs (embedding rows: uncached SSD reads; n-gram rows) of the sequences in parallel
        let inputs: Vec<Result<(Vec<u16>, Option<ngram::Lookup<u16>>)>> = {
            let (st, ng) = (&self.st, &self.ngram);
            let memb = &self.vf.as_ref().unwrap().memb;
            let one = |ctx: &[i64], x: &[u32]| -> Result<(Vec<u16>, Option<ngram::Lookup<u16>>)> {
                let mut e = vec![0u16; x.len() * H];
                // (embedding rows: always through the row cache, which the merged MTP head pass fills with the
                // tokens it consumed, so a stream's next input token is read from the SSD once)
                for (row, &t) in e.chunks_mut(H).zip(x) {
                    if let Some(r) = memb.read().unwrap().get(&t) {
                        row.copy_from_slice(r);
                        continue;
                    }
                    weights::read_embedding(st, t as usize, H, row)?;
                    let mut m = memb.write().unwrap();
                    if m.len() >= MCACHE_EMB_ROWS {
                        m.clear();
                    }
                    m.insert(t, row.to_vec().into_boxed_slice());
                }
                let lk = if has_ple { Some(ng.lookup_f16(ctx, x)?) } else { None };
                Ok((e, lk))
            };
            if slots.len() == 1 {
                vec![one(&ctxs[0], ids[0])]
            } else {
                std::thread::scope(|sc| {
                    let hs: Vec<_> =
                        ctxs[1..].iter().zip(&ids[1..]).map(|(c, &x)| sc.spawn(move || one(c, x))).collect();
                    let mut out = vec![one(&ctxs[0], ids[0])];
                    out.extend(hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("input thread".into())))));
                    out
                })
            }
        };
        let host_in_s = th.elapsed().as_secs_f64();
        let mut key = MKey { groups: [None; MMAX] };
        let (mut r0, mut sb) = (0, 0);
        for (gi, ((&q, &x), inp)) in slots.iter().zip(ids).zip(inputs).enumerate() {
            let (erows, lk) = inp?;
            let n = x.len();
            let pos0 = self.slot_pos(q);
            let par = self.slot_par(q);
            let ctx0 = ctxs[gi].clone();
            let v = self.vf.as_ref().unwrap();
            // SAFETY: the GPU is idle between passes
            let emb = unsafe { v.emb.as_mut_slice::<u16>() };
            emb[r0 * H..(r0 + n) * H].copy_from_slice(&erows);
            let mut sparse_from = n;
            {
                // SAFETY: GPU idle
                let prm = unsafe { v.prm.as_mut_slice::<i32>() };
                for j in 0..n {
                    let pos = pos0 + j;
                    let t_ = pos + 1;
                    let ng = t_ / 4;
                    let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
                    let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
                    let o = (r0 + j) * PRM_STRIDE / 4;
                    prm[o..o + 8].copy_from_slice(&[pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0]);
                    if ng > KG && sparse_from == n {
                        sparse_from = j;
                    }
                }
            }
            if let Some(lk) = lk {
                // SAFETY: GPU idle
                let dst = unsafe { v.ng.as_mut_slice::<u16>() };
                dst[r0 * H..(r0 + n) * H].copy_from_slice(&lk.out);
                *self.slot_ctx_mut(q) = lk.ctx;
            }
            // drafts of this sequence's rows 1..: its penalty rows
            self.with_slot_pen(q, |e| e.penalty_drafts(x.get(1..).unwrap_or(&[])));
            key.groups[gi] =
                Some(GKey { slot: q as u8, base: 0, n: n as u8, par: par as u8, sparse_from: sparse_from as u8 });
            let vm = self.vf.as_mut().unwrap();
            vm.mpend[q] = Some(MPending { spec: rollback::SpecLog::begin(pos0, &ctx0, 0, x), par0: par, r0, sb });
            vm.mlast[q] = Some((r0, n));
            r0 += n;
            sb += n - 1;
        }
        if !self.vf.as_ref().unwrap().mlists.contains_key(&key) {
            self.build_mqmv()?;
            let mut gs: Vec<G> = Vec::new();
            let (mut r0, mut sb) = (0, 0);
            for (k, &q) in key.groups.iter().flatten().zip(slots) {
                gs.push(G {
                    r0,
                    sb,
                    n: k.n as usize,
                    par: k.par as usize,
                    sparse_from: k.sparse_from as usize,
                    seq: self.seq_view(q)?,
                });
                r0 += k.n as usize;
                sb += k.n as usize - 1;
            }
            let rec = Recorder::default();
            let v = self.vf.as_ref().unwrap();
            v.merged.set(true);
            let r = self.encode_multi(&rec, &gs);
            v.merged.set(false);
            r?;
            let cmds = rec.finish();
            let icb = self.gpu.make_icb(&cmds)?;
            drop(gs);
            self.vf.as_mut().unwrap().mlists.insert(key, icb);
        }
        let host_s = th.elapsed().as_secs_f64();
        let v = self.vf.as_ref().unwrap();
        let icb = &v.mlists[&key];
        let tm = self.gpu.run_concurrent(|enc| {
            enc.execute_icb(icb);
            Ok(())
        })?;
        let out = v.out.to_vec::<i32>();
        let vm = self.vf.as_mut().unwrap();
        vm.mgpu_s = tm.seconds;
        vm.mhost_s = host_s;
        vm.mhost_in_s = host_in_s;
        self.bus_src = BusSrc::Verify(s);
        let mut r = 0;
        Ok(ids
            .iter()
            .map(|x| {
                let o = (r..r + x.len()).map(|j| out[2 * j + 1] as u32).collect();
                r += x.len();
                o
            })
            .collect())
    }

    /// Bus rows [r0, r0 + rows) of the last merged pass (a sequence's rows, for its MTP update).
    pub fn multi_bus(&self, r0: usize, rows: usize) -> Option<crate::mtp::BusView<'_>> {
        let v = self.vf.as_ref()?;
        (r0 + rows <= MMAX).then_some(crate::mtp::BusView { buf: &v.hx, offset: r0 * HC * 2, rows })
    }

    /// Rows (first row, count) of sequence `slot` in the last merged pass (None: not in it).
    pub fn multi_rows(&self, slot: usize) -> Option<(usize, usize)> {
        self.vf.as_ref()?.mlast.get(slot).copied().flatten()
    }

    /// Logits (vocabulary A, f32, every penalty of the sequence applied: presence / script / DRY / ban / once token,
    /// row m >= 1 with the drafts 1..=m as in a verify pass) of row `row` of sequence `slot` in the last merged pass:
    /// exactly the logits its own decode step (row 0) / verify pass would give, so sampling from them with the
    /// sequence's own Sampling and RNG (backend `sample` / `Pick`) gives the same tokens.
    pub fn multi_row_logits(&self, slot: usize, row: usize) -> Option<Vec<f32>> {
        let (r0, n) = self.multi_rows(slot)?;
        (row < n).then(|| self.multi_logits(r0 + row))
    }

    /// The MTP head's embedding rows for merged passes: through the merged passes' embedding row cache (filled with
    /// the rows read here, so the next pass finds its input tokens), else `table` (same bytes).
    pub fn multi_embeddings<'a>(&'a self, table: &'a EmbTable) -> MergedEmb<'a> {
        MergedEmb { table, cache: &self.vf.as_ref().unwrap().memb }
    }

    /// [`Engine::multi_logits`] as the fp16 values in the pass's buffer (valid until the next pass).
    pub fn multi_logits_f16(&self, row: usize) -> &[u16] {
        let v = self.vf.as_ref().unwrap();
        let n = self.vocab_a;
        // SAFETY: GPU idle between passes
        let l = unsafe { v.logits.as_slice::<u16>() };
        &l[row * n..(row + 1) * n]
    }

    /// Logits (vocabulary A) of row `row` of the last merged pass (rows numbered across sequences).
    pub fn multi_logits(&self, row: usize) -> Vec<f32> {
        let v = self.vf.as_ref().unwrap();
        let n = self.vocab_a;
        // SAFETY: GPU idle between passes
        let l = unsafe { v.logits.as_slice::<u16>() };
        l[row * n..(row + 1) * n].iter().map(|&h| crate::npy::f16_to_f32(h)).collect()
    }

    /// Keeps the first `keeps[g]` tokens (1..=n) of sequence `slots[g]`'s rows of the pending merged pass (every
    /// sequence of the pass must be committed, in one call or several).
    pub fn multi_commit(&mut self, slots: &[usize], keeps: &[usize]) -> Result<()> {
        let mut copies: Vec<(Arg, Arg, usize)> = Vec::new();
        let mut upd = Vec::new();
        let has_ple = self.layers.iter().any(|l| l.ple.is_some());
        let v = self.vf.as_ref().unwrap();
        // a pass with draft rows: every sequence's conv / PLE state goes to parity 0 (the committed state copied to
        // buffer 0), so the sequences' parities do not diverge with their accepted counts (the recorded lists are
        // keyed by every group's parity: diverging parities multiply the lists to record)
        let norm =
            slots.iter().any(|&q| v.mpend.get(q).and_then(|p| p.as_ref()).is_some_and(|p| p.spec.ids.len() >= 2));
        for (&q, &keep) in slots.iter().zip(keeps) {
            let p =
                v.mpend.get(q).and_then(|p| p.as_ref()).ok_or_else(|| Error("commit without merged pass".into()))?;
            let s = p.spec.ids.len();
            if keep == 0 || keep > s {
                return Err(Error(format!("commit: keep {keep} out of 1..={s}")));
            }
            let (off, ctx, _) = p.spec.commit(keep, self.cfg.ngram - 1, 4, 0);
            let par = p.par0 ^ (keep & 1);
            // target parity of the committed conv / PLE state; keep == 1: the state row 0 wrote (buffer par), copied
            // to buffer 0 when normalizing
            let tpar = if norm { 0 } else { par };
            let sv = self.seq_view(q)?;
            for (li, ls) in sv.state.iter().enumerate() {
                if let (Some(st), Some(conv), Some((sscr, cscr))) = (&ls.st, &ls.conv, &v.st_scr[li]) {
                    if keep < s {
                        copies.push((at(sscr, (p.sb + keep - 1) * st.len()), Arg::from(st), st.len()));
                    }
                    let n = conv[0].len();
                    if keep >= 2 {
                        copies.push((at(cscr, (p.sb + keep - 2) * n), Arg::from(&conv[tpar]), n));
                    } else if par != tpar {
                        copies.push((Arg::from(&conv[par]), Arg::from(&conv[tpar]), n));
                    }
                }
            }
            if has_ple {
                let n = 9 * HC * 2;
                if keep >= 2 {
                    copies.push((at(&v.ple_scr, (p.r0 + keep - 2) * n), Arg::from(&sv.ple[tpar]), n));
                } else if par != tpar {
                    copies.push((Arg::from(&sv.ple[par]), Arg::from(&sv.ple[tpar]), n));
                }
            }
            upd.push((q, off, tpar, ctx));
        }
        if !copies.is_empty() {
            let p = self.gpu.copy_submit(&copies)?;
            self.settle()?;
            *self.pending_copy.borrow_mut() = Some(p);
        }
        for (q, off, par, ctx) in upd {
            self.vf.as_mut().unwrap().mpend[q] = None;
            if q == self.slot {
                self.pos = off;
                self.par = par;
                self.ngram.ctx = ctx;
            } else {
                let p = self.parked[q].as_mut().unwrap();
                p.pos = off;
                p.par = par;
                p.ctx = ctx;
            }
        }
        Ok(())
    }

    /// kMQmv instances for every INT8 / 4-bit linear of the pass at the current rows per simdgroup (once).
    fn build_mqmv(&mut self) -> Result<()> {
        if self.vf.as_ref().unwrap().mq_built {
            return Ok(());
        }
        let mut ls: Vec<(QLin, usize)> = Vec::new();
        for l in &self.layers {
            match &l.mixer {
                Mixer::Lin(w) => ls.push((w.qkvz, 0)),
                Mixer::Attn(w) => ls.push((w.q, 0)),
            }
            ls.push((l.moe.sgu, 0));
            ls.push((l.moe.sdown, 1));
        }
        ls.push((QLin { w: 0, s: 0, b: 0, n: self.vocab_a, k: H, bits: 4 }, 0));
        let mut insts = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for (l, xm) in ls {
            if !seen.insert((l.k, l.n, l.bits, xm)) {
                continue;
            }
            // 8-bit: half inputs (PF), up to MMAX rows per weight pass; 4-bit (lm_head): vector weight loads, <= SMAX
            let mmax = if l.bits == 8 { MMAX } else { SMAX };
            for m in 1..=mmax {
                let mut t = t_mqmv(l.k, l.n, l.bits, xm, 0, m);
                t.push(("RS", i(4)));
                t.push(("PF", b(l.bits == 8)));
                insts.push(ms::spec("kMQmv").instance(&t));
            }
        }
        // split-K multi-row kernels with the weights converted once (hyper-connection down, out_proj / o_proj), the
        // hyper-connection up and the fp16 multi-row GEMVs with unrolled loops
        if let Some(h) = self.layers.first().map(|l| &l.attn_hc) {
            for m in 1..=MMAX {
                insts.push(ms::spec("kMQmvSplitHn").instance(&t_vsplit(h.down.k, h.down.n, m)));
                insts.push(ms::spec("kMHyperUpW").instance(&t_mhup(true, m)));
                insts.push(ms::spec("kMHyperUpW").instance(&t_mhup(false, m)));
            }
        }
        let mut hl: Vec<HLin> = Vec::new();
        for l in &self.layers {
            if let Some(p) = &l.ple {
                hl.extend([p.key, p.val]);
            }
            match &l.mixer {
                Mixer::Lin(w) => hl.push(w.ba),
                Mixer::Attn(w) => hl.extend([w.kv, w.iqk]),
            }
        }
        let mut seen_h = std::collections::HashSet::new();
        for l in hl {
            if seen_h.insert((l.n, l.k)) {
                for m in 1..=MMAX {
                    if let Some(t) = t_vgemv(l.n, l.k, m) {
                        insts.push(ms::spec("kMGemvM").instance(&t));
                    }
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        for l in &self.layers {
            let o = match &l.mixer {
                Mixer::Lin(w) => w.out,
                Mixer::Attn(w) => w.o,
            };
            if seen.insert((o.k, o.n)) {
                for m in 1..=MMAX {
                    insts.push(ms::spec("kMQmvInjS").instance(&t_vinj(&o, VISPLIT, m)));
                }
            }
        }
        // lm_head stage 2 over the candidates of up to MMAX rows
        let mpr = self.vf.as_ref().unwrap().mpr;
        for s in SMAX + 1..=MMAX {
            insts.push(ms::spec("kQ8Rows").instance(&[
                ("K", i(H as i64)),
                ("M", i((s * mpr) as i64)),
                ("MPR", i(mpr as i64)),
                ("OutT", t(Dtype::F16)),
            ]));
        }
        let v = self.vf.as_mut().unwrap();
        v.k.extend(&self.gpu, &insts)?;
        v.mq_built = true;
        Ok(())
    }

    /// GPU time of the last merged pass (seconds).
    pub fn multi_gpu_s(&self) -> f64 {
        self.vf.as_ref().map_or(0.0, |v| v.mgpu_s)
    }

    /// Host time of the last merged pass before its command buffer (inputs, parameters, list lookup / recording).
    pub fn multi_host_s(&self) -> f64 {
        self.vf.as_ref().map_or(0.0, |v| v.mhost_s)
    }

    /// Part of [`Engine::multi_host_s`] spent on the embedding and n-gram rows.
    pub fn multi_host_in_s(&self) -> f64 {
        self.vf.as_ref().map_or(0.0, |v| v.mhost_in_s)
    }
}
