// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Batched decode: one pass decodes the next token of up to [`BM`] independent sequences, one row each, every row at
//! its own position (continuous batching; the scheduler is the caller's).
//!
//! Every sequence lives in a slot of its own ([`Engine::batch_init`]): DeltaNet state, conv and PLE states (two each,
//! alternating per token), the KV cache of the attention layers (K, V, group keys) for `slot_cap` positions and the
//! ring of raw indexer keys (kv::IK_RING rows), the n-gram context, and the response state of the penalties (presence
//! bitmap, script-switch text state, banned tokens and the repetition guard: the engine's own fields, swapped in for
//! the host-side updates, so the rules stay those of run/mod.rs / ops/head.rs). A pass reads everything per row
//! from device memory: the row parameters (position, keys, group), the state table (per layer [DeltaNet state, same,
//! conv in, conv out], per attention layer [kc, vc, ik, kg] of the row's slot, PLE [in, out]) and the row's penalty
//! words. One CUDA graph per row count is captured once and replayed whatever the slots and positions of the rows (the
//! attention kernels take every row in one launch and pick the QSA selection per row from its parameters).
//!
//! Per row the arithmetic is the single-stream decode step's: the dense projections run the R-row GEMV variants
//! (weights read once for up to 16 rows; each row's sums in the one-row order), the routed experts one block per
//! (row, expert) pair, attention / indexer / DeltaNet per row. So a sequence decoded in a batch gives the tokens of
//! the single-stream path (the same kernels, the same summation order). Passes of MICRINF_BATCH_GEMM_MIN rows or more
//! (default [`GEMM_MIN`] = 5: up to 4 rows stay bit-identical to single-stream decoding) run the dense projections as cuBLAS GEMMs on the prefill's fp16 weight copies instead (faster, the
//! prefill's arithmetic: tokens may drift from the single-stream ones; docs/cuda.md).
//!
//! Prompts: [`Engine::seq_prefill`] runs the chunked prefill in the engine's own (single-stream) state, copied from
//! and back to the slot (the KV rows the prefill added): prompts can be prefilled in pieces between batched passes. The
//! single-stream state is scratch afterwards (call [`Engine::reset`] before using [`Engine::step`] again). MTP stays off
//! in batched decoding.
use super::*;

mod prefill_many;

/// Rows from which a batched or merged pass runs the dense projections as GEMMs (decision D5, as the Mac: up to 4
/// rows are bit-identical to single-stream decode steps; from 5 rows the throughput of the GEMMs).
pub const GEMM_MIN: usize = 5;

/// [`GEMM_MIN`], or MICRINF_BATCH_GEMM_MIN (0: never).
pub(crate) fn gemm_min() -> usize {
    match std::env::var("MICRINF_BATCH_GEMM_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(m) => m,
        None => GEMM_MIN,
    }
}

/// Index of a sequence slot.
pub type SeqId = usize;

/// Device state of one sequence slot.
struct SlotBufs {
    /// per layer: DeltaNet state (linear layers), conv states (by parity), KV [kc, vc, ik, kg] (attention layers)
    st: Vec<Option<DevBuf>>,
    conv: Vec<Option<[DevBuf; 2]>>,
    kv: Vec<Option<[DevBuf; 4]>>,
    ple: [DevBuf; 2],
}

/// Response state of a sequence: the engine's penalty fields (swapped in for the host-side updates).
pub(crate) struct Resp {
    pen_h: Vec<u32>,
    pen_on: bool,
    pen_dirty: bool,
    scr_h: [u32; SCR_HEAD],
    scr_dirty: bool,
    script: Option<script::Script>,
    foreign: bool,
    guard: head::Guard,
}

impl Resp {
    pub(crate) fn new(words: usize) -> Resp {
        let mut pen_h = vec![0u32; PEN_HEAD + words];
        pen_h[1..PEN_HEAD].fill(u32::MAX);
        let mut guard = head::Guard::new(words);
        guard.set_dirty(true);
        Resp {
            pen_h,
            pen_on: false,
            pen_dirty: true,
            scr_h: [0; SCR_HEAD],
            scr_dirty: true,
            script: None,
            foreign: false,
            guard,
        }
    }
}

struct Seq {
    pos: usize,
    /// conv / PLE state parity (the current one)
    par: usize,
    /// n-gram context
    ctx: Vec<i64>,
    /// None only while swapped into the engine
    resp: Option<Resp>,
    /// unique id (which sequence's words a row holds)
    gen: u64,
}

pub(crate) struct Batch {
    pub(crate) slot_cap: usize,
    bufs: Vec<SlotBufs>,
    seqs: Vec<Option<Seq>>,
    /// rows' penalty words: BM rows of `rw` words [pen | scr | gd], and their pinned staging copy
    words: DevBuf,
    pub(crate) words_h: HostBuf,
    pub(crate) rw: usize,
    /// words of the vocabulary-A bitmaps, and the entries of vocabulary A
    vw: usize,
    vocab_a: usize,
    owner: [u64; BM],
    gen: u64,
    /// attention scratch per row: indexer query, scores (slot_cap / 4), selected tokens, split partials
    pub(crate) iq: DevBuf,
    pub(crate) sc: DevBuf,
    pub(crate) toks: DevBuf,
    pub(crate) part: DevBuf,
    /// passes of at least this many rows run the dense projections as cuBLAS GEMMs on the fp16 copies
    /// (MICRINF_BATCH_GEMM_MIN; default [`GEMM_MIN`]; 0 = never); their scratch rows
    pub(crate) gemm_from: usize,
    pub(crate) gt: DevBuf,
    pub(crate) gup: DevBuf,
    pub(crate) gy: DevBuf,
    /// merged passes with drafts (run/merged.rs): the pending pass of each sequence, its rows (first, count) in the
    /// last pass, the GEMM threshold of such passes
    pub(crate) mpend: Vec<Option<merged::MPend>>,
    pub(crate) mlast: Vec<Option<(usize, usize)>>,
    pub(crate) gemm_multi: usize,
}

impl Batch {
    /// Sequence slots of their own (batch_init); none: the scratch of merged passes over the engine's sequences.
    pub(crate) fn has_slots(&self) -> bool {
        !self.bufs.is_empty()
    }
    pub(crate) fn scr_off(&self) -> usize {
        PEN_HEAD + self.vw
    }
    pub(crate) fn gd_off(&self) -> usize {
        PEN_HEAD + self.vw + scr_row_words(self.vocab_a)
    }
    /// (pen, scr, gd, row stride in words) of the rows' penalty words (kernels pen_topk / pen_argmax)
    pub(crate) fn words_at(&self) -> (u64, u64, u64, usize) {
        (self.words.ptr, self.words.at(self.scr_off() * 4), self.words.at(self.gd_off() * 4), self.rw)
    }
    fn seq(&self, s: SeqId) -> Result<&Seq> {
        self.seqs.get(s).and_then(|q| q.as_ref()).ok_or_else(|| Error(format!("no sequence {s}")))
    }
    fn seq_mut(&mut self, s: SeqId) -> Result<&mut Seq> {
        self.seqs.get_mut(s).and_then(|q| q.as_mut()).ok_or_else(|| Error(format!("no sequence {s}")))
    }
}

/// Device bytes of `slots` sequence slots of `slot_cap` positions (KV, DeltaNet / conv / PLE states).
pub fn slot_bytes(cfg: &Config, kv: KvCache, slot_cap: usize) -> usize {
    let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
    let lin = cfg.linear.iter().filter(|&&l| l).count();
    let attn = cfg.layers - lin;
    lin * (cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4 + 2 * (cfg.conv_k - 1) * cd * 2)
        + attn
            * (2 * 2 * slot_cap * kv.row_bytes() + crate::context::pages::IK_RING * ID * 2 + slot_cap / RATIO * ID * 2)
        + 2 * 9 * HC * 2
}

impl Engine {
    /// Allocates `slots` sequence slots of `slot_cap` positions each (rounded up to a multiple of 4, at most the
    /// engine's capacity) for batched decoding; replaces earlier slots (their sequences are dropped).
    pub fn batch_init(&mut self, slots: usize, slot_cap: usize) -> Result<()> {
        if self.off.is_some() {
            return Err(Error(
                "batched decoding needs the Resident strategy (the Offload strategy is single-stream)".into(),
            ));
        }
        if self.kv_seqs() > 1 {
            return Err(Error("batched decoding and the paged KV pool of several sequences exclude each other".into()));
        }
        let slot_cap = slot_cap.div_ceil(RATIO) * RATIO;
        if slots == 0 || slot_cap == 0 || slot_cap > self.capacity {
            return Err(Error(format!(
                "batch: {slots} slots of {slot_cap} positions (1.. slots, 4..={} positions)",
                self.capacity
            )));
        }
        self.batch = None;
        self.graphs.retain(|v, _| !v.batch);
        let need = slots * slot_bytes(&self.cfg, self.kv, slot_cap);
        let (mut free, _) = self.cuda.mem_info()?;
        if self.cuda.integrated {
            // unified memory: the CUDA free figure leaves out the page cache (e.g. the n-gram and expert files just
            // read), which the kernel gives back; MemAvailable less the OS headroom counts it
            free =
                free.max(
                    crate::device::hw::effective_available().saturating_sub(crate::device::hw::os_headroom()) as usize
                );
        }
        if need + (1 << 30) > free {
            return Err(Error(format!(
                "batch: {slots} slots of {slot_cap} positions need {:.2} GB, {:.2} GB free (1 GB kept)",
                need as f64 / 1e9,
                free as f64 / 1e9
            )));
        }
        let cfg = &self.cfg;
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
        let row = self.kv.row_bytes();
        let mut bufs = Vec::with_capacity(slots);
        for _ in 0..slots {
            let mut b = SlotBufs {
                st: Vec::new(),
                conv: Vec::new(),
                kv: Vec::new(),
                ple: [DevBuf::zeroed(9 * HC * 2)?, DevBuf::zeroed(9 * HC * 2)?],
            };
            for li in 0..cfg.layers {
                if cfg.linear[li] {
                    b.st.push(Some(DevBuf::zeroed(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4)?));
                    b.conv.push(Some([
                        DevBuf::zeroed((cfg.conv_k - 1) * cd * 2)?,
                        DevBuf::zeroed((cfg.conv_k - 1) * cd * 2)?,
                    ]));
                    b.kv.push(None);
                } else {
                    b.st.push(None);
                    b.conv.push(None);
                    b.kv.push(Some([
                        DevBuf::zeroed(2 * slot_cap * row)?,
                        DevBuf::zeroed(2 * slot_cap * row)?,
                        DevBuf::zeroed(crate::context::pages::IK_RING * ID * 2)?,
                        DevBuf::zeroed(slot_cap / RATIO * ID * 2)?,
                    ]));
                }
            }
            bufs.push(b);
        }
        // penalty words of the BM rows: everything off, the Latin-initial bitmap of the script-switch penalty (static);
        // the token groups of the foreign-script penalty are one table (act.scr) the kernels get by pointer
        let vw = self.vocab_a.div_ceil(32);
        let sw = scr_row_words(self.vocab_a);
        let rw = PEN_HEAD + vw + sw + head::GD_HEAD + vw;
        let words_h = HostBuf::new(BM * rw * 4)?;
        let scr: Vec<u32> = self.act.scr.to_vec()?;
        let gd0 = head::Guard::new(vw).words();
        for r in 0..BM {
            let w = words_h.slice::<u32>(r * rw * 4, rw);
            w.fill(0);
            w[1..PEN_HEAD].fill(u32::MAX);
            let so = PEN_HEAD + vw;
            // the static part of act.scr: the Latin-initial bitmap
            w[so + SCR_HEAD..so + sw].copy_from_slice(&scr[SCR_HEAD..sw]);
            w[so + sw..].copy_from_slice(&gd0);
        }
        let words = DevBuf::new(BM * rw * 4)?;
        self.cuda.stream.h2d(words.ptr, words_h.ptr, BM * rw * 4)?;
        self.cuda.stream.sync()?;
        eprintln!("batch: {slots} sequence slots of {slot_cap} positions ({:.2} GB)", need as f64 / 1e9);
        self.batch = Some(Batch {
            slot_cap,
            bufs,
            seqs: (0..slots).map(|_| None).collect(),
            words,
            words_h,
            rw,
            vw,
            vocab_a: self.vocab_a,
            owner: [0; BM],
            gen: 0,
            iq: DevBuf::zeroed(BM * IQ_DIM * 2)?,
            sc: DevBuf::zeroed(BM * slot_cap / RATIO * 4)?,
            toks: DevBuf::zeroed(BM * B_TOKS * 4)?,
            part: DevBuf::zeroed(BM * NH * SDPA_SPLITS * (2 + HD) * 4)?,
            gemm_from: gemm_min(),
            gt: DevBuf::zeroed(BM * 512 * 2)?,
            gup: DevBuf::zeroed(BM * HC * 2)?,
            gy: DevBuf::zeroed(BM * H * 2)?,
            mpend: Vec::new(),
            mlast: Vec::new(),
            gemm_multi: merged::gemm_multi_from_env(),
        });
        Ok(())
    }

    /// The scratch of merged passes over the engine's sequences (context/seq.rs `multi_step`): a batch without slots
    /// whose rows address caches of the engine's capacity. Kept until a resize or `batch_init`.
    pub(crate) fn merged_scratch(&mut self) -> Result<()> {
        if self.batch.as_ref().is_some_and(|b| b.slot_cap == self.capacity && b.bufs.is_empty()) {
            return Ok(());
        }
        if self.batch.as_ref().is_some_and(|b| !b.bufs.is_empty()) {
            return Err(Error("merged passes and batch slots are exclusive".into()));
        }
        let cap = self.capacity;
        let vw = self.vocab_a.div_ceil(32);
        let sw = scr_row_words(self.vocab_a);
        let rw = PEN_HEAD + vw + sw + head::GD_HEAD + vw;
        let words_h = HostBuf::new(BM * rw * 4)?;
        let scr: Vec<u32> = self.act.scr.to_vec()?;
        let gd0 = head::Guard::new(vw).words();
        for r in 0..BM {
            let w = words_h.slice::<u32>(r * rw * 4, rw);
            w.fill(0);
            w[1..PEN_HEAD].fill(u32::MAX);
            let so = PEN_HEAD + vw;
            // the static part of act.scr: the Latin-initial bitmap
            w[so + SCR_HEAD..so + sw].copy_from_slice(&scr[SCR_HEAD..sw]);
            w[so + sw..].copy_from_slice(&gd0);
        }
        let words = DevBuf::new(BM * rw * 4)?;
        self.cuda.stream.h2d(words.ptr, words_h.ptr, BM * rw * 4)?;
        self.cuda.stream.sync()?;
        self.batch = Some(Batch {
            slot_cap: cap,
            bufs: Vec::new(),
            seqs: Vec::new(),
            words,
            words_h,
            rw,
            vw,
            vocab_a: self.vocab_a,
            owner: [0; BM],
            gen: 0,
            iq: DevBuf::zeroed(BM * IQ_DIM * 2)?,
            sc: DevBuf::zeroed(BM * cap / RATIO * 4)?,
            toks: DevBuf::zeroed(BM * B_TOKS * 4)?,
            part: DevBuf::zeroed(BM * NH * SDPA_SPLITS * (2 + HD) * 4)?,
            gemm_from: gemm_min(),
            gt: DevBuf::zeroed(BM * 512 * 2)?,
            gup: DevBuf::zeroed(BM * HC * 2)?,
            gy: DevBuf::zeroed(BM * H * 2)?,
            mpend: Vec::new(),
            mlast: Vec::new(),
            gemm_multi: merged::gemm_multi_from_env(),
        });
        Ok(())
    }

    /// Drops the merged-pass scratch (its rows address caches of the old capacity).
    pub(crate) fn merged_scratch_drop(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.bufs.is_empty()) {
            self.batch = None;
        }
    }

    /// The penalty words of row `r` of the next merged pass: the selected sequence's (the engine's own penalty
    /// fields; their dirty flags stay for the single-stream buffers).
    pub(crate) fn words_from_selected(&mut self, r: usize) {
        let b = self.batch.as_mut().unwrap();
        let (rw, so, go) = (b.rw, b.scr_off(), b.gd_off());
        let w = b.words_h.slice::<u32>(r * rw * 4, rw);
        w[..PEN_HEAD + b.vw].copy_from_slice(&self.pen_h);
        w[so..so + SCR_HEAD].copy_from_slice(&self.scr_h);
        let (head, map, _, _) = self.guard.parts();
        w[go..go + head.len()].copy_from_slice(head);
        w[go + head::GD_HEAD..go + head::GD_HEAD + map.len()].copy_from_slice(map);
        b.owner[r] = 0;
    }

    /// Uploads the penalty words of the first `n` rows (merged passes).
    pub(crate) fn words_upload(&mut self, n: usize) -> Result<()> {
        let b = self.batch.as_ref().unwrap();
        self.cuda.stream.h2d(b.words.ptr, b.words_h.ptr, n * b.rw * 4)
    }

    /// Sequence slots (0 before [`Engine::batch_init`]) and the positions of each.
    pub fn batch_slots(&self) -> (usize, usize) {
        self.batch.as_ref().map(|b| (b.seqs.len(), b.slot_cap)).unwrap_or((0, 0))
    }

    /// A new, empty sequence in a free slot (no response state: every penalty off until set).
    pub fn seq_new(&mut self) -> Result<SeqId> {
        let vw = self.vocab_a.div_ceil(32);
        let b = self.batch.as_mut().ok_or_else(|| Error("batch not initialized (batch_init)".into()))?;
        let s = b
            .seqs
            .iter()
            .position(|q| q.is_none())
            .ok_or_else(|| Error(format!("all {} sequence slots in use", b.seqs.len())))?;
        let sb = &b.bufs[s];
        for x in sb.st.iter().flatten() {
            self.cuda.stream.memset(x.ptr, 0, x.len)?;
        }
        for c in sb.conv.iter().flatten() {
            self.cuda.stream.memset(c[0].ptr, 0, c[0].len)?;
        }
        self.cuda.stream.memset(sb.ple[0].ptr, 0, sb.ple[0].len)?;
        b.gen += 1;
        b.seqs[s] = Some(Seq { pos: 0, par: 0, ctx: Vec::new(), resp: Some(Resp::new(vw)), gen: b.gen });
        Ok(s)
    }

    /// Frees the slot of sequence `s`.
    pub fn seq_remove(&mut self, s: SeqId) {
        if let Some(b) = self.batch.as_mut() {
            if let Some(q) = b.seqs.get_mut(s).and_then(|q| q.take()) {
                for o in b.owner.iter_mut().filter(|o| **o == q.gen) {
                    *o = 0;
                }
            }
        }
    }

    /// Tokens in the context of sequence `s`.
    pub fn seq_pos(&self, s: SeqId) -> Result<usize> {
        Ok(self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?.seq(s)?.pos)
    }

    /// Live sequences.
    pub fn seq_ids(&self) -> Vec<SeqId> {
        self.batch
            .as_ref()
            .map(|b| b.seqs.iter().enumerate().filter(|q| q.1.is_some()).map(|q| q.0).collect())
            .unwrap_or_default()
    }

    pub(crate) fn swap_resp(&mut self, r: &mut Resp) {
        std::mem::swap(&mut self.pen_h, &mut r.pen_h);
        std::mem::swap(&mut self.pen_on, &mut r.pen_on);
        std::mem::swap(&mut self.pen_dirty, &mut r.pen_dirty);
        std::mem::swap(&mut self.scr_h, &mut r.scr_h);
        std::mem::swap(&mut self.scr_dirty, &mut r.scr_dirty);
        std::mem::swap(&mut self.script, &mut r.script);
        std::mem::swap(&mut self.foreign, &mut r.foreign);
        std::mem::swap(&mut self.guard, &mut r.guard);
    }

    /// Runs `f` with the response state of sequence `s` in the engine's penalty fields (`penalty_reset`,
    /// `penalty_add`, `ban_set`, `repeat_reset`, `looped`, ... act on that sequence).
    pub fn with_seq<T>(&mut self, s: SeqId, f: impl FnOnce(&mut Engine) -> T) -> Result<T> {
        let b = self.batch.as_mut().ok_or_else(|| Error("batch not initialized".into()))?;
        let mut r = b.seq_mut(s)?.resp.take().ok_or_else(|| Error("sequence state in use".into()))?;
        self.swap_resp(&mut r);
        let out = f(self);
        self.swap_resp(&mut r);
        self.batch.as_mut().unwrap().seq_mut(s).unwrap().resp = Some(r);
        Ok(out)
    }
    /// [`Engine::penalty_reset`] of sequence `s` (a new response: presence penalty `p`, script-switch penalty `b`).
    pub fn seq_penalty_reset(&mut self, s: SeqId, p: f32, b: f32) -> Result<()> {
        self.with_seq(s, |e| e.penalty_reset(p, b))
    }
    /// [`Engine::penalty_add`] of sequence `s` (`token` was generated / sampled).
    pub fn seq_penalty_add(&mut self, s: SeqId, token: u32) -> Result<()> {
        self.with_seq(s, |e| e.penalty_add(token))
    }
    /// [`Engine::ban_set`] of sequence `s`.
    pub fn seq_ban_set(&mut self, s: SeqId, ids: &[u32], once: Option<u32>) -> Result<()> {
        self.with_seq(s, |e| e.ban_set(ids, once))
    }
    /// [`Engine::repeat_reset`] of sequence `s`.
    pub fn seq_repeat_reset(&mut self, s: SeqId, r: repeat::Repeat) -> Result<()> {
        self.with_seq(s, |e| e.repeat_reset(r))
    }
    /// [`Engine::looped`] of sequence `s` (the loop stop).
    pub fn seq_looped(&mut self, s: SeqId) -> Result<Option<String>> {
        self.with_seq(s, |e| e.looped())
    }

    /// Copies the KV rows [a, b) of the attention layers from the single-stream state to slot `s` (`to_slot`) or back.
    fn kv_copy(&self, s: SeqId, a: usize, b: usize, to_slot: bool) -> Result<()> {
        if b <= a {
            return Ok(());
        }
        let bt = self.batch.as_ref().unwrap();
        let sb = &bt.bufs[s];
        let (cap, scap, row) = (self.capacity, bt.slot_cap, self.kv.row_bytes());
        let st = &self.cuda.stream;
        let cp = |main: u64, slot: u64, n: usize| if to_slot { st.d2d(slot, main, n) } else { st.d2d(main, slot, n) };
        for (li, ls) in self.state.iter().enumerate() {
            let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&ls.kc, &ls.vc, &ls.ik, &ls.kg) else { continue };
            let k = sb.kv[li].as_ref().unwrap();
            for h in 0..2 {
                cp(kc.at((h * cap + a) * row), k[0].at((h * scap + a) * row), (b - a) * row)?;
                cp(vc.at((h * cap + a) * row), k[1].at((h * scap + a) * row), (b - a) * row)?;
            }
            // raw indexer keys: the ring rows of positions [a, b) (the last IK_RING of them)
            let ring = crate::context::pages::IK_RING;
            let mut t = a.max(b.saturating_sub(ring));
            while t < b {
                let r = t % ring;
                let n = (ring - r).min(b - t);
                cp(ik.at(r * ID * 2), k[2].at(r * ID * 2), n * ID * 2)?;
                t += n;
            }
            let (g0, g1) = (a / RATIO, b / RATIO);
            if g1 > g0 {
                cp(kg.at(g0 * ID * 2), k[3].at(g0 * ID * 2), (g1 - g0) * ID * 2)?;
            }
        }
        Ok(())
    }

    /// Prompt prefill of sequence `s`: `ids` follow its context (the whole prompt, or the next piece of it). Runs the
    /// chunked prefill in the single-stream state (copied from the slot, and the rows it added copied back). Returns
    /// the step of the last id (greedy token; the logits / candidates of [`Engine::logits`] / [`Engine::candidates`]
    /// are the sequence's next-token distribution, its penalties applied) and how many ids were consumed (fewer when
    /// cancelled). Leaves the single-stream state as scratch ([`Engine::reset`] before [`Engine::step`]).
    pub fn seq_prefill(
        &mut self,
        s: SeqId,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        let bt = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
        let q = bt.seq(s)?;
        let (pos, par, gen) = (q.pos, q.par, q.gen);
        if pos + ids.len() > bt.slot_cap {
            return Err(Error(format!("context full: {pos} + {} > {} (sequence slot)", ids.len(), bt.slot_cap)));
        }
        // single-stream state <- slot
        {
            let sb = &bt.bufs[s];
            let st = &self.cuda.stream;
            for (li, ls) in self.state.iter().enumerate() {
                if let (Some(d), Some(c)) = (&ls.st, &ls.conv) {
                    let (sd, sc) = (sb.st[li].as_ref().unwrap(), sb.conv[li].as_ref().unwrap());
                    st.d2d(d[0].ptr, sd.ptr, sd.len)?;
                    st.d2d(c[0].ptr, sc[par].ptr, sc[par].len)?;
                }
            }
            st.d2d(self.act.ple[0].ptr, sb.ple[par].ptr, sb.ple[par].len)?;
        }
        self.kv_copy(s, 0, pos, false)?;
        self.scur = 0;
        self.ccur = 0;
        self.spec = None;
        self.pos = pos;
        let ctx = std::mem::take(&mut self.batch.as_mut().unwrap().seq_mut(s)?.ctx);
        self.ngram.ctx = ctx;
        let mtp = self.mtp.take();
        let mut r = self
            .batch
            .as_mut()
            .unwrap()
            .seq_mut(s)?
            .resp
            .take()
            .ok_or_else(|| Error("sequence state in use".into()))?;
        self.swap_resp(&mut r);
        // the sequence's words into the single-stream penalty buffers
        self.pen_dirty = true;
        self.scr_dirty = true;
        self.guard.set_dirty(true);
        let res = self.prefill_chunked(ids, progress, cancelled);
        self.swap_resp(&mut r);
        self.pen_dirty = true;
        self.scr_dirty = true;
        self.guard.set_dirty(true);
        self.mtp = mtp;
        // slot <- the states and the KV rows added
        let new_pos = self.pos;
        let copy = (|| -> Result<()> {
            let bt = self.batch.as_ref().unwrap();
            let sb = &bt.bufs[s];
            let st = &self.cuda.stream;
            for (li, ls) in self.state.iter().enumerate() {
                if let (Some(d), Some(c)) = (&ls.st, &ls.conv) {
                    let (sd, sc) = (sb.st[li].as_ref().unwrap(), sb.conv[li].as_ref().unwrap());
                    st.d2d(sd.ptr, d[self.scur].ptr, sd.len)?;
                    st.d2d(sc[0].ptr, c[self.ccur].ptr, sc[0].len)?;
                }
            }
            st.d2d(sb.ple[0].ptr, self.act.ple[self.ccur].ptr, sb.ple[0].len)?;
            self.kv_copy(s, pos, new_pos, true)?;
            st.sync()
        })();
        let ctx = std::mem::take(&mut self.ngram.ctx);
        let b = self.batch.as_mut().unwrap();
        for o in b.owner.iter_mut().filter(|o| **o == gen) {
            *o = 0;
        }
        let q = b.seq_mut(s)?;
        q.resp = Some(r);
        q.ctx = ctx;
        q.pos = new_pos;
        q.par = 0;
        self.pos = 0;
        self.scur = 0;
        self.ccur = 0;
        copy?;
        res
    }

    /// Host inputs of a batched pass: row r consumes `rows[r].1` in sequence `rows[r].0` at its position.
    fn batch_prep(&mut self, rows: &[(SeqId, u32)]) -> Result<Variant> {
        let n = rows.len();
        if n == 0 || n > BM {
            return Err(Error(format!("batched pass of {n} rows (1..={BM})")));
        }
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let nl = self.layers.len();
        for (r, &(s, token)) in rows.iter().enumerate() {
            if rows[..r].iter().any(|x| x.0 == s) {
                return Err(Error(format!("sequence {s} twice in one pass")));
            }
            if token as usize >= self.cfg.vocab {
                return Err(Error(format!("token {token} out of range")));
            }
            let b = self.batch.as_mut().ok_or_else(|| Error("batch not initialized".into()))?;
            let cap = b.slot_cap;
            let q = b.seq_mut(s)?;
            let (p, par) = (q.pos, q.par);
            if p + 1 > cap {
                return Err(Error(format!("context full ({cap} tokens, sequence slot)")));
            }
            let mut ctx = std::mem::take(&mut q.ctx);
            let row = self.inp_h.slice::<u16>(INP_EMB_ROW + r * H * 2, H);
            read_embedding(&self.st, token as usize, row)?;
            if ple {
                std::mem::swap(&mut self.ngram.ctx, &mut ctx);
                let e = self.ngram.embed(token as i64);
                std::mem::swap(&mut self.ngram.ctx, &mut ctx);
                let e = e?;
                let dst = self.inp_h.slice::<u16>(INP_EMB + r * H * 2, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(v);
                }
            }
            self.batch.as_mut().unwrap().seq_mut(s)?.ctx = ctx;
            let t_ = p + 1;
            let ng = t_ / RATIO;
            let n_attn = if ng > KG { KG * RATIO + (t_ - ng * RATIO) } else { t_ };
            let g = if t_ % RATIO == 0 { (t_ / RATIO) as i32 - 1 } else { -1 };
            let prm: [i32; 8] = [p as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0];
            self.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&prm);
            // state table: DeltaNet state in place, conv / PLE par -> 1 - par, the slot's caches
            let sb = &self.batch.as_ref().unwrap().bufs[s];
            let tab = self.inp_h.slice::<u64>(INP_TAB + r * TAB_ROW, TAB_ENTRIES * 4);
            tab.fill(0);
            for li in 0..nl {
                let e = &mut tab[li * 4..li * 4 + 4];
                if let (Some(d), Some(c)) = (&sb.st[li], &sb.conv[li]) {
                    e.copy_from_slice(&[d.ptr, d.ptr, c[par].ptr, c[1 - par].ptr]);
                } else if let Some(k) = &sb.kv[li] {
                    e.copy_from_slice(&[k[0].ptr, k[1].ptr, k[2].ptr, k[3].ptr]);
                }
            }
            tab[nl * 4] = sb.ple[par].ptr;
            tab[nl * 4 + 1] = sb.ple[1 - par].ptr;
        }
        Ok(Variant { rows: n, sparse_from: n, group: true, batch: true, smask: 0 })
    }

    /// Uploads the inputs of a batched pass and the penalty words of rows whose sequence or words changed.
    fn batch_upload(&mut self, rows: &[(SeqId, u32)]) -> Result<()> {
        let n = rows.len();
        let s = &self.cuda.stream;
        s.h2d(self.act.inp.ptr, self.inp_h.ptr, INP_EMB_ROW + n * H * 2)?;
        if self.layers.iter().any(|l| l.ple.is_some()) {
            // SAFETY: INP_EMB and INP_TAB are offsets of regions inside inp_h (INP_BYTES)
            s.h2d(self.act.inp.at(INP_EMB), unsafe { self.inp_h.ptr.add(INP_EMB) }, n * H * 2)?;
        }
        s.h2d(self.act.inp.at(INP_TAB), unsafe { self.inp_h.ptr.add(INP_TAB) }, n * TAB_ROW)?;
        let sids: Vec<SeqId> = rows.iter().map(|r| r.0).collect();
        self.upload_words(&sids)
    }

    /// Uploads the penalty words of row r = sequence `sids[r]` where its sequence or its words changed.
    fn upload_words(&mut self, sids: &[SeqId]) -> Result<()> {
        let s = &self.cuda.stream;
        let b = self.batch.as_mut().unwrap();
        let (rw, so, go) = (b.rw, b.scr_off(), b.gd_off());
        let mut lo = BM;
        let mut hi = 0;
        for (r, &sid) in sids.iter().enumerate() {
            let q = b.seqs[sid].as_mut().unwrap();
            let resp = q.resp.as_mut().ok_or_else(|| Error("sequence state in use".into()))?;
            let full = b.owner[r] != q.gen;
            let w = b.words_h.slice::<u32>(r * rw * 4, rw);
            let mut changed = full;
            if full || resp.pen_dirty {
                w[..PEN_HEAD + b.vw].copy_from_slice(&resp.pen_h);
                changed = true;
            }
            if full || resp.scr_dirty {
                w[so..so + SCR_HEAD].copy_from_slice(&resp.scr_h);
                changed = true;
            }
            let (head, map, hd, md) = resp.guard.parts();
            if full || hd {
                w[go..go + head.len()].copy_from_slice(head);
                changed = true;
            }
            if full || md {
                w[go + head::GD_HEAD..go + head::GD_HEAD + map.len()].copy_from_slice(map);
                changed = true;
            }
            resp.pen_dirty = false;
            resp.scr_dirty = false;
            resp.guard.set_dirty(false);
            // the dirty flags are clear now: another row holding this sequence's words is stale
            for (x, o) in b.owner.iter_mut().enumerate() {
                if x != r && *o == q.gen {
                    *o = 0;
                }
            }
            b.owner[r] = q.gen;
            if changed {
                lo = lo.min(r);
                hi = hi.max(r + 1);
            }
        }
        if hi > lo {
            // SAFETY: lo < hi <= BM rows of rw words, the size of words_h
            s.h2d(b.words.at(lo * rw * 4), unsafe { b.words_h.ptr.add(lo * rw * 4) }, (hi - lo) * rw * 4)?;
        }
        Ok(())
    }

    /// One batched decode pass: row r consumes token `rows[r].1` in sequence `rows[r].0` (distinct sequences, at most
    /// [`BM`] rows) and returns that sequence's greedy next token (its penalties applied); [`Engine::candidates_row`] /
    /// [`Engine::logits_row`] (row r) give its distribution for sampling until the next pass. Each sequence advances
    /// by one position.
    pub fn seq_step(&mut self, rows: &[(SeqId, u32)]) -> Result<Vec<Step>> {
        let t0 = Instant::now();
        let v = self.batch_prep(rows)?;
        self.batch_upload(rows)?;
        let n = rows.len();
        self.ev.0.record(&self.cuda.stream)?;
        self.run_pass(v)?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * n)?;
        s.sync()?;
        let gpu_s = self.ev.0.elapsed_ms(&self.ev.1)? as f64 / 1e3;
        self.prof_collect()?;
        let b = self.batch.as_mut().unwrap();
        for &(sid, _) in rows {
            let q = b.seqs[sid].as_mut().unwrap();
            q.pos += 1;
            q.par = 1 - q.par;
        }
        let out = self.out_h.slice::<i32>(0, 2 * n);
        let wall_s = t0.elapsed().as_secs_f64();
        Ok((0..n).map(|r| Step { token: out[2 * r + 1] as u32, index: out[2 * r] as u32, gpu_s, wall_s }).collect())
    }
}
