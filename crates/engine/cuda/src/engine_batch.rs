// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Batched decode: one pass decodes the next token of up to [`BM`] independent sequences, one row each, every row at
//! its own position (continuous batching; the scheduler is the caller's).
//!
//! Every sequence lives in a slot of its own ([`Engine::batch_init`]): DeltaNet state, conv and PLE states (two each,
//! alternating per token), the KV cache of the attention layers (K, V, group keys) for `slot_cap` positions and the
//! ring of raw indexer keys (kv::IK_RING rows), the n-gram context, and the response state of the penalties (presence
//! bitmap, script-switch text state, banned tokens and the repetition guard: the engine's own fields, swapped in for
//! the host-side updates, so the rules stay those of engine.rs / engine_guard.rs). A pass reads everything per row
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

/// Rows from which a batched or merged pass runs the dense projections as GEMMs (decision D5, as the Mac: up to 4
/// rows are bit-identical to single-stream decode steps; from 5 rows the throughput of the GEMMs).
pub const GEMM_MIN: usize = 5;

/// [`GEMM_MIN`], or MICRINF_BATCH_GEMM_MIN (0: never).
fn gemm_min() -> usize {
    match std::env::var("MICRINF_BATCH_GEMM_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
        Some(0) => usize::MAX,
        Some(m) => m,
        None => GEMM_MIN,
    }
}

#[path = "engine_multi.rs"]
pub mod multi;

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
pub(super) struct Resp {
    pen_h: Vec<u32>,
    pen_on: bool,
    pen_dirty: bool,
    scr_h: [u32; 1 + SCR_ROWS],
    scr_dirty: bool,
    script: Option<script::Script>,
    guard: guard::Guard,
}

impl Resp {
    pub(super) fn new(words: usize) -> Resp {
        let mut pen_h = vec![0u32; PEN_HEAD + words];
        pen_h[1..PEN_HEAD].fill(u32::MAX);
        let mut guard = guard::Guard::new(words);
        guard.set_dirty(true);
        Resp { pen_h, pen_on: false, pen_dirty: true, scr_h: [0; 1 + SCR_ROWS], scr_dirty: true, script: None, guard }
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

pub(super) struct Batch {
    pub(super) slot_cap: usize,
    bufs: Vec<SlotBufs>,
    seqs: Vec<Option<Seq>>,
    /// rows' penalty words: BM rows of `rw` words [pen | scr | gd], and their pinned staging copy
    words: DevBuf,
    words_h: HostBuf,
    rw: usize,
    /// words of the vocabulary-A bitmaps
    vw: usize,
    owner: [u64; BM],
    gen: u64,
    /// attention scratch per row: indexer query, scores (slot_cap / 4), selected tokens, split partials
    pub(super) iq: DevBuf,
    pub(super) sc: DevBuf,
    pub(super) toks: DevBuf,
    pub(super) part: DevBuf,
    /// passes of at least this many rows run the dense projections as cuBLAS GEMMs on the fp16 copies
    /// (MICRINF_BATCH_GEMM_MIN; default [`GEMM_MIN`]; 0 = never); their scratch rows
    pub(super) gemm_from: usize,
    pub(super) gt: DevBuf,
    pub(super) gup: DevBuf,
    pub(super) gy: DevBuf,
    /// fp16 copy of the 4-bit lm_head (stage 1 of the lm_head of GEMM passes of `lm16_from` rows or more as one GEMM;
    /// MICRINF_BATCH_LM16_MIN, default 12, 0 = never)
    pub(super) lm16: Option<DevBuf>,
    pub(super) lm16_from: usize,
    /// merged passes with drafts (engine_multi.rs): the pending pass of each sequence, its rows (first, count) in the
    /// last pass, the GEMM threshold of such passes
    mpend: Vec<Option<multi::MPend>>,
    mlast: Vec<Option<(usize, usize)>>,
    gemm_multi: usize,
}

impl Batch {
    /// Sequence slots of their own (batch_init); none: the scratch of merged passes over the engine's sequences.
    pub(super) fn has_slots(&self) -> bool {
        !self.bufs.is_empty()
    }
    fn scr_off(&self) -> usize {
        PEN_HEAD + self.vw
    }
    fn gd_off(&self) -> usize {
        PEN_HEAD + self.vw + 1 + SCR_ROWS + self.vw
    }
    /// (pen, scr, gd, row stride in words) of the rows' penalty words (kernels pen_topk / pen_argmax)
    pub(super) fn words_at(&self) -> (u64, u64, u64, usize) {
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
        + attn * (2 * 2 * slot_cap * kv.row_bytes() + crate::kv::IK_RING * 128 * 2 + slot_cap / 4 * 128 * 2)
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
        let slot_cap = slot_cap.div_ceil(4) * 4;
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
            free = free.max(crate::hw::effective_available().saturating_sub(crate::hw::os_headroom()) as usize);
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
                        DevBuf::zeroed(crate::kv::IK_RING * 128 * 2)?,
                        DevBuf::zeroed(slot_cap / 4 * 128 * 2)?,
                    ]));
                }
            }
            bufs.push(b);
        }
        // penalty words of the BM rows: everything off, the Latin-initial bitmap of the script-switch penalty (static)
        let vw = self.vocab_a.div_ceil(32);
        let rw = PEN_HEAD + vw + 1 + SCR_ROWS + vw + guard::GD_HEAD + vw;
        let words_h = HostBuf::new(BM * rw * 4)?;
        let latin: Vec<u32> = self.act.scr.to_vec()?;
        let gd0 = guard::Guard::new(vw).words();
        for r in 0..BM {
            let w = words_h.slice::<u32>(r * rw * 4, rw);
            w.fill(0);
            w[1..PEN_HEAD].fill(u32::MAX);
            let so = PEN_HEAD + vw;
            w[so + 1 + SCR_ROWS..so + 1 + SCR_ROWS + vw].copy_from_slice(&latin[1 + SCR_ROWS..1 + SCR_ROWS + vw]);
            w[so + 1 + SCR_ROWS + vw..].copy_from_slice(&gd0);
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
            owner: [0; BM],
            gen: 0,
            iq: DevBuf::zeroed(BM * 512 * 2)?,
            sc: DevBuf::zeroed(BM * slot_cap / 4 * 4)?,
            toks: DevBuf::zeroed(BM * B_TOKS * 4)?,
            part: DevBuf::zeroed(BM * 16 * SDPA_SPLITS * (2 + 256) * 4)?,
            gemm_from: gemm_min(),
            gt: DevBuf::zeroed(BM * 512 * 2)?,
            gup: DevBuf::zeroed(BM * HC * 2)?,
            gy: DevBuf::zeroed(BM * H * 2)?,
            lm16: None,
            lm16_from: match std::env::var("MICRINF_BATCH_LM16_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(0) => usize::MAX,
                Some(m) => m,
                None => 12,
            },
            mpend: Vec::new(),
            mlast: Vec::new(),
            gemm_multi: multi::gemm_multi_from_env(),
        });
        self.batch_lm16()?;
        Ok(())
    }

    /// The fp16 copy of the 4-bit lm_head for GEMM passes of `lm16_from` rows or more (when the memory holds it).
    fn batch_lm16(&mut self) -> Result<()> {
        let b = self.batch.as_mut().unwrap();
        // (stage 1 trellis-coded: its FP16 rows serve every pass, enc_lm_w)
        if b.lm16_from <= BM && b.gemm_from <= BM && self.pf.is_some() && self.lm1h.is_none() {
            let n = self.vocab_a * H;
            let (free, _) = self.cuda.mem_info()?;
            if free > n * 2 + (2 << 30) {
                let out = DevBuf::new(n * 2)?;
                let groups = (n / 128) as i32;
                let p = Lm4DeqP { q4: self.lm4[0].ptr, s4: self.lm4[1].ptr, b4: self.lm4[2].ptr, out: out.ptr, groups };
                launch(
                    self.cuda.func("lm4_deq_f16")?,
                    [(groups as u32).div_ceil(8), 1, 1],
                    [256, 1, 1],
                    0,
                    &self.cuda.stream,
                    &p,
                )?;
                self.cuda.stream.sync()?;
                eprintln!(
                    "batch: fp16 lm_head copy ({:.2} GB) for passes of {}+ rows",
                    (n * 2) as f64 / 1e9,
                    b.lm16_from
                );
                b.lm16 = Some(out);
            }
        }
        Ok(())
    }

    /// The scratch of merged passes over the engine's sequences (engine_seq.rs `multi_step`): a batch without slots
    /// whose rows address caches of the engine's capacity. Kept until a resize or `batch_init`.
    pub(super) fn merged_scratch(&mut self) -> Result<()> {
        if self.batch.as_ref().is_some_and(|b| b.slot_cap == self.capacity && b.bufs.is_empty()) {
            return Ok(());
        }
        if self.batch.as_ref().is_some_and(|b| !b.bufs.is_empty()) {
            return Err(Error("merged passes and batch slots are exclusive".into()));
        }
        let cap = self.capacity;
        let vw = self.vocab_a.div_ceil(32);
        let rw = PEN_HEAD + vw + 1 + SCR_ROWS + vw + guard::GD_HEAD + vw;
        let words_h = HostBuf::new(BM * rw * 4)?;
        let latin: Vec<u32> = self.act.scr.to_vec()?;
        let gd0 = guard::Guard::new(vw).words();
        for r in 0..BM {
            let w = words_h.slice::<u32>(r * rw * 4, rw);
            w.fill(0);
            w[1..PEN_HEAD].fill(u32::MAX);
            let so = PEN_HEAD + vw;
            w[so + 1 + SCR_ROWS..so + 1 + SCR_ROWS + vw].copy_from_slice(&latin[1 + SCR_ROWS..1 + SCR_ROWS + vw]);
            w[so + 1 + SCR_ROWS + vw..].copy_from_slice(&gd0);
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
            owner: [0; BM],
            gen: 0,
            iq: DevBuf::zeroed(BM * 512 * 2)?,
            sc: DevBuf::zeroed(BM * cap / 4 * 4)?,
            toks: DevBuf::zeroed(BM * B_TOKS * 4)?,
            part: DevBuf::zeroed(BM * 16 * SDPA_SPLITS * (2 + 256) * 4)?,
            gemm_from: gemm_min(),
            gt: DevBuf::zeroed(BM * 512 * 2)?,
            gup: DevBuf::zeroed(BM * HC * 2)?,
            gy: DevBuf::zeroed(BM * H * 2)?,
            lm16: None,
            // the fp16 lm_head copy for GEMM passes of 12+ rows, as batch_init (MICRINF_BATCH_LM16_MIN; 0 = never)
            lm16_from: match std::env::var("MICRINF_BATCH_LM16_MIN").ok().and_then(|v| v.parse::<usize>().ok()) {
                Some(0) => usize::MAX,
                Some(m) => m,
                None => 12,
            },
            mpend: Vec::new(),
            mlast: Vec::new(),
            gemm_multi: multi::gemm_multi_from_env(),
        });
        self.batch_lm16()
    }

    /// Drops the merged-pass scratch (its rows address caches of the old capacity).
    pub(super) fn merged_scratch_drop(&mut self) {
        if self.batch.as_ref().is_some_and(|b| b.bufs.is_empty()) {
            self.batch = None;
        }
    }

    /// The penalty words of row `r` of the next merged pass: the selected sequence's (the engine's own penalty
    /// fields; their dirty flags stay for the single-stream buffers).
    pub(super) fn words_from_selected(&mut self, r: usize) {
        let b = self.batch.as_mut().unwrap();
        let (rw, so, go) = (b.rw, b.scr_off(), b.gd_off());
        let w = b.words_h.slice::<u32>(r * rw * 4, rw);
        w[..PEN_HEAD + b.vw].copy_from_slice(&self.pen_h);
        w[so..so + 1 + SCR_ROWS].copy_from_slice(&self.scr_h);
        let (head, map, _, _) = self.guard.parts();
        w[go..go + head.len()].copy_from_slice(head);
        w[go + guard::GD_HEAD..go + guard::GD_HEAD + map.len()].copy_from_slice(map);
        b.owner[r] = 0;
    }

    /// Uploads the penalty words of the first `n` rows (merged passes).
    pub(super) fn words_upload(&mut self, n: usize) -> Result<()> {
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

    pub(super) fn swap_resp(&mut self, r: &mut Resp) {
        std::mem::swap(&mut self.pen_h, &mut r.pen_h);
        std::mem::swap(&mut self.pen_on, &mut r.pen_on);
        std::mem::swap(&mut self.pen_dirty, &mut r.pen_dirty);
        std::mem::swap(&mut self.scr_h, &mut r.scr_h);
        std::mem::swap(&mut self.scr_dirty, &mut r.scr_dirty);
        std::mem::swap(&mut self.script, &mut r.script);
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
            let ring = crate::kv::IK_RING;
            let mut t = a.max(b.saturating_sub(ring));
            while t < b {
                let r = t % ring;
                let n = (ring - r).min(b - t);
                cp(ik.at(r * 256), k[2].at(r * 256), n * 256)?;
                t += n;
            }
            let (g0, g1) = (a / 4, b / 4);
            if g1 > g0 {
                cp(kg.at(g0 * 256), k[3].at(g0 * 256), (g1 - g0) * 256)?;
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
            let ng = t_ / 4;
            let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
            let g = if t_ % 4 == 0 { (t_ / 4) as i32 - 1 } else { -1 };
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
                w[so..so + 1 + SCR_ROWS].copy_from_slice(&resp.scr_h);
                changed = true;
            }
            let (head, map, hd, md) = resp.guard.parts();
            if full || hd {
                w[go..go + head.len()].copy_from_slice(head);
                changed = true;
            }
            if full || md {
                w[go + guard::GD_HEAD..go + guard::GD_HEAD + map.len()].copy_from_slice(map);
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
                    self.gh(pf, b.mixed.ptr, &w.ba, b.ba.ptr, s, 64)?;
                    for &(sid, r0, n, _, par) in &segs {
                        let c = bt.bufs[sid].conv[li].as_ref().unwrap();
                        let p = PfDeltaConvP {
                            qkvz: b.qkvz.at(r0 * 12288 * 2),
                            cst: c[par].ptr,
                            cw: w.conv_w,
                            cv: b.cv.at(r0 * 8192 * 2),
                        };
                        self.k("pf_delta_conv", [32, n as u32, 1], [256, 1, 1], 0, &p)?;
                        let p = PfConvStateP {
                            qkvz: b.qkvz.at(r0 * 12288 * 2),
                            cst: c[par].ptr,
                            nst: c[1 - par].ptr,
                            s: n as i32,
                        };
                        self.k("pf_conv_state", [32, 1, 1], [256, 1, 1], 0, &p)?;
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
                            q: b.dq.at(r0 * 2048 * 4),
                            k: b.dk.at(r0 * 2048 * 4),
                            cv: b.cv.at(r0 * 8192 * 2),
                            bg: b.bg.at(r0 * 64 * 4),
                            st: sd.ptr,
                            o: b.o.at(r0 * 4096 * 4),
                            s: n as i32,
                        };
                        // (as prefill_chunk: 32 state rows per block)
                        self.k("pf_delta_scan32", [(32 * 128 / 32) as u32, 1, 1], [(4 * 32) as u32, 1, 1], 0, &p)?;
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
    /// caches: prefill_chunk's attention (engine_prefill.rs pf_attn) with the buffers offset to the item's rows.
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
            qg: b.qg.at(r0 * 8192 * 2),
            kv: b.kv.at(r0 * 1024 * 2),
            qk: b.qk.at(r0 * 640 * 2),
            qn: w.qn,
            kn: w.kn,
            prm: 0,
            q: b.q.at(r0 * 4096 * 2),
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
        let g0 = (p0 + 3) / 4;
        let g1 = (p0 + n) / 4;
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
        let toks = b.toks.at(r0 * (KG * 4 + 4) * 4);
        if (p0 + n) / 4 > KG {
            let a =
                IdxQP { qk: b.qk.at(r0 * 640 * 2), w: w.iqn, prm: 0, iq: b.iq.at(r0 * 512 * 2), rb, eps: self.cfg.eps };
            self.k("pf_idx_q", [4, n as u32, 1], [32, 1, 1], 0, &PfIdxQP { a, p0: p0 as i32 })?;
            let mut j = 0;
            while j < n {
                let rn = prefill::SC_ROWS.min(n - j);
                let ngr = (p0 + j + rn) / 4;
                if ngr > KG {
                    self.timed("gemm_indexer", &|| {
                        pf.blas.gemm(b.iq.at((r0 + j) * 512 * 2), kg.ptr, b.sc4.ptr, rn * 4, ngr, 128, ngr, true)
                    })?;
                    let p = PfSelectP {
                        sc4: b.sc4.ptr,
                        toks: b.toks.at((r0 + j) * (KG * 4 + 4) * 4),
                        sc: b.sc4.ptr,
                        ldg: ngr as i32,
                        p0: (p0 + j) as i32,
                        isq: (128f32).sqrt(),
                    };
                    self.k("pf_idx_select", [rn as u32, 1, 1], [1024, 1, 1], 0, &p)?;
                }
                j += rn;
            }
        }
        let p = PfAttnP {
            q: b.q.at(r0 * 4096 * 2),
            kc: kc.ptr,
            vc: vc.ptr,
            toks,
            qg: b.qg.at(r0 * 8192 * 2),
            og: b.og.at(r0 * 4096 * 2),
            scale: 1.0 / 16.0,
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
