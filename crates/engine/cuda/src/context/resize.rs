// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Live context resizing on the CUDA engine (micrinf-engine's engine/resize.rs): [`Engine::resize`] changes the KV
//! capacity without reloading the model, keeping the context.
//!
//! Everything sized by the capacity is replaced one buffer at a time while the GPU is idle: the K / V caches
//! ([2 heads][cap][row]) of the 10 attention layers and the MTP layer's K / V (rows [0, pos) copied, the rest zero),
//! the pooled group keys (groups [0, pos / 4)), the decode indexer scores and the prefill chunk's score matrix (no
//! state: rebuilt). The raw indexer keys are a fixed ring (kv::IK_RING rows) and stay as they are. The kernels take
//! the capacity as an argument, so the captured decode / MTP graphs are dropped (re-captured on first use). DeltaNet,
//! conv and PLE states, the n-gram context and the penalty words do not depend on the capacity. Elastic KV (Offload):
//! the K / V ranges are reserved anew for the new capacity and backed for the positions backed before (VRAM taken from
//! the expert slots when needed); the backing keeps growing with the context as before.
//!
//! Memory: Resident needs the growth plus the largest new buffer free (each old buffer is freed right after its copy);
//! Offload re-runs the load-time rule (offload/policy.rs: the full KV cache of the new capacity plus the smallest expert slot
//! pool fit in the VRAM the engine started with). On an error the engine is back at its old capacity.
use crate::run::*;

/// One capacity-sized buffer.
#[derive(Clone, Copy, Debug)]
enum Item {
    /// attention layer `li`'s K, V, pooled group keys
    K(usize),
    V(usize),
    Kg(usize),
    /// decode indexer scores
    Sc,
    /// the MTP layer's K / V cache
    Mtp,
    /// the prefill chunk buffers
    Pf,
}

impl Engine {
    /// KV capacity `capacity` (rounded up to a multiple of 2048, as at load), keeping the context: rows [0, pos) of
    /// every cache are copied, recurrent states are untouched, so decoding continues exactly as if the engine had
    /// been loaded with the new capacity. Refused below the live length (`pos`) and when the memory rule says no. On
    /// an error the engine is back at its previous capacity. Returns the new capacity.
    pub fn resize(&mut self, capacity: usize) -> Result<usize> {
        let cap = capacity.div_ceil(BLOCK) * BLOCK;
        if cap == 0 || cap < self.pos {
            return Err(Error(format!("capacity {cap} is below the {} tokens of the live context", self.pos)));
        }
        let smem_cap = prefill::max_capacity_for_smem(self.cuda.max_smem.max(0) as usize);
        if self.pf.is_some() && cap > smem_cap {
            return Err(Error(format!(
                "capacity {cap}: the prefill attention needs more shared memory than this GPU has: {smem_cap} at most"
            )));
        }
        if cap > crate::offload::policy::MAX_CONTEXT {
            return Err(Error(format!(
                "capacity {cap} is above the model's maximum of {} tokens",
                crate::offload::policy::MAX_CONTEXT
            )));
        }
        if self.spec.is_some() {
            return Err(Error("resize during a speculative verify pass".into()));
        }
        let old = self.capacity;
        if cap == old {
            return Ok(cap);
        }
        if self.kv_seqs() > 1 {
            return Err(Error(
                "resize: the paged KV pool of several sequences keeps its size (MICRINF_KV_PAGED=0 \
                              gives each sequence a region that resizes)"
                    .into(),
            ));
        }
        // several sequences (context/seq.rs): the others must be empty; their regions are made anew
        let held: Vec<usize> = (0..self.seqs()).filter(|&i| i != self.selected() && self.pos_of(i) > 0).collect();
        if !held.is_empty() {
            return Err(Error(format!("resize: sequences {held:?} hold conversations (release them first)")));
        }
        self.resize_check(old, cap)?;
        self.cuda.stream.sync()?;
        // paged KV pool: the pages in use below the new size first
        self.kv_pages_resize_begin(cap)?;
        let items = self.resize_items();
        for (k, &it) in items.iter().enumerate() {
            if let Err(e) = self.resize_item(it, old, cap) {
                // every item is per buffer: redoing the converted ones at the old capacity restores them
                for &b in items[..k].iter().rev() {
                    if let Err(e2) = self.resize_item(b, cap, old) {
                        panic!("context resize to {cap} failed ({e}) and could not be undone ({e2})");
                    }
                }
                self.capacity = old;
                self.kv_pages_resize_end(old)?;
                return Err(e);
            }
        }
        self.capacity = cap;
        self.kv_cap = cap;
        self.plan.capacity = cap;
        self.kv_pages_resize_end(cap)?;
        // captured graphs hold the old buffers and the old capacity
        self.graphs.clear();
        self.mtp_clear_graphs();
        self.merged_scratch_drop();
        self.seq_regions_renew()?;
        if let Some(kv) = self.kv_el.as_mut() {
            kv.tokens = kv.tokens.min(cap);
        }
        self.record_plan(&self.plan_note.0.clone(), false);
        Ok(cap)
    }

    /// The memory rule of a resize from `old` to `cap` tokens (growing only).
    fn resize_check(&self, old: usize, cap: usize) -> Result<()> {
        if cap <= old {
            return Ok(());
        }
        if self.off.is_some() {
            // Offload: the load-time rule at the new capacity, with the VRAM the engine started with
            if let Some((gpu, free0, sizes, req)) = &self.policy_in {
                let r = crate::offload::policy::Request { capacity: Some(cap), residency: Some(true), ..req.clone() };
                crate::offload::policy::choose(gpu, *free0, sizes, &r).map_err(Error)?;
            }
            if self.kv_el.is_some() {
                // the backing follows the context (growing it takes VRAM from the slots)
                return Ok(());
            }
        }
        let row = self.kv.row_bytes();
        let na = self.state.iter().filter(|s| s.kc.is_some()).count();
        let per_layer = |c: usize| 2 * (2 * c * row) + c / RATIO * ID * 2;
        let mtp = |c: usize| if self.mtp.is_some() { 2 * (2 * c * row) } else { 0 };
        let pf = |c: usize| {
            if self.pf.is_some() {
                prefill::pf_bufs(self.pf_rows(), c, Some(0)).map(|x| x.1).unwrap_or(0)
            } else {
                0
            }
        };
        let total = |c: usize| na * per_layer(c) + mtp(c) + c + pf(c);
        let grow = total(cap).saturating_sub(total(old));
        // the largest single buffer while its old copy still exists
        let peak = 2 * cap * row;
        let (free, _) = self.cuda.mem_info()?;
        let free = self.hw.gpu.as_ref().map_or(free as u64, |g| g.free(free as u64));
        let margin = crate::offload::policy::VRAM_MARGIN;
        let need = (grow + peak) as u64 + margin;
        if need > free {
            return Err(Error(format!(
                "not enough GPU memory to grow the context to {cap} tokens: {:.2} GB needed ({:.2} GB more for the caches, \
                 {:.2} GB while copying, {:.2} GB margin), {:.2} GB free",
                need as f64 / 1e9,
                grow as f64 / 1e9,
                peak as f64 / 1e9,
                margin as f64 / 1e9,
                free as f64 / 1e9
            )));
        }
        Ok(())
    }

    fn resize_items(&self) -> Vec<Item> {
        let mut v = Vec::new();
        for (li, s) in self.state.iter().enumerate() {
            if s.kc.is_some() {
                v.extend([Item::K(li), Item::V(li), Item::Kg(li)]);
            }
        }
        v.push(Item::Sc);
        if self.mtp.is_some() {
            v.push(Item::Mtp);
        }
        if self.pf.is_some() {
            v.push(Item::Pf);
        }
        v
    }

    /// Converts one buffer from capacity `from` to `to` (rows [0, pos) kept).
    fn resize_item(&mut self, it: Item, from: usize, to: usize) -> Result<()> {
        let row = self.kv.row_bytes();
        // (paged KV pool: the physical rows in use)
        let pos = self.kv_keep_rows();
        match it {
            Item::K(li) | Item::V(li) => {
                let j = if matches!(it, Item::K(_)) { 0 } else { 1 };
                if self.kv_el.is_some() {
                    return self.resize_elastic(li, j, 2, row, from, to);
                }
                let s = &mut self.state[li];
                let b = if j == 0 { &mut s.kc } else { &mut s.vc };
                let old = b.as_ref().unwrap();
                let new = regrow(old, 2, from, to, row, pos)?;
                *b = Some(new);
            }
            Item::Kg(li) if self.kv_el.is_some() => return self.resize_groups(li, from, to),
            Item::Kg(li) => {
                let s = &mut self.state[li];
                let new = regrow(s.kg.as_ref().unwrap(), 1, from / RATIO, to / RATIO, ID * 2, pos / RATIO)?;
                s.kg = Some(new);
            }
            Item::Sc => {
                // no state: freed before the new one is allocated
                self.act.sc = DevBuf::new(256)?;
                self.act.sc = DevBuf::zeroed(to / RATIO * 4)?;
            }
            Item::Mtp => self.mtp_set_capacity(from, to)?,
            Item::Pf => self.pf_set_capacity(to)?,
        }
        Ok(())
    }

    /// Elastic group-key range of attention layer `li` (Offload): a new reservation for capacity `to`, backed for the
    /// positions backed now, the groups of rows [0, pos) copied.
    fn resize_groups(&mut self, li: usize, from: usize, to: usize) -> Result<()> {
        let a = self.state[..li].iter().filter(|s| s.kc.is_some()).count();
        let t = self.kv_el.as_ref().unwrap().tokens.min(to);
        let mut na = crate::device::cuda::VmmArena::reserve(self.cuda.dev, to / RATIO * ID * 2)?;
        let want = (t / RATIO * ID * 2).div_ceil(na.gran) * na.gran + (64 << 20);
        let (free, _) = self.cuda.mem_info()?;
        if free < want {
            self.slots_yield(want - free)?;
        }
        na.back(0, t / RATIO * ID * 2)?;
        let keep = (self.kv_keep_rows().min(t).min(from) / RATIO) * ID * 2;
        let kv = self.kv_el.as_mut().unwrap();
        crate::device::cuda::copy_d2d(na.ptr, kv.groups[a].ptr, keep)?;
        let view = na.view();
        // the old range is unmapped and freed here
        kv.groups[a] = na;
        self.state[li].kg = Some(view);
        Ok(())
    }

    /// Elastic KV range `j` (0 K, 1 V) of attention layer `li`: a new reservation for capacity `to`,
    /// backed for the positions backed now, rows [0, pos) copied.
    fn resize_elastic(&mut self, li: usize, j: usize, blocks: usize, rb: usize, from: usize, to: usize) -> Result<()> {
        let a = self.state[..li].iter().filter(|s| s.kc.is_some()).count();
        let t = self.kv_el.as_ref().unwrap().tokens.min(to);
        let mut na = crate::device::cuda::VmmArena::reserve(self.cuda.dev, blocks * to * rb)?;
        let want = blocks * (t * rb).div_ceil(na.gran) * na.gran + (64 << 20);
        let (free, _) = self.cuda.mem_info()?;
        if free < want {
            self.slots_yield(want - free)?;
        }
        for k in 0..blocks {
            na.back(k * to * rb, t * rb)?;
        }
        let keep = self.kv_keep_rows().min(t) * rb;
        let kv = self.kv_el.as_mut().unwrap();
        let old = &kv.arenas[2 * a + j];
        for k in 0..blocks {
            crate::device::cuda::copy_d2d(na.ptr + (k * to * rb) as u64, old.ptr + (k * from * rb) as u64, keep)?;
        }
        let view = na.view();
        // the old range is unmapped and freed here
        kv.arenas[2 * a + j] = na;
        let s = &mut self.state[li];
        if j == 0 {
            s.kc = Some(view);
        } else {
            s.vc = Some(view);
        }
        Ok(())
    }
}

/// `old` (laid out as `blocks` x `from` rows of `row` bytes) as a new buffer of `blocks` x `to` rows, rows [0, keep)
/// of every block copied, the rest zero. `old` is freed when the caller replaces it.
pub(crate) fn regrow(old: &DevBuf, blocks: usize, from: usize, to: usize, row: usize, keep: usize) -> Result<DevBuf> {
    let new = DevBuf::zeroed(blocks * to * row)?;
    let n = keep.min(from).min(to) * row;
    for k in 0..blocks {
        if n > 0 {
            crate::device::cuda::copy_d2d(new.ptr + (k * to * row) as u64, old.ptr + (k * from * row) as u64, n)?;
        }
    }
    Ok(new)
}

// ---- the elastic KV of the Offload strategy (a VMM reservation per buffer, backed for the positions in use)

/// Elastic KV: per attention layer the kc and vc ranges (in that order) and the group-key range (`groups`, one per
/// attention layer); `tokens` positions are backed. (The raw indexer keys are a fixed ring of kv::IK_RING rows per
/// layer, not elastic.)
pub(crate) struct KvElastic {
    pub(crate) arenas: Vec<crate::device::cuda::VmmArena>,
    /// per attention layer the pooled group keys (cap / 4 rows of 256 bytes), backed for `tokens / 4` groups
    pub(crate) groups: Vec<crate::device::cuda::VmmArena>,
    pub(crate) tokens: usize,
    /// most positions / bytes backed so far
    pub(crate) peak: (usize, usize),
}

/// Positions the elastic KV grows by (and keeps backed at least).
pub(crate) const KV_STEP: usize = 4096;

impl Engine {
    /// Elastic KV: back the KV ranges up to `need` positions (in KV_STEP steps), releasing expert slots when the free
    /// VRAM does not cover it.
    pub(crate) fn kv_need(&mut self, need: usize) -> Result<()> {
        let Some(kv) = self.kv_el.as_ref() else { return Ok(()) };
        if need <= kv.tokens {
            return Ok(());
        }
        let t = need.div_ceil(KV_STEP).max(1) * KV_STEP;
        let t = t.min(self.capacity);
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        // bytes of the chunks still to back (an over-estimate by at most a chunk per range)
        let (old, gran) = (kv.tokens, kv.arenas.first().map(|a| a.gran).unwrap_or(1 << 21));
        let per_layer =
            2 * 2 * ((t - old) * row).div_ceil(gran) * gran + ((t - old) / RATIO * ID * 2).div_ceil(gran) * gran;
        let want = per_layer * kv.arenas.len() / 2 + (128 << 20);
        let (free, _) = self.cuda.mem_info()?;
        if free < want {
            self.slots_yield(want - free)?;
        }
        let kv = self.kv_el.as_mut().unwrap();
        for a in kv.arenas.iter_mut() {
            a.back(0, t * row)?;
            a.back(cap * row, t * row)?;
        }
        for g in kv.groups.iter_mut() {
            g.back(0, t / RATIO * ID * 2)?;
        }
        kv.tokens = t;
        let b = kv.arenas.iter().chain(kv.groups.iter()).map(|a| a.backed_bytes()).sum::<usize>();
        kv.peak = (kv.peak.0.max(t), kv.peak.1.max(b));
        Ok(())
    }

    /// Elastic KV ranges for another sequence (context/seq.rs): per attention layer the kc, vc and group-key
    /// reservations at the engine's capacity, nothing backed yet (the first pass of the sequence backs them through
    /// `kv_need`), and their views in that order. (The raw indexer keys are a fixed ring per sequence, context/pages.rs.)
    pub(crate) fn kv_el_new(&self) -> Result<(KvElastic, Vec<[DevBuf; 3]>)> {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let mut arenas = Vec::new();
        let mut groups = Vec::new();
        let mut views = Vec::new();
        for s in &self.state {
            if s.kc.is_none() {
                continue;
            }
            let k = crate::device::cuda::VmmArena::reserve(self.cuda.dev, 2 * cap * row)?;
            let v = crate::device::cuda::VmmArena::reserve(self.cuda.dev, 2 * cap * row)?;
            let g = crate::device::cuda::VmmArena::reserve(self.cuda.dev, cap / RATIO * ID * 2)?;
            views.push([k.view(), v.view(), g.view()]);
            arenas.extend([k, v]);
            groups.push(g);
        }
        Ok((KvElastic { arenas, groups, tokens: 0, peak: (0, 0) }, views))
    }

    /// Elastic KV with several sequences: swaps the selected sequence's ranges with `other` (context/seq.rs `select`).
    pub(crate) fn kv_el_swap(&mut self, other: &mut Option<KvElastic>) {
        std::mem::swap(&mut self.kv_el, other);
    }

    /// Context reset: the KV backing shrinks to one step and the expert slots grow back to their planned counts (with
    /// several sequences: as far as the free VRAM allows, the other sequences keep their backing). With the paged
    /// pool: the backing shrinks to the highest page still mapped ([`Engine::kv_trim`]).
    pub(crate) fn kv_reclaim(&mut self) -> Result<()> {
        if self.kvp.is_some() {
            return self.kv_trim();
        }
        let Some(kv) = self.kv_el.as_ref() else { return Ok(()) };
        if kv.tokens <= KV_STEP {
            return Ok(());
        }
        self.kv_unback_from(KV_STEP)?;
        if self.seqs() > 1 {
            return self.slots_regrow();
        }
        if let Some(off) = self.off.as_mut() {
            for st in off.layers.iter_mut() {
                for f in 1..store::NFMT {
                    if st.active[f] < st.param.slots[f] {
                        let n = st.param.slots[f];
                        st.set_active(f, n)?;
                    }
                }
            }
            off.yielded = 0;
        }
        Ok(())
    }

    /// Device bytes backing the elastic KV ranges of every sequence (the selected one's and the parked ones'; 0 without
    /// elastic KV).
    pub fn kv_backed_bytes(&self) -> usize {
        let b = |k: &KvElastic| k.arenas.iter().chain(k.groups.iter()).map(|a| a.backed_bytes()).sum::<usize>();
        self.kv_el.as_ref().map_or(0, b)
            + self.seqs.parked.iter().flatten().filter_map(|p| p.kv_el.as_ref()).map(b).sum::<usize>()
    }

    /// Elastic KV: releases the backing of the rows [tokens, capacity) of every K / V / group-key range (a multiple
    /// of KV_STEP, at least one step).
    pub(crate) fn kv_unback_from(&mut self, tokens: usize) -> Result<()> {
        let Some(kv) = self.kv_el.as_mut() else { return Ok(()) };
        let cap = self.kv_cap;
        let t = tokens.max(KV_STEP).min(cap);
        if t >= kv.tokens {
            return Ok(());
        }
        self.cuda.stream.sync()?;
        let row = self.kv.row_bytes();
        for a in kv.arenas.iter_mut() {
            a.trim_range(t * row, cap * row - t * row)?;
            a.trim_range(cap * row + t * row, a.len)?;
        }
        for g in kv.groups.iter_mut() {
            g.trim_range(t / RATIO * ID * 2, g.len)?;
        }
        kv.tokens = t;
        Ok(())
    }

    /// Elastic KV under the paged pool (Offload): the backing shrinks to the KV_STEP above the highest page any
    /// sequence still maps (the free list hands out the lowest pages first, so the pages in use stay low), and the
    /// expert slots take the VRAM back as far as it is free.
    pub(crate) fn kv_trim(&mut self) -> Result<()> {
        if self.kv_el.is_none() {
            return Ok(());
        }
        let Some(hi) = self.kv_pages_live_hi() else { return Ok(()) };
        let t = (hi * KV_PAGE).div_ceil(KV_STEP) * KV_STEP;
        if t >= self.kv_el.as_ref().map_or(0, |k| k.tokens) {
            return Ok(());
        }
        self.kv_unback_from(t)?;
        self.slots_regrow()
    }
}
