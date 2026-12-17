// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Paged KV pool (micrinf-engine's engine/seq.rs `KvPages`): the KV of several sequences in one pool, a prefix shared
//! between sequences through refcounted pages, copy-on-write of the pages a sequence is about to write.
//!
//! The pool is the engine's own capacity-sized buffers: per attention layer K and V ([2 heads][cap][row]), the raw
//! indexer keys ([cap][128] fp16) and the pooled group keys ([cap / 4][128] fp16), and the MTP layer's K and V. It is
//! cut into pages of P = 16 tokens ([`KV_PAGE`]; physical page p = rows [16 p, 16 p + 16) of every row buffer and
//! groups [4 p, 4 p + 4) of the group keys). Each sequence has one page table (logical page -> physical page, shared
//! by all layers and the MTP layer, whose row t is base position t), mirrored in an int32 device buffer. Every kernel
//! that reads or writes KV rows maps logical row t to `pt[t >> 4] << 4 | t & 15` (kernels/common.cuh `kv_row`,
//! `kv_grp`): the decode / verify / MTP kernels take the selected sequence's table from their row parameters
//! (prm[6..7]: no pointer is baked into a captured graph, so one graph set serves every sequence), the prefill kernels
//! as a field. With no pool ([`Engine::kv_pages_init`] not called) the pointer is null and the layout is the v0.2.0
//! contiguous one; with one sequence the table is the identity over the whole pool (the same layout, through the
//! table).
//!
//! Sequences ([`Engine::kv_select`]; the stepwise backend's `Engine::select` swaps the recurrent state and calls it)
//! map pages on demand: a pass that writes rows [a, b) of the selected sequence first maps the pages up to b from the
//! free list (lowest page first, so the elastic VMM backing of the Offload strategy still grows with use) and copies
//! the pages holding [a, b) that other sequences share (copy-on-write: in practice only the partial last page of a
//! shared prefix, written by whichever sequence appends there first; a page copy is one kernel over every pool
//! buffer). [`Engine::copy_prefix`] maps a source sequence's prefix pages (no copy: P2b);
//! [`Engine::copy_rows`] copies them into pages of the selected sequence's own (P2a). The selected sequence's
//! recurrent state is not touched by either: restore a light checkpoint of the source's prefix next
//! ([`Engine::restore_state`], context/ckpt.rs).
use crate::run::*;

// The KV cache format: the common crate's, plus the largest prefill chunk the indexer key ring allows.
pub use micrinf_engine_common::kv::*;

/// Largest prefill chunk (rows) the ring allows: a chunk's group keys read back up to 3 rows before the chunk.
pub const fn max_prefill_rows() -> usize {
    IK_RING - 4
}

/// Tokens per KV page (kernels/common.cuh KV_PAGE_LOG).
pub const KV_PAGE: usize = 16;
const LP: usize = 4;
/// Page pairs per launch of the page copy kernel.
const PAIRS_MAX: usize = 4096;

/// Region of the KV pool as the callers see it: with pages, `base` is 0 and `len` the rows the sequence has mapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub base: usize,
    pub len: usize,
}

/// Occupancy of the KV pool.
#[derive(Clone, Debug, Default)]
pub struct KvPoolInfo {
    /// pool capacity (tokens)
    pub capacity: usize,
    /// per sequence: rows mapped
    pub seqs: Vec<Region>,
    /// free rows (free pages x page size): rows mapped by several sequences count once
    pub free_rows: usize,
    /// rows of pages mapped by more than one sequence (counted once)
    pub shared_rows: usize,
    /// page size (tokens)
    pub page: usize,
    /// pages copied on write so far
    pub cow_pages: usize,
    /// bytes of KV per pool row (all layers, MTP included): used rows x this = KV bytes in use
    pub row_bytes: usize,
}

impl KvPoolInfo {
    pub fn free(&self) -> usize {
        self.free_rows
    }
    /// Rows in use (pages mapped by any sequence, shared pages once).
    pub fn used_rows(&self) -> usize {
        self.capacity - self.free_rows
    }
}

/// The paged KV pool: refcounts, free list, page tables (host + device per sequence).
pub(crate) struct KvPages {
    /// owners of every physical page
    refc: Vec<u32>,
    /// free physical pages (a stack: the lowest id on top)
    free: Vec<u32>,
    /// per sequence: logical page -> physical page
    tabs: Vec<Vec<u32>>,
    /// the same as int32 device tables, [sequences][tab_cap] (read by the kernels: common.cuh g_kv_pt)
    tbuf: DevBuf,
    tab_cap: usize,
    /// the selected sequence
    cur: usize,
    /// pages copied on write (statistics)
    cow: usize,
    /// one more than the highest page handed out (the elastic KV backing covers these rows)
    hi: usize,
    /// page copies: the pool's buffers ([`KvRegion`] array) and (from, to) pairs
    regs: DevBuf,
    pairs: DevBuf,
    /// prefill: the selected sequence's group keys of one layer in logical order (the indexer GEMM's operand)
    pub(crate) kgl: DevBuf,
}

impl KvPages {
    /// A pool of `cap` rows for `seqs` sequences of up to `ctx` tokens each.
    fn new(cap: usize, ctx: usize, seqs: usize) -> Result<KvPages> {
        let np = cap >> LP;
        // the device tables cover 1M tokens (or the pool, if larger): resizing below that keeps them
        let tab_cap = np.max((1 << 20) >> LP);
        let mut k = KvPages {
            refc: vec![0; np],
            free: (0..np as u32).rev().collect(),
            tabs: vec![Vec::new(); seqs],
            tbuf: DevBuf::zeroed(seqs * tab_cap * 4)?,
            tab_cap,
            cur: 0,
            cow: 0,
            hi: 0,
            regs: DevBuf::zeroed(64 * 32)?,
            pairs: DevBuf::zeroed(PAIRS_MAX * 8)?,
            kgl: DevBuf::new(ctx / RATIO * ID * 2)?,
        };
        if seqs == 1 {
            k.map(0, np)?;
        }
        Ok(k)
    }

    fn np(&self) -> usize {
        self.refc.len()
    }

    fn rows(&self, i: usize) -> usize {
        self.tabs[i].len() << LP
    }

    /// Writes table entries [from, to) of sequence `i` to its device table.
    fn upload(&self, i: usize, from: usize, to: usize) -> Result<()> {
        if to <= from {
            return Ok(());
        }
        let t: Vec<i32> = self.tabs[i][from..to].iter().map(|&p| p as i32).collect();
        self.tbuf.write((i * self.tab_cap + from) * 4, as_bytes(&t))
    }

    /// Maps logical pages of sequence `i` up to `pages` from the free list. Ok(false): not enough free pages (nothing
    /// mapped).
    fn map(&mut self, i: usize, pages: usize) -> Result<bool> {
        let have = self.tabs[i].len();
        if pages <= have {
            return Ok(true);
        }
        if pages - have > self.free.len() || pages > self.tab_cap {
            return Ok(false);
        }
        for _ in have..pages {
            let p = self.free.pop().unwrap();
            self.refc[p as usize] = 1;
            self.hi = self.hi.max(p as usize + 1);
            self.tabs[i].push(p);
        }
        self.upload(i, have, pages)?;
        Ok(true)
    }

    /// Drops sequence `i`'s logical pages from `keep` on (pages return to the free list at refcount 0).
    fn unmap_from(&mut self, i: usize, keep: usize) {
        while self.tabs[i].len() > keep {
            let p = self.tabs[i].pop().unwrap() as usize;
            self.refc[p] -= 1;
            if self.refc[p] == 0 {
                self.push_free(p as u32);
            }
        }
    }

    /// Returns a page to the free list, keeping the lowest free page on top.
    fn push_free(&mut self, p: u32) {
        match self.free.last() {
            Some(&top) if top < p => {
                // keep the stack sorted (descending): insert at its place
                let at = self.free.partition_point(|&x| x > p);
                self.free.insert(at, p);
            }
            _ => self.free.push(p),
        }
    }

    /// Sequence `dst` maps `src`'s first `pages` pages (its own pages there are dropped first; pages past them kept).
    fn share(&mut self, src: usize, dst: usize, pages: usize) -> Result<()> {
        let pages = pages.min(self.tabs[src].len());
        let n = self.tabs[dst].len().max(pages);
        for l in 0..pages {
            let new = self.tabs[src][l];
            if let Some(&old) = self.tabs[dst].get(l) {
                if old == new {
                    continue;
                }
                self.refc[old as usize] -= 1;
                if self.refc[old as usize] == 0 {
                    self.push_free(old);
                }
                self.tabs[dst][l] = new;
            } else {
                self.tabs[dst].push(new);
            }
            self.refc[new as usize] += 1;
        }
        self.upload(dst, 0, n.min(self.tabs[dst].len()))
    }

    fn free_rows(&self) -> usize {
        self.free.len() << LP
    }
}

/// Runs of consecutive physical rows for the logical rows [from, from + n) of a table `pt` whose pages hold `ppr`
/// rows: (offset from `from`, physical row, rows). `pt` None: the identity.
pub(crate) fn phys_runs(pt: Option<&[u32]>, ppr: usize, from: usize, n: usize) -> Vec<(usize, usize, usize)> {
    let Some(pt) = pt else { return if n > 0 { vec![(0, from, n)] } else { vec![] } };
    let mut out: Vec<(usize, usize, usize)> = Vec::new();
    let mut r = from;
    while r < from + n {
        let l = r / ppr;
        let off = r % ppr;
        let take = (ppr - off).min(from + n - r);
        let ph = pt[l] as usize * ppr + off;
        match out.last_mut() {
            Some(last) if last.1 + last.2 == ph => last.2 += take,
            _ => out.push((r - from, ph, take)),
        }
        r += take;
    }
    out
}

impl Engine {
    /// Sets up the paged KV pool over the engine's KV buffers for `seqs` sequences (sequence 0 selected; with one
    /// sequence its table is the identity over the whole pool). The selected sequence's context is kept as the first
    /// rows of sequence 0 only with one sequence; with more, call it on an empty context.
    pub fn kv_pages_init(&mut self, seqs: usize) -> Result<()> {
        if seqs == 0 {
            self.kvp = None;
            return Ok(());
        }
        if seqs > 1 && self.seqs() > 1 {
            // (context/seq.rs regions: wiring the pool into seq_init / select is the next step)
            return Err(Error(
                "the paged KV pool of several sequences and engine sequences (seq_init) exclude each other".into(),
            ));
        }
        if seqs > 1 && self.batch.is_some() {
            return Err(Error("the paged KV pool and batched decoding (batch_init) exclude each other".into()));
        }
        self.cuda.stream.sync()?;
        let mut k = KvPages::new(self.kv_cap, self.capacity, seqs)?;
        if seqs > 1 && self.pos > 0 {
            // the context so far stays sequence 0's: identity pages under it
            let pages = self.pos.div_ceil(KV_PAGE);
            k.free.retain(|&p| (p as usize) >= pages);
            for p in 0..pages {
                k.refc[p] = 1;
                k.tabs[0].push(p as u32);
            }
            k.hi = pages;
            k.upload(0, 0, pages)?;
        }
        if seqs == 1 && std::env::var("MICRINF_KV_PAGES_SHUFFLE").map(|v| v == "1").unwrap_or(false) && self.pos == 0 {
            // measurements: a scrambled table (no two logical neighbours physically adjacent)
            let np = k.np();
            let mut x = 0x9E37_79B9_7F4A_7C15u64;
            for l in (1..np).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                k.tabs[0].swap(l, (x % (l as u64 + 1)) as usize);
            }
            k.upload(0, 0, np)?;
        }
        self.kvp = Some(k);
        self.kv_set_globals()?;
        Ok(())
    }

    /// Makes the KV buffers (K / V / group keys of every attention layer, the MTP layer's K / V; not the indexer key
    /// rings) hold
    /// `rows` rows: the pool of several sequences (each of at most `capacity` tokens). Their contents are dropped
    /// (call on an empty engine); the captured graphs go (they hold the buffers and the stride).
    pub(crate) fn kv_pool_alloc(&mut self, rows: usize) -> Result<()> {
        if self.kv_el.is_some() {
            // Offload: the pool is the elastic K / V / group-key ranges of one capacity (VMM reservations, backed
            // up to the highest page handed out: kv_back, kv_trim); they stay
            if rows != self.kv_cap {
                return Err(Error(format!(
                    "the elastic KV pool holds one capacity ({} rows), not {rows} (Offload: MICRINF_KV_POOL ignored)",
                    self.kv_cap
                )));
            }
            self.cuda.stream.sync()?;
            if let Some(m) = self.mtp.as_mut() {
                m.offset = 0;
                m.pending = false;
            }
            self.pos = 0;
            return Ok(());
        }
        self.cuda.stream.sync()?;
        let row = self.kv.row_bytes();
        for s in self.state.iter_mut().filter(|s| s.kc.is_some()) {
            // (the old buffer is freed before the new one is allocated)
            s.kc = None;
            s.kc = Some(DevBuf::zeroed(2 * rows * row)?);
            s.vc = None;
            s.vc = Some(DevBuf::zeroed(2 * rows * row)?);
            s.kg = None;
            s.kg = Some(DevBuf::zeroed(rows / RATIO * ID * 2)?);
        }
        if let Some(m) = self.mtp.as_mut() {
            m.kc = DevBuf::new(0)?;
            m.kc = DevBuf::zeroed(2 * rows * row)?;
            m.vc = DevBuf::new(0)?;
            m.vc = DevBuf::zeroed(2 * rows * row)?;
            m.offset = 0;
            m.pending = false;
        }
        self.kv_cap = rows;
        self.pos = 0;
        self.graphs.clear();
        self.mtp_clear_graphs();
        self.merged_scratch_drop();
        Ok(())
    }

    /// Number of sequences of the KV pool (0: no pool, contiguous KV).
    pub fn kv_seqs(&self) -> usize {
        self.kvp.as_ref().map_or(0, |k| k.tabs.len())
    }

    /// The sequence whose page table the passes use.
    pub fn kv_selected(&self) -> usize {
        self.kvp.as_ref().map_or(0, |k| k.cur)
    }

    /// Makes sequence `i`'s page table the one every pass reads and writes (only the KV: the stepwise backend's
    /// `select` swaps the recurrent state; on its own, restore a light checkpoint of `i` next). Cheap: no copy, no
    /// graph recapture.
    pub fn kv_select(&mut self, i: usize) -> Result<()> {
        let k = self.kvp.as_mut().ok_or_else(|| Error("no paged KV pool (kv_pages_init)".into()))?;
        if i >= k.tabs.len() {
            return Err(Error(format!("sequence {i} of {}", k.tabs.len())));
        }
        k.cur = i;
        Ok(())
    }

    /// KV page size (tokens).
    pub fn kv_page(&self) -> usize {
        KV_PAGE
    }

    /// The selected sequence's KV rows (base 0: pages are mapped through its table; no pool: the whole capacity).
    pub fn kv_region(&self) -> Region {
        match &self.kvp {
            Some(k) => Region { base: 0, len: k.rows(k.cur) },
            None => Region { base: 0, len: self.capacity },
        }
    }

    /// Rows sequence `i` has mapped.
    pub fn kv_mapped(&self, i: usize) -> usize {
        self.kvp.as_ref().map_or(self.capacity, |k| k.rows(i))
    }

    /// Bytes of KV per pool row: the K / V rows of the attention layers, their indexer keys and group keys, and the
    /// MTP layer's K / V when loaded.
    pub fn kv_row_bytes(&self) -> usize {
        crate::context::pages::kv_bytes_per_token(self.kv, self.mtp.is_some())
    }

    /// KV pool occupancy.
    pub fn kv_pool(&self) -> KvPoolInfo {
        let Some(k) = &self.kvp else {
            return KvPoolInfo {
                capacity: self.capacity,
                seqs: vec![Region { base: 0, len: self.capacity }],
                page: KV_PAGE,
                row_bytes: self.kv_row_bytes(),
                ..KvPoolInfo::default()
            };
        };
        KvPoolInfo {
            capacity: k.np() << LP,
            seqs: (0..k.tabs.len()).map(|i| Region { base: 0, len: k.rows(i) }).collect(),
            free_rows: k.free_rows(),
            shared_rows: k.refc.iter().filter(|&&r| r > 1).count() << LP,
            page: KV_PAGE,
            cow_pages: k.cow,
            row_bytes: self.kv_row_bytes(),
        }
    }

    /// Sequence `i`'s device page table (int32, logical page -> physical page).
    pub fn page_table(&self, i: usize) -> Option<u64> {
        self.kvp.as_ref().map(|k| k.tbuf.at(i * k.tab_cap * 4))
    }

    /// Physical pages of sequence `i` (logical order).
    pub fn pages_of(&self, i: usize) -> &[u32] {
        self.kvp.as_ref().map_or(&[], |k| &k.tabs[i])
    }

    /// Device pointer of the selected sequence's page table (0: no pool, contiguous rows): the kernels' `pt`.
    pub(crate) fn kv_pt(&self) -> u64 {
        self.kvp.as_ref().map_or(0, |k| k.tbuf.at(k.cur * k.tab_cap * 4))
    }

    /// The selected sequence's table on the host (None: identity).
    pub(crate) fn kv_tab(&self) -> Option<&[u32]> {
        self.kvp.as_ref().map(|k| &k.tabs[k.cur][..])
    }

    /// Row parameter prm[7] of a pass row: the selected sequence + 1 (its page table in common.cuh g_kv_pt), 0: no
    /// pool (contiguous rows).
    pub(crate) fn kv_prm_pt(&self) -> i32 {
        self.kvp.as_ref().map_or(0, |k| k.cur as i32 + 1)
    }

    /// Points the kernels' page tables (common.cuh g_kv_pt, g_kv_ptcap) at the pool's (after it is made or its tables
    /// grow).
    fn kv_set_globals(&self) -> Result<()> {
        let (t, cap) = self.kvp.as_ref().map_or((0, 0), |k| (k.tbuf.ptr, k.tab_cap as i32));
        let (p, _) = self.cuda.global("g_kv_pt")?;
        crate::device::cuda::copy_h2d(p, &t.to_le_bytes())?;
        let (p, _) = self.cuda.global("g_kv_ptcap")?;
        crate::device::cuda::copy_h2d(p, &cap.to_le_bytes())
    }

    /// Makes the selected sequence hold rows [0, `tokens`): maps free pages (no row ever moves), then copies the shared
    /// pages it is about to write (rows from its position - 1 on: the MTP layer's row lags one position). Ok(false):
    /// the pool has no room (the caller frees another sequence's pages or waits). No pool: Ok(tokens <= capacity).
    pub fn kv_reserve(&mut self, tokens: usize) -> Result<bool> {
        if self.kvp.is_none() {
            return Ok(tokens <= self.capacity);
        }
        let tokens = tokens.min(self.capacity);
        let cur = self.kvp.as_ref().unwrap().cur;
        if !self.kvp.as_mut().unwrap().map(cur, tokens.div_ceil(KV_PAGE))? {
            return Ok(false);
        }
        let from = self.pos.saturating_sub(1);
        if !self.make_private(cur, from, tokens.max(from))? {
            return Ok(false);
        }
        // (the elastic backing (Offload) follows the writes: kv_rows / make_private back the pages they write, so pages
        // reserved and then replaced by a shared prefix cost no VRAM)
        Ok(true)
    }

    /// Frees the selected sequence's pages (its rows are gone; with one sequence nothing changes: the identity table
    /// covers the pool). Offload: the elastic backing above the pages still in use goes back to the expert slots.
    pub fn kv_release(&mut self) {
        if let Some(k) = self.kvp.as_mut() {
            if k.tabs.len() > 1 {
                let cur = k.cur;
                k.unmap_from(cur, 0);
                if let Err(e) = self.kv_trim() {
                    eprintln!("KV pool: trimming the elastic backing failed: {e}");
                }
            }
        }
    }

    /// One more than the highest physical page any sequence maps (None: no pool); also lowers the pool's high-water
    /// mark to it, so the elastic backing ([`Engine::kv_back`]) follows the pages in use again.
    pub(crate) fn kv_pages_live_hi(&mut self) -> Option<usize> {
        let k = self.kvp.as_mut()?;
        let hi = k.refc.iter().rposition(|&r| r > 0).map_or(0, |p| p + 1);
        k.hi = hi;
        Some(hi)
    }

    /// Whether other sequences hold pages of the pool (a reset must keep the pool rows and their backing).
    pub(crate) fn kv_pool_shared(&self) -> bool {
        self.kvp
            .as_ref()
            .is_some_and(|k| k.tabs.len() > 1 && k.tabs.iter().enumerate().any(|(i, t)| i != k.cur && !t.is_empty()))
    }

    /// Before a pass writes rows [from, to) of the selected sequence: its pages mapped, the shared ones among them
    /// copied, the elastic backing grown (no pool: the backing only).
    pub(crate) fn kv_rows(&mut self, from: usize, to: usize) -> Result<()> {
        if to > self.capacity {
            return Err(Error(format!("context full ({} tokens)", self.capacity)));
        }
        let Some(k) = self.kvp.as_mut() else { return self.kv_need(to) };
        let cur = k.cur;
        if !k.map(cur, to.div_ceil(KV_PAGE))? || !self.make_private(cur, from, to)? {
            let p = self.kv_pool();
            return Err(Error(format!(
                "KV pool full: {} rows needed, {} of {} rows free ({} sequences)",
                to,
                p.free_rows,
                p.capacity,
                p.seqs.len()
            )));
        }
        self.kv_back()
    }

    /// Grows the elastic KV backing over every page handed out so far.
    pub(crate) fn kv_back(&mut self) -> Result<()> {
        let hi = self.kvp.as_ref().map_or(0, |k| k.hi);
        self.kv_need((hi << LP).min(self.kv_cap).max(1))
    }

    /// Copies the pages of sequence `i` that hold rows [from, to) and have other owners (copy-on-write). Ok(false): no
    /// free page for a copy.
    pub(crate) fn make_private(&mut self, i: usize, from: usize, to: usize) -> Result<bool> {
        let Some(k) = self.kvp.as_mut() else { return Ok(true) };
        let (p0, p1) = (from >> LP, to.div_ceil(KV_PAGE).min(k.tabs[i].len()));
        let mut pairs = Vec::new();
        for l in p0..p1 {
            let old = k.tabs[i][l] as usize;
            if k.refc[old] <= 1 {
                continue;
            }
            let Some(new) = k.free.pop() else { return Ok(false) };
            k.refc[old] -= 1;
            k.refc[new as usize] = 1;
            k.hi = k.hi.max(new as usize + 1);
            k.tabs[i][l] = new;
            k.cow += 1;
            pairs.push((old as u32, new));
        }
        if pairs.is_empty() {
            return Ok(true);
        }
        self.kv_back()?;
        self.copy_pages(&pairs)?;
        let k = self.kvp.as_ref().unwrap();
        k.upload(i, p0, p1)?;
        Ok(true)
    }

    /// Makes the selected sequence's pages holding rows [from, to) its own (copy-on-write of shared ones). Ok(false):
    /// no free page for a copy.
    pub fn privatize(&mut self, from: usize, to: usize) -> Result<bool> {
        let cur = self.kv_selected();
        self.make_private(cur, from, to)
    }

    /// The pool buffers for [`KvPageCopyP`]: K / V of both heads and group keys per attention layer, then
    /// the MTP layer's K / V.
    fn kv_regions(&self) -> Vec<KvRegion> {
        let row = self.kv.row_bytes();
        let cap = self.kv_cap;
        let r = |base: u64, heads: usize, hstride: usize, pbytes: usize| KvRegion {
            base,
            hstride: hstride as u64,
            heads: heads as i32,
            pbytes: pbytes as i32,
            pad: 0,
        };
        let mut v = Vec::new();
        for s in &self.state {
            // (the raw indexer keys are a ring per sequence, not pool rows)
            if let (Some(kc), Some(vc), Some(kg)) = (&s.kc, &s.vc, &s.kg) {
                v.push(r(kc.ptr, 2, cap * row, KV_PAGE * row));
                v.push(r(vc.ptr, 2, cap * row, KV_PAGE * row));
                v.push(r(kg.ptr, 1, 0, KV_PAGE / RATIO * ID * 2));
            }
        }
        if let Some((kc, vc)) = self.mtp_kv() {
            v.push(r(kc, 2, cap * row, KV_PAGE * row));
            v.push(r(vc, 2, cap * row, KV_PAGE * row));
        }
        v
    }

    /// Copies physical pages (from, to) in every pool buffer (stream-ordered: before the next pass).
    fn copy_pages(&self, pairs: &[(u32, u32)]) -> Result<()> {
        let k = self.kvp.as_ref().unwrap();
        let regs = self.kv_regions();
        let words: Vec<u64> = regs
            .iter()
            .flat_map(|r| [r.base, r.hstride, (r.heads as u32 as u64) | ((r.pbytes as u32 as u64) << 32), 0])
            .collect();
        if regs.len() * 32 > k.regs.len {
            return Err(Error(format!("{} KV pool regions", regs.len())));
        }
        k.regs.write(0, as_bytes(&words))?;
        for c in pairs.chunks(PAIRS_MAX) {
            let pv: Vec<i32> = c.iter().flat_map(|&(a, b)| [a as i32, b as i32]).collect();
            k.pairs.write(0, as_bytes(&pv))?;
            let p = KvPageCopyP { regs: k.regs.ptr, pairs: k.pairs.ptr };
            launch(
                self.cuda.func("kv_page_copy")?,
                [c.len() as u32, regs.len() as u32, 2],
                [256, 1, 1],
                0,
                &self.cuda.stream,
                &p,
            )?;
        }
        // the pair buffer is rewritten by the next call (a synchronous write: ordered after this launch)
        Ok(())
    }

    fn kv_check_src(&self, src: usize, rows: usize) -> Result<()> {
        let k = self.kvp.as_ref().ok_or_else(|| Error("no paged KV pool (kv_pages_init)".into()))?;
        if src >= k.tabs.len() || src == k.cur || rows > k.rows(src) {
            return Err(Error(format!("copy_prefix: sequence {src} does not hold {rows} rows")));
        }
        Ok(())
    }

    /// Makes the selected sequence's rows [0, rows) the same as sequence `src`'s by sharing its pages (refcounted, no
    /// copy; the MTP layer's rows come with them). `rows` must be rows `src` has written (the caller tracks positions).
    /// The selected sequence's recurrent state is not touched (restore a light checkpoint of `src`'s prefix next). The
    /// partial last page is shared too and copied when either sequence writes it.
    pub fn kv_share_prefix(&mut self, src: usize, rows: usize) -> Result<()> {
        self.kv_check_src(src, rows)?;
        let k = self.kvp.as_mut().unwrap();
        let cur = k.cur;
        k.share(src, cur, rows.div_ceil(KV_PAGE))
    }

    /// As [`Engine::copy_prefix`] by copying (P2a, `KvSource::Seq` without sharing): the selected sequence maps pages
    /// of its own for rows [0, rows) and gets a copy of `src`'s (whole pages; one kernel launch per 4096 pages).
    /// Ok(false): not enough free pages (nothing changed).
    pub fn copy_rows(&mut self, src: usize, rows: usize) -> Result<bool> {
        self.kv_check_src(src, rows)?;
        let pages = rows.div_ceil(KV_PAGE);
        let k = self.kvp.as_mut().unwrap();
        let cur = k.cur;
        // its shared pages there get a page of their own, the missing ones are mapped
        let have = k.tabs[cur].len().min(pages);
        let shared = k.tabs[cur][..have].iter().filter(|&&p| k.refc[p as usize] > 1).count();
        if pages - have + shared > k.free.len() {
            return Ok(false);
        }
        for l in 0..have {
            let p = k.tabs[cur][l] as usize;
            if k.refc[p] > 1 {
                k.refc[p] -= 1;
                let new = k.free.pop().unwrap();
                k.refc[new as usize] = 1;
                k.hi = k.hi.max(new as usize + 1);
                k.tabs[cur][l] = new;
            }
        }
        k.upload(cur, 0, have)?;
        k.map(cur, pages)?;
        let pairs: Vec<(u32, u32)> =
            (0..pages).map(|l| (k.tabs[src][l], k.tabs[cur][l])).filter(|(a, b)| a != b).collect();
        self.kv_back()?;
        self.copy_pages(&pairs)?;
        Ok(true)
    }

    /// Device runs (address, bytes) of the selected sequence's logical rows [from, from + n) of `blk` of a
    /// `[blocks][stride][rb]` pool buffer at `base` (pages of `ppr` rows), in order.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn kv_runs(
        &self,
        base: u64,
        blk: usize,
        stride: usize,
        rb: usize,
        ppr: usize,
        from: usize,
        n: usize,
    ) -> Vec<(u64, usize)> {
        let o = base + (blk * stride * rb) as u64;
        phys_runs(self.kv_tab(), ppr, from, n).into_iter().map(|(_, ph, k)| (o + (ph * rb) as u64, k * rb)).collect()
    }

    /// Device runs to host vectors, one per item (its runs concatenated), through the pinned staging buffers.
    pub(crate) fn d2h_items(&mut self, items: &[Vec<(u64, usize)>]) -> Result<Vec<Vec<u8>>> {
        let flat: Vec<(u64, usize)> = items.iter().flatten().copied().collect();
        let mut got = self.d2h_ranges(&flat)?.into_iter();
        Ok(items.iter().map(|runs| runs.iter().flat_map(|_| got.next().unwrap()).collect()).collect())
    }

    /// Host bytes to device runs (each item's bytes split over its runs in order), through the pinned staging
    /// buffers. An item's bytes may be shorter than its runs (its first bytes are written).
    pub(crate) fn h2d_items(&mut self, items: &[(Vec<(u64, usize)>, &[u8])]) -> Result<()> {
        let mut flat: Vec<(u64, &[u8])> = Vec::new();
        for (runs, d) in items {
            let mut o = 0;
            for &(a, n) in runs {
                let k = n.min(d.len() - o);
                if k > 0 {
                    flat.push((a, &d[o..o + k]));
                }
                o += k;
            }
        }
        self.h2d_ranges(&flat)
    }

    /// The selected sequence's page table as an owned copy (None: contiguous rows), for [`Engine::row_chunks`].
    pub(crate) fn kv_tab_owned(&self) -> Option<Vec<u32>> {
        self.kv_tab().map(<[u32]>::to_vec)
    }

    /// Rows sequence `i` has mapped (no pool: 0, the region budget is context/seq.rs's).
    pub(crate) fn kv_mapped_rows(&self, i: usize) -> usize {
        self.kvp.as_ref().map_or(0, |k| k.rows(i))
    }

    /// Swap out (context/swap.rs): unmaps the selected sequence's pages past its leading pages shared with other
    /// sequences; returns the rows kept mapped (0 without a pool of several sequences).
    pub(crate) fn kv_swap_release(&mut self) -> usize {
        let Some(k) = self.kvp.as_mut() else { return 0 };
        if k.tabs.len() < 2 {
            return 0;
        }
        let cur = k.cur;
        let keep = k.tabs[cur].iter().take_while(|&&p| k.refc[p as usize] > 1).count();
        k.unmap_from(cur, keep);
        keep << LP
    }

    /// Rows of the pool to keep through a capacity change: the physical rows in use (no pool / one sequence: the
    /// position, the identity table).
    pub(crate) fn kv_keep_rows(&self) -> usize {
        match &self.kvp {
            Some(k) if k.tabs.len() > 1 => k.refc.iter().rposition(|&r| r > 0).map_or(0, |p| (p + 1) << LP),
            _ => self.pos,
        }
    }

    /// Before a capacity change to `cap` tokens: with several sequences, the pages in use move below the new pool size
    /// (compaction). Err: they do not fit.
    pub(crate) fn kv_pages_resize_begin(&mut self, cap: usize) -> Result<()> {
        let Some(k) = self.kvp.as_mut() else { return Ok(()) };
        if k.tabs.len() == 1 {
            return Ok(());
        }
        let np = cap >> LP;
        let used = k.refc.iter().filter(|&&r| r > 0).count();
        if used > np {
            return Err(Error(format!("{} KV rows in use do not fit {cap} tokens", used << LP)));
        }
        // move every used page >= np to the lowest free page below np
        let mut pairs = Vec::new();
        let mut low: Vec<u32> = (0..np as u32).filter(|&p| k.refc[p as usize] == 0).rev().collect();
        let mut map = std::collections::HashMap::new();
        for p in np..k.np() {
            if k.refc[p] > 0 {
                let to = low.pop().unwrap();
                map.insert(p as u32, to);
                pairs.push((p as u32, to));
            }
        }
        if pairs.is_empty() {
            return Ok(());
        }
        for (&from, &to) in &map {
            k.refc[to as usize] = k.refc[from as usize];
            k.refc[from as usize] = 0;
        }
        for i in 0..k.tabs.len() {
            for p in k.tabs[i].iter_mut() {
                if let Some(&to) = map.get(p) {
                    *p = to;
                }
            }
            let n = k.tabs[i].len();
            k.upload(i, 0, n)?;
        }
        self.copy_pages(&pairs)?;
        self.cuda.stream.sync()
    }

    /// After a capacity change to `cap` tokens: the pool has `cap / 16` pages (one sequence: the identity over them).
    pub(crate) fn kv_pages_resize_end(&mut self, cap: usize) -> Result<()> {
        let Some(k) = self.kvp.as_mut() else { return Ok(()) };
        let np = cap >> LP;
        k.kgl = DevBuf::new(256)?;
        k.kgl = DevBuf::new(cap / RATIO * ID * 2)?;
        if np > k.tab_cap {
            k.tbuf = DevBuf::zeroed(k.tabs.len() * np * 4)?;
            k.tab_cap = np;
        }
        if k.tabs.len() == 1 {
            k.tabs[0].clear();
            k.refc = vec![0; np];
            k.free = (0..np as u32).rev().collect();
            k.hi = 0;
            k.map(0, np)?;
            return self.kv_set_globals();
        }
        k.refc.resize(np, 0);
        k.free = (0..np as u32).rev().filter(|&p| k.refc[p as usize] == 0).collect();
        k.hi = k.hi.min(np);
        for i in 0..k.tabs.len() {
            let n = k.tabs[i].len();
            k.upload(i, 0, n)?;
        }
        self.kv_set_globals()
    }

    /// Prefill: group keys [0, ng) of attention layer state `kg` in logical order (the indexer GEMM's operand): the
    /// buffer itself without a pool, else a gather into the pool's scratch through the selected table.
    pub(crate) fn kv_groups_logical(&self, kg: u64, ng: usize) -> Result<u64> {
        let Some(k) = &self.kvp else { return Ok(kg) };
        let p = KgGatherP { kg, pt: k.tbuf.at(k.cur * k.tab_cap * 4), out: k.kgl.ptr, ng: ng as i32 };
        self.k("kg_gather", [(ng * 16).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &p)?;
        Ok(k.kgl.ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels' ring matches IK_RING: the constant in common.cuh, and every raw indexer key access goes through
    /// `ik_row` (2 writers, 2 readers).
    #[test]
    fn ik_ring_in_kernels() {
        assert!(IK_RING.is_power_of_two());
        let common = include_str!("../../kernels/common.cuh");
        assert!(common.contains(&format!("constexpr int IK_RING = {IK_RING};")));
        let n = |src: &str| src.matches("p.ik[ik_row(").count();
        assert_eq!(n(include_str!("../../kernels/attention.cuh")), 2);
        assert_eq!(n(include_str!("../../kernels/attention_prefill.cuh")), 2);
        assert_eq!(crate::device::kernels::SOURCES.iter().map(|(_, s)| n(s)).sum::<usize>(), 4);
        for (_, src) in crate::device::kernels::SOURCES {
            assert!(!src.contains("p.ik[(size_t)"), "raw indexer key access without the ring mask");
        }
    }

    #[test]
    fn runs_through_a_page_table() {
        // pages of 4 rows: logical pages 0..4 at physical 2, 3, 0, 7
        let pt = [2u32, 3, 0, 7];
        assert_eq!(phys_runs(Some(&pt), 4, 0, 16), vec![(0, 8, 8), (8, 0, 4), (12, 28, 4)]);
        assert_eq!(phys_runs(Some(&pt), 4, 3, 7), vec![(0, 11, 5), (5, 0, 2)]);
        assert_eq!(phys_runs(Some(&pt), 4, 5, 0), vec![]);
        assert_eq!(phys_runs(Some(&pt), 1, 1, 2), vec![(0, 3, 1), (1, 0, 1)]);
        assert_eq!(phys_runs(None, 4, 5, 7), vec![(0, 5, 7)]);
    }

    fn pool(np: usize, seqs: usize) -> KvPages {
        KvPages {
            refc: vec![0; np],
            free: (0..np as u32).rev().collect(),
            tabs: vec![Vec::new(); seqs],
            tbuf: DevBuf { ptr: 0, len: 0, view: true },
            tab_cap: np,
            cur: 0,
            cow: 0,
            hi: 0,
            regs: DevBuf { ptr: 0, len: 0, view: true },
            pairs: DevBuf { ptr: 0, len: 0, view: true },
            kgl: DevBuf { ptr: 0, len: 0, view: true },
        }
    }

    #[test]
    fn refcounts_and_free_list() {
        let mut k = pool(8, 3);
        // the list logic only (map / share upload to a device table)
        let take = |k: &mut KvPages, i: usize, n: usize| {
            for _ in 0..n {
                let p = k.free.pop().unwrap();
                k.refc[p as usize] = 1;
                k.tabs[i].push(p);
            }
        };
        take(&mut k, 0, 3);
        assert_eq!(k.tabs[0], vec![0, 1, 2]);
        take(&mut k, 1, 2);
        assert_eq!(k.tabs[1], vec![3, 4]);
        k.unmap_from(0, 1);
        // freed pages come back lowest first
        assert_eq!(k.free.last(), Some(&1));
        take(&mut k, 2, 2);
        assert_eq!(k.tabs[2], vec![1, 2]);
        k.unmap_from(1, 0);
        k.unmap_from(2, 0);
        k.unmap_from(0, 0);
        let mut f = k.free.clone();
        f.sort();
        assert_eq!(f, (0..8).collect::<Vec<u32>>());
        assert!(k.free.windows(2).all(|w| w[0] > w[1]), "free stack sorted: {:?}", k.free);
    }
}
