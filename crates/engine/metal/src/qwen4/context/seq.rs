//! Several sequences on one engine (time slicing: one sequence runs a work unit at a time).
use crate::qwen4::run::*;

/// A sequence is everything that belongs to one conversation: the KV rows of the attention layers and of the MTP
/// layer (a region of the shared KV pool, below), the indexer keys and pooled group keys, the DeltaNet recurrent and
/// conv states, the PLE conv state, the position and conv parity, the n-gram context, and the penalty state (presence
/// bitmap, ban list, script-switch state, DRY history). The selected sequence's state lives in the engine's usual
/// fields (`state`, `act.ple`, `pos`, `par`, `ngram.ctx`, `pen`), so the decode, prefill and verify code is unchanged;
/// the others are parked. [`Engine::select`] swaps handles (no copies). The recorded command lists (decode ICBs,
/// verify lists, the prefill head) bind the per-sequence buffers, so they are keyed by sequence.
///
/// KV pool (paged): every attention layer keeps ONE K / V buffer laid out [NKV][CAP][row] (CAP = the pool capacity,
/// the kernels' head stride) and a pooled group key buffer [CAP / 4][128]; the MTP layer's K / V are laid out the same
/// way. The pool is cut into pages of P = [`crate::qwen4::context::page_tokens`] tokens (physical page p = rows [p P, p P + P) of
/// every one of these buffers). Each sequence has one page table (logical page -> physical page, shared by all
/// layers), mirrored in a GPU buffer the kernels read (`kv_row` / `kv_grp` in kernels/engine.metal), so no
/// region ever moves: [`Engine::reserve`] maps free pages, any free page serves any sequence. Pages are refcounted:
/// a prefix can be shared between sequences ([`Engine::copy_prefix`] maps the source's pages instead of copying
/// rows); a page with more than one owner is copied before it is written (copy-on-write: only the partial last page
/// of a shared prefix is ever written, by whichever sequence appends there first). With one sequence the table is
/// the identity over the whole pool (the v0.1 layout).
///
/// Region of the KV pool as the callers see it: with pages, `base` is 0 and `len` the rows the sequence has mapped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Region {
    pub base: usize,
    pub len: usize,
}

/// Occupancy of the KV pool.
#[derive(Clone, Debug, Default)]
pub struct PoolInfo {
    /// pool capacity (tokens)
    pub capacity: usize,
    /// per sequence: (rows mapped, tokens in use)
    pub seqs: Vec<(Region, usize)>,
    /// free rows (free pages x page size): rows mapped by several sequences count once
    pub free_rows: usize,
    /// rows of pages mapped by more than one sequence (counted once)
    pub shared_rows: usize,
    /// page size (tokens)
    pub page: usize,
    /// pages copied on write so far
    pub cow_pages: usize,
    /// the beyond-RAM sequence (context/longseq.rs), if one is on: it maps the whole pool as its page cache
    pub long: Option<usize>,
    /// largest context of a beyond-RAM sequence ([`super::EngineOpts::long`]; 0: off)
    pub long_max: usize,
    /// per sequence: it has no buffers of its own yet (a family that makes them at a sequence's first use: Muse); a
    /// new conversation placed there costs memory and a cold start. Empty: none is cold.
    pub cold: Vec<bool>,
}

impl PoolInfo {
    pub fn free(&self) -> usize {
        self.free_rows
    }
}

/// The paged KV pool: refcounts, free list, page tables (host mirror + GPU buffer per sequence).
pub(crate) struct KvPages {
    /// log2 of the page size (tokens)
    pub(crate) lp: usize,
    /// owners of every physical page
    pub(crate) refc: Vec<u32>,
    /// free physical pages (a stack: the lowest id on top)
    pub(crate) free: Vec<u32>,
    /// per sequence: logical page -> physical page
    pub(crate) tabs: Vec<Vec<u32>>,
    /// per sequence: the same as an int32 GPU buffer (shared storage; bound by every attention kernel)
    pub(crate) bufs: Vec<Buffer>,
    /// entries of each GPU table
    pub(crate) tab_cap: usize,
    /// pages copied on write (statistics)
    pub(crate) cow: usize,
}

impl KvPages {
    /// A pool of `cap` tokens for `seqs` sequences; one sequence maps the whole pool (identity table).
    pub(crate) fn new(gpu: &Gpu, cap: usize, seqs: usize) -> Result<KvPages> {
        let lp = crate::qwen4::context::page_log();
        let np = cap >> lp;
        // the GPU tables are sized for 1M tokens (or the pool, if larger): resizing below that keeps their buffers
        let tab_cap = np.max((1 << 20) >> lp);
        let mut bufs = Vec::with_capacity(seqs);
        for _ in 0..seqs {
            bufs.push(gpu.buffer_from(&vec![0i32; tab_cap])?);
        }
        let mut k = KvPages {
            lp,
            refc: vec![0; np],
            free: (0..np as u32).rev().collect(),
            tabs: vec![Vec::new(); seqs],
            bufs,
            tab_cap,
            cow: 0,
        };
        if seqs == 1 {
            k.map(0, np);
        }
        Ok(k)
    }

    pub(crate) fn page(&self) -> usize {
        1 << self.lp
    }

    /// Rows sequence `i` has mapped.
    pub(crate) fn rows(&self, i: usize) -> usize {
        self.tabs[i].len() << self.lp
    }

    /// Maps logical pages of sequence `i` up to `pages` from the free list. false: not enough free pages (nothing
    /// mapped).
    pub(crate) fn map(&mut self, i: usize, pages: usize) -> bool {
        let have = self.tabs[i].len();
        if pages <= have {
            return true;
        }
        if pages - have > self.free.len() || pages > self.tab_cap {
            return false;
        }
        // SAFETY: GPU idle between calls (Engine::pending_copy: the commit copy does not touch page tables); the only
        // view; indexing is bounds checked (pages <= tab_cap, checked above)
        let t = unsafe { self.bufs[i].as_mut_slice::<i32>() };
        for l in have..pages {
            let p = self.free.pop().unwrap();
            self.refc[p as usize] = 1;
            self.tabs[i].push(p);
            t[l] = p as i32;
        }
        true
    }

    /// Drops sequence `i`'s logical pages from `keep` on (their pages return to the free list at refcount 0).
    pub(crate) fn unmap_from(&mut self, i: usize, keep: usize) {
        while self.tabs[i].len() > keep {
            let p = self.tabs[i].pop().unwrap() as usize;
            self.refc[p] -= 1;
            if self.refc[p] == 0 {
                self.free.push(p as u32);
            }
        }
    }

    /// Sequence `dst` maps `src`'s first `pages` pages (its own pages there are dropped first).
    pub(crate) fn share(&mut self, src: usize, dst: usize, pages: usize) {
        let pages = pages.min(self.tabs[src].len());
        // keep dst's pages past the shared ones (it may have reserved room)
        let rest: Vec<u32> = if self.tabs[dst].len() > pages { self.tabs[dst][pages..].to_vec() } else { Vec::new() };
        let mine: Vec<u32> = self.tabs[dst].iter().take(pages).copied().collect();
        self.tabs[dst].clear();
        for p in mine {
            self.refc[p as usize] -= 1;
            if self.refc[p as usize] == 0 {
                self.free.push(p);
            }
        }
        let shared: Vec<u32> = self.tabs[src][..pages].to_vec();
        for &p in &shared {
            self.refc[p as usize] += 1;
        }
        self.tabs[dst] = shared;
        self.tabs[dst].extend(rest);
        let n = self.tabs[dst].len();
        // SAFETY: the caller settled the GPU
        let t = unsafe { self.bufs[dst].as_mut_slice::<i32>() };
        for (l, &p) in self.tabs[dst].iter().enumerate().take(n) {
            t[l] = p as i32;
        }
    }

    /// Free rows of the pool.
    pub(crate) fn free_rows(&self) -> usize {
        self.free.len() << self.lp
    }

    /// Pages in use (shared pages once).
    pub(crate) fn used_pages(&self) -> usize {
        self.refc.iter().filter(|&&r| r > 0).count()
    }

    /// A pool of `np` pages (live resizing; the used pages are below `np`: `Engine::pack_pages`). The GPU tables
    /// grow if needed (their old contents copied).
    pub(crate) fn set_pages(&mut self, gpu: &Gpu, np: usize) -> Result<()> {
        self.refc.resize(np, 0);
        self.free = (0..np as u32).rev().filter(|&p| self.refc[p as usize] == 0).collect();
        if np > self.tab_cap {
            for (i, b) in self.bufs.iter_mut().enumerate() {
                let mut t = vec![0i32; np];
                for (l, &p) in self.tabs[i].iter().enumerate() {
                    t[l] = p as i32;
                }
                *b = gpu.buffer_from(&t)?;
            }
            self.tab_cap = np;
        }
        Ok(())
    }
}

/// A step of [`identity_plan`]: copy physical page `from` to `to`, or swap the contents of two physical pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageMove {
    Copy { from: u32, to: u32 },
    Swap(u32, u32),
}

/// The page moves that bring the logical pages [0, keep) of the page table `tab` (distinct physical pages below
/// `np`, owned by this table only) to the physical pages [0, keep), in order; afterwards the whole pool can be mapped
/// as the identity. The table's pages from `keep` on hold nothing that matters (they are overwritten freely).
pub(crate) fn identity_plan(tab: &[u32], np: usize, keep: usize) -> Vec<PageMove> {
    let keep = keep.min(tab.len());
    // logical -> physical, physical -> logical (of the pages that matter)
    let mut at: Vec<u32> = tab[..keep].to_vec();
    let mut owner: Vec<Option<u32>> = vec![None; np];
    for (l, &p) in at.iter().enumerate() {
        owner[p as usize] = Some(l as u32);
    }
    let mut out = Vec::new();
    for l in 0..keep {
        let cur = at[l];
        if cur as usize == l {
            continue;
        }
        match owner[l] {
            // physical page l is free (or holds nothing that matters)
            None => {
                out.push(PageMove::Copy { from: cur, to: l as u32 });
                owner[cur as usize] = None;
            }
            // it holds logical page k (> l: the pages below l are in place): the two change places
            Some(k) => {
                out.push(PageMove::Swap(cur, l as u32));
                at[k as usize] = cur;
                owner[cur as usize] = Some(k);
            }
        }
        at[l] = l as u32;
        owner[l] = Some(l as u32);
    }
    out
}

/// Runs of consecutive physical rows for the logical rows [from, from + n) of a table `pt` whose pages hold `ppr`
/// rows: (offset from `from`, physical row, rows).
pub(crate) fn phys_runs(pt: &[u32], ppr: usize, from: usize, n: usize) -> Vec<(usize, usize, usize)> {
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

/// Copies the logical rows [from, from + n) of block `blk` of a `[blocks][stride][rb]` buffer to the host.
pub(crate) fn gather_rows(
    b: &Buffer,
    blk: usize,
    stride: usize,
    rb: usize,
    pt: &[u32],
    ppr: usize,
    from: usize,
    n: usize,
) -> Vec<u8> {
    // SAFETY: the GPU is idle (callers settle)
    let s = unsafe { b.as_slice::<u8>() };
    let mut v = vec![0u8; n * rb];
    let o = blk * stride * rb;
    for (d, ph, k) in phys_runs(pt, ppr, from, n) {
        v[d * rb..(d + k) * rb].copy_from_slice(&s[o + ph * rb..o + (ph + k) * rb]);
    }
    v
}

/// Writes host rows (`data`: whole rows) at the logical rows from `from` of block `blk` of a `[blocks][stride][rb]`
/// buffer.
#[allow(clippy::too_many_arguments)]
pub(crate) fn scatter_rows(
    b: &Buffer,
    blk: usize,
    stride: usize,
    rb: usize,
    pt: &[u32],
    ppr: usize,
    from: usize,
    data: &[u8],
) {
    // SAFETY: the GPU is idle (callers settle)
    let s = unsafe { b.as_mut_slice::<u8>() };
    let n = data.len() / rb;
    let o = blk * stride * rb;
    for (d, ph, k) in phys_runs(pt, ppr, from, n) {
        s[o + ph * rb..o + (ph + k) * rb].copy_from_slice(&data[d * rb..(d + k) * rb]);
    }
}

/// The state of a sequence that is not selected.
pub(crate) struct Parked {
    /// per layer: DeltaNet + conv state (attention layers: the pool buffers are not parked, they stay with the
    /// selected sequence's `state`)
    pub(crate) state: Vec<LayerState>,
    pub(crate) ple: [Buffer; 2],
    pub(crate) pos: usize,
    pub(crate) par: usize,
    pub(crate) ctx: Vec<i64>,
    pub(crate) pen: head::Penalty,
    /// the sequence's images (the selected one's are `Engine::rope`)
    pub(crate) rope: ImageSpans,
}

impl Engine {
    /// Number of sequences ([`EngineOpts::seqs`]).
    pub fn seqs(&self) -> usize {
        self.kvp.tabs.len()
    }

    /// The selected sequence.
    pub fn selected(&self) -> usize {
        self.slot
    }

    /// KV page size (tokens).
    pub fn kv_page(&self) -> usize {
        self.kvp.page()
    }

    /// The selected sequence's KV rows (base 0: pages are mapped through its table).
    pub fn region(&self) -> Region {
        Region { base: 0, len: self.kvp.rows(self.slot) }
    }

    /// Rows sequence `i` has mapped.
    pub(crate) fn mapped(&self, i: usize) -> usize {
        self.kvp.rows(i)
    }

    /// Position of sequence `i`.
    pub(crate) fn pos_of(&self, i: usize) -> usize {
        if i == self.slot {
            self.pos
        } else {
            self.parked[i].as_ref().map_or(0, |p| p.pos)
        }
    }

    /// KV pool occupancy (tokens in use = position of each sequence).
    pub fn pool(&self) -> PoolInfo {
        // (a swapped-out sequence reports no rows: the scheduler does not pick it for eviction again)
        let seqs = (0..self.seqs())
            .map(|i| {
                let len = if self.swapped.get(i).is_some_and(|s| s.is_some()) { 0 } else { self.kvp.rows(i) };
                (Region { base: 0, len }, self.pos_of(i))
            })
            .collect();
        let shared = self.kvp.refc.iter().filter(|&&r| r > 1).count() << self.kvp.lp;
        PoolInfo {
            capacity: self.capacity,
            seqs,
            free_rows: self.kvp.free_rows(),
            shared_rows: shared,
            page: self.kvp.page(),
            cow_pages: self.kvp.cow,
            long: self.long.as_ref().map(|_| self.slot),
            long_max: self.long_cfg.as_ref().map_or(0, |c| c.max_tokens),
            // (every sequence's page table is made with the engine)
            cold: Vec::new(),
        }
    }

    /// Sequence `i`'s page table (int32 GPU buffer, logical page -> physical page): what the MTP cache binds.
    pub fn page_table(&self, i: usize) -> &Buffer {
        &self.kvp.bufs[i]
    }

    /// Physical pages of sequence `i` (logical order).
    pub fn pages_of(&self, i: usize) -> &[u32] {
        &self.kvp.tabs[i]
    }

    /// Byte offset of the selected sequence's raw indexer key ring (one ring of `kv::IK_RING` rows per sequence).
    pub(crate) fn ik_offset(&self) -> usize {
        self.slot * crate::qwen4::context::IK_RING * ID_BYTES
    }

    /// K, V, indexer keys, group keys of attention layer state `s` and the selected sequence's page table.
    pub(crate) fn kv_args<'a>(&'a self, s: &'a LayerState) -> [Arg<'a>; 5] {
        [
            Arg { buf: s.kc.as_ref().unwrap(), offset: 0 },
            Arg { buf: s.vc.as_ref().unwrap(), offset: 0 },
            Arg { buf: s.ik.as_ref().unwrap(), offset: self.ik_offset() },
            Arg { buf: s.kg.as_ref().unwrap(), offset: 0 },
            Arg { buf: &self.kvp.bufs[self.slot], offset: 0 },
        ]
    }

    /// The MTP layer's K / V buffers (owned by the backend's MTP cache): paged with the sequences' tables.
    pub fn attach_mtp_kv(&mut self, kc: &Buffer, vc: &Buffer) {
        self.mtp_kv = Some([kc.clone(), vc.clone()]);
    }

    fn new_parked(&self) -> Result<Parked> {
        let cfg = &self.cfg;
        let mut state = Vec::with_capacity(cfg.layers);
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
                let pr = crate::device::mlock::Prio::State;
                state.push(LayerState {
                    st: Some(self.gpu.buffer_prio(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4, pr)?),
                    conv: Some([
                        self.gpu.buffer_prio((cfg.conv_k - 1) * cd * 2, pr)?,
                        self.gpu.buffer_prio((cfg.conv_k - 1) * cd * 2, pr)?,
                    ]),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else {
                state.push(LayerState { st: None, conv: None, kc: None, vc: None, ik: None, kg: None });
            }
        }
        let ple = [self.gpu.buffer(PLE_STATE_ROWS * HC * 2)?, self.gpu.buffer(PLE_STATE_ROWS * HC * 2)?];
        let pen = self.pen.fresh(&self.gpu)?;
        Ok(Parked { state, ple, pos: 0, par: 0, ctx: Vec::new(), pen, rope: ImageSpans::default() })
    }

    /// Makes `slot` the selected sequence: the decode / prefill / verify calls and snapshot / restore / reset act on
    /// it. Cheap (handles are swapped; the first selection of a sequence allocates its recurrent state, ~64 MB).
    pub fn select(&mut self, slot: usize) -> Result<()> {
        if slot >= self.seqs() {
            return Err(Error(format!("sequence {slot} of {}", self.seqs())));
        }
        if slot == self.slot {
            return Ok(());
        }
        if self.long.is_some() {
            // the beyond-RAM sequence maps the whole pool and the tier's state is the engine's: it ends first
            return Err(Error(format!(
                "sequence {} is beyond RAM (SSD tier): release it before selecting sequence {slot}",
                self.slot
            )));
        }
        // (no settle: a pending commit copy writes the outgoing sequence's buffers on the GPU, ordered before the
        // next pass in the queue; CPU readers settle as before)
        let mut inc = match self.parked[slot].take() {
            Some(p) => p,
            None => self.new_parked()?,
        };
        for (a, b) in self.state.iter_mut().zip(inc.state.iter_mut()) {
            // the pool buffers stay with the selected sequence
            b.kc = a.kc.take();
            b.vc = a.vc.take();
            b.ik = a.ik.take();
            b.kg = a.kg.take();
        }
        std::mem::swap(&mut self.state, &mut inc.state);
        std::mem::swap(&mut self.act.ple, &mut inc.ple);
        std::mem::swap(&mut self.pos, &mut inc.pos);
        std::mem::swap(&mut self.par, &mut inc.par);
        std::mem::swap(&mut self.ngram.ctx, &mut inc.ctx);
        std::mem::swap(&mut self.pen, &mut inc.pen);
        std::mem::swap(&mut self.rope, &mut inc.rope);
        self.parked[self.slot] = Some(inc);
        self.slot = slot;
        self.clear_spec();
        Ok(())
    }

    /// Makes the selected sequence hold at least `tokens` rows: maps free pages (no row ever moves), then copies the
    /// shared pages it is about to write (copy-on-write). Ok(false): the pool has no room (the caller frees another
    /// sequence's pages or waits). (Public entry: [`Engine::reserve`], which first brings a swapped-out sequence
    /// back, context/swap.rs.)
    pub(crate) fn reserve_region(&mut self, tokens: usize) -> Result<bool> {
        // (asks past the pool are capped: the decode / prefill calls refuse what does not fit, "context full")
        let tokens = tokens.min(self.capacity);
        let slot = self.slot;
        let pages = tokens.div_ceil(self.kvp.page());
        if !self.kvp.map(slot, pages) {
            return Ok(false);
        }
        // rows the next units write: from the position (- 1: the MTP layer's row lags one position) on
        let from = self.pos.saturating_sub(1);
        self.make_private(slot, from, tokens.max(from))
    }

    /// Copies the pages of sequence `i` that hold rows [from, to) and have other owners (copy-on-write; GPU idle).
    /// Ok(false): no free page for a copy.
    pub(crate) fn make_private(&mut self, i: usize, from: usize, to: usize) -> Result<bool> {
        let lp = self.kvp.lp;
        let (p0, p1) = (from >> lp, to.div_ceil(1 << lp).min(self.kvp.tabs[i].len()));
        for l in p0..p1 {
            let old = self.kvp.tabs[i][l] as usize;
            if self.kvp.refc[old] <= 1 {
                continue;
            }
            let Some(new) = self.kvp.free.pop() else { return Ok(false) };
            self.settle()?;
            self.copy_page(old, new as usize);
            self.kvp.refc[old] -= 1;
            self.kvp.refc[new as usize] = 1;
            self.kvp.tabs[i][l] = new;
            // SAFETY: GPU idle (settled)
            unsafe { self.kvp.bufs[i].as_mut_slice::<i32>()[l] = new as i32 };
            self.kvp.cow += 1;
        }
        Ok(true)
    }

    /// Makes the selected sequence's pages holding rows [from, to) its own (copy-on-write of shared ones). Ok(false):
    /// no free page for a copy.
    pub fn privatize(&mut self, from: usize, to: usize) -> Result<bool> {
        self.make_private(self.slot, from, to)
    }

    /// Copies physical page `from` to `to` in every pool buffer (K / V of both heads, group keys, MTP K / V).
    pub(crate) fn copy_page(&self, from: usize, to: usize) {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let p = self.kvp.page();
        let cp = |b: &Buffer, blocks: usize, stride: usize, rb: usize, ppr: usize| {
            // SAFETY: the GPU is idle (settled)
            let s = unsafe { b.as_mut_slice::<u8>() };
            for k in 0..blocks {
                let o = k * stride * rb;
                s.copy_within(o + from * ppr * rb..o + (from + 1) * ppr * rb, o + to * ppr * rb);
            }
        };
        for s in &self.state {
            if let (Some(kc), Some(vc), Some(kg)) = (&s.kc, &s.vc, &s.kg) {
                cp(kc, NKV, cap, row, p);
                cp(vc, NKV, cap, row, p);
                cp(kg, 1, cap / RATIO, ID_BYTES, p / RATIO);
            }
        }
        if let Some([kc, vc]) = &self.mtp_kv {
            cp(kc, NKV, cap, row, p);
            cp(vc, NKV, cap, row, p);
        }
    }

    /// Swaps physical pages `a` and `b` (a != b) in every pool buffer, as [`Engine::copy_page`] copies (GPU idle).
    pub(crate) fn swap_page(&self, a: usize, b: usize) {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let p = self.kvp.page();
        let (lo, hi) = (a.min(b), a.max(b));
        let sw = |buf: &Buffer, blocks: usize, stride: usize, rb: usize, ppr: usize| {
            // SAFETY: the GPU is idle (settled)
            let s = unsafe { buf.as_mut_slice::<u8>() };
            let n = ppr * rb;
            for k in 0..blocks {
                let o = k * stride * rb;
                let (x, y) = s.split_at_mut(o + hi * n);
                x[o + lo * n..o + (lo + 1) * n].swap_with_slice(&mut y[..n]);
            }
        };
        for s in &self.state {
            if let (Some(kc), Some(vc), Some(kg)) = (&s.kc, &s.vc, &s.kg) {
                sw(kc, NKV, cap, row, p);
                sw(vc, NKV, cap, row, p);
                sw(kg, 1, cap / RATIO, ID_BYTES, p / RATIO);
            }
        }
        if let Some([kc, vc]) = &self.mtp_kv {
            sw(kc, NKV, cap, row, p);
            sw(vc, NKV, cap, row, p);
        }
    }

    /// Maps the whole pool to the selected sequence in order (its page table becomes the identity, as with a single
    /// sequence), moving the pages that hold its first `keep_rows` rows into place; the rest of the pool's content is
    /// not kept. Only while no other sequence holds a page (a beyond-RAM sequence, context/longseq.rs).
    pub(crate) fn identity_pages(&mut self, keep_rows: usize) -> Result<()> {
        let slot = self.slot;
        if (0..self.seqs()).any(|i| i != slot && !self.kvp.tabs[i].is_empty()) {
            return Err(Error("other sequences hold KV pages: they must be released first".into()));
        }
        let np = self.kvp.refc.len();
        let tab = self.kvp.tabs[slot].clone();
        if tab.len() == np && tab.iter().enumerate().all(|(l, &p)| p as usize == l) {
            return Ok(());
        }
        self.settle()?;
        let keep = keep_rows.div_ceil(self.kvp.page()).min(tab.len());
        for m in identity_plan(&tab, np, keep) {
            match m {
                PageMove::Copy { from, to } => self.copy_page(from as usize, to as usize),
                PageMove::Swap(a, b) => self.swap_page(a as usize, b as usize),
            }
        }
        self.kvp.tabs[slot] = (0..np as u32).collect();
        self.kvp.refc.iter_mut().for_each(|r| *r = 1);
        self.kvp.free.clear();
        // SAFETY: GPU idle (settled); the table buffer holds at least the pool's pages
        let t = unsafe { self.kvp.bufs[slot].as_mut_slice::<i32>() };
        for (l, x) in t.iter_mut().enumerate().take(np) {
            *x = l as i32;
        }
        Ok(())
    }

    /// Several sequences: the selected sequence gives all its pages back (after a beyond-RAM sequence ended).
    pub(crate) fn unmap_all(&mut self) {
        if self.seqs() > 1 {
            self.kvp.unmap_from(self.slot, 0);
        }
    }

    /// Makes the selected sequence's rows [0, rows) the same as sequence `src`'s by sharing its pages (refcounted, no
    /// copy; the MTP layer's rows come with them). `rows` <= `src`'s position. The selected sequence's recurrent
    /// state is not touched (restore a light checkpoint of `src`'s prefix next). The partial last page is shared too
    /// and copied when either sequence writes it. A swapped-out source's rows are read from its file instead.
    pub fn copy_prefix(&mut self, src: usize, rows: usize) -> Result<()> {
        if src >= self.seqs() || src == self.slot || rows > self.pos_of(src) || self.long.is_some() {
            return Err(Error(format!("copy_prefix: sequence {src} does not hold {rows} rows")));
        }
        self.settle()?;
        if let Some(r) = self.swapped_prefix(src, rows) {
            // the source is swapped out: its rows come from its file
            let saved = r?;
            if !self.kvp.map(self.slot, rows.div_ceil(self.kvp.page())) || !self.make_private(self.slot, 0, rows)? {
                return Err(Error("copy_prefix: the KV pool is full".into()));
            }
            self.put_rows(self.slot, saved);
            return Ok(());
        }
        let pages = rows.div_ceil(self.kvp.page());
        self.kvp.share(src, self.slot, pages);
        Ok(())
    }

    /// Frees the selected sequence's pages (its context becomes empty, as after [`Engine::reset`]).
    pub fn release(&mut self) {
        self.reset();
        if self.seqs() > 1 {
            self.kvp.unmap_from(self.slot, 0);
        }
    }

    /// The logical rows [0, rows) of sequence `i` in every pool buffer, to the host (K / V of both heads and the
    /// group keys per attention layer, then the MTP K / V): the swap / persist file layout. GPU idle.
    pub(crate) fn save_rows(&self, i: usize, rows: usize) -> Vec<Vec<u8>> {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let p = self.kvp.page();
        let pt = &self.kvp.tabs[i];
        let mut out = Vec::new();
        for s in &self.state {
            if let (Some(kc), Some(vc), Some(kg)) = (&s.kc, &s.vc, &s.kg) {
                for b in [kc, vc] {
                    for h in 0..NKV {
                        out.push(gather_rows(b, h, cap, row, pt, p, 0, rows));
                    }
                }
                out.push(gather_rows(kg, 0, cap / RATIO, ID_BYTES, pt, p / RATIO, 0, rows.div_ceil(RATIO)));
            }
        }
        if let Some([kc, vc]) = &self.mtp_kv {
            for b in [kc, vc] {
                for h in 0..NKV {
                    out.push(gather_rows(b, h, cap, row, pt, p, 0, rows));
                }
            }
        }
        out
    }

    /// Writes rows saved by [`Engine::save_rows`] at the logical rows from 0 of sequence `i` (mapped and private).
    pub(crate) fn put_rows(&self, i: usize, saved: Vec<Vec<u8>>) {
        self.put_rows_from(i, saved, 0);
    }

    /// As [`Engine::put_rows`], skipping the first `skip` rows (a multiple of the page size: pages kept mapped).
    pub(crate) fn put_rows_from(&self, i: usize, saved: Vec<Vec<u8>>, skip: usize) {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let p = self.kvp.page();
        let pt = &self.kvp.tabs[i];
        let mut it = saved.into_iter();
        let put = |b: &Buffer, blk: usize, stride: usize, rb: usize, ppr: usize, d: Vec<u8>| {
            let k = if ppr == p { skip } else { skip / RATIO };
            if d.len() > k * rb {
                scatter_rows(b, blk, stride, rb, pt, ppr, k, &d[k * rb..]);
            }
        };
        for s in &self.state {
            if let (Some(kc), Some(vc), Some(kg)) = (&s.kc, &s.vc, &s.kg) {
                for b in [kc, vc] {
                    for h in 0..NKV {
                        put(b, h, cap, row, p, it.next().unwrap());
                    }
                }
                put(kg, 0, cap / RATIO, ID_BYTES, p / RATIO, it.next().unwrap());
            }
        }
        if let Some([kc, vc]) = &self.mtp_kv {
            for b in [kc, vc] {
                for h in 0..NKV {
                    put(b, h, cap, row, p, it.next().unwrap());
                }
            }
        }
    }
}

impl Engine {
    /// Live context resizing: [`Engine::resize`] changes the KV capacity without reloading the model.
    ///
    /// Everything sized by the capacity is replaced one buffer at a time while the GPU is idle: the K / V caches of the 10
    /// attention layers, their indexer keys and pooled group keys (rows [0, pos) copied, see [`Gpu::regrow`]), and the
    /// score scratch of decode, the verify pass and the prefill chunk (not copied). The kernels that take the capacity
    /// as a template argument (`CAP`) are compiled for the new value (the old ones stay built, so going back costs
    /// nothing), and the recorded decode / verify command lists are dropped (they hold the old buffers; re-recorded on
    /// first use). DeltaNet, conv and PLE states do not depend on the capacity and are untouched. The MTP head and its
    /// cache live in the backend: `MtpHead::set_capacity`, `MtpCache::resize`.
    ///
    /// Transient memory: the new size plus the one old buffer being copied (each old buffer is freed right after its
    /// copy; the chunk score matrix, which holds no state, is freed before its replacement is allocated).
    /// KV capacity `capacity` (rounded up to a multiple of 2048, as at load), keeping the context: rows [0, pos)
    /// of every cache are copied, recurrent states are untouched, so decoding continues exactly as if the engine had
    /// been loaded with the new capacity. Refused below the live length (`pos`). On an error the engine is back at
    /// its previous capacity. Returns the new capacity.
    pub fn resize(&mut self, capacity: usize) -> Result<usize> {
        if self.long.is_some() {
            return Err(Error("a long (SSD tier) conversation is active: resize after it ends".into()));
        }
        let cap = capacity.div_ceil(BLOCK) * BLOCK;
        let used = if self.seqs() == 1 { self.pos } else { self.kvp.used_pages() << self.kvp.lp };
        if cap == 0 || cap < used {
            return Err(Error(format!("capacity {cap} is below the {used} tokens of the live context")));
        }
        let old = self.capacity;
        if let Err(e) = self.set_capacity(cap) {
            // every step of set_capacity is per buffer and idempotent: redoing the old capacity restores it
            if let Err(e2) = self.set_capacity(old) {
                panic!("context resize to {cap} failed ({e}) and could not be undone ({e2})");
            }
            return Err(e);
        }
        Ok(cap)
    }

    fn set_capacity(&mut self, cap: usize) -> Result<()> {
        self.settle()?;
        // kernels first (nothing changed yet if a compile fails)
        let missing: Vec<(&'static str, TArgs)> =
            cap_kernels(cap, self.kv).into_iter().filter(|(src, t)| !self.pidx.contains_key(&pkey(src, t))).collect();
        if !missing.is_empty() {
            let insts: Vec<Instance> = missing.iter().map(|(src, t)| spec(src).instance(t, &[])).collect();
            for ((src, t), p) in missing.iter().zip(specs::build(&self.gpu, &insts)?) {
                self.pidx.insert(pkey(src, t), self.pipes.len());
                self.pipes.push(p);
            }
        }
        if let Some(pf) = self.pf.as_mut() {
            pf.pre.set_capacity(&self.gpu, cap)?;
        }
        self.verify_set_capacity(cap)?;
        // recorded lists retain the old buffers
        self.icbs.clear();
        // pages in use move below the new capacity first (shrinking), then rows [0, end of the highest used page)
        // are kept
        if self.seqs() == 1 {
            let np = cap >> self.kvp.lp;
            self.kvp.unmap_from(0, np.min(self.kvp.tabs[0].len()));
        } else {
            self.pack_pages(cap >> self.kvp.lp);
        }
        let gpu = &self.gpu;
        let state = crate::device::mlock::Prio::State;
        if let Some(n) = gpu.regrow(&self.act.sc, 1, cap / RATIO, 4, 0, crate::device::mlock::Prio::Hot)? {
            self.act.sc = n;
        }
        if let Some(pf) = self.pf.as_mut() {
            // [rows][cap / 4] f32, no state: freed before the new one is allocated
            let bytes = pf.c.rows * (cap / RATIO) * 4;
            if pf.c.lsc.len() != bytes {
                let old = std::mem::replace(&mut pf.c.lsc, gpu.buffer(4)?);
                gpu.unpin(&old);
                gpu.sync_residency();
                drop(old);
                pf.c.lsc = gpu.buffer_prio(bytes, state)?;
            }
        }
        let (pos, row) = (self.pool_end(), self.kv.row_bytes());
        for s in self.state.iter_mut() {
            // K, V: [2][cap][row]; pooled group keys [cap / RATIO][ID] fp16 (the raw indexer key rings do not depend on
            // the capacity)
            for (b, blocks, rows, rb, keep) in [
                (&mut s.kc, NKV, cap, row, pos),
                (&mut s.vc, NKV, cap, row, pos),
                (&mut s.kg, 1, cap / RATIO, ID_BYTES, pos / RATIO),
            ] {
                if let Some(b) = b.as_mut() {
                    if let Some(n) = gpu.regrow(b, blocks, rows, rb, keep, state)? {
                        *b = n;
                    }
                }
            }
        }
        self.capacity = cap;
        self.kvp.set_pages(&self.gpu, cap >> self.kvp.lp)?;
        if self.seqs() == 1 {
            self.kvp.map(0, cap >> self.kvp.lp);
        }
        self.gpu.sync_residency();
        Ok(())
    }

    /// Rows of the pool in use: the end of the highest mapped page (the MTP cache keeps them too on a resize).
    pub fn pool_end(&self) -> usize {
        if self.seqs() == 1 {
            return self.pos;
        }
        let top = self.kvp.tabs.iter().flatten().map(|&p| p as usize + 1).max().unwrap_or(0);
        top << self.kvp.lp
    }

    /// Moves the used pages with ids >= `np` to free ids below it (every pool buffer; GPU idle), updating the tables.
    fn pack_pages(&mut self, np: usize) {
        let mut low_free: Vec<u32> = self.kvp.free.iter().copied().filter(|&p| (p as usize) < np).collect();
        low_free.sort_unstable_by(|a, b| b.cmp(a));
        let mut remap = std::collections::HashMap::new();
        for i in 0..self.seqs() {
            for l in 0..self.kvp.tabs[i].len() {
                let p = self.kvp.tabs[i][l];
                if (p as usize) < np {
                    continue;
                }
                let q = *remap.entry(p).or_insert_with(|| {
                    let q = low_free.pop().expect("pack_pages: fewer free pages than used ones");
                    self.copy_page(p as usize, q as usize);
                    q
                });
                self.kvp.tabs[i][l] = q;
                // SAFETY: GPU idle (settled)
                unsafe { self.kvp.bufs[i].as_mut_slice::<i32>()[l] = q as i32 };
            }
        }
        for (p, q) in remap {
            self.kvp.refc[q as usize] = self.kvp.refc[p as usize];
            self.kvp.refc[p as usize] = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{identity_plan, phys_runs, PageMove};

    /// Applies the plan to a simulated pool (physical page -> the logical page whose rows it holds) and checks that
    /// the kept pages end up in order.
    fn check_identity(tab: &[u32], np: usize, keep: usize) {
        let mut pool: Vec<Option<u32>> = vec![None; np];
        for (l, &p) in tab.iter().enumerate() {
            pool[p as usize] = Some(l as u32);
        }
        let plan = identity_plan(tab, np, keep);
        for m in &plan {
            match *m {
                PageMove::Copy { from, to } => pool[to as usize] = pool[from as usize],
                PageMove::Swap(a, b) => pool.swap(a as usize, b as usize),
            }
        }
        for (l, p) in pool.iter().enumerate().take(keep.min(tab.len())) {
            assert_eq!(*p, Some(l as u32), "tab {tab:?} keep {keep}: plan {plan:?} gave {pool:?}");
        }
        // at most one move per page out of place
        assert!(plan.len() <= tab.iter().enumerate().filter(|(l, &p)| p as usize != *l).count());
    }

    #[test]
    fn pages_put_in_order() {
        // already in order: nothing to do
        assert!(identity_plan(&[0, 1, 2], 8, 3).is_empty());
        // a cycle, a free target, a page that matters only below `keep`, the whole pool mapped
        check_identity(&[2, 0, 1], 3, 3);
        check_identity(&[5, 6, 7], 8, 3);
        check_identity(&[1, 0, 3, 2], 6, 2);
        check_identity(&[3, 2, 1, 0], 4, 4);
        check_identity(&[7, 3, 0, 5, 1, 6, 2, 4], 8, 8);
        check_identity(&[7, 3, 0, 5, 1, 6, 2, 4], 9, 5);
        check_identity(&[4, 0], 5, 0);
        // pseudo-random tables (a permutation of the pool, cut to a prefix)
        let mut x = 0x2545f491u64;
        for _ in 0..300 {
            let np = 1 + (x % 40) as usize;
            let mut perm: Vec<u32> = (0..np as u32).collect();
            for i in (1..np).rev() {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                perm.swap(i, (x % (i as u64 + 1)) as usize);
            }
            let len = (x as usize >> 8) % (np + 1);
            let keep = (x as usize >> 16) % (len + 1);
            check_identity(&perm[..len], np, keep);
        }
    }

    #[test]
    fn runs_through_a_page_table() {
        // pages of 4 rows: logical pages 0..4 at physical 2, 3, 0, 7
        let pt = [2u32, 3, 0, 7];
        // whole pages 0-1 are physically adjacent (one run), then page 2, then page 3
        assert_eq!(phys_runs(&pt, 4, 0, 16), vec![(0, 8, 8), (8, 0, 4), (12, 28, 4)]);
        // partial first and last pages
        assert_eq!(phys_runs(&pt, 4, 3, 7), vec![(0, 11, 5), (5, 0, 2)]);
        assert_eq!(phys_runs(&pt, 4, 5, 0), vec![]);
        // group keys: pages of 1 group
        assert_eq!(phys_runs(&pt, 1, 1, 2), vec![(0, 3, 1), (1, 0, 1)]);
    }
}
