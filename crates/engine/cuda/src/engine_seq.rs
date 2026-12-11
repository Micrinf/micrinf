// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Several sequences on one engine (time slicing: one sequence runs a work unit at a time; merged decode passes take
//! one row of several). The CUDA counterpart of micrinf-engine's engine/seq.rs.
//!
//! # Contract
//!
//! **State per sequence.** A sequence is everything that belongs to one conversation: the DeltaNet state slots and
//! conv state slots of every linear layer, the KV cache of every attention layer (K, V, raw indexer keys, pooled
//! group keys), the PLE conv state slots, the position (`pos`) and the current state slots (`scur`, `ccur`), the
//! n-gram context, the response state of the penalties (presence bitmap, script-switch state, banned tokens, the
//! repetition guard: [`batch::Resp`]), and, with the MTP head, its K / V cache, row count, pending row and pending
//! bus. The selected sequence's state lives in the engine's usual fields (`state`, `act.ple`, `pos`, `scur`,
//! `ccur`, `ngram.ctx`, the penalty fields, `mtp`), so the decode, verify, prefill and MTP code is unchanged; the
//! others are [`Parked`]. [`Engine::select`] swaps handles (no copies, except the 16 KB MTP pending bus).
//!
//! **KV addressing.** Every pass reads the cache pointers from the per-row state table (`act.inp` at `INP_TAB`;
//! entry `li` of an attention layer = `[kc, vc, ik, kg]`, written by `prep_rows` from the selected sequence), and the
//! MTP head from its own table (`Mtp::inp` at `MTP_TAB` = `[kc, vc, 0, 0]`). Recurrent state pointers were already
//! table-driven. So the captured CUDA graphs bake no per-sequence pointer and one graph set serves every sequence.
//! The prefill (eager launches) reads the selected sequence's buffers directly. Every sequence's buffers have the
//! engine's capacity as their row stride (`cap` is a kernel argument baked into the graphs).
//!
//! **KV pool (P1).** Each sequence owns a region of `capacity` rows (its own buffers, allocated by
//! [`Engine::seq_init`]); the pool is a token budget over the regions ([`Engine::reserve_region`],
//! [`Engine::release`], [`Engine::pool`]): `pool = seqs * capacity` unless `EngineOpts::kv_pool` (or
//! `MICRINF_KV_POOL`) caps it.
//! With the Offload strategy's elastic KV each region is a VMM reservation backed only for the positions in use
//! (`kv_need`, taking VRAM from the expert slots; a reset gives it back), and the pool defaults to one capacity
//! shared by the sequences: the VRAM the KV can take stays the single-sequence plan's.
//!
//! # Hook points for the later phases
//!
//! - **Checkpoints / prefix sharing (P2).** Light checkpoints are [`Engine::snapshot_state`] (recurrent state only)
//!   restored with [`Engine::restore_state`] over the rows of a [`KvSrc`]: `Live` (rows already in this sequence's
//!   region), `Snap` (a full [`Snapshot`]'s rows), `Seq(j)` (sequence j's rows: [`Engine::copy_prefix`], a d2d copy
//!   in P2a, shared pages in P2b). P2b replaces the per-sequence regions with a paged pool: `reserve_region`,
//!   `release`, `pool`, `copy_prefix` and the table entries are the only places that know the layout (the kernels
//!   get a page table instead of `[kc, vc, ik, kg]`).
//! - **Swap / persist (P5, engine_swap.rs).** The selected sequence's swap file is `swap.cur`, parked with the rest
//!   of its state (`Parked::swap`). [`Engine::swap_out`] streams its rows `[0, pos)` to a file and returns its rows
//!   to the pool budget (its state stays); [`Engine::reserve`] brings them back before anything reads them; reset /
//!   release / a full restore drop the file. Persisted conversations use the same streaming (`persist`,
//!   `load_persisted`). Only `row_chunks` / `ik_row` (engine_swap.rs) know where the rows live.
use super::*;

/// Sequences by default with the Resident strategy (requests served at once).
pub const DEFAULT_SEQS: usize = 4;
/// Sequences by default on [`Engine::many_sm`] GPUs: on an A100 8 requests at once gave 467 tok/s in total against 354
/// with 4 (fewer when the memory does not hold them).
pub const MANY_SM_SEQS: usize = 8;

/// Where [`Engine::restore_state`] takes the KV rows of a light checkpoint from (engine_ckpt.rs).
pub use super::ckpt::KvSrc;

/// MTP head state of a sequence that is not selected.
pub(super) struct MtpParked {
    pub(super) kc: DevBuf,
    pub(super) vc: DevBuf,
    /// the pending prompt row's bus (copied into / out of `Mtp::pend`, whose pointer the graphs hold)
    pub(super) pend: DevBuf,
    pub(super) offset: usize,
    pub(super) pending: bool,
}

/// The state of a sequence that is not selected (see the module doc).
pub(super) struct Parked {
    pub(super) state: Vec<LayerState>,
    pub(super) ple: Vec<DevBuf>,
    pub(super) pos: usize,
    pub(super) scur: usize,
    pub(super) ccur: usize,
    pub(super) ctx: Vec<i64>,
    pub(super) resp: batch::Resp,
    pub(super) mtp: Option<MtpParked>,
    /// its swap file when its KV is swapped out (engine_swap.rs)
    pub(super) swap: Option<swap::Swapped>,
    /// Offload: the sequence's elastic KV ranges (swapped in by `select`)
    pub(super) kv_el: Option<KvElastic>,
}

/// The sequences of an engine.
pub(super) struct Seqs {
    /// the selected sequence
    pub(super) slot: usize,
    /// per sequence: its parked state (None: the selected one, or not allocated)
    pub(super) parked: Vec<Option<Parked>>,
    /// per sequence: rows reserved in the pool
    pub(super) rows: Vec<usize>,
    /// pool capacity (tokens; 0 = sequences x capacity)
    pub(super) pool: usize,
    /// scratch for swapping the MTP pending bus
    pub(super) tmp: Option<DevBuf>,
}

impl Seqs {
    pub(super) fn one() -> Seqs {
        Seqs { slot: 0, parked: vec![None], rows: vec![0], pool: 0, tmp: None }
    }
}

/// Occupancy of the KV pool.
#[derive(Clone, Debug, Default)]
pub struct PoolInfo {
    /// pool capacity (tokens)
    pub capacity: usize,
    /// per sequence: (rows reserved, tokens in use)
    pub seqs: Vec<(usize, usize)>,
    /// rows not reserved by any sequence
    pub free_rows: usize,
    /// rows of pages mapped by more than one sequence, counted once (paged KV pool; 0 with regions)
    pub shared_rows: usize,
    /// Offload: device bytes backing the elastic KV of every sequence (0 without elastic KV)
    pub backed_bytes: usize,
}

/// Sequences by default with the Offload strategy: two requests at once, time-sliced (one sequence's pass at a time,
/// no merged passes: under Offload a pass costs its experts' PCIe / CPU time, so merging saves little), sharing one
/// capacity of elastic KV (MICRINF_OFFLOAD_SEQS overrides).
pub const OFFLOAD_SEQS: usize = 2;

/// Device bytes of one further sequence with the Offload strategy's elastic KV: its recurrent state slots, indexer key
/// ring, PLE slots and MTP rows, plus one KV step (K, V, group keys) backed at its first pass (the rest of its KV is
/// backed as it fills, from the shared pool).
/// `pooled`: its KV rows are pages of the shared pool (no ranges of its own: recurrent state, ring and PLE only).
pub fn seq_bytes_elastic(
    cfg: &Config,
    cap: usize,
    nds: usize,
    ncs: usize,
    mtp: bool,
    kv: KvCache,
    pooled: bool,
) -> usize {
    let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
    let lin = cfg.linear.iter().filter(|&&l| l).count();
    let attn = cfg.layers - lin;
    let own = if pooled { 0 } else { KV_STEP / 4 * 256 + KV_STEP * 2 * 2 * kv.row_bytes() };
    lin * (nds * cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4 + ncs * (cfg.conv_k - 1) * cd * 2)
        + attn * (crate::kv::IK_RING * 256 + own)
        + ncs * 9 * HC * 2
        + if mtp && !pooled { 2 * 2 * cap * kv.row_bytes() + HC * 2 } else { 0 }
}

/// Device bytes of one sequence's state beyond the first (KV region, recurrent state slots, PLE slots, MTP cache).
pub fn seq_bytes(cfg: &Config, kv: KvCache, cap: usize, nds: usize, ncs: usize, mtp: bool) -> usize {
    let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
    let lin = cfg.linear.iter().filter(|&&l| l).count();
    let attn = cfg.layers - lin;
    let row = kv.row_bytes();
    lin * (nds * cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4 + ncs * (cfg.conv_k - 1) * cd * 2)
        + attn * (2 * 2 * cap * row + cap / 4 * 256)
        + crate::kv::ik_ring_bytes(1)
        + ncs * 9 * HC * 2
        + if mtp { 2 * 2 * cap * row + HC * 2 } else { 0 }
}

impl Engine {
    /// Rows of a prefill chunk (0: no chunked prefill).
    pub fn chunk_rows(&self) -> usize {
        self.pf_rows()
    }

    /// The Offload strategy (experts streamed from host memory) is in use.
    pub fn offload(&self) -> bool {
        self.off.is_some()
    }

    /// A discrete GPU with many SMs running Resident (A100 class: 80+ SMs): the policies tuned for it (merged MTP
    /// passes) instead of Thor's (20 SMs, unified memory) or the Offload strategy's (RTX 30xx).
    pub fn many_sm(&self) -> bool {
        self.off.is_none() && !self.cuda.integrated && self.cuda.sms >= 80
    }

    /// Number of sequences.
    pub fn seqs(&self) -> usize {
        self.seqs.parked.len()
    }

    /// The selected sequence.
    pub fn selected(&self) -> usize {
        self.seqs.slot
    }

    /// Makes the engine hold `n` sequences (allocates the state of sequences 1.., each a region of `capacity` rows),
    /// fewer when the memory does not hold them (at least 1); 0: by the strategy ([`DEFAULT_SEQS`] Resident,
    /// [`OFFLOAD_SEQS`] Offload). Sequence 0 is the engine's own state. With the Offload strategy's elastic KV a
    /// further sequence costs its recurrent state, indexer key ring and group keys (taken from the expert slots); its
    /// KV is backed as it fills, and `pool` 0 means one capacity shared by all. Returns the sequences.
    pub fn seq_init(&mut self, n: usize, pool: usize) -> Result<usize> {
        let mut n = if n == 0 {
            if self.off.is_some() {
                std::env::var("MICRINF_OFFLOAD_SEQS").ok().and_then(|v| v.parse().ok()).unwrap_or(OFFLOAD_SEQS).max(1)
            } else if self.many_sm() {
                MANY_SM_SEQS
            } else {
                DEFAULT_SEQS
            }
        } else {
            n
        };
        // MICRINF_KV_POOL=<tokens>: a pool smaller than sequences x capacity (idle sequences are swapped out sooner)
        let pool = match std::env::var("MICRINF_KV_POOL").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(p) if pool == 0 => p,
            _ => pool,
        };
        if n > 1 && !table_kv() {
            eprintln!("sequences: 1 (MICRINF_TABLE_KV=0 bakes the caches into the graphs)");
            n = 1;
        }
        if self.seqs.slot != 0 {
            return Err(Error("seq_init with a sequence other than 0 selected".into()));
        }
        if self.kv_el.is_some() {
            return self.seq_init_elastic(n, pool);
        }
        let per = seq_bytes(&self.cfg, self.kv, self.capacity, self.nds, self.ncs, self.mtp.is_some());
        let (mut free, _) = self.cuda.mem_info()?;
        if self.cuda.integrated {
            // unified memory: the page cache the kernel gives back counts (as batch_init)
            free = free.max(crate::hw::effective_available().saturating_sub(crate::hw::os_headroom()) as usize);
        }
        let fit = 1 + free.saturating_sub(2 << 30) / per.max(1);
        if fit < n {
            eprintln!(
                "sequences: {n} requested, {fit} fit ({:.2} GB each, {:.2} GB free, 2 GB kept)",
                per as f64 / 1e9,
                free as f64 / 1e9
            );
            n = fit;
        }
        let vw = self.vocab_a.div_ceil(32);
        // the paged KV pool (engine_pages.rs: one pool of pages for every sequence, prefixes shared) unless
        // MICRINF_KV_PAGED=0 (a region of `capacity` rows per sequence, prefixes copied)
        // (again: the earlier sequences and pool go)
        self.seqs = Seqs::one();
        self.kv_pages_init(0)?;
        if self.kv_cap != self.capacity {
            self.kv_pool_alloc(self.capacity)?;
        }
        let paged = n > 1 && self.kv_el.is_none() && std::env::var("MICRINF_KV_PAGED").map_or(true, |v| v != "0");
        if paged {
            let rows = if pool > 0 { pool.max(self.capacity) } else { n * self.capacity };
            self.kv_pool_alloc(rows.div_ceil(2048) * 2048)?;
            self.kv_pages_init(n)?;
        }
        let mut parked: Vec<Option<Parked>> = vec![None];
        for _ in 1..n {
            parked.push(Some(self.new_parked(vw, paged)?));
        }
        let tmp = if n > 1 && self.mtp.is_some() { Some(DevBuf::new(HC * 2)?) } else { None };
        self.seqs = Seqs { slot: 0, parked, rows: vec![0; n], pool, tmp };
        if n > 1 && paged {
            eprintln!(
                "sequences: {n} of up to {} tokens over a paged KV pool of {} tokens ({:.2} GB, {}-token pages)",
                self.capacity,
                self.kv_cap,
                (self.kv_cap * self.kv_row_bytes()) as f64 / 1e9,
                KV_PAGE
            );
        } else if n > 1 {
            eprintln!("sequences: {n} of {} tokens ({:.2} GB each beyond the first)", self.capacity, per as f64 / 1e9);
        }
        Ok(n)
    }

    /// After a resize: the parked sequences' regions at the new capacity (they are empty: `resize` checked).
    pub(super) fn seq_regions_renew(&mut self) -> Result<()> {
        let vw = self.vocab_a.div_ceil(32);
        for i in 0..self.seqs() {
            if self.seqs.parked[i].take().is_some() {
                self.seqs.parked[i] = Some(self.new_parked(vw, false)?);
                self.seqs.rows[i] = 0;
            }
        }
        Ok(())
    }

    /// [`Engine::seq_init`] with the Offload strategy's elastic KV (regions, no paged pool). The further sequences'
    /// state is allocated when they are first selected ([`Engine::select`]): every MB of it comes from the expert
    /// slots (RTX 3080: ~1 % decode per 100 MB), so one request at a time costs nothing.
    /// With several sequences the KV is the paged pool (engine_pages.rs) over the elastic ranges of one capacity:
    /// prefixes shared by page, the backing grows with the highest page handed out and shrinks when the top pages
    /// free (`kv_trim`); MICRINF_KV_PAGED=0: a region of elastic ranges per sequence (prefixes copied).
    fn seq_init_elastic(&mut self, n: usize, pool: usize) -> Result<usize> {
        let paged = n > 1 && std::env::var("MICRINF_KV_PAGED").map_or(true, |v| v != "0");
        let per = seq_bytes_elastic(&self.cfg, self.capacity, self.nds, self.ncs, self.mtp.is_some(), self.kv, paged);
        self.seqs = Seqs::one();
        self.kv_pages_init(0)?;
        if paged {
            // (the pool rows are the capacity: the elastic ranges as they are)
            self.kv_pool_alloc(self.kv_cap)?;
            self.kv_pages_init(n)?;
            // the backing so far covered sequence 0's identity rows: the pages start empty
            self.kv_trim()?;
        }
        let parked: Vec<Option<Parked>> = (0..n).map(|_| None).collect();
        let tmp = if n > 1 && self.mtp.is_some() { Some(DevBuf::new(HC * 2)?) } else { None };
        // the pool: one capacity shared (the KV the load plan sized the slot pool for), unless asked otherwise
        let pool = if pool == 0 || paged { self.capacity } else { pool };
        self.seqs = Seqs { slot: 0, parked, rows: vec![0; n], pool, tmp };
        if n > 1 {
            eprintln!(
                "sequences: {n} sharing a KV pool of {pool} tokens ({}elastic: backed as used, from the expert slots; {:.2} GB of state each beyond the first, allocated at its first use)",
                if paged { "16-token pages, prefixes shared; " } else { "" },
                per as f64 / 1e9
            );
        }
        Ok(n)
    }

    /// A new sequence's state; `pooled`: its KV rows live in the paged pool (no buffers of its own).
    fn new_parked(&self, vw: usize, pooled: bool) -> Result<Parked> {
        let cfg = &self.cfg;
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        // Offload: the K / V ranges are VMM reservations (views), backed when the sequence fills them
        let (kv_el, mut el_views) = match self.kv_el {
            Some(_) if !pooled => {
                let (k, v) = self.kv_el_new()?;
                (Some(k), v.into_iter())
            }
            _ => (None, Vec::new().into_iter()),
        };
        let mut state = Vec::with_capacity(cfg.layers);
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                state.push(LayerState {
                    st: Some(
                        (0..self.nds)
                            .map(|_| DevBuf::zeroed(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4))
                            .collect::<Result<Vec<_>>>()?,
                    ),
                    conv: Some(
                        (0..self.ncs).map(|_| DevBuf::zeroed((cfg.conv_k - 1) * cd * 2)).collect::<Result<Vec<_>>>()?,
                    ),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else if pooled {
                // (the K / V / group-key rows are the pool's; the raw indexer keys a ring of its own, kv.rs)
                state.push(LayerState {
                    st: None,
                    conv: None,
                    kc: None,
                    vc: None,
                    ik: Some(DevBuf::zeroed(crate::kv::IK_RING * 128 * 2)?),
                    kg: None,
                });
            } else if let Some([kc, vc, kg]) = el_views.next() {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    kc: Some(kc),
                    vc: Some(vc),
                    ik: Some(DevBuf::zeroed(crate::kv::IK_RING * 128 * 2)?),
                    kg: Some(kg),
                });
            } else {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    kc: Some(DevBuf::zeroed(2 * cap * row)?),
                    vc: Some(DevBuf::zeroed(2 * cap * row)?),
                    // raw indexer keys: a ring of IK_RING rows per sequence (kv.rs)
                    ik: Some(DevBuf::zeroed(crate::kv::IK_RING * 128 * 2)?),
                    kg: Some(DevBuf::zeroed(cap / 4 * 128 * 2)?),
                });
            }
        }
        let ple = (0..self.ncs).map(|_| DevBuf::zeroed(9 * HC * 2)).collect::<Result<Vec<_>>>()?;
        let mtp = match &self.mtp {
            // (pooled: the MTP rows are pool rows too; placeholders, never swapped in)
            Some(_) => Some(MtpParked {
                kc: DevBuf::new(if pooled { 0 } else { 2 * cap * row })?,
                vc: DevBuf::new(if pooled { 0 } else { 2 * cap * row })?,
                pend: DevBuf::zeroed(HC * 2)?,
                offset: 0,
                pending: false,
            }),
            None => None,
        };
        Ok(Parked {
            state,
            ple,
            pos: 0,
            scur: 0,
            ccur: 0,
            ctx: Vec::new(),
            resp: batch::Resp::new(vw),
            mtp,
            swap: None,
            kv_el,
        })
    }

    /// Makes `slot` the selected sequence: the decode / verify / prefill / MTP calls and snapshot / restore / reset
    /// act on it. Cheap (handles are swapped). Refused between a verify pass and its commit.
    pub fn select(&mut self, slot: usize) -> Result<()> {
        if slot >= self.seqs() {
            return Err(Error(format!("sequence {slot} of {}", self.seqs())));
        }
        let cur = self.seqs.slot;
        if slot == cur {
            return Ok(());
        }
        if self.spec.is_some() {
            return Err(Error("select between a verify pass and its commit".into()));
        }
        let mut p = match self.seqs.parked[slot].take() {
            Some(p) => p,
            // Offload: allocated at the first use (seq_init_elastic)
            None if self.kv_el.is_some() => {
                let pooled = self.kv_seqs() > 1;
                let per = seq_bytes_elastic(
                    &self.cfg,
                    self.capacity,
                    self.nds,
                    self.ncs,
                    self.mtp.is_some(),
                    self.kv,
                    pooled,
                );
                self.slots_make_room(per)?;
                self.new_parked(self.vocab_a.div_ceil(32), pooled)?
            }
            None => return Err(Error(format!("sequence {slot} has no state"))),
        };
        let pooled = self.kv_seqs() > 1;
        if pooled {
            // the pool's buffers stay with the selected sequence (its page table selects the rows); the indexer key
            // rings are swapped with the rest
            for (a, b) in self.state.iter_mut().zip(p.state.iter_mut()) {
                b.kc = a.kc.take();
                b.vc = a.vc.take();
                b.kg = a.kg.take();
            }
            self.kv_select(slot)?;
        }
        std::mem::swap(&mut self.state, &mut p.state);
        std::mem::swap(&mut self.act.ple, &mut p.ple);
        std::mem::swap(&mut self.pos, &mut p.pos);
        std::mem::swap(&mut self.scur, &mut p.scur);
        std::mem::swap(&mut self.ccur, &mut p.ccur);
        std::mem::swap(&mut self.ngram.ctx, &mut p.ctx);
        std::mem::swap(&mut self.swap.cur, &mut p.swap);
        if p.kv_el.is_some() {
            self.kv_el_swap(&mut p.kv_el);
        }
        self.swap_resp(&mut p.resp);
        // the device copies of the penalty words hold the outgoing sequence's: uploaded again at the next pass
        self.pen_dirty = true;
        self.scr_dirty = true;
        self.guard.set_dirty(true);
        if let (Some(m), Some(pm)) = (self.mtp.as_mut(), p.mtp.as_mut()) {
            if m.pending || pm.pending {
                // pend: the outgoing bus out, the incoming one in (stream order; the graphs hold `m.pend`)
                let s = &self.cuda.stream;
                let tmp = self.seqs.tmp.as_ref().ok_or_else(|| Error("no pend scratch".into()))?;
                s.d2d(tmp.ptr, m.pend.ptr, HC * 2)?;
                s.d2d(m.pend.ptr, pm.pend.ptr, HC * 2)?;
                s.d2d(pm.pend.ptr, tmp.ptr, HC * 2)?;
            }
            if !pooled {
                std::mem::swap(&mut m.kc, &mut pm.kc);
                std::mem::swap(&mut m.vc, &mut pm.vc);
            }
            std::mem::swap(&mut m.offset, &mut pm.offset);
            std::mem::swap(&mut m.pending, &mut pm.pending);
            // the head's output rows are the outgoing sequence's: no chained draft from them
            m.last_rows = 0;
        }
        self.seqs.parked[cur] = Some(p);
        self.seqs.slot = slot;
        Ok(())
    }

    /// Position of sequence `i`.
    pub fn pos_of(&self, i: usize) -> usize {
        if i == self.seqs.slot {
            self.pos
        } else {
            self.seqs.parked.get(i).and_then(|p| p.as_ref()).map_or(0, |p| p.pos)
        }
    }

    /// Pool capacity (tokens).
    fn pool_cap(&self) -> usize {
        let all = self.seqs() * self.capacity;
        if self.seqs.pool == 0 {
            all
        } else {
            self.seqs.pool.min(all)
        }
    }

    /// KV pool occupancy.
    pub fn pool(&self) -> PoolInfo {
        if self.kv_seqs() > 1 {
            // the paged pool: rows mapped per sequence, shared pages once
            let k = self.kv_pool();
            let seqs = (0..self.seqs()).map(|i| (k.seqs[i].len, self.pos_of(i))).collect();
            return PoolInfo {
                capacity: k.capacity,
                seqs,
                free_rows: k.free_rows,
                shared_rows: k.shared_rows,
                backed_bytes: self.kv_backed_bytes(),
            };
        }
        let cap = self.pool_cap();
        let seqs: Vec<(usize, usize)> = (0..self.seqs()).map(|i| (self.seqs.rows[i], self.pos_of(i))).collect();
        let used: usize = seqs.iter().map(|s| s.0).sum();
        PoolInfo {
            capacity: cap,
            seqs,
            free_rows: cap.saturating_sub(used),
            shared_rows: 0,
            backed_bytes: self.kv_backed_bytes(),
        }
    }

    /// Makes the selected sequence's region hold `tokens` rows (capped at the capacity: a pass past it fails with
    /// "context full"). Ok(false): the pool budget has no room (nothing changed).
    pub fn reserve_region(&mut self, tokens: usize) -> Result<bool> {
        let tokens = tokens.min(self.capacity);
        let slot = self.seqs.slot;
        if self.kv_seqs() > 1 {
            // the paged pool: pages mapped (shared ones about to be written are copied)
            let ok = self.kv_reserve(tokens)?;
            self.seqs.rows[slot] = self.kv_mapped(slot);
            return Ok(ok);
        }
        let have = self.seqs.rows[slot];
        if tokens <= have {
            return Ok(true);
        }
        let used: usize = self.seqs.rows.iter().sum();
        if used - have + tokens > self.pool_cap() {
            return Ok(false);
        }
        self.seqs.rows[slot] = tokens;
        Ok(true)
    }

    /// [`Engine::reserve_region`] for a sequence that may be swapped out: its rows come back first (the region holds
    /// at least the swapped rows). Ok(false): no room in the pool (it stays swapped out).
    pub fn reserve(&mut self, tokens: usize) -> Result<bool> {
        let tokens = tokens.max(self.swapped_rows());
        if !self.reserve_region(tokens)? {
            return Ok(false);
        }
        self.swap_in()?;
        Ok(true)
    }

    /// Frees the selected sequence's region (its context becomes empty, as after [`Engine::reset`]).
    pub fn release(&mut self) {
        self.reset();
        let slot = self.seqs.slot;
        self.seqs.rows[slot] = 0;
        self.kv_release();
    }

    /// Makes the selected sequence's rows `[0, rows)` those of sequence `src`: with the paged KV pool its pages are
    /// shared (P2b, engine_pages.rs; copied instead with MICRINF_KV_SHARE=0), else the rows are copied from its
    /// region (P2a: a d2d copy of K, V, group keys and the MTP rows it holds). The recurrent state is
    /// not touched (restore a light checkpoint of `src`'s prefix next: [`Engine::restore_state`], engine_ckpt.rs).
    pub fn copy_prefix(&mut self, src: usize, rows: usize) -> Result<()> {
        if self.kv_seqs() > 0 {
            if std::env::var("MICRINF_KV_SHARE").map(|v| v == "0").unwrap_or(false) {
                return if self.copy_rows(src, rows)? {
                    Ok(())
                } else {
                    Err(Error("copy_prefix: the KV pool is full".into()))
                };
            }
            self.kv_share_prefix(src, rows)?;
            // Offload: the pages reserved before and replaced by the shared ones give their backing back
            return self.kv_trim();
        }
        let slot = self.seqs.slot;
        if src >= self.seqs() || src == slot || rows > self.pos_of(src) {
            return Err(Error(format!("copy_prefix: sequence {src} does not hold {rows} rows")));
        }
        if !self.reserve_region(rows)? {
            return Err(Error("copy_prefix: the KV pool is full".into()));
        }
        // elastic KV (Offload): the destination rows backed before they are written
        self.kv_need(rows.max(1))?;
        let p = self.seqs.parked[src].as_ref().ok_or_else(|| Error(format!("sequence {src} has no state")))?;
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let s = &self.cuda.stream;
        for (d, q) in self.state.iter().zip(p.state.iter()) {
            // (the raw indexer keys are a ring per sequence: the checkpoint brings the incomplete group's)
            if let (Some(dk), Some(dv), Some(dg), Some(sk), Some(sv), Some(sg)) =
                (&d.kc, &d.vc, &d.kg, &q.kc, &q.vc, &q.kg)
            {
                for h in 0..2 {
                    s.d2d(dk.at(h * cap * row), sk.at(h * cap * row), rows * row)?;
                    s.d2d(dv.at(h * cap * row), sv.at(h * cap * row), rows * row)?;
                }
                s.d2d(dg.ptr, sg.ptr, rows / 4 * 256)?;
            }
        }
        if let (Some(m), Some(pm)) = (self.mtp.as_ref(), p.mtp.as_ref()) {
            let n = pm.offset.min(rows);
            for h in 0..2 {
                s.d2d(m.kc.at(h * cap * row), pm.kc.at(h * cap * row), n * row)?;
                s.d2d(m.vc.at(h * cap * row), pm.vc.at(h * cap * row), n * row)?;
            }
        }
        Ok(())
    }

    /// One merged decode pass: row r consumes `toks[r]` in sequence `seqs[r]` (distinct sequences, each at its own
    /// position) and returns its greedy next token (its penalties applied); [`Engine::candidates_row`] /
    /// [`Engine::logits_row`] (row r) give its distribution until the next pass. Each sequence advances by one
    /// position; their MTP heads get no row (the next single-sequence MTP cycle starts their drafts again). The
    /// pass is engine_batch.rs's batched pass over the sequences' own states (per row the single-stream decode
    /// step's kernels; passes of MICRINF_BATCH_GEMM_MIN = 5 rows or more run the dense projections as GEMMs). The
    /// selected sequence afterwards is the last of `seqs`.
    pub fn multi_step(&mut self, seqs: &[usize], toks: &[u32]) -> Result<Vec<Step>> {
        let t0 = Instant::now();
        let n = seqs.len();
        if n == 0 || n > BM || toks.len() != n {
            return Err(Error(format!("merged pass of {n} rows (1..={BM})")));
        }
        if self.off.is_some() {
            return Err(Error("merged passes need the Resident strategy".into()));
        }
        self.merged_scratch()?;
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let nl = self.layers.len();
        for (r, (&q, &token)) in seqs.iter().zip(toks).enumerate() {
            if seqs[..r].contains(&q) {
                return Err(Error(format!("sequence {q} twice in one pass")));
            }
            if token as usize >= self.cfg.vocab {
                return Err(Error(format!("token {token} out of range")));
            }
            self.select(q)?;
            let p = self.pos;
            if p + 1 > self.capacity {
                return Err(Error(format!("context full ({} tokens)", self.capacity)));
            }
            let row = self.inp_h.slice::<u16>(INP_EMB_ROW + r * H * 2, H);
            read_embedding(&self.st, token as usize, row)?;
            if ple {
                let e = self.ngram.embed(token as i64)?;
                let dst = self.inp_h.slice::<u16>(INP_EMB + r * H * 2, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(v);
                }
            }
            let t_ = p + 1;
            let ng = t_ / 4;
            let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
            let g = if t_ % 4 == 0 { (t_ / 4) as i32 - 1 } else { -1 };
            // (paged pool: the row's pages mapped / made private, its table in prm[6..7])
            self.kv_rows(p, p + 1)?;
            let pt = self.kv_prm_pt();
            let prm: [i32; 8] = [p as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, pt];
            self.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&prm);
            // the row of a one-row decode step: DeltaNet state in place, conv / PLE ccur -> ccur + 1, the caches
            let (din, dout, cin, cout) = self.slots(0);
            let tab = self.inp_h.slice::<u64>(INP_TAB + r * TAB_ROW, TAB_ENTRIES * 4);
            tab.fill(0);
            for (li, s) in self.state.iter().enumerate() {
                let e = &mut tab[li * 4..li * 4 + 4];
                if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                    e.copy_from_slice(&[st[din].ptr, st[dout].ptr, c[cin].ptr, c[cout].ptr]);
                } else if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                    e.copy_from_slice(&[kc.ptr, vc.ptr, ik.ptr, kg.ptr]);
                }
            }
            tab[nl * 4] = self.act.ple[cin].ptr;
            tab[nl * 4 + 1] = self.act.ple[cout].ptr;
            self.words_from_selected(r);
        }
        let s = &self.cuda.stream;
        s.h2d(self.act.inp.ptr, self.inp_h.ptr, INP_EMB_ROW + n * H * 2)?;
        if ple {
            s.h2d(self.act.inp.at(INP_EMB), unsafe { self.inp_h.ptr.add(INP_EMB) }, n * H * 2)?;
        }
        s.h2d(self.act.inp.at(INP_TAB), unsafe { self.inp_h.ptr.add(INP_TAB) }, n * TAB_ROW)?;
        self.words_upload(n)?;
        let v = Variant { rows: n, sparse_from: n, group: true, batch: true, smask: 0 };
        self.ev.0.record(&self.cuda.stream)?;
        self.run_pass(v)?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * n)?;
        s.sync()?;
        let gpu_s = self.ev.0.elapsed_ms(&self.ev.1)? as f64 / 1e3;
        self.prof_collect()?;
        for &q in seqs {
            self.select(q)?;
            self.pos += 1;
            self.commit_slots(1);
        }
        let out = self.out_h.slice::<i32>(0, 2 * n);
        let wall_s = t0.elapsed().as_secs_f64();
        Ok((0..n).map(|r| Step { token: out[2 * r + 1] as u32, index: out[2 * r] as u32, gpu_s, wall_s }).collect())
    }
}
