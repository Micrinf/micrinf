// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Live context resizing on the CUDA engine (micrinf-engine's engine/resize.rs): [`Engine::resize`] changes the KV
//! capacity without reloading the model, keeping the context.
//!
//! Everything sized by the capacity is replaced one buffer at a time while the GPU is idle: the K / V caches
//! ([2 heads][cap][row]) and indexer keys of the 10 attention layers and the MTP layer's K / V (rows [0, pos) copied,
//! the rest zero), the pooled group keys (groups [0, pos / 4)), the decode indexer scores and the prefill chunk's score
//! matrix (no state: rebuilt). The kernels take the capacity as an argument, so the captured decode / MTP graphs are
//! dropped (re-captured on first use). DeltaNet, conv and PLE states, the n-gram context and the penalty words do not
//! depend on the capacity. Elastic KV (Offload): the K / V / indexer ranges are reserved anew for the new capacity and
//! backed for the positions backed before (VRAM taken from the expert slots when needed); the backing keeps growing
//! with the context as before.
//!
//! Memory: Resident needs the growth plus the largest new buffer free (each old buffer is freed right after its copy);
//! Offload re-runs the load-time rule (policy.rs: the full KV cache of the new capacity plus the smallest expert slot
//! pool fit in the VRAM the engine started with). On an error the engine is back at its old capacity.
use super::*;

/// One capacity-sized buffer.
#[derive(Clone, Copy, Debug)]
enum Item {
    /// attention layer `li`'s K, V, indexer keys, pooled group keys
    K(usize),
    V(usize),
    Ik(usize),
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
        if self.spec.is_some() {
            return Err(Error("resize during a speculative verify pass".into()));
        }
        let old = self.capacity;
        if cap == old {
            return Ok(cap);
        }
        self.resize_check(old, cap)?;
        self.cuda.stream.sync()?;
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
                return Err(e);
            }
        }
        self.capacity = cap;
        self.plan.capacity = cap;
        // captured graphs hold the old buffers and the old capacity
        self.graphs.clear();
        self.mtp_clear_graphs();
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
                let r = crate::policy::Request { capacity: Some(cap), residency: Some(true), ..req.clone() };
                crate::policy::choose(gpu, *free0, sizes, &r).map_err(Error)?;
            }
            if self.kv_el.is_some() {
                // the backing follows the context (growing it takes VRAM from the slots)
                return Ok(());
            }
        }
        let row = self.kv.row_bytes();
        let na = self.state.iter().filter(|s| s.kc.is_some()).count();
        let per_layer = |c: usize| 2 * (2 * c * row) + c * 256 + c / 4 * 256;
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
        let margin = crate::policy::VRAM_MARGIN;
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
                v.extend([Item::K(li), Item::V(li), Item::Ik(li), Item::Kg(li)]);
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
        let pos = self.pos;
        match it {
            Item::K(li) | Item::V(li) | Item::Ik(li) => {
                let (blocks, rb, j) = match it {
                    Item::K(_) => (2, row, 0),
                    Item::V(_) => (2, row, 1),
                    _ => (1, 256, 2),
                };
                if self.kv_el.is_some() {
                    return self.resize_elastic(li, j, blocks, rb, from, to);
                }
                let s = &mut self.state[li];
                let b = match j {
                    0 => &mut s.kc,
                    1 => &mut s.vc,
                    _ => &mut s.ik,
                };
                let old = b.as_ref().unwrap();
                let new = regrow(old, blocks, from, to, rb, pos)?;
                *b = Some(new);
            }
            Item::Kg(li) => {
                let s = &mut self.state[li];
                let new = regrow(s.kg.as_ref().unwrap(), 1, from / 4, to / 4, 256, pos / 4)?;
                s.kg = Some(new);
            }
            Item::Sc => {
                // no state: freed before the new one is allocated
                self.act.sc = DevBuf::new(256)?;
                self.act.sc = DevBuf::zeroed(to / 4 * 4)?;
            }
            Item::Mtp => self.mtp_set_capacity(from, to)?,
            Item::Pf => self.pf_set_capacity(to)?,
        }
        Ok(())
    }

    /// Elastic KV range `j` (0 K, 1 V, 2 indexer keys) of attention layer `li`: a new reservation for capacity `to`,
    /// backed for the positions backed now, rows [0, pos) copied.
    fn resize_elastic(&mut self, li: usize, j: usize, blocks: usize, rb: usize, from: usize, to: usize) -> Result<()> {
        let a = self.state[..li].iter().filter(|s| s.kc.is_some()).count();
        let t = self.kv_el.as_ref().unwrap().tokens.min(to);
        let mut na = crate::cuda::VmmArena::reserve(self.cuda.dev, blocks * to * rb)?;
        let want = blocks * (t * rb).div_ceil(na.gran) * na.gran + (64 << 20);
        let (free, _) = self.cuda.mem_info()?;
        if free < want {
            self.slots_yield(want - free)?;
        }
        for k in 0..blocks {
            na.back(k * to * rb, t * rb)?;
        }
        let keep = self.pos.min(t) * rb;
        let kv = self.kv_el.as_mut().unwrap();
        let old = &kv.arenas[3 * a + j];
        for k in 0..blocks {
            crate::cuda::copy_d2d(na.ptr + (k * to * rb) as u64, old.ptr + (k * from * rb) as u64, keep)?;
        }
        let view = na.view();
        // the old range is unmapped and freed here
        kv.arenas[3 * a + j] = na;
        let s = &mut self.state[li];
        match j {
            0 => s.kc = Some(view),
            1 => s.vc = Some(view),
            _ => s.ik = Some(view),
        }
        Ok(())
    }
}

/// `old` (laid out as `blocks` x `from` rows of `row` bytes) as a new buffer of `blocks` x `to` rows, rows [0, keep)
/// of every block copied, the rest zero. `old` is freed when the caller replaces it.
pub(super) fn regrow(old: &DevBuf, blocks: usize, from: usize, to: usize, row: usize, keep: usize) -> Result<DevBuf> {
    let new = DevBuf::zeroed(blocks * to * row)?;
    let n = keep.min(from).min(to) * row;
    for k in 0..blocks {
        if n > 0 {
            crate::cuda::copy_d2d(new.ptr + (k * to * row) as u64, old.ptr + (k * from * row) as u64, n)?;
        }
    }
    Ok(new)
}
