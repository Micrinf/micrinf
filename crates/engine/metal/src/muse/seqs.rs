//! Several sequences (conversations held at once) on one Muse engine. The selected sequence's state is in the engine's
//! own fields (`kv`, its marks, the draft's context), so the prefill, decode and draft code is that of one
//! conversation; the others are parked here, and [`Engine::select`] exchanges handles (no copies).
//!
//! Memory: the first sequence is made when the engine opens, as with one sequence: its cache holds the whole pool, so a
//! server used by one request at a time is the server of one sequence. Another sequence's own buffers (its sliding
//! rings, 163 MB; with the draft its draft context, 84 MB; the scratch of merged passes) are made at its first use, when
//! requests run at once, and written once so that their pages are in memory before a pass uses them; they stay. The
//! pool reports the sequences not made yet (`PoolInfo::cold`): the scheduler places a new conversation on a sequence
//! that is made before it makes another one. The global layers' rows of all sequences together stay within the pool
//! the server planned (`budget`): a sequence's cache grows when a pass needs the room ([`Engine::reserve`]), from the
//! free rows, else after the parked sequences are cut to the rows they hold (at least [`CHUNK`]); the rows it grows by
//! are written once too. A released sequence keeps its buffers and [`CHUNK`] rows.
use crate::backend::{PoolInfo, Region};
use crate::muse::draft::{Context, Draft};
use crate::muse::engine::{Engine, Mark};
use crate::muse::kv::{Kv, CHUNK};
use crate::muse::marks::Marks;
use crate::muse::model::Model;
use micrinf_engine_common::{Error, Result};

/// Most sequences of one engine: a merged pass of four gives each its anchor and three drafts (16 rows).
pub const MAX_SEQS: usize = 4;

/// A sequence that is not the selected one.
pub(super) struct Parked {
    /// None only while it is the selected one (its cache is the engine's)
    kv: Option<Kv>,
    marks: Marks<Mark>,
    /// the draft's context of it (made at its first use)
    draft: Option<Context>,
}

impl Parked {
    fn new() -> Parked {
        Parked { kv: None, marks: fresh_marks(), draft: None }
    }
}

/// The marks of an empty conversation: its snapshot is the empty cache.
pub(super) fn fresh_marks() -> Marks<Mark> {
    let mut m = Marks::default();
    m.set_snap(0, None);
    m
}

pub struct Seqs {
    sel: usize,
    /// per sequence; the selected one's entry is a placeholder (its state is the engine's)
    parked: Vec<Parked>,
    /// rows of the global layers the sequences may hold together
    pub(super) budget: usize,
}

impl Seqs {
    pub(super) fn new(n: usize, budget: usize) -> Seqs {
        Seqs { sel: 0, parked: (0..n.clamp(1, MAX_SEQS)).map(|_| Parked::new()).collect(), budget }
    }
}

/// The rows a cache keeps when it is cut: its length and the rows of its marks (within `limit`).
fn kept_rows(kv: &Kv, marks: &Marks<Mark>, limit: usize) -> usize {
    kv.len.max(marks.longest_within(kv.capacity.min(limit)))
}

/// Cuts `kv` to the rows it holds ([`kept_rows`]) and the rows of one more decode cycle (a sequence that has room for
/// its next cycle keeps it), rounded up to [`CHUNK`] (at least that), at most `limit` (a multiple of it). The rings
/// stay.
fn trimmed(model: &Model, mut kv: Kv, marks: &Marks<Mark>, limit: usize) -> Result<Kv> {
    let keep = kept_rows(&kv, marks, limit);
    let cap = (kv.len + crate::muse::task::CYCLE_ROWS).max(keep).next_multiple_of(CHUNK).min(limit).max(keep);
    if cap < kv.capacity {
        kv.resize(&model.gpu, &model.cfg, model.kv_mode(), cap, keep)?;
    }
    Ok(kv)
}

impl Engine {
    /// Sequences of the engine.
    pub fn seqs(&self) -> usize {
        self.seqs.parked.len()
    }

    /// The sequence the other calls act on.
    pub fn selected(&self) -> usize {
        self.seqs.sel
    }

    /// Makes `q` the selected sequence (its cache, marks and draft context become the engine's).
    pub fn select(&mut self, q: usize) -> Result<()> {
        let old = self.seqs.sel;
        if q == old {
            return Ok(());
        }
        if q >= self.seqs() {
            return Err(Error(format!("no sequence {q}: the engine has {}", self.seqs())));
        }
        // (a sequence not used yet has an empty draft context: [`Engine::reserve`] makes its rings with its cache)
        let mut ctx = self.draft.as_ref().map(|_| self.seqs.parked[q].draft.take().unwrap_or_default());
        let p = std::mem::replace(&mut self.seqs.parked[q], Parked::new());
        let kv = std::mem::replace(&mut self.kv, p.kv.unwrap_or_else(Kv::empty));
        let marks = std::mem::replace(&mut self.marks, p.marks);
        if let (Some(d), Some(c)) = (&mut self.draft, ctx.as_mut()) {
            d.swap_context(c);
        }
        self.seqs.parked[old] = Parked { kv: kv.allocated().then_some(kv), marks, draft: ctx };
        self.seqs.sel = q;
        Ok(())
    }

    fn held_by_others(&self) -> usize {
        self.seqs.parked.iter().filter_map(|p| p.kv.as_ref()).map(|k| k.capacity).sum()
    }

    /// Makes the selected sequence's cache hold at least `rows` rows (it keeps what it has); false: the pool has no
    /// room for them now. A cache grows by half at least, within the free rows, so that a long answer does not copy
    /// its rows every few thousand tokens.
    pub fn reserve(&mut self, rows: usize) -> Result<bool> {
        let rows = rows.max(1);
        if rows <= self.kv.capacity {
            return Ok(true);
        }
        let budget = self.seqs.budget;
        if rows > budget {
            return Ok(false);
        }
        let need = rows.next_multiple_of(CHUNK);
        if self.held_by_others() + need > budget {
            self.trim_others()?;
        }
        let others = self.held_by_others();
        if others + need > budget {
            return Ok(false);
        }
        let cap = need.max((self.kv.capacity * 3 / 2).next_multiple_of(CHUNK)).min(budget - others);
        let (gpu, cfg, mode) = (&self.model.gpu, &self.model.cfg, self.model.kv_mode());
        // (the rows it grows by are written once: their pages are in memory before a pass writes them)
        if self.kv.allocated() {
            let keep = self.marks.longest_within(cap);
            self.kv.resize(gpu, cfg, mode, cap, keep)?;
            self.kv.touch_rows_from(cfg, keep.max(self.kv.len));
        } else {
            // a sequence's first use: its cache, and its draft context (written once too)
            if let Some(d) = self.draft.as_mut().filter(|d| !d.has_context()) {
                let c = d.new_context(&self.model)?;
                d.put_context(c);
            }
            let (gpu, cfg) = (&self.model.gpu, &self.model.cfg);
            self.kv = Kv::new(gpu, cfg, cap, mode)?;
            self.kv.touch();
        }
        gpu.sync_residency();
        Ok(true)
    }

    /// Cuts every parked sequence's cache to the rows it holds.
    fn trim_others(&mut self) -> Result<()> {
        for p in &mut self.seqs.parked {
            if let Some(kv) = p.kv.take() {
                p.kv = Some(trimmed(&self.model, kv, &p.marks, self.seqs.budget)?);
            }
        }
        self.model.gpu.sync_residency();
        Ok(())
    }

    /// Frees the selected sequence's state: with several sequences its rows of the pool too, all but [`CHUNK`] (its
    /// checkpoints go with them; its own buffers stay).
    pub fn release(&mut self) -> Result<()> {
        self.reset();
        if self.seqs() > 1 && self.kv.allocated() {
            self.marks.clear();
            let kv = std::mem::replace(&mut self.kv, Kv::empty());
            self.kv = trimmed(&self.model, kv, &self.marks, self.seqs.budget)?;
            self.model.gpu.sync_residency();
        }
        Ok(())
    }

    /// With several sequences, the pool becomes `capacity` rows (rounded up to [`CHUNK`]): refused when a sequence
    /// holds more tokens. Marks above it are dropped (their names), every cache is cut to the rows it holds.
    pub(super) fn resize_pool(&mut self, capacity: usize) -> Result<Vec<String>> {
        let cap = capacity.next_multiple_of(CHUNK);
        let lens = (0..self.seqs()).map(|q| if q == self.seqs.sel { self.kv.len } else { self.parked_len(q) });
        if let Some(most) = lens.max().filter(|&l| l > cap) {
            return Err(Error(format!("{most} tokens are live: the capacity cannot go below that")));
        }
        // (the rows every sequence keeps, rounded as their caches are, must fit the new pool together)
        let caches = std::iter::once((&self.kv, &self.marks))
            .chain(self.seqs.parked.iter().filter_map(|p| p.kv.as_ref().map(|k| (k, &p.marks))));
        let held: usize = caches.map(|(k, m)| kept_rows(k, m, cap).next_multiple_of(CHUNK)).sum();
        if held > cap {
            return Err(Error(format!("the sequences hold {held} rows together: the capacity cannot go below that")));
        }
        let mut dropped = self.marks.shrink(cap);
        for p in &mut self.seqs.parked {
            dropped.extend(p.marks.shrink(cap));
            if let Some(kv) = p.kv.take() {
                p.kv = Some(trimmed(&self.model, kv, &p.marks, cap)?);
            }
        }
        if self.kv.allocated() {
            let kv = std::mem::replace(&mut self.kv, Kv::empty());
            self.kv = trimmed(&self.model, kv, &self.marks, cap)?;
        }
        self.seqs.budget = cap;
        self.model.gpu.sync_residency();
        Ok(dropped)
    }

    fn parked_len(&self, q: usize) -> usize {
        self.seqs.parked[q].kv.as_ref().map_or(0, |k| k.len)
    }

    /// Occupancy of the pool: per sequence the rows its cache has and the tokens it holds.
    pub fn pool(&self) -> PoolInfo {
        let caches = (0..self.seqs()).map(|q| match q == self.seqs.sel {
            true => (Some(&self.kv), &self.marks),
            false => (self.seqs.parked[q].kv.as_ref(), &self.seqs.parked[q].marks),
        });
        // (a sequence that holds no conversation reports no rows: releasing it would free none, its [`CHUNK`] stay)
        let several = self.seqs() > 1;
        let mut used = 0;
        let mut seqs = Vec::with_capacity(self.seqs());
        let mut cold = Vec::with_capacity(self.seqs());
        for (k, m) in caches {
            let (cap, len) = k.map_or((0, 0), |k| (k.capacity, k.len));
            used += if several { cap } else { len };
            let holds = !several || k.is_some_and(|k| kept_rows(k, m, self.seqs.budget) > 0);
            seqs.push((Region { base: 0, len: if holds { cap } else { 0 } }, len));
            cold.push(!k.is_some_and(Kv::allocated));
        }
        PoolInfo {
            capacity: self.seqs.budget,
            seqs,
            free_rows: self.seqs.budget.saturating_sub(used),
            page: 1,
            cold: if several { cold } else { Vec::new() },
            ..Default::default()
        }
    }

    /// The sequence whose marks hold checkpoint `name`.
    pub(super) fn owner_of(&self, name: &str) -> Option<usize> {
        if self.marks.get(name).is_some() {
            return Some(self.seqs.sel);
        }
        self.seqs.parked.iter().position(|p| p.marks.get(name).is_some())
    }

    /// The marks of sequence `q`.
    pub(super) fn marks_of(&mut self, q: usize) -> &mut Marks<Mark> {
        if q == self.seqs.sel {
            &mut self.marks
        } else {
            &mut self.seqs.parked[q].marks
        }
    }

    /// Bytes checkpoint `name` holds, in whichever sequence it is.
    pub fn checkpoint_bytes(&self, name: &str) -> Option<u64> {
        let all = std::iter::once(&self.marks).chain(self.seqs.parked.iter().map(|p| &p.marks));
        all.filter_map(|m| m.get(name)).map(|m| crate::muse::engine::mark_bytes(&m.1)).next()
    }

    /// Forgets checkpoint `name` in every sequence.
    pub(super) fn forget_mark(&mut self, name: &str) {
        self.marks.remove(name);
        for p in &mut self.seqs.parked {
            p.marks.remove(name);
        }
    }

    /// The rows `[0, rows)` of sequence `src`'s cache copied into the selected one's (which must have room).
    pub(super) fn copy_rows_of(&mut self, src: usize, rows: usize) -> Result<()> {
        let from = self.seqs.parked[src].kv.as_ref().filter(|k| src != self.seqs.sel && k.capacity >= rows);
        let from = from.ok_or_else(|| Error(format!("sequence {src} does not hold {rows} rows")))?;
        self.kv.copy_rows_from(&self.model.gpu, &self.model.cfg, from, rows)
    }

    /// Runs `f` with the draft and the draft's contexts of the distinct sequences `qs`, in that order (a sequence
    /// without one gets an empty one). Without the draft: an error.
    pub(super) fn with_draft_contexts<R>(
        &mut self,
        qs: &[usize],
        f: impl FnOnce(&mut Draft, &mut Model, &mut [&mut Context]) -> Result<R>,
    ) -> Result<R> {
        let sel = self.seqs.sel;
        let d = self.draft.as_mut().ok_or_else(|| Error("no draft model".into()))?;
        let mut taken = Vec::with_capacity(qs.len());
        for &q in qs {
            let c = match q == sel {
                true => Ok(d.take_context()),
                false => match self.seqs.parked[q].draft.take().filter(|c| !c.is_empty()) {
                    Some(c) => Ok(c),
                    None => d.new_context(&self.model),
                },
            };
            match c {
                Ok(c) => taken.push(c),
                Err(e) => {
                    for (&q, c) in qs.iter().zip(taken) {
                        if q == sel {
                            d.put_context(c);
                        } else {
                            self.seqs.parked[q].draft = Some(c);
                        }
                    }
                    return Err(e);
                }
            }
        }
        let r = {
            let mut refs: Vec<&mut Context> = taken.iter_mut().collect();
            f(d, &mut self.model, &mut refs)
        };
        for (&q, c) in qs.iter().zip(taken) {
            if q == sel {
                d.put_context(c);
            } else {
                self.seqs.parked[q].draft = Some(c);
            }
        }
        r
    }

    /// Runs `f` with the caches of the distinct sequences `qs`, in that order (each must hold rows).
    pub(super) fn with_caches<R>(
        &mut self,
        qs: &[usize],
        f: impl FnOnce(&mut Model, &mut [&mut Kv]) -> Result<R>,
    ) -> Result<R> {
        let sel = self.seqs.sel;
        let mut taken = Vec::with_capacity(qs.len());
        for &q in qs {
            let kv = if q == sel {
                std::mem::replace(&mut self.kv, Kv::empty())
            } else {
                self.seqs.parked[q].kv.take().unwrap_or_else(Kv::empty)
            };
            taken.push(kv);
        }
        let r = {
            let mut refs: Vec<&mut Kv> = taken.iter_mut().collect();
            f(&mut self.model, &mut refs)
        };
        for (&q, kv) in qs.iter().zip(taken) {
            if q == sel {
                self.kv = kv;
            } else {
                self.seqs.parked[q].kv = kv.allocated().then_some(kv);
            }
        }
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_fresh_sequence_returns_to_the_empty_cache() {
        let m = fresh_marks();
        assert_eq!(m.snap().map(|s| s.0), Some(0));
        assert_eq!(Seqs::new(9, 4096).parked.len(), MAX_SEQS);
        assert_eq!(Seqs::new(0, 4096).parked.len(), 1);
    }
}
