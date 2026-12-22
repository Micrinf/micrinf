//! Several sequences (conversations held at once) on one Muse engine. The selected sequence's state is in the engine's
//! own fields (`kv`, its marks, the draft's context), so the prefill, decode and draft code is that of one
//! conversation; the others are parked here, and [`Engine::select`] exchanges handles (no copies).
//!
//! Memory: the global layers' rows of all sequences together stay within the pool the server planned the memory for
//! (`budget`, the capacity the engine was made with). A sequence's cache grows when a pass needs the room
//! ([`Engine::reserve`]): from the free rows, else after the parked sequences are cut to the rows they hold; a released
//! sequence gives its buffers back. Each sequence that holds rows has its own sliding rings (163 MB) and, with the
//! draft, its own draft context. With one sequence the cache is the whole pool from the start, as before there were
//! several.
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
    /// None: it holds no rows (never used, or released)
    kv: Option<Kv>,
    marks: Marks<Mark>,
    /// the draft's context of it (made at its first turn)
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
/// its next cycle keeps it), rounded up to [`CHUNK`], at most `limit` (a multiple of it); None when it holds none (its
/// buffers go).
fn trimmed(model: &Model, mut kv: Kv, marks: &Marks<Mark>, limit: usize) -> Result<Option<Kv>> {
    let keep = kept_rows(&kv, marks, limit);
    if keep == 0 {
        return Ok(None);
    }
    let cap = (kv.len + crate::muse::task::CYCLE_ROWS).max(keep).next_multiple_of(CHUNK).min(limit).max(keep);
    if cap < kv.capacity {
        kv.resize(&model.gpu, &model.cfg, model.kv_mode(), cap, keep)?;
    }
    Ok(Some(kv))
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
        // the draft's context of `q` first: nothing has moved when it cannot be made
        let mut ctx = match (&self.draft, self.seqs.parked[q].draft.take()) {
            (Some(_), Some(c)) => Some(c),
            (Some(d), None) => Some(d.new_context(&self.model)?),
            (None, _) => None,
        };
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
        if self.kv.allocated() {
            let keep = self.marks.longest_within(cap);
            self.kv.resize(gpu, cfg, mode, cap, keep)?;
        } else {
            self.kv = Kv::new(gpu, cfg, cap, mode)?;
        }
        gpu.sync_residency();
        Ok(true)
    }

    /// Cuts every parked sequence's cache to the rows it holds.
    fn trim_others(&mut self) -> Result<()> {
        for p in &mut self.seqs.parked {
            if let Some(kv) = p.kv.take() {
                p.kv = trimmed(&self.model, kv, &p.marks, self.seqs.budget)?;
            }
        }
        self.model.gpu.sync_residency();
        Ok(())
    }

    /// Frees the selected sequence's state: with several sequences its buffers too (its checkpoints go with them).
    pub fn release(&mut self) {
        if self.seqs() > 1 {
            self.kv = Kv::empty();
            self.marks.clear();
            self.model.gpu.sync_residency();
        }
        self.reset();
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
                p.kv = trimmed(&self.model, kv, &p.marks, cap)?;
            }
        }
        let kv = std::mem::replace(&mut self.kv, Kv::empty());
        self.kv = trimmed(&self.model, kv, &self.marks, cap)?.unwrap_or_else(Kv::empty);
        self.seqs.budget = cap;
        self.model.gpu.sync_residency();
        Ok(dropped)
    }

    fn parked_len(&self, q: usize) -> usize {
        self.seqs.parked[q].kv.as_ref().map_or(0, |k| k.len)
    }

    /// Occupancy of the pool: per sequence the rows its cache has and the tokens it holds.
    pub fn pool(&self) -> PoolInfo {
        let caches =
            (0..self.seqs()).map(|q| if q == self.seqs.sel { Some(&self.kv) } else { self.seqs.parked[q].kv.as_ref() });
        let seqs: Vec<(Region, usize)> =
            caches.map(|k| (Region { base: 0, len: k.map_or(0, |k| k.capacity) }, k.map_or(0, |k| k.len))).collect();
        let used: usize = if self.seqs() == 1 { self.kv.len } else { seqs.iter().map(|s| s.0.len).sum() };
        PoolInfo {
            capacity: self.seqs.budget,
            seqs,
            free_rows: self.seqs.budget.saturating_sub(used),
            page: 1,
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
                false => match self.seqs.parked[q].draft.take() {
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
