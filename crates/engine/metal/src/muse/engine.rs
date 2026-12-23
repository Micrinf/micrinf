//! Generation on top of `Model`: prefill, decode, and decode with the DFlash2 draft: the target runs the anchor and up to 15
//! drafts in one pass, a tree that branches where the draft is unsure (built by the Qwen4 engine's builder) or, with a fixed
//! number of drafts, one line; it keeps the path it agrees with, plus its own next token (greedy, or speculative sampling
//! against the sampling distribution). The state of a conversation is the KV cache and its length. A generation runs as a
//! task of work units ([`crate::muse::task`]); several conversations are sequences ([`crate::muse::seqs`]), whose decode
//! steps can share one pass ([`crate::muse::merged`]).
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use crate::draft::tree::{build_with_shape, grow, AcceptModel, Grown, Sampled, Shape, TreeCost, TreeDraft};
use micrinf_engine_common::{Error, Result};

use crate::muse::draft::{Draft, Lattice, BLOCK};
use crate::muse::kv::{Kv, Rings, Saved};
use crate::muse::marks::Marks;
use crate::muse::model::Model;
use crate::muse::sample::Sampler;
use crate::muse::seqs::{fresh_marks, Seqs};

/// `drafts` of [`Engine::generate`]: the draft count of each cycle follows the acceptance of the last two cycles.
pub const ADAPTIVE: usize = usize::MAX;

/// At most `k` drafts for a block of the anchor and its drafts written at rows `pos..` of a cache of `capacity` rows.
pub(super) fn room_for_drafts(k: usize, capacity: usize, pos: usize) -> usize {
    k.min(capacity.saturating_sub(pos + 1))
}

/// The adaptive draft count: a verify pass of 2 to 16 rows costs about the same, but a long block only pays when the
/// drafts are accepted (tool calls, copied text) and costs a little at long context when they are not. So: the larger of
/// twice the larger of the last two cycles' accepted counts plus 3, between 5 and 15 (a cycle that took every draft makes
/// the next one longer).
#[derive(Default)]
pub struct DraftLength {
    last: [usize; 2],
}

impl DraftLength {
    const MIN: usize = 5;
    pub fn next(&self) -> usize {
        (2 * self.last[0].max(self.last[1]) + 3).clamp(Self::MIN, BLOCK - 1)
    }
    pub fn note(&mut self, accepted: usize) {
        self.last = [self.last[1], accepted];
    }
}

/// Counters of one generation.
#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt: usize,
    pub generated: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// verify passes and the drafts they accepted (with a draft)
    pub cycles: usize,
    pub accepted: usize,
    /// cycles that rejected a draft, and those where the target's token was the draft row's runner-up candidate (what a tree
    /// with a branch at that row would have taken)
    pub rejected: usize,
    pub runner_up: usize,
    /// tree passes whose tree was offered a prompt lookup chain
    pub chained: usize,
    /// seconds in the draft pass (with the context update of the cycle before when they share a command buffer), the
    /// verify pass (with its sampling), and the draft context update (alone)
    pub draft_s: f64,
    pub verify_s: f64,
    pub context_s: f64,
    /// rows in the cache after the call
    pub context: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Eos,
    Length,
    Cancelled,
    /// the response ended in a loop ([`crate::backend::Repeat::loop_stop`])
    Loop,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Event {
    Token(u32),
    /// prefill progress (done, total)
    Progress(usize, usize),
    /// a checkpoint was saved during the prefill (name, host bytes)
    Checkpoint(String, u64),
}

/// Where the rows below a checkpoint are taken from ([`Engine::load_checkpoint_over`]).
#[derive(Clone, Copy, Debug)]
pub enum Rows<'a> {
    /// the selected sequence's cache holds them
    Live,
    /// slot `name` (its first rows are the checkpoint's)
    Slot(&'a str),
    /// sequence `q`'s cache (its first rows are the checkpoint's)
    Seq(usize),
}

/// A point of the conversation that can be returned to: its length (in [`Marks`]) and the sliding layers' rings, None at
/// length 0 (nothing to put back). The global layers' rows are not copied: they stay in the cache, and the mark is kept
/// only while no row below its length is rewritten ([`Marks::forget_after`], called before every pass). What can be
/// restored: the sliding layers keep the last window + 2048 positions, the global layers everything.
pub(super) type Mark = Option<Rings>;

pub(super) fn mark_bytes(m: &Mark) -> u64 {
    m.as_ref().map_or(0, Rings::bytes) as u64
}

pub struct Engine {
    pub model: Model,
    pub kv: Kv,
    pub draft: Option<Draft>,
    /// the snapshot (the state right after the previous generation's prompt prefill: `generate(from_snap = true)`
    /// returns to it) and the checkpoints saved during a prefill, by name (of the selected sequence)
    pub(super) marks: Marks<Mark>,
    /// named copies of a state: the rows in use, no more
    slots: HashMap<String, Saved>,
    /// how often a draft candidate turns out right, by its depth and the draft's confidence (learned as it goes)
    pub(super) accept: AcceptModel,
    /// the other sequences, and the pool of rows they share
    pub(super) seqs: Seqs,
}

impl Engine {
    /// One sequence whose cache holds `capacity` rows.
    pub fn new(model: Model, draft: Option<Draft>, capacity: usize) -> Result<Engine> {
        Self::with_seqs(model, draft, capacity, 1)
    }

    /// `seqs` sequences (1 to [`crate::muse::seqs::MAX_SEQS`]) sharing a pool of `capacity` rows: the first has them
    /// all from the start, as with one; the others are made at their first use and their caches grow as their
    /// conversations need ([`Engine::reserve`]), the first giving back the rows it does not hold.
    pub fn with_seqs(mut model: Model, draft: Option<Draft>, capacity: usize, seqs: usize) -> Result<Engine> {
        if let Some(d) = &draft {
            model.enable_capture(&d.cfg.target_layers)?;
        }
        let budget = capacity.max(1).next_multiple_of(crate::muse::kv::CHUNK);
        let kv = model.new_kv(capacity)?;
        Ok(Engine {
            model,
            kv,
            draft,
            marks: fresh_marks(),
            slots: HashMap::new(),
            accept: AcceptModel::default(),
            seqs: Seqs::new(seqs, budget),
        })
    }

    /// Runs a short generation (a prompt of 140 tokens: a tile of 128 and a tail, then decode and draft cycles) and forgets it:
    /// the first command buffers pay for making the model resident for the GPU and for the first use of every kernel
    /// (1.4 s measured), which a request should not.
    pub fn warm_up(&mut self, drafts: usize) -> Result<()> {
        let ids: Vec<u32> = (0..140u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut sampler = Sampler::new(Default::default());
        self.generate(false, &ids, 8, drafts, &[], &[], &[], &mut sampler, &AtomicBool::new(false), &mut |_| {})?;
        self.reset();
        Ok(())
    }

    pub fn reset(&mut self) {
        self.kv.len = 0;
        self.marks.set_snap(0, None);
        if let Some(d) = &mut self.draft {
            d.reset();
        }
    }

    /// The live state as a mark (`into`: an older mark whose buffers are reused).
    pub(super) fn mark(&self, into: Option<Mark>) -> Result<Mark> {
        let old = into.flatten();
        Ok(Some(self.kv.save_rings(&self.model.gpu, &self.model.cfg, old)?))
    }

    pub(super) fn restore(&mut self, len: usize, m: &Mark) -> Result<()> {
        if !self.reserve(len)? {
            return Err(Error(format!("KV pool full: no room for the {len} rows of the conversation")));
        }
        if let Some(r) = m {
            self.kv.restore_rings(&self.model.gpu, &self.model.cfg, r)?;
        }
        if let Some(d) = &mut self.draft {
            d.restore(len);
        }
        self.kv.len = len;
        Ok(())
    }

    /// Copies the live state into slot `name`: its rows in use and the rings. Returns the host bytes it holds.
    pub fn save(&mut self, name: &str) -> Result<u64> {
        let s = self.kv.save_all(&self.model.gpu, &self.model.cfg)?;
        let bytes = s.bytes() as u64;
        self.slots.insert(name.to_string(), s);
        Ok(bytes)
    }

    /// Host bytes of slot `name`.
    pub fn slot_bytes(&self, name: &str) -> Option<u64> {
        self.slots.get(name).map(|s| s.bytes() as u64)
    }

    /// Replaces the live state with slot `name` (the draft's context is rebuilt lazily: it only lowers acceptance).
    /// Every checkpoint of the old state is gone.
    pub fn load(&mut self, name: &str) -> Result<()> {
        let len = self.slots.get(name).ok_or_else(|| Error(format!("no slot {name}")))?.len;
        if !self.reserve(len)? {
            return Err(Error(format!("KV pool full: no room for the {len} rows of slot {name}")));
        }
        let s = &self.slots[name];
        self.kv.restore_all(&self.model.gpu, &self.model.cfg, s)?;
        self.marks.clear();
        let m = self.mark(None)?;
        self.marks.set_snap(self.kv.len, m);
        if let Some(d) = &mut self.draft {
            d.reset();
        }
        Ok(())
    }

    /// Returns the live state to checkpoint `name`: its length and rings, over the global rows of the cache (`slot`:
    /// over the rows of that slot, which holds the checkpoint's tokens: its first rows). A checkpoint whose rows were
    /// rewritten is not there ([`Marks::forget_after`]): the call fails. The checkpoint stays.
    pub fn load_checkpoint(&mut self, name: &str, slot: Option<&str>) -> Result<()> {
        self.load_checkpoint_over(name, slot.map_or(Rows::Live, Rows::Slot))
    }

    /// [`Engine::load_checkpoint`] from any sequence's checkpoints, over the rows of `rows`.
    pub fn load_checkpoint_over(&mut self, name: &str, rows: Rows) -> Result<()> {
        let owner = self.owner_of(name).ok_or_else(|| Error(format!("no such checkpoint {name}")))?;
        let (len, m) = self.marks_of(owner).remove(name).expect("the owner holds it");
        let r = (|| {
            match rows {
                Rows::Slot(s) => {
                    let held = self.slots.get(s).ok_or_else(|| Error(format!("no slot {s}")))?.len;
                    if held < len {
                        return Err(Error(format!("the slot holds {held} rows, checkpoint {name} {len}")));
                    }
                    if !self.reserve(held)? {
                        return Err(Error(format!("KV pool full: no room for the {held} rows of slot {s}")));
                    }
                    // (the slot's rows below the checkpoint are the checkpoint's; the cache is the slot's from now on)
                    self.kv.restore_all(&self.model.gpu, &self.model.cfg, &self.slots[s])?;
                    self.marks.clear();
                    if let Some(d) = &mut self.draft {
                        d.reset();
                    }
                }
                Rows::Seq(q) if q != self.selected() => {
                    if !self.reserve(len)? {
                        return Err(Error(format!("KV pool full: no room for the {len} rows of checkpoint {name}")));
                    }
                    // (sequence q's rows below the checkpoint are the checkpoint's; this cache's own marks are not true now)
                    self.copy_rows_of(q, len)?;
                    self.marks.clear();
                    if let Some(d) = &mut self.draft {
                        d.reset();
                    }
                }
                Rows::Live | Rows::Seq(_) => {}
            }
            self.restore(len, &m)
        })();
        self.marks_of(owner).insert(name, len, m);
        r
    }

    /// Changes the capacity of the cache to `capacity` rows, rounded up to a multiple of [`crate::muse::kv::CHUNK`],
    /// keeping the live state. Slots and checkpoints holding more rows than the new capacity are dropped (their names
    /// are returned; so is the snapshot, silently); below the live length it fails and nothing changes.
    pub fn resize(&mut self, capacity: usize) -> Result<(usize, Vec<String>)> {
        let capacity = capacity.next_multiple_of(crate::muse::kv::CHUNK);
        if self.seqs() > 1 {
            let mut dropped = self.resize_pool(capacity)?;
            self.drop_slots_above(capacity, &mut dropped);
            return Ok((capacity, dropped));
        }
        if capacity == self.kv.capacity {
            return Ok((capacity, vec![]));
        }
        if capacity < self.kv.len {
            return Err(Error(format!("{} tokens are live: the capacity cannot go below that", self.kv.len)));
        }
        let (gpu, cfg, mode) = (&self.model.gpu, &self.model.cfg, self.model.kv_mode());
        // (the rows of a checkpoint or the snapshot above the live length are carried over too)
        let rows = self.marks.longest_within(capacity);
        self.kv.resize(gpu, cfg, mode, capacity, rows)?;
        self.seqs.budget = capacity;
        let mut dropped = self.marks.shrink(capacity);
        self.drop_slots_above(capacity, &mut dropped);
        Ok((capacity, dropped))
    }

    /// Drops the slots that hold more rows than `capacity`, adding their names to `dropped` (then sorted).
    fn drop_slots_above(&mut self, capacity: usize, dropped: &mut Vec<String>) {
        let gone: Vec<String> = self.slots.iter().filter(|(_, s)| s.len > capacity).map(|(n, _)| n.clone()).collect();
        for n in gone {
            self.slots.remove(&n);
            dropped.push(n);
        }
        dropped.sort();
    }

    /// Tokens in the selected sequence's cache.
    pub fn len(&self) -> usize {
        self.kv.len
    }

    pub fn is_empty(&self) -> bool {
        self.kv.len == 0
    }

    /// Rows of the pool: the most a conversation may hold.
    pub fn capacity(&self) -> usize {
        self.seqs.budget
    }

    pub fn drop_slot(&mut self, name: &str) {
        self.slots.remove(name);
        self.forget_mark(name);
    }

    pub(super) fn row_logits(&self, i: usize) -> Vec<f32> {
        self.model.logits_vec(i)
    }

    /// The tree of drafts of the last proposal and the prompt lookup's `chain`, at most `rows` rows. A pass costs about the
    /// same for 2 and for 16 rows, so it is always full.
    pub(super) fn grow(&self, anchor: u32, rows: usize, sampler: &Sampler, chain: &[u32]) -> Result<TreeDraft> {
        let d = self.draft.as_ref().ok_or_else(|| Error("no draft model".into()))?;
        let lat = d.lattice();
        let scores = |prev: u32, i: usize| tree_scores(d, lat, prev, i);
        build_with_shape(scores, anchor, &self.accept, rows, &tree_cost(), chain, &tree_shape(sampler))
    }

    /// The nodes a tree over the candidates `lat` and the prompt lookup's `chain` may have, at most `rows`, best first
    /// (the rows of a pass several trees share are taken from these: [`crate::draft::tree::share`]).
    pub(super) fn grow_nodes(
        &self,
        lat: &Lattice,
        anchor: u32,
        rows: usize,
        sampler: &Sampler,
        chain: &[u32],
    ) -> Result<Grown> {
        let d = self.draft.as_ref().ok_or_else(|| Error("no draft model".into()))?;
        let scores = |prev: u32, i: usize| tree_scores(d, lat, prev, i);
        grow(scores, anchor, &self.accept, rows.min(BLOCK), chain, &tree_shape(sampler))
    }

    /// Runs the tree `t` from position `pos` and walks it: the rows the target agrees with and its token after the last of them.
    pub(super) fn verify_tree(
        &mut self,
        t: &TreeDraft,
        pos: usize,
        sampler: &mut Sampler,
    ) -> Result<(Vec<usize>, u32)> {
        let mut rows: Vec<[u32; 2]> = Vec::with_capacity(t.ids.len());
        for (i, &p) in t.parents.iter().enumerate() {
            let above = if p < 0 { 0 } else { rows[p as usize][1] };
            rows.push([(pos + t.depth[i]) as u32, above | 1 << i]);
        }
        self.model.forward_tree(&mut self.kv, &t.ids, &rows)?;
        Ok(self.walk_tree(t, 0, sampler))
    }

    /// Walks the tree `t` whose rows' logits are rows `row0..` of the last pass: the rows the target agrees with and its
    /// token after the last of them.
    pub(super) fn walk_tree(&mut self, t: &TreeDraft, row0: usize, sampler: &mut Sampler) -> (Vec<usize>, u32) {
        if sampler.greedy() {
            let (mut path, mut toks) = (vec![0usize], vec![u32::MAX; t.ids.len()]);
            loop {
                let row = path[path.len() - 1];
                let tok = sampler.pick_after(&self.row_logits(row0 + row), &t.branch(row));
                toks[row] = tok;
                match t.children(row).find(|&c| t.ids[c] == tok) {
                    Some(c) => path.push(c),
                    None => {
                        t.observe(&mut self.accept, &path, &toks);
                        return (path, tok);
                    }
                }
            }
        }
        // (the walk takes one number per child tried and one for the last token)
        let mut u: Vec<f64> = (0..2 * BLOCK).map(|_| sampler.next_f32() as f64).collect();
        let (path, out, dists) = t.walk_sampled(
            |r| {
                let logits = self.row_logits(row0 + r);
                sampler.dist_after(&logits, &t.branch(r)).into_iter().map(|(t, p)| (t, p as f64)).collect()
            },
            || u.pop().unwrap_or(0.5),
            |_| false,
        );
        t.observe_sampled(&mut self.accept, &path, &dists);
        (path, out[out.len() - 1])
    }
}

/// The candidates of drafted row `i` of `lat` and their selector scores after the token `prev` (None past the last row).
#[allow(clippy::type_complexity)]
fn tree_scores(d: &Draft, lat: &Lattice, prev: u32, i: usize) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
    match lat.cands.get(i) {
        Some(c) => Ok(Some((c.iter().map(|x| x.1).collect(), d.scores(lat, i, prev)?))),
        None => Ok(None),
    }
}

/// The cost of a tree's rows: flat, a pass of 2 and of 16 rows costs about the same.
pub(super) fn tree_cost() -> TreeCost {
    TreeCost::fixed(vec![1.0; BLOCK], 0.2)
}

/// Candidate children per node, and the request's sampling for a sampled tree.
fn tree_shape(sampler: &Sampler) -> Shape {
    let o = &sampler.opts;
    let sampled = (!sampler.greedy()).then_some(Sampled { temperature: o.temperature, top_k: o.top_k, top_p: o.top_p });
    Shape { kids: 4, sampled }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drafts_never_write_rows_past_the_cache() {
        // (the anchor's row and k drafts: pos + 1 + k <= capacity)
        assert_eq!(room_for_drafts(15, 4096, 100), 15);
        assert_eq!(room_for_drafts(15, 4096, 4090), 5);
        assert_eq!(room_for_drafts(15, 4096, 4095), 0);
        assert_eq!(room_for_drafts(15, 4096, 4096), 0);
        for pos in 0..40 {
            assert!(pos + 1 + room_for_drafts(15, 32, pos) <= 32 || room_for_drafts(15, 32, pos) == 0);
        }
    }
}
