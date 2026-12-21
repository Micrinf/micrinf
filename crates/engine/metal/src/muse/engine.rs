//! Generation on top of `Model`: prefill, decode, and decode with the DFlash2 draft: the target runs the anchor and up to 15
//! drafts in one pass, a tree that branches where the draft is unsure (built by the Qwen4 engine's builder) or, with a fixed
//! number of drafts, one line; it keeps the path it agrees with, plus its own next token (greedy, or speculative sampling
//! against the sampling distribution). The state of a conversation is the KV cache and its length.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::draft::tree::{build_with_shape, AcceptModel, Sampled, Shape, TreeCost, TreeDraft};
use micrinf_engine_common::{Error, Result};

use crate::muse::draft::{Draft, BLOCK};
use crate::muse::kv::{Kv, Rings, Saved};
use crate::muse::marks::Marks;
use crate::muse::model::{Inject, Model, Want};
use crate::muse::sample::Sampler;

/// `drafts` of [`Engine::generate`]: the draft count of each cycle follows the acceptance of the last two cycles.
pub const ADAPTIVE: usize = usize::MAX;

/// At most `k` drafts for a block of the anchor and its drafts written at rows `pos..` of a cache of `capacity` rows.
fn room_for_drafts(k: usize, capacity: usize, pos: usize) -> usize {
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
    /// seconds in the draft pass, the verify pass (with its sampling), and the draft context update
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

/// A point of the conversation that can be returned to: its length (in [`Marks`]) and the sliding layers' rings, None at
/// length 0 (nothing to put back). The global layers' rows are not copied: they stay in the cache, and the mark is kept
/// only while no row below its length is rewritten ([`Marks::forget_after`], called before every pass). What can be
/// restored: the sliding layers keep the last window + 2048 positions, the global layers everything.
type Mark = Option<Rings>;

fn mark_bytes(m: &Mark) -> u64 {
    m.as_ref().map_or(0, Rings::bytes) as u64
}

pub struct Engine {
    pub model: Model,
    pub kv: Kv,
    pub draft: Option<Draft>,
    /// the snapshot (the state right after the previous generation's prompt prefill: `generate(from_snap = true)`
    /// returns to it) and the checkpoints saved during a prefill, by name
    marks: Marks<Mark>,
    /// named copies of a state: the rows in use, no more
    slots: HashMap<String, Saved>,
    /// how often a draft candidate turns out right, by its depth and the draft's confidence (learned as it goes)
    accept: AcceptModel,
}

impl Engine {
    pub fn new(mut model: Model, draft: Option<Draft>, capacity: usize) -> Result<Engine> {
        if let Some(d) = &draft {
            model.enable_capture(&d.cfg.target_layers)?;
        }
        let kv = model.new_kv(capacity)?;
        Ok(Engine {
            model,
            kv,
            draft,
            marks: {
                let mut m = Marks::default();
                m.set_snap(0, None);
                m
            },
            slots: HashMap::new(),
            accept: AcceptModel::default(),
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
    fn mark(&self, into: Option<Mark>) -> Result<Mark> {
        let old = into.flatten();
        Ok(Some(self.kv.save_rings(&self.model.gpu, &self.model.cfg, old)?))
    }

    fn restore(&mut self, len: usize, m: &Mark) -> Result<()> {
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

    /// Bytes checkpoint `name` holds.
    pub fn checkpoint_bytes(&self, name: &str) -> Option<u64> {
        self.marks.get(name).map(|m| mark_bytes(&m.1))
    }

    /// Host bytes of slot `name`.
    pub fn slot_bytes(&self, name: &str) -> Option<u64> {
        self.slots.get(name).map(|s| s.bytes() as u64)
    }

    /// Replaces the live state with slot `name` (the draft's context is rebuilt lazily: it only lowers acceptance).
    /// Every checkpoint of the old state is gone.
    pub fn load(&mut self, name: &str) -> Result<()> {
        let s = self.slots.get(name).ok_or_else(|| Error(format!("no slot {name}")))?;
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
        let (len, m) = self.marks.remove(name).ok_or_else(|| Error(format!("no such checkpoint {name}")))?;
        let r = (|| {
            if let Some(s) = slot {
                let s = self.slots.get(s).ok_or_else(|| Error(format!("no slot {s}")))?;
                if s.len < len {
                    return Err(Error(format!("the slot holds {} rows, checkpoint {name} {len}", s.len)));
                }
                // (the slot's rows below the checkpoint are the checkpoint's; the cache is the slot's from now on)
                self.kv.restore_all(&self.model.gpu, &self.model.cfg, s)?;
                self.marks.clear();
                if let Some(d) = &mut self.draft {
                    d.reset();
                }
            }
            self.restore(len, &m)
        })();
        self.marks.insert(name, len, m);
        r
    }

    /// Changes the capacity of the cache to `capacity` rows, rounded up to a multiple of [`crate::muse::kv::CHUNK`],
    /// keeping the live state. Slots and checkpoints holding more rows than the new capacity are dropped (their names
    /// are returned; so is the snapshot, silently); below the live length it fails and nothing changes.
    pub fn resize(&mut self, capacity: usize) -> Result<(usize, Vec<String>)> {
        let capacity = capacity.next_multiple_of(crate::muse::kv::CHUNK);
        if capacity == self.kv.capacity {
            return Ok((capacity, vec![]));
        }
        if capacity < self.kv.len {
            return Err(Error(format!("{} tokens are live: the capacity cannot go below that", self.kv.len)));
        }
        let (gpu, cfg, mode) = (&self.model.gpu, &self.model.cfg, self.model.kv_mode());
        // (the rows of a checkpoint or the snapshot above the live length are carried over too)
        let rows = self.marks.longest_within(capacity);
        self.kv = self.kv.resized(gpu, cfg, mode, capacity, rows)?;
        let mut dropped = self.marks.shrink(capacity);
        let gone: Vec<String> = self.slots.iter().filter(|(_, s)| s.len > capacity).map(|(n, _)| n.clone()).collect();
        for n in gone {
            self.slots.remove(&n);
            dropped.push(n);
        }
        dropped.sort();
        Ok((capacity, dropped))
    }

    pub fn len(&self) -> usize {
        self.kv.len
    }

    pub fn is_empty(&self) -> bool {
        self.kv.len == 0
    }

    pub fn capacity(&self) -> usize {
        self.kv.capacity
    }

    pub fn drop_slot(&mut self, name: &str) {
        self.slots.remove(name);
        self.marks.remove(name);
    }

    fn row_logits(&self, i: usize) -> Vec<f32> {
        self.model.logits_vec(i)
    }

    /// Runs `ids` through the model in passes; a checkpoint `(at, name)` of `stops` is saved once `ids[..at]` is in (the
    /// passes end there). None: cancelled (what was read stays consumed).
    fn prefill(
        &mut self,
        ids: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Option<Vec<f32>>> {
        let mut cuts: Vec<usize> = stops.iter().map(|s| s.0).filter(|&a| a > 0 && a < ids.len()).collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts.push(ids.len());
        let mut done = 0;
        for end in cuts {
            for n in self.model.passes(end - done) {
                let chunk = &ids[done..done + n];
                if cancel.load(Ordering::Relaxed) {
                    return Ok(None);
                }
                let pos0 = self.kv.len;
                // the pictures' rows inside this pass, with its own token numbers
                let here: Vec<Inject> = pictures
                    .iter()
                    .filter_map(|p| {
                        let (a, b) = (p.at.max(done), (p.at + p.count).min(done + n));
                        (a < b).then(|| Inject {
                            rows: p.rows.clone(),
                            at: a - done,
                            src: p.src + a - p.at,
                            count: b - a,
                        })
                    })
                    .collect();
                self.model.set_images(here);
                self.model.forward(&mut self.kv, chunk, Want::Rows(1), None)?;
                if let Some(d) = &mut self.draft {
                    let feats = self.model.features().expect("capture is on with a draft").clone();
                    d.push_context(&mut self.model, &feats, chunk.len(), pos0)?;
                }
                done += chunk.len();
                on_event(Event::Progress(done, ids.len()));
            }
            if end < ids.len() {
                for (_, name) in stops.iter().filter(|s| s.0 == end) {
                    let old = self.marks.remove(name).map(|s| s.1);
                    let m = self.mark(old)?;
                    on_event(Event::Checkpoint(name.clone(), mark_bytes(&m)));
                    self.marks.insert(name, self.kv.len, m);
                }
            }
        }
        Ok(Some(self.row_logits(0)))
    }

    /// The tree of drafts of the last proposal, at most `rows` rows. A pass costs about the same for 2 and for 16 rows, so it is always full.
    fn grow(&self, anchor: u32, rows: usize, sampler: &Sampler) -> Result<TreeDraft> {
        let d = self.draft.as_ref().ok_or_else(|| Error("no draft model".into()))?;
        let lat = &d.lattice;
        let o = &sampler.opts;
        let sampled =
            (!sampler.greedy()).then_some(Sampled { temperature: o.temperature, top_k: o.top_k, top_p: o.top_p });
        let scores = |prev: u32, i: usize| match lat.cands.get(i) {
            Some(c) => Ok(Some((c.iter().map(|x| x.1).collect(), d.scores(lat, i, prev)?))),
            None => Ok(None),
        };
        let cost = TreeCost::fixed(vec![1.0; BLOCK], 0.2);
        build_with_shape(scores, anchor, &self.accept, rows, &cost, &[], &Shape { kids: 4, sampled })
    }

    /// Runs the tree `t` from position `pos` and walks it: the rows the target agrees with and its token after the last of them.
    fn verify_tree(&mut self, t: &TreeDraft, pos: usize, sampler: &mut Sampler) -> Result<(Vec<usize>, u32)> {
        let mut rows: Vec<[u32; 2]> = Vec::with_capacity(t.ids.len());
        for (i, &p) in t.parents.iter().enumerate() {
            let above = if p < 0 { 0 } else { rows[p as usize][1] };
            rows.push([(pos + t.depth[i]) as u32, above | 1 << i]);
        }
        self.model.forward_tree(&mut self.kv, &t.ids, &rows)?;
        if sampler.greedy() {
            let (mut path, mut toks) = (vec![0usize], vec![u32::MAX; t.ids.len()]);
            loop {
                let row = path[path.len() - 1];
                let tok = sampler.pick_after(&self.row_logits(row), &t.branch(row));
                toks[row] = tok;
                match t.children(row).find(|&c| t.ids[c] == tok) {
                    Some(c) => path.push(c),
                    None => {
                        t.observe(&mut self.accept, &path, &toks);
                        return Ok((path, tok));
                    }
                }
            }
        }
        // (the walk takes one number per child tried and one for the last token)
        let mut u: Vec<f64> = (0..2 * BLOCK).map(|_| sampler.next_f32() as f64).collect();
        let (path, out, dists) = t.walk_sampled(
            |r| sampler.dist_after(&self.row_logits(r), &t.branch(r)).into_iter().map(|(t, p)| (t, p as f64)).collect(),
            || u.pop().unwrap_or(0.5),
            |_| false,
        );
        t.observe_sampled(&mut self.accept, &path, &dists);
        Ok((path, out[out.len() - 1]))
    }

    /// The end of a cycle: the draft's context takes the `a + 1` rows kept from `pos`, and the accepted drafts `block[1..=a]` are
    /// emitted. The reason when the generation ends here.
    #[allow(clippy::too_many_arguments)]
    fn emit(
        &mut self,
        block: &[u32],
        a: usize,
        pos: usize,
        max_new: usize,
        eos: &[u32],
        sampler: &mut Sampler,
        st: &mut Stats,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Option<Reason>> {
        let t0 = Instant::now();
        let feats = self.model.features().expect("capture").clone();
        let d = self.draft.as_mut().expect("checked");
        d.push_context(&mut self.model, &feats, a + 1, pos)?;
        st.context_s += t0.elapsed().as_secs_f64();
        for (j, &tok) in block[1..=a].iter().enumerate() {
            st.generated += 1;
            sampler.note(tok);
            on_event(Event::Token(tok));
            let stop = eos.contains(&tok);
            // (a loop is looked for token by token on the accepted path, as plain decoding does: what follows is cut)
            let looped = !stop && sampler.looped();
            if stop || looped || st.generated >= max_new {
                // rows kept: the anchor and the drafts before this one; `tok` is the unconsumed last token
                self.kv.len = pos + j + 1;
                return Ok(Some(if stop {
                    Reason::Eos
                } else if looped {
                    Reason::Loop
                } else {
                    Reason::Length
                }));
            }
        }
        Ok(None)
    }

    /// Appends `ids` to the cache (after returning to the snapshot when `from_snap`), prefills them and generates up to
    /// `max_new` tokens, each passed to `on_event`. `drafts`: draft tokens per cycle (0: no draft; [`ADAPTIVE`]: chosen per cycle). After the call the
    /// cache holds the prompt and every generated token but the last.
    #[allow(clippy::too_many_arguments)]
    pub fn generate(
        &mut self,
        from_snap: bool,
        ids: &[u32],
        max_new: usize,
        drafts: usize,
        eos: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        sampler: &mut Sampler,
        cancel: &AtomicBool,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<(Reason, Stats)> {
        if ids.is_empty() {
            return Err(Error("generate needs at least one token".into()));
        }
        if from_snap {
            let (len, m) = self.marks.take_snap().ok_or_else(|| Error("the snapshot was overwritten".into()))?;
            let r = self.restore(len, &m);
            self.marks.set_snap(len, m);
            r?;
        }
        // (the pass writes the rows from here on: no mark above it is kept)
        self.marks.forget_after(self.kv.len);
        if self.kv.len + ids.len() + max_new > self.kv.capacity {
            return Err(Error(format!(
                "{} tokens do not fit the cache of {}",
                self.kv.len + ids.len() + max_new,
                self.kv.capacity
            )));
        }
        let mut st = Stats { prompt: ids.len(), ..Default::default() };
        let t = Instant::now();
        let Some(first) = self.prefill(ids, stops, pictures, cancel, on_event)? else {
            // (the caller goes on from the rows that were read)
            st.context = self.kv.len;
            return Ok((Reason::Cancelled, st));
        };
        st.prefill_s = t.elapsed().as_secs_f64();
        let old = self.marks.take_snap().map(|s| s.1);
        let m = self.mark(old)?;
        self.marks.set_snap(self.kv.len, m);
        let t = Instant::now();
        let eos: Vec<u32> = if eos.is_empty() { self.model.cfg.eos.clone() } else { eos.to_vec() };
        let mut anchor = sampler.pick(&first);
        let mut reason = Reason::Length;
        let mut length = DraftLength::default();
        'outer: while st.generated < max_new {
            st.generated += 1;
            sampler.note(anchor);
            on_event(Event::Token(anchor));
            if eos.contains(&anchor) {
                reason = Reason::Eos;
                break;
            }
            if sampler.looped() {
                reason = Reason::Loop;
                break;
            }
            if st.generated >= max_new {
                break;
            }
            if cancel.load(Ordering::Relaxed) {
                reason = Reason::Cancelled;
                break;
            }
            let pos = self.kv.len;
            let k = if drafts == ADAPTIVE { length.next() } else { drafts.min(BLOCK - 1) };
            // (the block's rows must fit the cache: near its end a reply goes on in plain steps and ends as Length)
            let k = room_for_drafts(k, self.kv.capacity, pos);
            if k == 0 || self.draft.is_none() {
                self.model.forward(&mut self.kv, &[anchor], Want::Rows(1), None)?;
                if let Some(d) = &mut self.draft {
                    let feats = self.model.features().expect("capture").clone();
                    d.push_context(&mut self.model, &feats, 1, pos)?;
                }
                anchor = sampler.pick(&self.row_logits(0));
                continue;
            }
            let t0 = Instant::now();
            let tree = self.model.trees() && drafts == ADAPTIVE;
            let k = if tree { BLOCK - 1 } else { k };
            let d = self.draft.as_mut().expect("checked");
            let prop = d.propose(&mut self.model, anchor, pos, k)?;
            let mut block = vec![anchor];
            if tree {
                let t = self.grow(anchor, BLOCK.min(self.kv.capacity - pos), sampler)?;
                st.draft_s += t0.elapsed().as_secs_f64();
                let t0 = Instant::now();
                let (path, next) = self.verify_tree(&t, pos, sampler)?;
                st.verify_s += t0.elapsed().as_secs_f64();
                block.extend(path[1..].iter().map(|&r| t.ids[r]));
                self.model.keep_path(&mut self.kv, pos, &path);
                let a = path.len() - 1;
                st.cycles += 1;
                st.accepted += a;
                if let Some(r) = self.emit(&block, a, pos, max_new, &eos, sampler, &mut st, on_event)? {
                    reason = r;
                    break 'outer;
                }
                anchor = next;
                continue;
            }
            st.draft_s += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            block.extend_from_slice(&prop.tokens[..k]);
            self.model.forward(&mut self.kv, &block, Want::Rows(block.len()), None)?;
            // accepted drafts, and the token after them
            let mut a = 0;
            let next;
            if sampler.greedy() {
                loop {
                    let tok = sampler.pick_after(&self.row_logits(a), &block[1..=a]);
                    if a < k && block[a + 1] == tok {
                        a += 1;
                    } else {
                        next = tok;
                        break;
                    }
                }
            } else {
                loop {
                    let dist = sampler.dist_after(&self.row_logits(a), &block[1..=a]);
                    if a == k {
                        next = sampler.draw(&dist);
                        break;
                    }
                    match sampler.verify(&dist, block[a + 1]) {
                        Ok(()) => a += 1,
                        Err(t) => {
                            next = t;
                            break;
                        }
                    }
                }
            }
            st.verify_s += t0.elapsed().as_secs_f64();
            st.cycles += 1;
            st.accepted += a;
            length.note(a);
            if a < k {
                st.rejected += 1;
                st.runner_up += usize::from(prop.alts[a] == next);
            }
            self.kv.len = pos + a + 1;
            if let Some(r) = self.emit(&block, a, pos, max_new, &eos, sampler, &mut st, on_event)? {
                reason = r;
                break 'outer;
            }
            anchor = next;
        }
        st.decode_s = t.elapsed().as_secs_f64();
        st.context = self.kv.len;
        Ok((reason, st))
    }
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
