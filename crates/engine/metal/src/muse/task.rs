//! A generation as a task of work units: a prefill pass, or a decode cycle (one decode step, or the draft's block and the
//! target's verify pass). `start` prepares it, `unit` runs the next unit; [`Engine::generate`] runs the units to the end
//! and the shared engine thread runs them in turns with other sequences' (`start` / `run`), or several sequences'
//! decode steps in one pass ([`crate::muse::merged`]). The units do what one call over the whole generation did, in the
//! same order, so the answers do not depend on how they are run.
//!
//! Between units the state of a task is: the prompt read up to `done` (prefill), or the last token emitted (`anchor`),
//! which the cache does not hold yet (decode).
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use micrinf_engine_common::{Error, Result};

use crate::draft::lookup::{min_match, Lookup};
use crate::draft::tree::CHAIN_DEPTH;

use crate::muse::draft::BLOCK;
use crate::muse::engine::{room_for_drafts, DraftLength, Engine, Event, Reason, Stats, ADAPTIVE};
use crate::muse::model::{Inject, Want};
use crate::muse::sample::Sampler;

/// Rows a decode cycle may write from the position on: the anchor and up to `BLOCK - 1` drafts.
pub const CYCLE_ROWS: usize = BLOCK;

/// A cycle's block proposed in the pass of the cycle before's context rows (`MICRINF_MUSE_DRAFT_AHEAD=0`: apart).
fn draft_ahead() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_MUSE_DRAFT_AHEAD").map_or(true, |v| v != "0"))
}

pub struct Task {
    pub sampler: Sampler,
    pub st: Stats,
    pub(super) max_new: usize,
    /// drafts per cycle: 0 none, [`ADAPTIVE`], or a fixed number
    pub(super) drafts: usize,
    eos: Vec<u32>,
    ids: Vec<u32>,
    stops: Vec<(usize, String)>,
    pictures: Vec<Inject>,
    pub(super) phase: Phase,
    pub(super) length: DraftLength,
    /// the prompt lookup of a generation with trees (`MICRINF_TREE_LOOKUP`: 0 off, n >= 3 the tokens that must match):
    /// the prompt and every token emitted; a tree also holds what followed an earlier occurrence of their end
    pub(super) lookup: Option<Lookup>,
    t0: Instant,
    t1: Option<Instant>,
}

pub(super) enum Phase {
    /// `done` tokens of the prompt read; `passes`: those left before the next end in `cuts` (a checkpoint, the last
    /// is the prompt's end)
    Prefill {
        done: usize,
        passes: Vec<usize>,
        cuts: Vec<usize>,
    },
    /// `anchor` was emitted; the cache does not hold it yet
    Decode {
        anchor: u32,
    },
    Done(Reason),
}

/// What a unit ended with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    More,
    /// the pool has no room for the unit's rows (the sequence needs this many): nothing was done
    Blocked(usize),
    Done(Reason),
}

impl Task {
    /// The token the cache does not hold yet, while decoding.
    pub fn anchor(&self) -> Option<u32> {
        match self.phase {
            Phase::Decode { anchor } => Some(anchor),
            _ => None,
        }
    }

    /// Emits `tok`: the reason when the generation ends with it.
    pub(super) fn emit(&mut self, tok: u32, on_event: &mut dyn FnMut(Event)) -> Option<Reason> {
        self.st.generated += 1;
        self.sampler.note(tok);
        if let Some(l) = &mut self.lookup {
            l.push(tok);
        }
        on_event(Event::Token(tok));
        if self.eos.contains(&tok) {
            Some(Reason::Eos)
        } else if self.sampler.looped() {
            Some(Reason::Loop)
        } else if self.st.generated >= self.max_new {
            Some(Reason::Length)
        } else {
            None
        }
    }

    /// After a decode cycle: emits `next`, the token after the accepted ones (when the cycle has not ended it).
    pub(super) fn go_on(&mut self, ended: Option<Reason>, next: u32, on_event: &mut dyn FnMut(Event)) -> Step {
        let r = ended.or_else(|| self.emit(next, on_event));
        self.phase = match r {
            Some(r) => Phase::Done(r),
            None => Phase::Decode { anchor: next },
        };
        r.map_or(Step::More, Step::Done)
    }
}

impl Engine {
    /// Prepares a generation on the selected sequence: `ids` after the cache (after returning to the snapshot when
    /// `from_snap`), up to `max_new` tokens. `drafts`: draft tokens per cycle (0: no draft; [`ADAPTIVE`]: chosen per
    /// cycle); `eos` (empty: the model's), `stops` (checkpoints `(at, name)` saved once `ids[..at]` is in), `pictures`.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        from_snap: bool,
        ids: &[u32],
        max_new: usize,
        drafts: usize,
        eos: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        sampler: Sampler,
    ) -> Result<Task> {
        self.begin(from_snap, ids, max_new)?;
        Ok(self.task(ids, max_new, drafts, eos, stops, pictures, sampler))
    }

    /// What can fail of [`Engine::start`]: the prompt, the return to the snapshot, the room for the generation.
    fn begin(&mut self, from_snap: bool, ids: &[u32], max_new: usize) -> Result<()> {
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
        if self.kv.len + ids.len() + max_new > self.capacity() {
            return Err(Error(format!(
                "{} tokens do not fit the cache of {}",
                self.kv.len + ids.len() + max_new,
                self.capacity()
            )));
        }
        Ok(())
    }

    /// The task of a generation [`Engine::begin`] accepted.
    #[allow(clippy::too_many_arguments)]
    fn task(
        &self,
        ids: &[u32],
        max_new: usize,
        drafts: usize,
        eos: &[u32],
        stops: &[(usize, String)],
        pictures: &[Inject],
        sampler: Sampler,
    ) -> Task {
        let mut cuts: Vec<usize> = stops.iter().map(|s| s.0).filter(|&a| a > 0 && a < ids.len()).collect();
        cuts.sort_unstable();
        cuts.dedup();
        cuts.push(ids.len());
        let passes = self.model.passes(cuts[0]);
        let trees = self.draft.is_some() && self.model.trees() && drafts == ADAPTIVE;
        Task {
            sampler,
            st: Stats { prompt: ids.len(), ..Default::default() },
            max_new,
            drafts,
            eos: if eos.is_empty() { self.model.cfg.eos.clone() } else { eos.to_vec() },
            ids: ids.to_vec(),
            stops: stops.to_vec(),
            pictures: pictures.to_vec(),
            phase: Phase::Prefill { done: 0, passes, cuts },
            length: DraftLength::default(),
            lookup: min_match().filter(|_| trees).map(|m| Lookup::new(ids, m)),
            t0: Instant::now(),
            t1: None,
        }
    }

    /// Runs the next unit of `t`, which belongs to the selected sequence.
    pub fn unit(&mut self, t: &mut Task, on_event: &mut dyn FnMut(Event)) -> Result<Step> {
        match t.phase {
            Phase::Prefill { .. } => self.prefill_unit(t, on_event),
            Phase::Decode { anchor } => self.decode_unit(t, anchor, on_event),
            Phase::Done(r) => Ok(Step::Done(r)),
        }
    }

    /// Ends `t` (cancelled when it had not ended): its counters, with the cache's length.
    pub fn finish(&self, t: &mut Task) -> (Reason, Stats) {
        let reason = match t.phase {
            Phase::Done(r) => r,
            _ => Reason::Cancelled,
        };
        t.st.decode_s = t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64());
        t.st.context = self.kv.len;
        (reason, std::mem::take(&mut t.st))
    }

    /// One pass of the prompt; at a checkpoint's end the checkpoint is saved, at the prompt's end the first token is
    /// picked and emitted.
    fn prefill_unit(&mut self, t: &mut Task, on_event: &mut dyn FnMut(Event)) -> Result<Step> {
        let Phase::Prefill { done, passes, cuts } = &mut t.phase else { unreachable!() };
        let n = passes.first().copied().unwrap_or(cuts[0] - *done);
        if !self.reserve(self.kv.len + n)? {
            return Ok(Step::Blocked(self.kv.len + n));
        }
        if !passes.is_empty() {
            passes.remove(0);
        }
        let (at, ids) = (*done, &t.ids);
        let chunk = &ids[at..at + n];
        let pos0 = self.kv.len;
        // the pictures' rows inside this pass, with its own token numbers
        let here: Vec<Inject> = t
            .pictures
            .iter()
            .filter_map(|p| {
                let (a, b) = (p.at.max(at), (p.at + p.count).min(at + n));
                (a < b).then(|| Inject { rows: p.rows.clone(), at: a - at, src: p.src + a - p.at, count: b - a })
            })
            .collect();
        self.model.set_images(here);
        self.model.forward(&mut self.kv, chunk, Want::Rows(1), None)?;
        if let Some(d) = &mut self.draft {
            let feats = self.model.features().expect("capture is on with a draft").clone();
            d.push_context(&mut self.model, &feats, chunk.len(), pos0)?;
        }
        *done += n;
        let done = *done;
        on_event(Event::Progress(done, ids.len()));
        if done < cuts[0] {
            return Ok(Step::More);
        }
        if done < ids.len() {
            for (_, name) in t.stops.iter().filter(|s| s.0 == done) {
                let old = self.marks.remove(name).map(|s| s.1);
                let m = self.mark(old)?;
                on_event(Event::Checkpoint(name.clone(), crate::muse::engine::mark_bytes(&m)));
                self.marks.insert(name, self.kv.len, m);
            }
            cuts.remove(0);
            *passes = self.model.passes(cuts[0] - done);
            return Ok(Step::More);
        }
        let first = self.row_logits(0);
        t.st.prefill_s = t.t0.elapsed().as_secs_f64();
        let old = self.marks.take_snap().map(|s| s.1);
        let m = self.mark(old)?;
        self.marks.set_snap(self.kv.len, m);
        t.t1 = Some(Instant::now());
        let anchor = t.sampler.pick(&first);
        if t.max_new == 0 {
            t.phase = Phase::Done(Reason::Length);
            return Ok(Step::Done(Reason::Length));
        }
        Ok(t.go_on(None, anchor, on_event))
    }

    /// The drafts of a decode cycle of `t` from position `pos`: 0 for a plain step; a tree's block has all of them.
    fn cycle_drafts(&self, t: &Task, pos: usize) -> usize {
        let k = if t.drafts == ADAPTIVE { t.length.next() } else { t.drafts.min(BLOCK - 1) };
        // (the block's rows must fit the cache: near its end a reply goes on in plain steps and ends as Length)
        let k = room_for_drafts(k, self.kv.capacity, pos);
        if k == 0 || self.draft.is_none() {
            0
        } else if self.model.trees() && t.drafts == ADAPTIVE {
            BLOCK - 1
        } else {
            k
        }
    }

    /// One decode cycle from `anchor`: a decode step, or the draft's block (a tree or a line) and its verify pass.
    fn decode_unit(&mut self, t: &mut Task, anchor: u32, on_event: &mut dyn FnMut(Event)) -> Result<Step> {
        let pos = self.kv.len;
        let need = (pos + CYCLE_ROWS).min(self.capacity()).max(pos + 1);
        if !self.reserve(need)? {
            return Ok(Step::Blocked(need));
        }
        let drafts = t.drafts;
        let k = self.cycle_drafts(t, pos);
        if k == 0 {
            self.model.forward(&mut self.kv, &[anchor], Want::Rows(1), None)?;
            if let Some(d) = &mut self.draft {
                let feats = self.model.features().expect("capture").clone();
                d.push_context(&mut self.model, &feats, 1, pos)?;
            }
            let next = t.sampler.pick(&self.row_logits(0));
            return Ok(t.go_on(None, next, on_event));
        }
        let t0 = Instant::now();
        let tree = self.model.trees() && drafts == ADAPTIVE;
        let d = self.draft.as_mut().expect("checked");
        let prop = d.propose(&mut self.model, anchor, pos, k)?;
        let mut block = vec![anchor];
        if tree {
            let chain = t.lookup.as_ref().map_or(Vec::new(), |l| l.chain(CHAIN_DEPTH));
            t.st.chained += usize::from(!chain.is_empty());
            let tr = self.grow(anchor, BLOCK.min(self.kv.capacity - pos), &t.sampler, &chain)?;
            t.st.draft_s += t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            let (path, next) = self.verify_tree(&tr, pos, &mut t.sampler)?;
            t.st.verify_s += t0.elapsed().as_secs_f64();
            block.extend(path[1..].iter().map(|&r| tr.ids[r]));
            self.model.keep_path(&mut self.kv, pos, &path);
            let a = path.len() - 1;
            t.st.cycles += 1;
            t.st.accepted += a;
            return self.end_cycle(t, &block, a, pos, next, on_event);
        }
        t.st.draft_s += t0.elapsed().as_secs_f64();
        let t0 = Instant::now();
        block.extend_from_slice(&prop.tokens[..k]);
        self.model.forward(&mut self.kv, &block, Want::Rows(block.len()), None)?;
        let (a, next) = self.accept_line(t, &block, 0);
        t.st.verify_s += t0.elapsed().as_secs_f64();
        t.st.cycles += 1;
        t.st.accepted += a;
        t.length.note(a);
        if a < k {
            t.st.rejected += 1;
            t.st.runner_up += usize::from(prop.alts[a] == next);
        }
        self.kv.len = pos + a + 1;
        self.end_cycle(t, &block, a, pos, next, on_event)
    }

    /// The verify of a line of drafts `block` (the anchor and `block.len() - 1` drafts) whose rows' logits are rows
    /// `row0..` of the last pass: the drafts accepted and the token after them (greedy, or speculative sampling).
    pub(super) fn accept_line(&self, t: &mut Task, block: &[u32], row0: usize) -> (usize, u32) {
        let k = block.len() - 1;
        let mut a = 0;
        if t.sampler.greedy() {
            loop {
                let tok = t.sampler.pick_after(&self.row_logits(row0 + a), &block[1..=a]);
                if a < k && block[a + 1] == tok {
                    a += 1;
                } else {
                    return (a, tok);
                }
            }
        }
        loop {
            let dist = t.sampler.dist_after(&self.row_logits(row0 + a), &block[1..=a]);
            if a == k {
                return (a, t.sampler.draw(&dist));
            }
            match t.sampler.verify(&dist, block[a + 1]) {
                Ok(()) => a += 1,
                Err(tok) => return (a, tok),
            }
        }
    }

    /// The end of a draft cycle: the accepted drafts `block[1..=a]` and the token after them, `next`, are emitted, and
    /// the draft's context takes the `a + 1` rows kept from `pos` (their features are the first rows of the last pass).
    /// When the generation goes on and its next cycle drafts, that cycle's block pass shares the command buffer of these
    /// context rows ([`crate::muse::draft::Draft::push_and_propose`]): the same proposal, one wait less
    /// (`MICRINF_MUSE_DRAFT_AHEAD=0`: apart, to compare).
    fn end_cycle(
        &mut self,
        t: &mut Task,
        block: &[u32],
        a: usize,
        pos: usize,
        next: u32,
        on_event: &mut dyn FnMut(Event),
    ) -> Result<Step> {
        let ended = self.emit_drafts(t, block, a, pos, on_event);
        let step = t.go_on(ended, next, on_event);
        let t0 = Instant::now();
        let feats = self.model.features().expect("capture").clone();
        let ahead = match step {
            Step::More => self.drafts_ahead(t, pos + a + 1),
            _ => 0,
        };
        let d = self.draft.as_mut().expect("checked");
        if ahead > 0 {
            d.push_and_propose(&mut self.model, &feats, a + 1, pos, next, ahead)?;
            t.st.draft_s += t0.elapsed().as_secs_f64();
        } else {
            d.push_context(&mut self.model, &feats, a + 1, pos)?;
            t.st.context_s += t0.elapsed().as_secs_f64();
        }
        Ok(step)
    }

    /// The drafts of the next cycle of `t` (from `pos`) when its block can be proposed now, in the pass of this cycle's
    /// context rows: the cycle drafts, and its room is there already (the cycle's reserve then changes nothing, so it
    /// drafts as many as now). 0: not ahead.
    fn drafts_ahead(&self, t: &Task, pos: usize) -> usize {
        if !draft_ahead() || pos + CYCLE_ROWS > self.kv.capacity {
            return 0;
        }
        self.cycle_drafts(t, pos)
    }

    /// Emits the accepted drafts `block[1..=a]` of a cycle from `pos` (the draft's context already has their rows):
    /// the reason when the generation ends here (the cache then keeps the rows before the last token emitted).
    pub(super) fn emit_drafts(
        &mut self,
        t: &mut Task,
        block: &[u32],
        a: usize,
        pos: usize,
        on_event: &mut dyn FnMut(Event),
    ) -> Option<Reason> {
        for (j, &tok) in block[1..=a].iter().enumerate() {
            // (a loop is looked for token by token on the accepted path, as plain decoding does: what follows is cut)
            if let Some(r) = t.emit(tok, on_event) {
                // rows kept: the anchor and the drafts before this one; `tok` is the unconsumed last token
                self.kv.len = pos + j + 1;
                return Some(r);
            }
        }
        None
    }

    /// Appends `ids` to the cache (after returning to the snapshot when `from_snap`), prefills them and generates up to
    /// `max_new` tokens, each passed to `on_event`, on the selected sequence: [`Engine::start`] and its units to the
    /// end. `cancel` is looked at before every unit. After the call the cache holds the prompt and every generated
    /// token but the last.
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
        // (the sampler goes into the task only once the generation is accepted: the caller keeps it on an error)
        self.begin(from_snap, ids, max_new)?;
        let s = std::mem::replace(sampler, Sampler::new(Default::default()));
        let mut t = self.task(ids, max_new, drafts, eos, stops, pictures, s);
        let r = loop {
            if cancel.load(Ordering::Relaxed) {
                break Ok(());
            }
            match self.unit(&mut t, on_event) {
                Ok(Step::More) => {}
                Ok(Step::Done(_)) => break Ok(()),
                Ok(Step::Blocked(need)) => {
                    break Err(Error(format!("context full: the KV pool has no room for {need} tokens")))
                }
                Err(e) => break Err(e),
            }
        };
        let out = self.finish(&mut t);
        *sampler = std::mem::replace(&mut t.sampler, Sampler::new(Default::default()));
        r.map(|_| out)
    }
}
