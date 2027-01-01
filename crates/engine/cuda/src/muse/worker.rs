//! Muse Glimmer's part of the CUDA engine thread: the commands of [`crate::backend::CudaBackend`] on [`Engine`].
//!
//! Supported: generations whole (`generate`) or in work units (`start` / `run`: a prefill chunk, a decode step or a
//! speculative cycle each) on one sequence, continuing the live state or the snapshot after the last prompt (`From::Snap`),
//! named slots (host copies of the rings and the global rows), `reset`, cancel. Speculative decoding with the DFlash2 draft
//! runs for every generation: greedy picks on the GPU when they can (bans included), else on the CPU from the rows'
//! logits with their branch's history; sampled generations through speculative sampling's walk. Answered "not supported": several sequences, merged passes, light checkpoints, resizing;
//! the SSD tier (swap, persist) answers "not done", so the server releases or prefills instead.
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;
use std::time::Instant;

use crate::backend::{Cmd, End, EndReason, Ev, From, GenEvent, Quota, RunOut, Sampling};
use crate::context::seq::PoolInfo;
use crate::muse::engine::{Engine, Opts, Reason, Spec};
use crate::muse::sample::Sampler;
use crate::muse::state::Saved;
use crate::muse::tree::Lookup;
use crate::run::{EngineOpts, TokenBytes};
use crate::util::{Error, Result};

/// A generation: the prompt still to prefill, then the decode phase.
struct Task {
    prompt: Vec<u32>,
    done: usize,
    max_new: usize,
    sampler: Sampler,
    spec: bool,
    lookup: Lookup,
    /// the last emitted token (not in the cache yet)
    cur: Option<u32>,
    n_gen: usize,
    reason: Option<Reason>,
    t0: Instant,
    t1: Option<Instant>,
    prefill_s: f64,
    stats: Spec,
}

struct Worker {
    e: Engine,
    texts: Option<TokenBytes>,
    snap: Option<Saved>,
    slots: HashMap<String, Saved>,
    task: Option<Task>,
}

/// Loads the model on this thread, tells the caller (sequences, merged passes, Offload), then serves commands until the
/// handle is dropped.
pub(crate) fn run(
    opts: EngineOpts,
    rx: Receiver<Cmd>,
    cancel: Arc<AtomicBool>,
    ready: Sender<Result<(usize, bool, bool)>>,
) {
    let o = Opts {
        dir: opts.model_dir.clone(),
        capacity: if opts.capacity == 0 { 32768 } else { opts.capacity },
        capacity_auto: opts.capacity_auto || opts.capacity == 0,
        draft: opts.dflash.clone(),
    };
    match Engine::open(&o) {
        Ok(e) => {
            let _ = ready.send(Ok((1, false, false)));
            let mut w = Worker { e, texts: opts.token_bytes.clone(), snap: None, slots: HashMap::new(), task: None };
            while let Ok(cmd) = rx.recv() {
                w.command(cmd, &cancel);
            }
        }
        Err(e) => {
            let _ = ready.send(Err(e));
        }
    }
}

/// A panic (a bug, or a failed allocation reported as one) fails the command, not the engine thread.
fn guard<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
        Err(Error(format!("engine panicked: {}", msg.unwrap_or_default())))
    })
}

fn unsupported(what: &str) -> Error {
    Error(format!("{what}: not supported by the CUDA engine for Muse Glimmer"))
}

impl Worker {
    fn command(&mut self, cmd: Cmd, cancel: &AtomicBool) {
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, events, .. } => {
                cancel.store(false, Ordering::SeqCst);
                let r = guard(|| {
                    self.start(from, ids, max_new, &sampling)?;
                    let stop = || cancel.swap(false, Ordering::SeqCst);
                    match self.run(&Quota::default(), &events, &stop)? {
                        RunOut::Done(end) => Ok(end),
                        _ => Err(Error("generation yielded without a quota".into())),
                    }
                });
                if r.is_err() {
                    self.task = None;
                }
                let _ = events.send(Ev::Done(r));
            }
            Cmd::Start { from, ids, max_new, sampling, reply, .. } => {
                let _ = reply.send(guard(|| self.start(from, ids, max_new, &sampling)));
            }
            Cmd::Run { seq, quota, events } => {
                let r = if seq != 0 {
                    Err(unsupported("sequences beyond the first"))
                } else {
                    guard(|| self.run(&quota, &events, &|| false))
                };
                if r.is_err() {
                    self.task = None;
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { events, .. } => {
                let _ = events.send(Ev::Merged(Err(unsupported("merged passes"))));
            }
            Cmd::Select(seq, tx) => {
                let _ = tx.send(if seq == 0 { Ok(()) } else { Err(unsupported("sequences beyond the first")) });
            }
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(Ok(tokens <= self.e.capacity()));
            }
            Cmd::Release(tx) | Cmd::Reset(tx) => {
                self.task = None;
                self.snap = None;
                self.e.reset();
                let _ = tx.send(Ok(()));
            }
            Cmd::Pool(tx) => {
                let (cap, len) = (self.e.capacity(), self.e.len());
                let _ = tx.send(PoolInfo {
                    capacity: cap,
                    seqs: vec![(cap, len)],
                    free_rows: 0,
                    shared_rows: 0,
                    backed_bytes: 0,
                });
            }
            Cmd::Save(n, tx) => {
                let r = guard(|| self.e.save(true)).map(|s| {
                    self.slots.insert(n, s);
                });
                let _ = tx.send(r);
            }
            Cmd::Load(n, tx) => {
                // (the slot's global rows replace those the snapshot's rings belong to)
                self.snap = None;
                let r = match self.slots.get(&n) {
                    Some(s) => guard(|| s.put(&mut self.e)),
                    None => Err(Error(format!("no slot {n}"))),
                };
                let _ = tx.send(r);
            }
            Cmd::Drop(n, tx) => {
                self.slots.remove(&n);
                let _ = tx.send(Ok(()));
            }
            Cmd::LoadCheckpoint(_, _, tx) => {
                let _ = tx.send(Err(unsupported("light checkpoints")));
            }
            Cmd::Resize(_, tx) => {
                let _ = tx.send(Err(unsupported("resizing the context")));
            }
            Cmd::SwapOut(tx) => {
                let _ = tx.send(Ok(false));
            }
            Cmd::Persist(_, _, tx) => {
                let _ = tx.send(Ok(None));
            }
            Cmd::LoadPersisted(_, tx) => {
                let _ = tx.send(Ok(None));
            }
        }
    }

    fn start(&mut self, from: From, ids: Vec<u32>, max_new: u32, s: &Sampling) -> Result<()> {
        self.task = None;
        if ids.is_empty() {
            return Err(Error("a generation needs at least one prompt token".into()));
        }
        if from == From::Snap {
            let snap = self.snap.as_ref().ok_or_else(|| Error("no snapshot to continue from".into()))?;
            snap.put(&mut self.e)?;
        }
        if self.e.len() + ids.len() >= self.e.capacity() {
            return Err(Error(format!(
                "the prompt ({} tokens after {} in the cache) does not fit the context of {} tokens",
                ids.len(),
                self.e.len(),
                self.e.capacity()
            )));
        }
        let sampler = Sampler::new(s, self.texts.clone());
        // (every generation speculates with the draft: greedy ones exactly, sampled ones with speculative sampling)
        let spec = self.e.draft.is_some();
        let mut lookup = Lookup::new(crate::muse::tree::LOOKUP_MIN);
        if spec {
            for &t in self.e.tokens.iter().chain(&ids) {
                lookup.push(t);
            }
        }
        self.task = Some(Task {
            prompt: ids,
            done: 0,
            max_new: max_new as usize,
            sampler,
            spec,
            lookup,
            cur: None,
            n_gen: 0,
            reason: None,
            t0: Instant::now(),
            t1: None,
            prefill_s: 0.0,
            stats: Spec::default(),
        });
        Ok(())
    }

    /// Work units of the generation within `quota` (or until it ends / `stop()`).
    fn run(&mut self, quota: &Quota, events: &Sender<Ev>, stop: &dyn Fn() -> bool) -> Result<RunOut> {
        let mut t = self.task.take().ok_or_else(|| Error("no generation started".into()))?;
        let mut units = 0;
        loop {
            if quota.cancel || stop() {
                t.reason = Some(Reason::Cancelled);
            }
            if t.reason.is_none() {
                self.unit(&mut t, events)?;
            }
            if t.reason.is_some() {
                return Ok(RunOut::Done(self.end(t)));
            }
            units += 1;
            if (quota.units > 0 && units >= quota.units)
                || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            {
                self.task = Some(t);
                return Ok(RunOut::Yield);
            }
        }
    }

    /// One unit: a prefill chunk (the last one also picks the first token), a decode step or a speculative cycle.
    fn unit(&mut self, t: &mut Task, events: &Sender<Ev>) -> Result<()> {
        let e = &mut self.e;
        if t.done < t.prompt.len() {
            let n = e.md.chunk.min(t.prompt.len() - t.done);
            e.prefill_chunk(&t.prompt[t.done..t.done + n])?;
            t.done += n;
            if t.done < t.prompt.len() {
                let _ = events.send(Ev::E(GenEvent::Progress(t.done, t.prompt.len())));
                return Ok(());
            }
            // (no token asked: the prompt is read, nothing is emitted)
            let tok = if t.max_new > 0 { Some(e.first_token(n, &mut t.sampler)?) } else { None };
            t.prefill_s = t.t0.elapsed().as_secs_f64();
            t.t1 = Some(Instant::now());
            // (the old snapshot first: never two copies at once)
            self.snap = None;
            self.snap = Some(self.e.save(false)?);
            let Some(tok) = tok else {
                t.reason = Some(Reason::Length);
                return Ok(());
            };
            let (eos, cap, base) = (self.e.eos.clone(), self.e.capacity(), self.e.len());
            Self::emit(&eos, cap, base, t, &[tok], events);
            return Ok(());
        }
        let cur = t.cur.ok_or_else(|| Error("decode without a token".into()))?;
        let (eos, cap) = (e.eos.clone(), e.capacity());
        if t.spec {
            let before = e.len();
            match e.cycle(cur, &mut t.sampler, &mut t.lookup, &mut t.stats)? {
                None => t.reason = Some(Reason::Length),
                Some(toks) => {
                    let k = Self::emit(&eos, cap, before + 1, t, &toks, events);
                    // a stop inside the cycle: the cache holds the anchor and the tokens before the last one emitted
                    e.truncate(before + k);
                }
            }
        } else if e.len() >= cap {
            t.reason = Some(Reason::Length);
        } else {
            let next = e.step(cur, &mut t.sampler)?;
            Self::emit(&eos, cap, e.len(), t, &[next], events);
        }
        Ok(())
    }

    /// Emits tokens in order until one ends the generation; returns how many were emitted. After token i the cache holds
    /// `base + i` tokens (the emitted one is not in it): the next pass needs one more slot of the context `cap`.
    fn emit(eos: &[u32], cap: usize, base: usize, t: &mut Task, toks: &[u32], events: &Sender<Ev>) -> usize {
        for (i, &tok) in toks.iter().enumerate() {
            t.sampler.note(tok);
            if t.spec {
                t.lookup.push(tok);
            }
            t.n_gen += 1;
            t.cur = Some(tok);
            let _ = events.send(Ev::E(GenEvent::Token(tok)));
            t.reason = if eos.contains(&tok) {
                Some(Reason::Eos)
            } else if t.sampler.looped() {
                Some(Reason::Loop)
            } else if t.n_gen >= t.max_new || base + i >= cap {
                Some(Reason::Length)
            } else {
                None
            };
            if t.reason.is_some() {
                return i + 1;
            }
        }
        toks.len()
    }

    fn end(&mut self, t: Task) -> End {
        let st = &t.stats;
        if st.cycles > 0 {
            let n = st.cycles as f64;
            eprintln!(
                "muse drafts: {} cycles, {:.2} accepted per cycle, {:.1} ms draft, {:.1} ms verify per cycle",
                st.cycles,
                st.accepted as f64 / n,
                st.draft_s / n * 1e3,
                st.verify_s / n * 1e3
            );
        }
        let reason = match t.reason.unwrap_or(Reason::Cancelled) {
            Reason::Eos => EndReason::Eos,
            Reason::Length => EndReason::Length,
            Reason::Loop => EndReason::Loop,
            Reason::Cancelled => EndReason::Cancelled,
        };
        End {
            reason,
            n_prompt: t.prompt.len(),
            n_gen: t.n_gen,
            prefill_s: if t.t1.is_some() { t.prefill_s } else { t.t0.elapsed().as_secs_f64() },
            decode_s: t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64()),
            context: self.e.len(),
            checkpoints: Vec::new(),
        }
    }
}
