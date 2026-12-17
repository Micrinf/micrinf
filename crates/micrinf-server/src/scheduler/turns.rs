//! The scheduler's turns: the active jobs, the choice of the next work unit, merged decode passes, the end of a job,
//! status publishing, resizing and the worker loop.
use super::one_job::{continue_job, finish_job, Prepared};
use super::*;

/// An active job of the scheduler (one per backend sequence).
pub(super) struct Active {
    pub(super) p: Prepared,
    pub(super) seq: u64,
    pub(super) cancelled: Arc<AtomicBool>,
    pub(super) priority: Priority,
    /// GPU time received within its class (prefilling: weighted by priority; decoding: plain), stride scheduling: the
    /// smallest of the class runs next
    pub(super) vtime: f64,
    /// no work unit has run yet (it runs before everything else)
    pub(super) fresh: bool,
    /// the KV pool has no room for its next unit
    pub(super) blocked: bool,
    /// prompt tokens prefilled so far (progress)
    pub(super) prefilled: usize,
    /// GPU seconds of this job's work units, and of the other jobs' while it was active (interleaving cost)
    pub(super) busy_s: f64,
    pub(super) waited_s: f64,
    /// constrained decoding (structured outputs): not in merged passes
    pub(super) masked: bool,
    /// tokens it got from merged passes
    pub(super) merged: usize,
}

/// Prompt tokens still to prefill above which a job's prefill is split into `SchedConfig::interleave_rows` chunks
/// while other jobs decode.
pub(super) const LONG_PREFILL: usize = 2048;

/// Rows of KV a new job asks for beyond its prompt before it starts (the rest grows on demand).
pub(super) const ADMIT_MARGIN: usize = 256;

/// Share of the GPU time the prefilling jobs get while other jobs decode (and the decoding ones the rest). Measured
/// on v0.2.0 with the old per-priority weights everywhere: Zed's 16K-token prompt (main) beside the app's long answer
/// (interactive) got 20 % of the GPU, 94 tok/s instead of ~600.
pub const PREFILL_SHARE: f64 = 0.5;

/// Scheduling classes ([`Sched::pick`]).
pub(super) const PRE: usize = 0;
const DEC: usize = 1;

/// The class of an active job: prefilling until its first token, then decoding.
fn class_of(a: &Active) -> usize {
    if a.p.generated.is_empty() {
        PRE
    } else {
        DEC
    }
}

/// Weight of a job's GPU time within its class.
fn class_weight(a: &Active, class: usize) -> f64 {
    if class == PRE {
        a.priority.weight()
    } else {
        1.0
    }
}

/// The share of the GPU time of a class while both have runnable jobs.
fn class_share(class: usize) -> f64 {
    if class == PRE {
        PREFILL_SHARE
    } else {
        1.0 - PREFILL_SHARE
    }
}

pub(super) struct Sched {
    pub(super) backend: Box<dyn Backend>,
    pub(super) caches: Vec<StateCache>,
    pub(super) acts: Vec<Option<Active>>,
    /// last use of each sequence (LRU eviction / placement)
    pub(super) used: Vec<u64>,
    pub(super) tick: u64,
    pub(super) queue: Vec<Queued>,
    pub(super) shared: Arc<Shared>,
    pub(super) cfg: SchedConfig,
    /// last status update
    pub(super) published: Instant,
    /// GPU time of the prefilling / decoding class, each divided by its share, counted while both have runnable jobs
    /// (`contended`, set by [`Sched::pick`] for the unit it picks)
    pub(super) clock: [f64; 2],
    pub(super) contended: bool,
    /// the sequence that is beyond RAM (`PoolStatus::long`; refreshed at every admission and status update)
    pub(super) long: Option<usize>,
    /// largest beyond-RAM context of the backend (`PoolStatus::long_max`; 0: none) and the KV pool's capacity
    pub(super) long_max: usize,
    pub(super) capacity: usize,
}

impl Sched {
    /// Smallest time of the active jobs of `class` (None: none).
    pub(super) fn class_min(&self, class: usize) -> Option<f64> {
        self.acts.iter().flatten().filter(|a| class_of(a) == class).map(|a| a.vtime).min_by(f64::total_cmp)
    }

    /// The next job to run (not blocked, unless cancelled: it ends now):
    /// 1. a job that has not run yet (best priority, then the oldest): a short prompt's first token, a long one's first
    ///    chunk, come at once;
    /// 2. the class (prefilling / decoding) whose clock (its GPU time divided by its share, [`PREFILL_SHARE`]) is
    ///    behind, when both have runnable jobs (the clocks only count such units: no class banks time or keeps a debt
    ///    from a time it ran alone), and never two prompt chunks in a row;
    /// 3. within the class the smallest time (prefilling: weighted by priority, but a prompt with at most one chunk
    ///    ([`LONG_PREFILL`]) left first; decoding: equal shares).
    fn pick(&mut self) -> Option<usize> {
        let runnable = |a: &Active| !a.blocked || a.cancelled.load(Ordering::Relaxed);
        let cands: Vec<usize> = (0..self.n()).filter(|&i| self.acts[i].as_ref().is_some_and(runnable)).collect();
        let act = |i: usize| self.acts[i].as_ref().unwrap();
        // the shares only count while both classes have runnable jobs: otherwise no class banks time or keeps a debt
        // (e.g. a job that ran alone through its prompt and part of its answer in one call)
        let has = |c: usize| cands.iter().any(|&i| class_of(act(i)) == c);
        let (pre, dec) = (has(PRE), has(DEC));
        self.contended = pre && dec;
        if !self.contended {
            let m = self.clock[PRE].max(self.clock[DEC]);
            self.clock = [m, m];
        }
        // a new job goes first: a short prompt's first token, a long one's first chunk
        if let Some(&i) = cands.iter().filter(|&&i| act(i).fresh).min_by_key(|&&i| (act(i).priority, act(i).seq)) {
            return Some(i);
        }
        let class = if pre && (!dec || self.clock[PRE] <= self.clock[DEC]) { PRE } else { DEC };
        if self.contended && class == PRE {
            // what the answers took beyond their share is not made up for with a second chunk in a row: a chunk may take
            // more than a second, and they stand still meanwhile
            self.clock[PRE] = self.clock[DEC];
        }
        let act = |i: usize| self.acts[i].as_ref().unwrap();
        // (of several prompts, one whose first token is at most one chunk away goes first)
        let far =
            |a: &Active| class == PRE && a.p.job.ids.len().saturating_sub(a.p.plan.reused + a.prefilled) > LONG_PREFILL;
        cands.into_iter().filter(|&i| class_of(act(i)) == class).min_by(|&a, &b| {
            let (x, y) = (act(a), act(b));
            (far(x).cmp(&far(y)))
                .then(x.vtime.total_cmp(&y.vtime))
                .then(x.priority.cmp(&y.priority))
                .then(x.seq.cmp(&y.seq))
        })
    }

    /// Books `dt` seconds of GPU time of `a`, which was in `class` when its unit started: its time within the class,
    /// the class clock. A job that got its first token moves to the decoding class at the smallest time there.
    fn charge(&mut self, a: &mut Active, class: usize, dt: f64) {
        a.fresh = false;
        a.vtime += dt / class_weight(a, class);
        if self.contended {
            self.clock[class] += dt / class_share(class);
        }
        if class == PRE && class_of(a) == DEC {
            // (`a` is not in `self.acts` while it runs)
            a.vtime = self.class_min(DEC).unwrap_or(0.0);
        }
    }

    /// The next work for the picked job on `slot`: if it decodes and other jobs decode too, one merged pass over up
    /// to `Backend::merged_rows` decoding jobs (one row each, smallest weighted time first; track C2), else its own
    /// unit(s).
    fn step(&mut self, slot: usize) {
        let merging = |a: &Active| !a.blocked && !a.masked && !a.p.prefilling() && !a.cancelled.load(Ordering::Relaxed);
        if self.backend.merged() && self.acts[slot].as_ref().is_some_and(merging) {
            let mut group: Vec<usize> = (0..self.n()).filter(|&i| self.acts[i].as_ref().is_some_and(merging)).collect();
            if group.len() >= 2 {
                group.sort_by(|&x, &y| {
                    let (a, b) = (self.acts[x].as_ref().unwrap(), self.acts[y].as_ref().unwrap());
                    a.vtime.total_cmp(&b.vtime).then(a.priority.cmp(&b.priority))
                });
                group.truncate(self.backend.merged_rows().max(2));
                if !group.contains(&slot) {
                    let last = group.len() - 1;
                    group[last] = slot;
                }
                group.sort_unstable();
                return self.run_merged(group);
            }
        }
        self.run(slot)
    }

    /// One merged decode pass over the jobs on `group`.
    fn run_merged(&mut self, group: Vec<usize>) {
        let mut acts: Vec<Active> = group.iter().map(|&q| self.acts[q].take().unwrap()).collect();
        let t = Instant::now();
        let backend = self.backend.as_mut();
        let r = {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                backend.run_merged(&group, &mut |q, e| {
                    if let (Some(i), GenEvent::Token(t)) = (group.iter().position(|&slot| slot == q), e) {
                        acts[i].p.sampled(t);
                    }
                })
            }))
            .unwrap_or_else(|p| {
                let msg =
                    p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
                Err(anyhow::anyhow!("model worker panicked: {}", msg.unwrap_or_default()))
            })
        };
        let dt = t.elapsed().as_secs_f64();
        for o in self.acts.iter_mut().flatten() {
            o.waited_s += dt;
        }
        self.tick += 1;
        let outs: Vec<anyhow::Result<RunOut>> = match r {
            Ok(v) if v.len() == group.len() => v.into_iter().map(Ok).collect(),
            Ok(v) => group.iter().map(|_| Err(anyhow::anyhow!("merged pass returned {} results", v.len()))).collect(),
            Err(e) => group.iter().map(|_| Err(anyhow::anyhow!("{e:#}"))).collect(),
        };
        // one pass of the decoding class; every job in it got the pass's time
        if self.contended {
            self.clock[DEC] += dt / class_share(DEC);
        }
        for ((q, mut a), o) in group.into_iter().zip(acts.drain(..)).zip(outs) {
            a.busy_s += dt;
            a.vtime += dt;
            a.fresh = false;
            a.merged += 1;
            self.used[q] = self.tick;
            match o {
                Ok(RunOut::Yield) => self.after_yield(q, a),
                Ok(RunOut::Blocked { need }) => {
                    if !self.evict_idle(q) {
                        tracing::info!("req#{} sequence {q}: waiting for KV room ({need} rows)", a.p.job.req_id);
                        a.blocked = true;
                    }
                    self.acts[q] = Some(a);
                }
                Ok(RunOut::Done(end)) => self.finish(q, a, Ok(end)),
                Err(e) => self.finish(q, a, Err(e)),
            }
        }
        self.resolve_deadlock();
    }

    /// A job on another sequence decodes (and can run).
    pub(super) fn decoding_beside(&self, slot: usize) -> bool {
        (0..self.n())
            .any(|i| i != slot && self.acts[i].as_ref().is_some_and(|a| !a.blocked && !a.p.generated.is_empty()))
    }

    /// Runs work units of the job on `slot`.
    fn run(&mut self, slot: usize) {
        let others = (0..self.n()).any(|i| i != slot && self.acts[i].as_ref().is_some_and(|a| !a.blocked));
        if !others {
            // this call may last until the job's end: what waits for it is told first
            self.publish_now();
        }
        // smaller prefill chunks only for a long prompt while another job decodes (its tokens would stall behind a
        // long chunk); a short prompt (one chunk) goes at once: its first token matters more than a short stall
        let decoding = self.decoding_beside(slot);
        let a = self.acts[slot].as_ref().unwrap();
        let left = a.p.job.ids.len().saturating_sub(a.p.plan.reused + a.prefilled);
        let decoding = decoding && left > LONG_PREFILL;
        let mut a = self.acts[slot].take().unwrap();
        let class = class_of(&a);
        let cancel = a.cancelled.load(Ordering::Relaxed);
        let quota = Quota {
            // alone: until the end (a new job or a cancel sets the wake flag: back at the next unit boundary)
            units: if others { self.cfg.slice_units.max(1) } else { 0 },
            prefill_rows: if decoding { self.cfg.interleave_rows } else { self.cfg.alone_rows },
            yield_flag: Some(self.shared.wake.clone()),
            cancel,
        };
        let t = Instant::now();
        let ev = a.p.job.events.clone();
        // (a continuation after the thinking budget prefills a few tokens: no progress for the client)
        let resumed = a.p.resumed > 0;
        let (p, pre) = (&mut a.p, &mut a.prefilled);
        p.meter.resume(t);
        let wake = self.shared.wake.clone();
        // a job alone runs to its end in one call: the status follows it from here (`publish` runs between calls)
        let (shared, priority) = (self.shared.clone(), a.priority);
        let show = |p: &Prepared, prefilled: usize| {
            if let Some(s) = shared.seqs.lock().unwrap().get_mut(slot) {
                s.show(p, priority, prefilled);
            }
        };
        let backend = self.backend.as_mut();
        let mut cps: Vec<(String, u64)> = Vec::new();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.run(slot, quota, &mut |e| match e {
                GenEvent::Token(t) => {
                    if p.sampled(t) {
                        wake.store(true, Ordering::Relaxed);
                    }
                    show(p, *pre);
                }
                GenEvent::Progress(d, n) if !resumed => {
                    p.meter.progress(d, Instant::now());
                    *pre = d;
                    show(p, d);
                    let _ = ev.send(WorkerEvent::Progress(d, n));
                }
                GenEvent::Progress(..) => {}
                GenEvent::Checkpoint(n, b) => cps.push((n, b)),
            })
        }))
        .unwrap_or_else(|p| {
            let msg = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string()));
            Err(anyhow::anyhow!("model worker panicked: {}", msg.unwrap_or_default()))
        });
        for (n, b) in cps {
            self.caches[slot].checkpoint_saved_now(&a.p.job.ids, &n, b);
        }
        let dt = t.elapsed().as_secs_f64();
        a.busy_s += dt;
        self.charge(&mut a, class, dt);
        for o in self.acts.iter_mut().flatten() {
            o.waited_s += dt;
        }
        self.tick += 1;
        self.used[slot] = self.tick;
        match r {
            Ok(RunOut::Yield) => self.after_yield(slot, a),
            Ok(RunOut::Blocked { need }) => {
                if self.evict_idle(slot) {
                    // retried at the next turn
                } else {
                    tracing::info!("req#{} sequence {slot}: waiting for KV room ({need} rows)", a.p.job.req_id);
                    a.blocked = true;
                }
                self.acts[slot] = Some(a);
                self.resolve_deadlock();
            }
            Ok(RunOut::Done(end)) => self.finish(slot, a, Ok(end)),
            Err(e) => self.finish(slot, a, Err(e)),
        }
    }

    /// Requeue a yielded job, optionally continuing with a hint or the budget stop.
    fn after_yield(&mut self, slot: usize, mut a: Active) {
        let room = |a: &Active, k: &ThinkRun| {
            let extra = if a.p.generated.len() < k.b.budget as usize {
                k.hint.as_ref().map_or(0, |h| h.ids.len() + 128)
            } else {
                0
            };
            a.p.generated.len() + k.b.forced.len() + extra < a.p.job.max_new as usize
        };
        let answer = a.p.answer.as_ref().is_some_and(|g| g.due());
        if answer
            && a.p.generated.len() + a.p.answer.as_ref().unwrap().instruction.len() + 64 >= a.p.job.max_new as usize
        {
            a.p.flush_answer();
        }
        let due = !a.cancelled.load(Ordering::Relaxed)
            && (a.p.answer.as_ref().is_some_and(|g| g.due())
                || (a.p.think.as_ref().is_some_and(|k| room(&a, k))
                    && a.p.think.as_mut().is_some_and(|k| k.due(&a.p.generated))));
        if !due {
            self.acts[slot] = Some(a);
            return;
        }
        let p = &mut a.p;
        let backend = self.backend.as_mut();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            backend.run(slot, Quota { cancel: true, ..Quota::default() }, &mut |e| {
                if let GenEvent::Token(t) = e {
                    p.sampled(t);
                }
            })
        }))
        .unwrap_or_else(|_| Err(anyhow::anyhow!("model worker panicked")));
        match r {
            Ok(RunOut::Done(end)) if end.reason == EndReason::Cancelled && !a.p.generated.is_empty() => {
                if a.cancelled.load(Ordering::Relaxed) || (answer && !a.p.answer.as_ref().is_some_and(|g| g.due())) {
                    return self.finish(slot, a, Ok(end));
                }
                let (ids, max_new, s) = continue_job(self.backend.as_mut(), &mut a.p, end, slot);
                match self.select(slot).and_then(|_| self.backend.start(From::Live, &ids, max_new, &s)) {
                    Ok(()) => self.acts[slot] = Some(a),
                    Err(e) => self.finish(slot, a, Err(e)),
                }
            }
            Ok(RunOut::Done(end)) => self.finish(slot, a, Ok(end)),
            Ok(o) => self.finish(slot, a, Err(anyhow::anyhow!("unexpected run result {o:?}"))),
            Err(e) => self.finish(slot, a, Err(e)),
        }
    }

    fn finish(&mut self, slot: usize, a: Active, r: anyhow::Result<End>) {
        let extra = if a.waited_s > 0.0 {
            format!(
                " seq={slot} prio={} interleaved={:.2}s engine={:.2}s merged={}",
                a.priority.as_str(),
                a.waited_s,
                a.busy_s,
                a.merged
            )
        } else {
            format!(" seq={slot} prio={}", a.priority.as_str())
        };
        let last = finish_job(self.backend.as_mut(), &mut self.caches[slot], a.p, r, &extra);
        if let Some(l) = last {
            *self.shared.last.lock().unwrap() = Some(l);
        }
        self.shared.running.fetch_sub(1, Ordering::Relaxed);
        self.shared.done.fetch_add(1, Ordering::Relaxed);
        // memory may have been freed
        for o in self.acts.iter_mut().flatten() {
            o.blocked = false;
        }
    }

    /// Every active job waits for KV room and nothing else can free it: the lowest-priority, newest one ends (as if
    /// its max_tokens were reached) and its KV is released.
    fn resolve_deadlock(&mut self) {
        if self.acts.iter().flatten().any(|a| !a.blocked) || self.acts.iter().all(|a| a.is_none()) {
            return;
        }
        let victim = (0..self.n())
            .filter(|&i| self.acts[i].is_some())
            .max_by_key(|&i| {
                let a = self.acts[i].as_ref().unwrap();
                (a.priority, a.seq)
            })
            .unwrap();
        let mut a = self.acts[victim].take().unwrap();
        tracing::warn!(
            "req#{}: KV pool full with every job waiting: ending it at {} tokens",
            a.p.job.req_id,
            a.p.generated.len()
        );
        let q = Quota { cancel: true, ..Quota::default() };
        let r = self.backend.run(victim, q, &mut |_| {});
        let r = match r {
            Ok(RunOut::Done(mut end)) => {
                if end.reason == EndReason::Cancelled && !a.p.prefilling() {
                    end.reason = EndReason::Length;
                }
                Ok(end)
            }
            Ok(o) => Err(anyhow::anyhow!("unexpected run result {o:?}")),
            Err(e) => Err(e),
        };
        a.blocked = false;
        self.finish(victim, a, r);
        if self.select(victim).and_then(|_| self.backend.release()).is_ok() {
            self.caches[victim].did_reset();
        }
    }

    /// Status for the endpoints, at most every 100 ms while jobs run (it asks the backend for the KV pool).
    fn publish(&mut self) {
        let busy = self.acts.iter().any(|a| a.is_some());
        if busy && self.published.elapsed() < std::time::Duration::from_millis(100) {
            return;
        }
        self.publish_now();
    }

    fn publish_now(&mut self) {
        self.published = Instant::now();
        let pool = self.backend.pool();
        let seqs = (0..self.n())
            .map(|i| {
                let mut s =
                    SeqStatus { seq: i, state: "idle", live_tokens: self.caches[i].live_len(), ..Default::default() };
                if let Some(p) = &pool {
                    s.kv_tokens = p.seqs.get(i).map_or(0, |x| x.0);
                }
                if let Some(a) = &self.acts[i] {
                    s.show(&a.p, a.priority, a.prefilled);
                    if a.blocked {
                        s.state = "blocked";
                    }
                }
                s
            })
            .collect();
        *self.shared.seqs.lock().unwrap() = seqs;
        self.long = pool.as_ref().and_then(|p| p.long);
        let one = if self.long.is_some_and(|l| self.acts[l].is_some()) {
            Some(OneAtATime::Running)
        } else if self.long_waits() {
            Some(OneAtATime::Waiting)
        } else {
            None
        };
        *self.shared.one_at_a_time.lock().unwrap() = one;
        *self.shared.pool.lock().unwrap() = pool.map(|p| (p.capacity, p.reserved()));
        *self.shared.live_tokens.lock().unwrap() = Some(self.recent_live());
    }

    /// Tokens of the most recently used sequence's conversation (status `live_tokens`).
    fn recent_live(&self) -> usize {
        (0..self.n())
            .filter(|&i| self.caches[i].live_len() > 0)
            .max_by_key(|&i| self.used[i])
            .map_or(0, |i| self.caches[i].live_len())
    }

    /// Live context resizing with several sequences: every idle sequence's KV is released first (their
    /// conversations re-prefill), then the pool is resized.
    fn resize(&mut self, tokens: usize) -> Result<Resized, ResizeError> {
        if self.n() == 1 {
            self.select(0).map_err(|e| ResizeError::Failed(format!("{e:#}")))?;
            return resize(self.backend.as_mut(), &mut self.caches[0], tokens);
        }
        let most = self.caches.iter().map(|c| c.live_len()).max().unwrap_or(0);
        if tokens < most {
            return Err(ResizeError::Invalid(format!(
                "max_context {tokens} is below the {most} tokens of a current conversation"
            )));
        }
        // every sequence keeps its conversation when the regions fit the new size; otherwise they are released
        let mut released = false;
        let r = match self.backend.resize(tokens) {
            Ok(r) => r,
            Err(e) => {
                tracing::info!("context resize keeping every sequence failed ({e:#}); releasing them");
                for i in 0..self.n() {
                    if self.select(i).and_then(|_| self.backend.release()).is_ok() {
                        self.caches[i].did_reset();
                    } else {
                        self.caches[i].invalidate();
                    }
                }
                released = true;
                self.backend.resize(tokens).map_err(|e| ResizeError::Failed(format!("{e:#}")))?
            }
        };
        for c in self.caches.iter_mut() {
            let kept = c.live_len();
            for n in c.resized(r.capacity, kept) {
                let _ = self.backend.drop_slot(&n);
            }
        }
        let r = Resized { kept: self.recent_live(), ..r };
        tracing::info!(
            "context resized to {} tokens in {:.2} s ({})",
            r.capacity,
            r.seconds,
            if released { "all sequences released" } else { "every sequence kept" }
        );
        Ok(r)
    }
}

/// The worker of a stepwise backend: up to `cfg.max_concurrency` jobs at once (see the module doc).
pub(super) fn scheduler(
    backend: Box<dyn Backend>,
    cache: StateCache,
    mut rx: mpsc::UnboundedReceiver<Msg>,
    shared: Arc<Shared>,
    mut cfg: SchedConfig,
) {
    if let Some(p) = cfg.persist.as_mut().filter(|p| !p.model.is_empty() && !backend.arithmetic().is_empty()) {
        p.model = format!("{}/{}", p.model, backend.arithmetic());
    }
    let n = cfg.max_concurrency.clamp(1, backend.sequences().max(1));
    tracing::info!("scheduler: up to {n} concurrent requests (backend sequences: {})", backend.sequences());
    let pool = backend.pool();
    let (capacity, long_max) = pool.as_ref().map_or((0, 0), |p| (p.capacity, p.long_max));
    if long_max > 0 && n > 1 {
        tracing::info!(
            "beyond-RAM contexts on: a request that does not fit the {capacity}-token KV pool runs alone (up to \
             {long_max} tokens); the others run side by side as usual"
        );
    }
    let mut s = Sched {
        backend,
        caches: (0..n).map(|i| cache.for_sequence(i, n)).collect(),
        acts: (0..n).map(|_| None).collect(),
        used: vec![0; n],
        tick: 0,
        queue: Vec::new(),
        shared,
        cfg,
        published: Instant::now(),
        clock: [0.0; 2],
        contended: false,
        long: pool.and_then(|p| p.long),
        long_max,
        capacity,
    };
    if n == 1 {
        // one sequence: the cache as configured (names unchanged)
        s.caches[0] = cache;
    }
    s.load_persisted();
    let mut resizes: Vec<(usize, tokio::sync::oneshot::Sender<Result<Resized, ResizeError>>)> = Vec::new();
    let mut persists: Vec<tokio::sync::oneshot::Sender<String>> = Vec::new();
    let mut open = true;
    loop {
        let idle = s.acts.iter().all(|a| a.is_none());
        let pending = !resizes.is_empty() || !persists.is_empty();
        let mut take = |m: Msg, s: &mut Sched| match m {
            Msg::Job(q) => s.queue.push(q),
            Msg::Resize(t, r) => resizes.push((t, r)),
            Msg::Persist(r) => persists.push(r),
        };
        // cleared before the queue is read: a job or cancel that comes later sets it again (a backend run returns)
        s.shared.wake.store(false, Ordering::Relaxed);
        // (a persist or resize that came while jobs ran is handled below, without waiting for another message: the
        // shutdown's persist used to wait here for its 30 s timeout)
        if idle && s.queue.is_empty() && open && !pending {
            s.publish();
            match rx.blocking_recv() {
                Some(m) => take(m, &mut s),
                None => open = false,
            }
        }
        loop {
            match rx.try_recv() {
                Ok(m) => take(m, &mut s),
                Err(mpsc::error::TryRecvError::Empty) => break,
                Err(mpsc::error::TryRecvError::Disconnected) => {
                    open = false;
                    break;
                }
            }
        }
        if s.acts.iter().all(|a| a.is_none()) {
            for reply in persists.drain(..) {
                let r = s.persist_all();
                tracing::info!("persistent prefix cache: {r}");
                let _ = reply.send(r);
            }
            for (t, reply) in resizes.drain(..) {
                *s.shared.current.lock().unwrap() = Some(0);
                let r = s.resize(t);
                let _ = reply.send(r);
                *s.shared.current.lock().unwrap() = None;
            }
        }
        // (a shutdown waits to save the conversations: a new job would hold it up)
        if resizes.is_empty() && persists.is_empty() {
            s.admit();
        }
        s.publish();
        match s.pick() {
            Some(slot) => s.step(slot),
            None => {
                if s.acts.iter().all(|a| a.is_none()) && s.queue.is_empty() && resizes.is_empty() && !open {
                    break;
                }
                if s.acts.iter().any(|a| a.is_some()) {
                    // every active job is blocked and nothing was freed
                    s.resolve_deadlock();
                } else if !s.queue.is_empty() && resizes.is_empty() {
                    // queued jobs that cannot start (no room even with every sequence free): start the first anyway,
                    // the backend refuses it
                    let q = s.queue.remove(0);
                    s.shared.queued.fetch_sub(1, Ordering::Relaxed);
                    let _ = s.select(0);
                    s.start(0, q);
                }
            }
        }
    }
    s.publish();
}
