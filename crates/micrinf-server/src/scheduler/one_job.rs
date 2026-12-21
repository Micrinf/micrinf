//! Running one job on a backend: the plan from the prefix cache, the generation, and the end of the job (cache
//! update, reply, timing).
use super::*;

/// A job after its prefix-cache plan: what the backend generates and what the end needs.
pub(super) struct Prepared {
    pub(super) job: Job,
    pub(super) plan: Plan,
    pub(super) source: String,
    pub(super) queue_s: f64,
    pub(super) t0: Instant,
    pub(super) generated: Vec<u32>,
    pub(super) answer: Answer,
    pub(super) first: Option<(End, Vec<(String, u64)>)>,
    pub(super) hidden: bool,
    /// thinking budget (scheduler only)
    pub(super) think: Option<ThinkRun>,
    /// `generated[..resumed]` came before the backend's current generation (the reasoning the budget ended and the
    /// early-stop text); 0: one generation
    pub(super) resumed: usize,
    /// the speed figures (`crate::scheduler::timing`)
    pub(super) meter: Meter,
}

impl Prepared {
    fn emit(&mut self, t: u32) {
        if let Some(g) = &mut self.answer {
            g.token(t, &self.job.events);
        } else {
            let _ = self.job.events.send(WorkerEvent::Token(t));
        }
    }
    pub(super) fn sampled(&mut self, t: u32) -> bool {
        self.meter.token(t, Instant::now());
        self.generated.push(t);
        self.emit(t);
        self.think.as_mut().is_some_and(|k| k.due(&self.generated)) || self.answer.as_ref().is_some_and(|g| g.due())
    }
    pub(super) fn flush_answer(&mut self) {
        if let Some(mut g) = self.answer.take() {
            g.flush(&self.job.events);
        }
    }

    pub(super) fn remainder(&self) -> &[u32] {
        &self.job.ids[self.plan.reused..]
    }

    /// The backend's current generation has produced no token yet (it is prefilling).
    pub(super) fn prefilling(&self) -> bool {
        self.generated.len() == self.resumed
    }
}

/// Plans the job's prefix reuse, issues the backend ops and sends `Started`. `rows`: rows per prefill chunk of that many
/// prompt tokens (0: the backend's).
pub(super) fn prepare_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    mut job: Job,
    rows: impl Fn(usize) -> usize,
) -> Prepared {
    let queue_s = job.enqueued.elapsed().as_secs_f64();
    // the prompt length as the client counted it
    let n_prompt = job.ids.len();
    let mut plan = cache.plan_marked(&job.ids, job.mark);
    let text = plan.text_ids.is_some();
    if let Some(ids) = plan.text_ids.take() {
        // a non-canonical prefix may be longer (the plan keeps it below the KV capacity): fewer new tokens only when
        // prompt + max_new would not fit
        let room = cache.capacity().saturating_sub(ids.len()).max(1);
        job.max_new = job.max_new.min(u32::try_from(room).unwrap_or(u32::MAX));
        job.ids = ids;
    }
    let (before, rest) = job.ids.split_at(plan.reused);
    let first = plan.checkpoints.iter().map(|c| c.0).min().unwrap_or(rest.len()).min(rest.len());
    backend.prefill_soon(before, &rest[..first], rows(rest.len()));
    for op in &plan.ops {
        let r = match op {
            Op::Save(n) => backend.save(n),
            Op::Drop(n) => backend.drop_slot(n),
            Op::Load(n) => backend.load(n),
            Op::LoadCheckpoint(n, kv) => backend.load_checkpoint(n, kv.clone()),
            Op::Reset => backend.reset().map(|_| cache.did_reset()),
        };
        if let Err(e) = r {
            // Slot bookkeeping may be out of sync: drop every slot we know of, reset (or restart) the backend and
            // serve this request with a full prefill.
            tracing::error!("req#{} backend op {op:?} failed: {e:#}; falling back to a full prefill", job.req_id);
            for name in cache.slot_names().into_iter().chain(cache.checkpoint_names()) {
                let _ = backend.drop_slot(&name);
            }
            recover(backend, cache);
            cache.lost_all();
            plan = Plan::simple(vec![], Base::Reset, From::Live, 0);
            break;
        }
    }
    let source =
        if text && plan.base != Base::Reset { format!("{}, text match", plan.base) } else { plan.base.to_string() };
    if plan.miss.is_some() || text {
        let why = plan
            .miss
            .as_ref()
            .map(|m| format!("; longest common prefix {} tokens with {}: {}", m.lcp, m.with, m.detail));
        tracing::info!(
            "req#{} [{}] prefix: reused {} ({}) of {}{}",
            job.req_id,
            job.label,
            plan.reused,
            source,
            job.ids.len(),
            why.unwrap_or_default()
        );
    }
    if !plan.checkpoints.is_empty() {
        if let Err(e) = backend.set_checkpoints(plan.checkpoints.clone()) {
            tracing::info!("checkpoints off: {e:#}");
            cache.disable_checkpoints();
            plan.checkpoints.clear();
        }
    }
    let remainder = job.ids.len() - plan.reused;
    // cached = the client's prompt tokens minus those prefilled (with a text match the prompt's tokens differ)
    let cached = n_prompt.saturating_sub(remainder);
    let _ = job.events.send(WorkerEvent::Started { reused: cached, base: source.clone() });
    let think = job.think.take().map(|mut b| ThinkRun {
        hint: b.hint.take().and_then(|src| crate::text::think_hint::Hint::new(src.0)).map(Box::new),
        recipient: None,
        b,
        seen: 0,
        closed: false,
        budget_hit: false,
    });
    let mut meter = Meter::new(job.enqueued, remainder, job.reasoning_end);
    meter.set_cached_tokens(cached);
    Prepared {
        job,
        plan,
        source,
        queue_s,
        t0: Instant::now(),
        generated: Vec::new(),
        answer: None,
        first: None,
        hidden: false,
        think,
        resumed: 0,
        meter,
    }
}

/// Continue the live KV state with the last sampled token and the inserted text.
/// A hint keeps the reasoning open. Only the hard budget consumes the closing tag.
pub(super) fn continue_job(
    backend: &mut dyn Backend,
    p: &mut Prepared,
    first: End,
    seq: usize,
) -> (Vec<u32>, u32, Sampling) {
    let reasoning = p.generated.len();
    let answer = p.answer.as_ref().is_some_and(|g| g.due());
    let (insert, close, hidden) = if answer {
        let g = p.answer.take().unwrap();
        (g.instruction, false, true)
    } else {
        let k = p.think.as_mut().expect("thinking budget");
        // A run ends a few tokens after the budget asked for it (the cancel is read at the next step of the engine,
        // which may be a draft of several tokens). When the model closed its reasoning in those tokens, it is closed:
        // forcing the closing text now would put it into the answer the model has begun.
        let closed_by_itself = k.closed;
        k.budget_hit = reasoning >= k.b.budget as usize && !closed_by_itself;
        k.closed = k.budget_hit || closed_by_itself;
        let hint = k.hint.take();
        if closed_by_itself {
            (Vec::new(), true, false)
        } else if k.budget_hit {
            (k.b.forced.clone(), true, false)
        } else {
            p.answer = None; // one corrective intervention per response
            (hint.expect("hint due").ids, false, true)
        }
    };
    if let Some((prior, cps)) = &mut p.first {
        prior.decode_s += first.prefill_s + first.decode_s;
        cps.extend(backend.take_checkpoints());
    } else {
        p.first = Some((first, backend.take_checkpoints()));
    }
    p.hidden |= hidden;
    let mut ids = vec![*p.generated.last().expect("generated tokens")];
    ids.extend_from_slice(&insert);
    for &t in &insert {
        p.generated.push(t);
        if !hidden {
            p.emit(t);
        }
    }
    p.meter.forced(&insert, Instant::now());
    p.resumed = p.generated.len();
    let max_new = (p.job.max_new as usize).saturating_sub(p.generated.len()).max(1) as u32;
    let mut s = p.job.sampling.clone();
    if !answer && !close {
        tracing::info!(
            "req#{} seq={seq}: thinking hint after {reasoning} tokens, live continuation with {} input tokens",
            p.job.req_id,
            ids.len()
        );
        return (ids, max_new, s);
    }
    if let Some(once) = s.ban.once.take() {
        s.ban.ids.push(once);
        s.ban.ids.sort_unstable();
    }
    if answer {
        tracing::info!("req#{} seq={seq}: answer loop recovery from live KV", p.job.req_id);
        return (ids, max_new, s);
    }
    let k = p.think.as_ref().unwrap();
    if !k.budget_hit {
        tracing::info!(
            "req#{} seq={seq}: the reasoning closed itself as the budget was reached; the answer goes on",
            p.job.req_id
        );
        return (ids, max_new, s);
    }
    tracing::info!(
        "req#{} [{}] seq={seq}: thinking budget reached ({reasoning} reasoning tokens, budget {}, effort {}): \
         reasoning ended with the early-stop text",
        p.job.req_id,
        p.job.label,
        k.b.budget,
        k.b.effort
    );
    (ids, max_new, s)
}

/// The end of a job's generation: prefix-cache bookkeeping, checkpoints, the log line, `End` / `Error`. Returns its
/// figures when it ended without an error.
pub(super) fn finish_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    p: Prepared,
    result: anyhow::Result<End>,
    extra: &str,
) -> Option<LastJob> {
    let mut p = p;
    p.flush_answer();
    let Prepared { job, plan, source, queue_s, t0, generated, think, resumed, meter, first, hidden, .. } = p;
    let send = |ev: WorkerEvent| {
        let _ = job.events.send(ev);
    };
    let remainder = &job.ids[plan.reused..];
    let budget = think.filter(|k| k.budget_hit).map(|k| k.b.budget);
    let (first, mut saved) = match first {
        Some((e, cps)) => (Some(e), cps),
        None => (None, Vec::new()),
    };
    match result {
        Ok(end) => {
            if hidden || (end.reason == EndReason::Cancelled && generated.len() == resumed) {
                // Never reuse or persist a private continuation as the visible history.
                // stopped inside the prefill: live / snap are not what the cache would assume
                cache.invalidate();
            } else {
                cache.after_gen_resumed(&job.ids, &generated, Some(end.context), resumed);
            }
            // one generation for the client and the figures
            let end = match first {
                Some(f) => End {
                    n_prompt: f.n_prompt,
                    n_gen: generated.len(),
                    prefill_s: f.prefill_s,
                    decode_s: f.decode_s + end.prefill_s + end.decode_s,
                    ..end
                },
                None => end,
            };
            let timing = meter.timing(Instant::now());
            let end = End { timing: Some(timing.clone()), ..end };
            saved.extend(backend.take_checkpoints());
            let drops = cache.checkpoints_saved(&job.ids, &saved);
            for n in &drops {
                if let Err(e) = backend.drop_slot(n) {
                    tracing::warn!("dropping checkpoint {n}: {e:#}");
                }
            }
            if !saved.is_empty() || !drops.is_empty() {
                tracing::info!(
                    "req#{} checkpoints: saved {:?}, dropped {:?}; {} held ({:.0} MB)",
                    job.req_id,
                    saved.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(),
                    drops,
                    cache.checkpoint_names().len(),
                    cache.checkpoint_bytes() as f64 / 1e6
                );
            }
            let total = t0.elapsed().as_secs_f64();
            let last = LastJob {
                prompt_tokens: job.ids.len(),
                reused_tokens: plan.reused,
                prefill_tokens: remainder.len(),
                gen_tokens: generated.len(),
                prefill_s: end.prefill_s,
                decode_s: end.decode_s,
                // (no figure for a job that was stopped before it read or wrote anything)
                prefill_tok_s: if end.prefill_s > 0.0 { remainder.len() as f64 / end.prefill_s } else { 0.0 },
                decode_tok_s: if end.decode_s > 0.0 { generated.len() as f64 / end.decode_s } else { 0.0 },
                end: end.reason.as_str(),
                thermal_state: crate::run::model::thermal_state(),
                think_budget: budget,
                timing,
            };
            let think = budget.map(|b| format!(" think_budget={b}")).unwrap_or_default();
            tracing::info!(
                "req#{} [{}] prompt={} reused={} ({}) sent={} gen={} end={} prefill={:.2}s ({}) decode={:.2}s ({}) queue={:.2}s total={:.2}s ctx={} thermal={}{}{}",
                job.req_id,
                job.label,
                last.prompt_tokens,
                last.reused_tokens,
                source,
                last.prefill_tokens,
                last.gen_tokens,
                last.end,
                last.prefill_s,
                if last.prefill_tok_s > 0.0 { format!("{:.0} tok/s", last.prefill_tok_s) } else { "-".into() },
                last.decode_s,
                if last.decode_tok_s > 0.0 { format!("{:.1} tok/s", last.decode_tok_s) } else { "-".into() },
                queue_s,
                total,
                end.context,
                last.thermal_state,
                think,
                extra,
            );
            send(WorkerEvent::End(end));
            Some(last)
        }
        Err(e) => {
            tracing::error!("req#{} [{}] generation failed: {e:#}", job.req_id, job.label);
            recover(backend, cache);
            // (the checkpoints of a first generation the thinking budget ended are the prompt's: kept)
            let lost = backend.take_checkpoints().into_iter().map(|c| c.0);
            for n in lost.chain(cache.checkpoints_saved(&job.ids, &saved)) {
                let _ = backend.drop_slot(&n);
            }
            send(WorkerEvent::Error(format!("model backend error: {e:#}")));
            None
        }
    }
}

/// Runs one job; returns its figures when it ended without an error.
pub(super) fn run_job(
    backend: &mut dyn Backend,
    cache: &mut StateCache,
    mut job: Job,
    cancelled: &AtomicBool,
    bc: Option<&AtomicBool>,
    shared: &Shared,
) -> Option<LastJob> {
    let mask = job.mask.take();
    let priority = job.priority;
    let mut p = prepare_job(backend, cache, job, |_| 0);
    // a cancel that raced with the start of `generate` (a backend may clear its flag there) is re-applied here
    let reassert = || {
        if let Some(b) = bc {
            if cancelled.load(Ordering::Relaxed) && !b.load(Ordering::Relaxed) {
                b.store(true, Ordering::Relaxed);
            }
        }
    };
    // the status (`/engine/v1/status`) follows the job: reading the prompt, then answering
    let show = |p: &Prepared, prefilled: usize| {
        if let Some(s) = shared.seqs.lock().unwrap().get_mut(0) {
            s.show(p, priority, prefilled);
            s.live_tokens = p.plan.reused + p.generated.len();
        }
    };
    let ready = mask.map_or(Ok(()), |m| backend.set_mask(m)).and_then(|()| set_images(backend, &p.job));
    p.meter.resume(Instant::now());
    show(&p, 0);
    let (mut from, mut ids, mut max_new) = (p.plan.from, p.remainder().to_vec(), p.job.max_new);
    let mut sampling = p.job.sampling.clone();
    let mut prefilled = 0;
    // A backend without work units cannot be stopped at a boundary: the generation is cancelled when the thinking budget
    // is reached and goes on from the live state with the forced text (`continue_job`), as the scheduler does.
    let result = ready.and_then(|()| loop {
        let ev = p.job.events.clone();
        let mut due = false;
        let r = backend.generate(from, &ids, max_new, &sampling, &mut |e| {
            reassert();
            match e {
                GenEvent::Token(t) => {
                    if p.sampled(t) && !due {
                        due = true;
                        if let Some(b) = bc {
                            b.store(true, Ordering::Relaxed);
                        }
                    }
                    show(&p, prefilled);
                }
                GenEvent::Progress(d, n) => {
                    prefilled = d;
                    p.meter.progress(d, Instant::now());
                    let _ = ev.send(WorkerEvent::Progress(d, n));
                    show(&p, d);
                }
                GenEvent::Checkpoint(..) => {}
            }
        });
        match r {
            Ok(end) if due && end.reason == EndReason::Cancelled && !cancelled.load(Ordering::Relaxed) => {
                if let Some(b) = bc {
                    b.store(false, Ordering::Relaxed);
                }
                (ids, max_new, sampling) = continue_job(backend, &mut p, end, 0);
                from = From::Live;
                p.meter.resume(Instant::now());
            }
            other => break other,
        }
    });
    finish_job(backend, cache, p, result, "")
}

/// Gives the backend the images of a job's prompt (nothing for a prompt without images).
pub(super) fn set_images(backend: &mut dyn Backend, job: &Job) -> anyhow::Result<()> {
    if job.images.is_empty() {
        return Ok(());
    }
    backend.set_images(job.images.clone())
}
