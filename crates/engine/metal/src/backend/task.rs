//! Generations as tasks: start, run (work units under a quota), finish and light checkpoints.

use super::*;

/// Starts a generation on the selected sequence (after restoring its snap if `from == Snap`).
#[allow(clippy::too_many_arguments)]
pub(super) fn start_task(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    rng: &mut Rng,
    from: From,
    ids: Vec<u32>,
    max_new: u32,
    s: Sampling,
    mask: Option<Box<dyn TokenMask>>,
    checkpoints: Vec<(usize, String)>,
) -> Result<()> {
    if max_new == 0 {
        return Err(Error("max_new must be > 0".into()));
    }
    if ids.is_empty() {
        return Err(Error("gen needs at least one id".into()));
    }
    let slot = e.selected();
    sq.tasks[slot] = None;
    if from == From::Snap {
        sq.draft_clear(slot);
        match sq.snaps[slot].take() {
            Some(sn) => {
                let r = if reserve(e, m, sn.e.pos + 1)? {
                    restore(e, m, &sn);
                    Ok(())
                } else {
                    Err(Error("KV pool full: the snapshot does not fit".into()))
                };
                sq.snaps[slot] = Some(sn);
                r?;
            }
            None => {
                e.reset();
                if let Some(m) = m.as_mut() {
                    m.cache.reset();
                }
            }
        };
    }
    let need = e.pos + ids.len() + max_new as usize;
    if need > e.capacity || e.long().is_some() {
        long_switch(e, m, sq, need)?;
    }
    let cap = e.long().map_or(e.capacity, |l| l.o.lcap);
    if need > cap {
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, cap)));
    }
    let trng = match s.seed {
        Some(seed) => Rng::new(seed),
        None => Rng::new(rng.next()),
    };
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized); no
    // script-switch penalty in constrained generations (JSON values in English after Korean ones are fine)
    e.penalty_reset(s.presence_penalty, if mask.is_some() { 0.0 } else { s.script_penalty });
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, mask.is_some()));
    let mut stops: Vec<(usize, String)> = checkpoints.into_iter().filter(|c| c.0 > 0 && c.0 < ids.len()).collect();
    stops.sort();
    stops.dedup_by_key(|c| c.0);
    // (no MTP on a long sequence: its verify pass reads the whole KV)
    let mtp = m.is_some() && mask.is_none() && e.long().is_none();
    // (the same for the DFlash2 draft: constrained generations and long sequences decode plainly)
    let dflash = sq.dflash.is_some() && mask.is_none() && e.long().is_none();
    if let Some(mt) = m.as_mut().filter(|_| mtp) {
        if mt.cache.offset != e.pos {
            // MTP rows out of step with live (e.g. a snapshot without MTP rows): restart the draft cache
            mt.cache.offset = mt.cache.offset.min(e.pos);
        }
    }
    let mut mask = mask;
    if let Some(k) = mask.as_mut() {
        e.mask_set(k.allowed());
    }
    let n = ids.len();
    sq.tasks[slot] = Some(Task {
        ids,
        done: 0,
        max_new,
        s,
        mask,
        stops,
        rng: trng,
        mtp,
        dflash,
        phase: Phase::Prefill,
        end: End {
            reason: EndReason::Length,
            n_prompt: n,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            mtp_cycles: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
            checkpoints: Vec::new(),
        },
        t0: Instant::now(),
        t1: None,
        st: SpecStats::default(),
        last_row: None,
        dfl_prof: Default::default(),
        dfl_len: crate::dflash::DraftLen::new(sq.dflash.as_ref().map_or(1, |d| d.max)),
        tree_acc: Default::default(),
        lookup: None,
        tree_depth: TREE_DEPTH0,
        tree_stats: Default::default(),
        prof: (0, 0, 0.0, 0.0),
    });
    Ok(())
}

/// Runs work units of sequence `slot`'s generation until it ends, `quota` is used up or `cancel()` (polled before
/// every unit) is true.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_task(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    slot: usize,
    quota: &Quota,
    ev: &Sender<Ev>,
    cancel: &dyn Fn() -> bool,
) -> Result<RunOut> {
    let ts = Instant::now();
    select(e, m, sq, slot)?;
    let mut task = sq.tasks[slot].take().ok_or_else(|| Error(format!("no generation on sequence {slot}")))?;
    task.prof.0 += 1;
    task.prof.2 += ts.elapsed().as_secs_f64();
    let mut units = 0;
    // the cancel flag of `generate` is consumed when read: remembered here
    let cancelled = std::cell::Cell::new(false);
    let stop = || {
        if !cancelled.get() && cancel() {
            cancelled.set(true);
        }
        quota.cancel || cancelled.get()
    };
    let interrupt = || stop() || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed));
    // alone (no unit limit, default chunks): a plain prefill runs over the whole prompt (up to the next checkpoint)
    // in one call, so it overlaps the next chunk's inputs with the GPU as v0.1 did
    let whole = quota.units == 0 && quota.prefill_rows == 0;
    let r = (|| -> Result<RunOut> {
        loop {
            if stop() {
                task.end.reason = EndReason::Cancelled;
                return Ok(RunOut::Done(finish(e, &mut task)));
            }
            let tu = Instant::now();
            let u = match task.phase {
                Phase::Prefill => {
                    let w: Option<&dyn Fn() -> bool> = if whole { Some(&interrupt) } else { None };
                    prefill_unit(e, m, sq, cps, &mut task, quota.prefill_rows, w, ev)?
                }
                Phase::Decode { .. } => decode_unit(e, m, sq, &mut task, ev)?,
            };
            task.prof.1 += 1;
            task.prof.3 += tu.elapsed().as_secs_f64();
            match u {
                Unit::Done => return Ok(RunOut::Done(finish(e, &mut task))),
                Unit::Blocked(need) => return Ok(RunOut::Blocked { need }),
                Unit::More => {}
            }
            units += 1;
            if (quota.units > 0 && units >= quota.units)
                || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            {
                return Ok(RunOut::Yield);
            }
        }
    })();
    match &r {
        Ok(RunOut::Yield) | Ok(RunOut::Blocked { .. }) => sq.tasks[slot] = Some(task),
        _ => e.mask_set(None),
    }
    r
}

pub(super) fn finish(e: &mut Engine, t: &mut Task) -> End {
    let eos = [e.cfg.eos as u32, 248046];
    let mut end = std::mem::replace(
        &mut t.end,
        End {
            reason: EndReason::Length,
            n_prompt: 0,
            n_gen: 0,
            prefill_s: 0.0,
            decode_s: 0.0,
            context: 0,
            mtp_cycles: 0,
            mtp_drafted: 0,
            mtp_accepted: 0,
            checkpoints: Vec::new(),
        },
    );
    match t.phase {
        Phase::Prefill => {
            end.prefill_s = t.t0.elapsed().as_secs_f64();
        }
        Phase::Decode { cur, .. } => {
            if end.reason == EndReason::Length && eos.contains(&cur) {
                end.reason = EndReason::Eos;
            }
            end.decode_s = t.t1.map_or(0.0, |t1| t1.elapsed().as_secs_f64());
        }
    }
    if t.mtp || t.dflash {
        end.mtp_cycles = t.st.cycles;
        end.mtp_drafted = t.st.drafted;
        end.mtp_accepted = t.st.accepted;
    }
    end.context = e.pos;
    if (t.mtp || t.dflash) && end.mtp_cycles > 0 {
        eprintln!(
            "sequence {}: {} {} cycles, {} of {} drafts accepted ({:.2} tokens per cycle); {} run calls, {} units \
             in {:.2} s ({:.1} ms each), select {:.1} ms",
            e.selected(),
            if t.dflash { "DFlash2" } else { "MTP" },
            end.mtp_cycles,
            end.mtp_accepted,
            end.mtp_drafted,
            1.0 + end.mtp_accepted as f64 / end.mtp_cycles as f64,
            t.prof.0,
            t.prof.1,
            t.prof.3,
            1e3 * t.prof.3 / t.prof.1.max(1) as f64,
            1e3 * t.prof.2
        );
        // accepted drafts per cycle: count of cycles with 0, 1, 2, .. accepted
        eprintln!("sequence {}: accepted drafts per cycle (0, 1, ..): {:?}", e.selected(), t.st.accept_hist);
    }
    if t.dflash && end.mtp_cycles > 0 {
        let (c, p) = t.dfl_prof;
        let ms = |x: f64| 1e3 * x / end.mtp_cycles as f64;
        eprintln!(
            "DFlash2 ms per cycle: {:.1} (verify + commit {:.1}, draft append {:.1}, forward {:.1}, candidates {:.1}, \
             selector {:.1})",
            ms(c),
            ms(c - p.append - p.forward - p.cands - p.walk),
            ms(p.append),
            ms(p.forward),
            ms(p.cands),
            ms(p.walk)
        );
    }
    if t.dflash && t.tree_stats.cycles > 0 {
        let ts = &t.tree_stats;
        let n = ts.cycles as f64;
        eprintln!(
            "DFlash2 trees: {} cycles, {:.2} rows, depth {:.2}, expected {:.2} / emitted {:.2} tokens per cycle, {:.1} % of \
             the walks left the main chain; first position (trees with drafts): any child {:.3}, the selector's {:.3}",
            ts.cycles,
            ts.rows as f64 / n,
            ts.depth as f64 / n,
            ts.expected / n,
            ts.emitted as f64 / n,
            100.0 * ts.off as f64 / n,
            ts.first as f64 / ts.with_kids.max(1) as f64,
            ts.first_top as f64 / ts.with_kids.max(1) as f64
        );
    }
    end
}

/// Saves the light checkpoint whose position is `at`, if any.
pub(super) fn save_cp(e: &Engine, t: &mut Task, cps: &mut HashMap<String, Snapshot>, at: usize, ev: &Sender<Ev>) {
    if let Some((_, name)) = t.stops.iter().find(|c| c.0 == at) {
        let tm = Instant::now();
        let cp = e.snapshot_state();
        let b = cp.bytes();
        cps.insert(name.clone(), cp);
        eprintln!(
            "checkpoint {name} at position {}: {:.1} MB recurrent state copied in {:.1} ms",
            e.pos,
            b as f64 / 1e6,
            1e3 * tm.elapsed().as_secs_f64()
        );
        t.end.checkpoints.push((name.clone(), b));
        let _ = ev.send(Ev::E(GenEvent::Checkpoint(name.clone(), b)));
    }
}
