//! Generations as tasks: start, run (work units under a quota), finish and light checkpoints; the stepwise work units
//! of one sequence (prefill chunks, decode steps and MTP cycles) and the repetition glue.

use super::*;
use crate::draft::dflash2::DFlashDrafter;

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
    images: Vec<(std::sync::Arc<micrinf_engine_common::vision::ImageSource>, usize)>,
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
    // images the sequence holds at or after its end are left over from a start that did not finish
    e.rope.truncate(e.pos);
    let pos0 = e.pos;
    // the images: the tower's rows first (an error leaves the sequence as it is), then where the pads are
    // (the rows the cache has are taken now; the tower makes the others in work units of `run_task`, one image each,
    // so a stop or another sequence's turn is looked at between them)
    let (mut vis, mut todo, mut pads) = (Vec::new(), Vec::new(), Vec::new());
    if !images.is_empty() {
        if e.long().is_some() || e.pos + ids.len() + max_new as usize > e.capacity {
            return Err(Error("images are not supported on a sequence beyond RAM (SSD tier)".into()));
        }
        let items: Vec<_> = images.iter().map(|i| (i.0.grid, i.1)).collect();
        let starts = e.add_images(&ids, &items)?;
        for (st, (im, _)) in starts.into_iter().zip(&images) {
            pads.push((st.saturating_sub(pos0), (st + im.grid.pads()).saturating_sub(pos0)));
            match e.cached_rows(&im.digest) {
                Some(rows) => vis.push((st, rows)),
                None => todo.push((st, im.clone())),
            }
        }
    }
    let need = e.pos + ids.len() + max_new as usize;
    if need > e.capacity || e.long().is_some() {
        // a sequence that holds images cannot go beyond RAM (its rows would be read back with wrong positions)
        if e.has_images() {
            e.rope.truncate(pos0);
            return Err(Error("images are not supported on a sequence beyond RAM (SSD tier)".into()));
        }
        if let Err(er) = long_switch(e, m, sq, need) {
            e.rope.truncate(pos0);
            return Err(er);
        }
    }
    let cap = e.long().map_or(e.capacity, |l| l.o.lcap);
    if need > cap {
        e.rope.truncate(pos0);
        return Err(Error(format!("context full: {} + {} + {} > {}", e.pos, ids.len(), max_new, cap)));
    }
    let trng = match s.seed {
        Some(seed) => Rng::new(seed),
        None => Rng::new(rng.next()),
    };
    // presence / script-switch penalty: a new response, nothing generated yet (the prompt is not penalized); no
    // script-switch penalty in constrained generations (JSON values in English after Korean ones are fine)
    e.penalty_reset(s.presence_penalty, if mask.is_some() { 0.0 } else { s.script_penalty });
    if mask.is_none() {
        e.foreign_set(s.foreign);
    }
    e.ban_set(&s.ban.ids, s.ban.once);
    e.repeat_reset(repeat_of(s.repeat, mask.is_some()));
    let mut stops: Vec<(usize, String)> = checkpoints.into_iter().filter(|c| c.0 > 0 && c.0 < ids.len()).collect();
    stops.sort();
    stops.dedup_by_key(|c| c.0);
    if !pads.is_empty() {
        // a segment of 4 tokens or fewer with image rows would run as decode steps: its stop goes
        let kept =
            micrinf_engine_common::vision::keep_stops(&stops.iter().map(|c| c.0).collect::<Vec<_>>(), ids.len(), &pads);
        stops.retain(|c| kept.contains(&c.0));
    }
    // (no MTP on a long sequence: its verify pass reads the whole KV)
    // (and none on a sequence with images: its draft passes do not know the 3-D positions)
    let mtp = m.is_some() && mask.is_none() && e.long().is_none() && !e.has_images();
    // (the same for the DFlash2 draft: constrained generations and long sequences decode plainly)
    let dflash = sq.dflash.is_some() && mask.is_none() && e.long().is_none() && !e.has_images();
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
        vis,
        todo,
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
        dfl_len: crate::draft::dflash2::DraftLen::new(sq.dflash.as_ref().map_or(1, |d| d.max)),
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
                // images registered but not consumed go (also when the tower had not got to them)
                e.rope.truncate(e.pos);
                return Ok(RunOut::Done(finish(e, &mut task)));
            }
            let tu = Instant::now();
            if !task.todo.is_empty() {
                // the tower's work: one image a unit, before the prefill that needs its rows. The engine keeps the tower
                // (0.9 GB) loaded between the units, also while other sequences run, until no sequence has an image
                // left to make (below)
                if let Err(er) = image_unit(e, &mut task) {
                    e.rope.truncate(e.pos);
                    return Err(er);
                }
                task.prof.1 += 1;
                task.prof.3 += tu.elapsed().as_secs_f64();
                units += 1;
                if (quota.units > 0 && units >= quota.units)
                    || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
                {
                    return Ok(RunOut::Yield);
                }
                continue;
            }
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
    // the tower is freed when no sequence has an image to make (this one done, stopped or failed)
    if e.tower.is_some() && sq.tasks.iter().flatten().all(|t| t.todo.is_empty()) {
        e.tower = None;
    }
    r
}

/// The vision tower's work unit: the rows of the next image of the prompt (from the cache if another request made them
/// meanwhile), put in the cache at once.
fn image_unit(e: &mut Engine, t: &mut Task) -> Result<()> {
    let (start, im) = t.todo.remove(0);
    let rows = match e.cached_rows(&im.digest) {
        Some(r) => r,
        None => {
            if e.tower.is_none() {
                e.tower = Some(e.open_tower()?);
            }
            e.make_rows(&im)?
        }
    };
    t.vis.push((start, rows));
    Ok(())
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

/// Rows a decode unit may append before its commit (verify rows) plus a margin.
pub(super) const UNIT_MARGIN: usize = crate::run::TREE_MAX_ROWS + 4;

pub(super) fn prefill_unit(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    cps: &mut HashMap<String, Snapshot>,
    t: &mut Task,
    rows: usize,
    whole: Option<&dyn Fn() -> bool>,
    ev: &Sender<Ev>,
) -> Result<Unit> {
    let n = t.ids.len();
    let s0 = t.done;
    e.set_image_rows(t.vis.clone());
    let rows = if rows > 0 { rows.min(e.spec_chunk()) } else { e.spec_chunk() };
    let spec = t.mtp || t.dflash;
    let whole = whole.filter(|_| !spec);
    // a chunk of up to `rows` rows from `at` ends early at a checkpoint position
    let base = e.pos as isize - s0 as isize;
    let end = |at: usize, rows: usize| {
        let cap = (at + rows).min(n);
        if let Some(p) = t.stops.iter().map(|c| c.0).find(|&p| p > at && p < cap) {
            return p;
        }
        // a rest of 1 to 4 tokens with image rows would run as decode steps: this chunk ends 5 tokens before the end
        let seq = |i: usize| (base + i as isize) as usize;
        if cap < n && n - cap <= 4 && t.vis.iter().any(|(st, r)| *st < seq(n) && st + r.rows > seq(cap)) && n - 5 > at {
            return n - 5;
        }
        cap
    };
    let s1 = end(s0, if whole.is_some() { n } else { rows });
    if !reserve(e, m, e.pos + (s1 - s0) + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + (s1 - s0) + UNIT_MARGIN));
    }
    let slot = e.selected();
    let last = s1 == n;
    if !last {
        // the next unit's chunk (if it is the same): its embedding and n-gram rows are read while this one runs
        e.prefill_hint(&t.ids[s1..end(s1, rows)]);
    }
    let _phase = crate::stats::on().then(crate::stats::prefill_scope);
    let greedy = t.s.temperature <= 0.0;
    // the first token goes out as soon as it is known: before the drafter's rows of the last chunk (~40 ms) and the
    // snapshot copy (neither changes it)
    let (t0, left) = (t.t0, t.max_new);
    let end_of = &mut t.end;
    let mut out = |tok: u32| {
        end_of.prefill_s = t0.elapsed().as_secs_f64();
        end_of.n_gen = 1;
        let _ = ev.send(Ev::E(GenEvent::Token(tok)));
        left > 1
    };
    let mut draft_s = 0.0;
    let (first, dlast) = if t.mtp {
        let mt = m.as_mut().unwrap();
        let Mtp { gpu, head, cache, shared, emb, rev, .. } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy, probe: None };
        sq.last_mtp = Some(slot);
        let r = spec_prefill_chunk(e, &mut dr, &mut pol, &t.ids, s0, s1, &mut out, &mut draft_s)?;
        if last {
            t.last_row = dr.last_row();
        }
        r
    } else if t.dflash {
        let Dfl { gpu, model, shared, emb, vmap, rev, k, tree, tree_s, .. } = sq.dflash.as_mut().unwrap();
        let drafts = if (if greedy { *tree } else { *tree_s }) > 0 {
            t.tree_depth
        } else if *k > 0 {
            *k
        } else {
            t.dfl_len.choose()
        };
        let mut dr = DFlashDrafter::new(gpu, model, slot, shared.lm_head(), emb, vmap, drafts);
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy, probe: None };
        spec_prefill_chunk(e, &mut dr, &mut pol, &t.ids, s0, s1, &mut out, &mut draft_s)?
    } else {
        let (st, k) = match whole {
            Some(stop) => {
                let mut progress = |d: usize, _: usize| {
                    if s0 + d < n {
                        let _ = ev.send(Ev::E(GenEvent::Progress(s0 + d, n)));
                    }
                };
                e.prefill_cancellable(&t.ids[s0..s1], &mut progress, stop)?
            }
            None => e.prefill_cancellable(&t.ids[s0..s1], &mut |_, _| {}, &|| false)?,
        };
        if k < s1 - s0 {
            // interrupted between chunks: the state holds the consumed prefix
            t.done = s0 + k;
            return Ok(Unit::More);
        }
        if last {
            let tok = if t.s.temperature <= 0.0 {
                st.step.token
            } else {
                let i = sample(&e.logits(), &t.s, &mut t.rng);
                e.vocab_map[i] as u32
            };
            out(tok);
            (Some(tok), None)
        } else {
            (None, None)
        }
    };
    t.done = s1;
    let Some(tok) = first else {
        save_cp(e, t, cps, s1, ev);
        if whole.is_none() || spec {
            let _ = ev.send(Ev::E(GenEvent::Progress(s1, n)));
        }
        return Ok(Unit::More);
    };
    e.penalty_add(tok);
    // the old snapshot is freed first: never two host copies of the prefix at once
    sq.snaps[slot] = None;
    sq.snaps[slot] = Some(take_snap(e, m));
    // (the drafter's rows come after the first token: decoding time)
    let now = Instant::now();
    t.t1 = Some(now.checked_sub(std::time::Duration::from_secs_f64(draft_s)).unwrap_or(now));
    t.phase = Phase::Decode { cur: tok, dlast };
    if mtp::SpecBase::is_eos(e, tok) || t.max_new <= 1 {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

pub(super) fn decode_unit(
    e: &mut Engine,
    m: &mut Option<Mtp>,
    sq: &mut Seqs,
    t: &mut Task,
    ev: &Sender<Ev>,
) -> Result<Unit> {
    let Phase::Decode { cur, dlast } = t.phase else { unreachable!() };
    if !reserve(e, m, e.pos + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + UNIT_MARGIN));
    }
    let slot = e.selected();
    let eos = [e.cfg.eos as u32, 248046];
    if t.mtp || t.dflash {
        let greedy = t.s.temperature <= 0.0;
        let left = t.max_new as usize - t.end.n_gen;
        let c = if t.mtp {
            let mt = m.as_mut().unwrap();
            let Mtp { gpu, head, cache, shared, emb, k, rev } = mt;
            let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
            // a chained draft continues the head's output bus of this sequence's last pass: only right after it
            let chain = sq.last_mtp == Some(slot);
            dr.set_last_row(if chain { t.last_row } else { None });
            let k = if chain { *k } else { 1 };
            let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy, probe: None };
            let c = spec_cycle(e, &mut dr, &mut pol, cur, dlast, k, left, &mut t.st)?;
            t.last_row = dr.last_row();
            sq.last_mtp = Some(slot);
            c
        } else if sq.dflash.as_ref().is_some_and(|d| d.tree_rows(&t.s) > 0) {
            tree_pass(e, sq.dflash.as_mut().unwrap(), &mut [(slot, &mut *t)])?.remove(0)
        } else {
            // the loop stop ahead of the engine: the cycle emits exactly plain decoding's tokens
            let probe = e.loop_probe();
            let Dfl { gpu, model, shared, emb, vmap, rev, k, max, .. } = sq.dflash.as_mut().unwrap();
            // the drafts of the block proposed at the end of this cycle (the cycle verifies the previous block)
            let drafts = if *k > 0 { *k } else { t.dfl_len.choose() };
            let mut dr = DFlashDrafter::new(gpu, model, slot, shared.lm_head(), emb, vmap, drafts);
            let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy, probe };
            let (t0, p0) = (Instant::now(), dr.model.prof);
            let (d0, a0) = (t.st.drafted, t.st.accepted);
            let c = spec_cycle(e, &mut dr, &mut pol, cur, dlast, *max, left, &mut t.st)?;
            t.dfl_len.observe(t.st.drafted - d0, t.st.accepted - a0);
            let p1 = dr.model.prof;
            let (cy, dp) = &mut t.dfl_prof;
            *cy += t0.elapsed().as_secs_f64();
            dp.append += p1.append - p0.append;
            dp.forward += p1.forward - p0.forward;
            dp.cands += p1.cands - p0.cands;
            dp.walk += p1.walk - p0.walk;
            c
        };
        // a loop found inside the cycle's tokens ends the generation after all of them (the engine state holds
        // them: live = ids + generated[..-1] stays true)
        let mut looped = false;
        for &tok in &c.emitted {
            e.penalty_add(tok);
            let _ = ev.send(Ev::E(GenEvent::Token(tok)));
            looped = looped || loop_found(e);
        }
        t.end.n_gen += c.emitted.len();
        let cur = *c.emitted.last().unwrap();
        t.phase = Phase::Decode { cur, dlast: c.next_draft };
        if looped && !eos.contains(&cur) {
            t.end.reason = EndReason::Loop;
            return Ok(Unit::Done);
        }
        // (a DFlash2 cycle may propose no draft for the next one: that is not the end)
        if (c.next_draft.is_none() && !t.dflash) || t.end.n_gen >= t.max_new as usize || eos.contains(&cur) {
            return Ok(Unit::Done);
        }
        return Ok(Unit::More);
    }
    if let Some(k) = t.mask.as_mut() {
        k.push(cur);
        e.mask_set(k.allowed());
    }
    let st = e.step(cur)?;
    let tok = if t.s.temperature <= 0.0 {
        st.token
    } else {
        let i = sample(&e.logits(), &t.s, &mut t.rng);
        e.vocab_map[i] as u32
    };
    e.penalty_add(tok);
    t.end.n_gen += 1;
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    t.phase = Phase::Decode { cur: tok, dlast: None };
    if !eos.contains(&tok) && loop_found(e) {
        t.end.reason = EndReason::Loop;
        return Ok(Unit::Done);
    }
    if eos.contains(&tok) || t.end.n_gen >= t.max_new as usize {
        return Ok(Unit::Done);
    }
    Ok(Unit::More)
}

/// One prefill unit of a speculative generation: the chunk ids[s0..s1] through the base, then the drafter's rows of
/// its positions; at the end of the prompt also the first token, given to `out` before the drafter runs, and the first
/// draft. `out` returns whether more tokens may follow: without them (or after an EOS) the drafter only appends the rows
/// (the conversation's next turn drafts from them). `draft_s`: the drafter's time after the first token.
#[allow(clippy::too_many_arguments)]
fn spec_prefill_chunk<D: mtp::Drafter<Engine>>(
    e: &mut Engine,
    dr: &mut D,
    pol: &mut Pick,
    ids: &[u32],
    s0: usize,
    s1: usize,
    out: &mut dyn FnMut(u32) -> bool,
    draft_s: &mut f64,
) -> Result<(Option<u32>, Option<u32>)> {
    let n = ids.len();
    if s1 < n {
        mtp::SpecBase::prefill(e, &ids[s0..s1], false)?;
        dr.update(e, &ids[s0 + 1..s1 + 1], false)?;
        return Ok((None, None));
    }
    let g = mtp::SpecBase::prefill(e, &ids[s0..s1], true)?.ok_or_else(|| Error("prefill returned no token".into()))?;
    let g0 = pol.first(e, g);
    let more = out(g0) && !mtp::SpecBase::is_eos(e, g0);
    let t = Instant::now();
    let mut next = ids[s0 + 1..n].to_vec();
    next.push(g0);
    // (None: the drafter proposes no draft for the first cycle, see crate::draft::dflash2::DraftLen)
    let d = dr.update(e, &next, more)?;
    *draft_s = t.elapsed().as_secs_f64();
    Ok((Some(g0), d))
}

/// One speculative cycle after `cur` with first draft `dlast`; without one (after merged passes) a cycle without
/// drafts whose drafter update yields the next first draft.
#[allow(clippy::too_many_arguments)]
fn spec_cycle<D: mtp::Drafter<Engine>>(
    e: &mut Engine,
    dr: &mut D,
    pol: &mut Pick,
    cur: u32,
    dlast: Option<u32>,
    k: usize,
    left: usize,
    st: &mut SpecStats,
) -> Result<mtp::CycleOut> {
    if let Some(d1) = dlast {
        return mtp::cycle::cycle(e, dr, cur, d1, k, left, pol, st);
    }
    let g = mtp::SpecBase::verify(e, &[cur])?;
    let tok = pol.row(e, 0, g[0], None).unwrap_or(g[0]);
    mtp::SpecBase::commit(e, &[cur], 1)?;
    let end = mtp::SpecBase::is_eos(e, tok) || left <= 1 || pol.ends(e, &[tok]);
    let d = dr.update(e, &[tok], !end)?;
    Ok(mtp::CycleOut { emitted: vec![tok], next_draft: d })
}

/// The repetition guard of a generation: none in a constrained one (JSON repeats its keys, and an array such as
/// `[true, true, ...]` is a pattern repeated on purpose: a loop stop would cut it into invalid JSON).
pub(super) fn repeat_of(r: Repeat, masked: bool) -> Repeat {
    if masked {
        Repeat { multiplier: 0.0, loop_stop: 0, ..r }
    } else {
        r
    }
}

/// The loop stop (engine/repeat.rs) after an emitted token: logs the pattern's length.
pub(super) fn loop_found(e: &Engine) -> bool {
    let Some(d) = e.looped() else { return false };
    eprintln!("loop stop: the response ends in a {d}");
    true
}
