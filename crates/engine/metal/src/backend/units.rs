//! Stepwise work units of one sequence: prefill chunks and decode steps / MTP cycles, and the repetition glue.

use super::*;

/// Rows a decode unit may append before its commit (verify rows) plus a margin.
pub(super) const UNIT_MARGIN: usize = crate::engine::VERIFY_MAX_ROWS + 4;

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
    let rows = if rows > 0 { rows.min(e.spec_chunk()) } else { e.spec_chunk() };
    let whole = whole.filter(|_| !t.mtp);
    let mut s1 = if whole.is_some() { n } else { (s0 + rows).min(n) };
    if let Some(&(p, _)) = t.stops.iter().find(|c| c.0 > s0 && c.0 < s1) {
        s1 = p;
    }
    if !reserve(e, m, e.pos + (s1 - s0) + UNIT_MARGIN)? {
        return Ok(Unit::Blocked(e.pos + (s1 - s0) + UNIT_MARGIN));
    }
    let slot = e.selected();
    let last = s1 == n;
    if !last {
        // the next unit's chunk (if it is the same): its embedding and n-gram rows are read while this one runs
        e.prefill_hint(&t.ids[s1..(s1 + rows).min(n)]);
    }
    let _phase = crate::stats::on().then(crate::stats::prefill_scope);
    let (first, dlast) = if t.mtp {
        let mt = m.as_mut().unwrap();
        let Mtp { gpu, head, cache, shared, emb, rev, .. } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        let greedy = t.s.temperature <= 0.0;
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy };
        sq.last_mtp = Some(slot);
        if !last {
            mtp::SpecBase::prefill(e, &t.ids[s0..s1], false)?;
            mtp::Drafter::update(&mut dr, e, &t.ids[s0 + 1..s1 + 1], false)?;
            (None, None)
        } else {
            let g = mtp::SpecBase::prefill(e, &t.ids[s0..s1], true)?
                .ok_or_else(|| Error("prefill returned no token".into()))?;
            let g0 = pol.first(e, g);
            let mut next = t.ids[s0 + 1..n].to_vec();
            next.push(g0);
            let d = mtp::Drafter::update(&mut dr, e, &next, true)?
                .ok_or_else(|| Error("MTP update returned no draft".into()))?;
            t.last_row = dr.last_row();
            (Some(g0), Some(d))
        }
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
            (Some(tok), None)
        } else {
            (None, None)
        }
    };
    t.done = s1;
    let Some(tok) = first else {
        save_cp(e, t, cps, s1, ev);
        if whole.is_none() || t.mtp {
            let _ = ev.send(Ev::E(GenEvent::Progress(s1, n)));
        }
        return Ok(Unit::More);
    };
    t.end.prefill_s = t.t0.elapsed().as_secs_f64();
    e.penalty_add(tok);
    t.end.n_gen = 1;
    // the first token goes out before the snapshot copy (it does not change the engine state)
    let _ = ev.send(Ev::E(GenEvent::Token(tok)));
    // the old snapshot is freed first: never two host copies of the prefix at once
    sq.snaps[slot] = None;
    sq.snaps[slot] = Some(take_snap(e, m));
    t.t1 = Some(Instant::now());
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
    if t.mtp {
        let mt = m.as_mut().unwrap();
        let Mtp { gpu, head, cache, shared, emb, k, rev } = mt;
        let mut dr = MtpDrafter::with_cache(gpu, head, cache, shared.lm_head(), emb);
        // a chained draft continues the head's output bus of this sequence's last pass: only right after it
        let chain = sq.last_mtp == Some(slot);
        dr.set_last_row(if chain { t.last_row } else { None });
        let k = if chain { *k } else { 1 };
        let greedy = t.s.temperature <= 0.0;
        let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy };
        let left = t.max_new as usize - t.end.n_gen;
        let c = match dlast {
            Some(d1) => mtp::cycle::cycle(e, &mut dr, cur, d1, k, left, &mut pol, &mut t.st)?,
            None => {
                // after merged passes (no draft): one cycle without drafts; its MTP update yields the next draft
                let g = mtp::SpecBase::verify(e, &[cur])?;
                let tok = pol.row(e, 0, g[0], None).unwrap_or(g[0]);
                mtp::SpecBase::commit(e, &[cur], 1)?;
                let end = mtp::SpecBase::is_eos(e, tok) || left <= 1;
                let d = mtp::Drafter::update(&mut dr, e, &[tok], !end)?;
                mtp::CycleOut { emitted: vec![tok], next_draft: d }
            }
        };
        t.last_row = dr.last_row();
        sq.last_mtp = Some(slot);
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
        if c.next_draft.is_none() || t.end.n_gen >= t.max_new as usize || eos.contains(&cur) {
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
