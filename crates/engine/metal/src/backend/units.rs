//! Stepwise work units of one sequence: prefill chunks and decode steps / MTP cycles, and the repetition glue.

use super::*;
use crate::dflash::DFlashDrafter;

/// Rows a decode unit may append before its commit (verify rows) plus a margin.
pub(super) const UNIT_MARGIN: usize = crate::engine::TREE_MAX_ROWS + 4;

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
    let spec = t.mtp || t.dflash;
    let whole = whole.filter(|_| !spec);
    // a chunk of up to `rows` rows from `at` ends early at a checkpoint position
    let end = |at: usize, rows: usize| {
        let e = (at + rows).min(n);
        t.stops.iter().map(|c| c.0).find(|&p| p > at && p < e).unwrap_or(e)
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
        } else {
            // the loop stop ahead of the engine: the cycle emits exactly plain decoding's tokens
            let probe = e.loop_probe();
            let Dfl { gpu, model, shared, emb, vmap, rev, k, max, tree, tree_s, kids_s, tree_cost } =
                sq.dflash.as_mut().unwrap();
            let tree = if greedy { *tree } else { *tree_s };
            let shape = crate::dflash::tree::Shape {
                kids: if greedy { crate::dflash::tree::KIDS } else { *kids_s },
                sampled: (!greedy).then_some(crate::dflash::tree::Sampled {
                    temperature: t.s.temperature,
                    top_k: t.s.top_k,
                    top_p: t.s.top_p,
                }),
            };
            // the drafts of the block proposed at the end of this cycle (the cycle verifies the previous block)
            let drafts = if tree > 0 {
                t.tree_depth
            } else if *k > 0 {
                *k
            } else {
                t.dfl_len.choose()
            };
            let mut dr = DFlashDrafter::new(gpu, model, slot, shared.lm_head(), emb, vmap, drafts);
            let mut pol = Pick { s: &t.s, rng: &mut t.rng, rev, greedy, probe };
            let (t0, p0) = (Instant::now(), dr.model.prof);
            let (d0, a0) = (t.st.drafted, t.st.accepted);
            // prompt lookup for trees: the prompt, then every token generated, from the first (`cur` of the first
            // decode unit; the later ones are pushed as they are emitted, in the tree cycles and in merged passes)
            if let (true, true, Some(min)) = (tree > 0, t.lookup.is_none(), crate::dflash::lookup::min_match()) {
                let mut l = crate::dflash::lookup::Lookup::new(&t.ids, min);
                l.push(cur);
                t.lookup = Some(l);
            }
            let c = if tree > 0 {
                if dlast.is_none() {
                    // (no proposal was made, or a merged pass has moved on since)
                    dr.model.forget(slot);
                }
                let (c, depth) = tree_cycle(
                    e,
                    &mut dr,
                    &mut pol,
                    cur,
                    left,
                    tree,
                    &mut t.tree_acc,
                    tree_cost,
                    &mut t.st,
                    &mut t.tree_stats,
                    &mut t.lookup,
                    &shape,
                )?;
                t.tree_depth = depth;
                c
            } else {
                let c = spec_cycle(e, &mut dr, &mut pol, cur, dlast, *max, left, &mut t.st)?;
                t.dfl_len.observe(t.st.drafted - d0, t.st.accepted - a0);
                c
            };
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
    // (None: the drafter proposes no draft for the first cycle, see crate::dflash::DraftLen)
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

/// One DFlash2 tree cycle after `cur`: the tree over the last proposal's lattice (crate::dflash::tree::build_shaped,
/// up to `max_rows` rows, shaped by `shape`), its verify pass, the walk (greedy, or for a sampled request
/// speculative sampling with recursive residual rejection over each row's children, from the target's sampling
/// distribution of each row reached; stopping where plain decoding would: EOS, the budget `left`, the loop stop), the
/// commit of the walked path, the acceptance model's labels, then the draft's update (the path's features and the
/// next proposal, unless copied tokens fill the next pass). `lookup` takes the emitted tokens. Without a lattice for
/// `cur` the tree holds copied tokens only, without those either a cycle without drafts. Returns the cycle and the
/// positions of the next proposal.
#[allow(clippy::too_many_arguments)]
fn tree_cycle(
    e: &mut Engine,
    dr: &mut DFlashDrafter,
    pol: &mut Pick,
    cur: u32,
    left: usize,
    max_rows: usize,
    acc: &mut crate::dflash::tree::AcceptModel,
    cost: &mut crate::dflash::tree::TreeCost,
    st: &mut SpecStats,
    ts: &mut crate::dflash::tree::TreeStats,
    lookup: &mut Option<crate::dflash::lookup::Lookup>,
    shape: &crate::dflash::tree::Shape,
) -> Result<(mtp::CycleOut, usize)> {
    use crate::dflash::tree::{build_shaped, chain_fills, CHAIN_DEPTH, DEPTH};
    let chain = lookup.as_ref().map_or(Vec::new(), |l| l.chain(CHAIN_DEPTH));
    let lat = match dr.model.lattice(dr.slot).filter(|l| l.anchor == cur) {
        Some(l) => l.clone(),
        None if !chain.is_empty() => crate::dflash::Lattice { anchor: cur, ..Default::default() },
        None => {
            let (d, c) = (dr.drafts, spec_cycle(e, dr, pol, cur, None, 1, left, st)?);
            if let Some(l) = lookup {
                c.emitted.iter().for_each(|&t| l.push(t));
            }
            return Ok((c, d));
        }
    };
    // no more rows than tokens may still be emitted (as a chain cycle's k <= max_emit): the rows then stay inside the
    // context the generation was admitted with (backend/task.rs), also in the last cycles before it is full
    let rows = max_rows.min(left + 1);
    let tree = build_shaped(dr.model, &lat, acc, rows, cost, &chain, shape)?;
    let tv = Instant::now();
    let toks = e.spec_verify_tree(&tree.ids, &tree.parents)?;
    let mut ended = false;
    let (path, emitted, dists) = if pol.greedy {
        let (p, o) = tree.walk(&toks, |out| {
            let t = *out.last().unwrap();
            if mtp::SpecBase::is_eos(e, t) || out.len() >= left {
                return true;
            }
            ended = pol.ends(e, out);
            ended
        });
        (p, o, None)
    } else {
        // the target's sampling distribution of each row reached (its logits after the row's path, every penalty
        // applied), as plain sampling would draw from
        let s = pol.s;
        let rng = &mut *pol.rng;
        let probe = &mut pol.probe;
        let ee = &*e;
        let (p, o, d) = tree.walk_sampled(
            |r| {
                let (cand, p) = super::pick::dist(&ee.spec_logits(r), s);
                cand.iter().zip(p).map(|(&(_, i), x)| (ee.vocab_map[i] as u32, x)).collect()
            },
            || rng.f64(),
            |out| {
                let t = *out.last().unwrap();
                if mtp::SpecBase::is_eos(ee, t) || out.len() >= left {
                    return true;
                }
                ended = probe.as_mut().is_some_and(|pr| pr.push(t));
                ended
            },
        );
        (p, o, Some(d))
    };
    e.spec_commit_tree(&path)?;
    let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
    match &dists {
        None => tree.observe(acc, &path, &toks),
        Some(d) => tree.observe_sampled(acc, &path, d),
    }
    ts.add(&tree, &path, emitted.len());
    let drafted = tree.ids.len() - 1;
    let accepted = path.len() - 1;
    st.cycles += 1;
    st.drafted += drafted;
    st.accepted += accepted;
    if st.accept_hist.len() <= accepted {
        st.accept_hist.resize(accepted + 1, 0);
    }
    st.accept_hist[accepted] += 1;
    let last = *emitted.last().unwrap();
    let more = !mtp::SpecBase::is_eos(e, last) && emitted.len() < left && !ended;
    // the next proposal: one position past the deepest row of this tree
    let depth = (tree.depth.iter().copied().max().unwrap_or(0) + 1).clamp(2, DEPTH);
    dr.drafts = depth;
    // no proposal where the next pass is full of copied tokens (the draft's context still takes the path's features)
    let mut propose = more;
    if let Some(l) = lookup {
        emitted.iter().for_each(|&t| l.push(t));
        let rows = max_rows.min(left - emitted.len() + 1);
        propose = more && !chain_fills(acc, rows, cost, &l.chain(CHAIN_DEPTH))?;
    }
    let td = Instant::now();
    let nd = mtp::Drafter::update(dr, e, &emitted, propose)?;
    if more {
        cost.observe(tree.ids.len(), verify_ms, propose.then(|| td.elapsed().as_secs_f64() * 1e3));
    }
    Ok((mtp::CycleOut { emitted, next_draft: if propose { nd } else { None } }, depth))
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
