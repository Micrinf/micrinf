//! DFlash2 tree cycles: one verify pass over the draft trees of one or several generations.
use super::*;
use crate::dflash::lookup::Lookup;
use crate::dflash::tree::{chain_fills, share, Grown, Sampled, Shape, CHAIN_DEPTH, DEPTH, KIDS};
use crate::dflash::{Ask, FeatRows, Lattice};

impl Dfl {
    /// Most rows of a tree for a request with sampling `s` (0: chains instead of trees).
    pub(super) fn tree_rows(&self, s: &Sampling) -> usize {
        if s.temperature <= 0.0 {
            self.tree
        } else {
            self.tree_s
        }
    }

    fn shape(&self, s: &Sampling) -> Shape {
        if s.temperature <= 0.0 {
            return Shape { kids: KIDS, sampled: None };
        }
        let sampled = Sampled { temperature: s.temperature, top_k: s.top_k, top_p: s.top_p };
        Shape { kids: self.kids_s, sampled: Some(sampled) }
    }
}

/// One DFlash2 tree cycle of each generation in `parts` ((sequence, its task, which decodes)), all in one verify pass:
/// the trees over the last proposals' lattices, whose rows share the pass by expected gain ([`share`]); per
/// generation the walk (greedy, or for a sampled request speculative sampling with recursive residual rejection over
/// each row's children, from the target's sampling distribution of each row reached; stopping where plain decoding
/// would: EOS, the budget, the loop stop), the commit of the walked paths, the acceptance models' labels, then the
/// draft's update in one pass for all (the paths' features and the next proposals, unless copied tokens fill the next
/// pass). Without a lattice for its last token a tree holds copied tokens only, without those the root alone (a decode
/// step). The tokens of a generation do not depend on the others: every row is a decode step of its own sequence.
pub(super) fn tree_pass(e: &mut Engine, d: &mut Dfl, parts: &mut [(usize, &mut Task)]) -> Result<Vec<mtp::CycleOut>> {
    let cycle = Instant::now();
    let k = parts.len();
    let mut grown = Vec::with_capacity(k);
    // (tokens left, whether the tree has nothing but its root to offer)
    let mut info = Vec::with_capacity(k);
    let mut max_rows = 0;
    for (slot, t) in parts.iter_mut() {
        let Phase::Decode { cur, dlast } = t.phase else {
            return Err(Error(format!("sequence {slot} is not decoding")));
        };
        if dlast.is_none() {
            // (no proposal was made, or a merged pass without drafts has moved on since)
            d.model.forget(*slot);
        }
        // prompt lookup: the prompt, then every token generated, from the first (`cur` of the first decode unit; the
        // later ones are pushed as they are emitted)
        if let (true, Some(min)) = (t.lookup.is_none(), crate::dflash::lookup::min_match()) {
            let mut l = Lookup::new(&t.ids, min);
            l.push(cur);
            t.lookup = Some(l);
        }
        let left = t.max_new as usize - t.end.n_gen;
        let cap = d.tree_rows(&t.s);
        max_rows = max_rows.max(cap);
        let chain = t.lookup.as_ref().map_or(Vec::new(), |l| l.chain(CHAIN_DEPTH));
        let lat = d.model.lattice(*slot).filter(|l| l.anchor == cur).cloned();
        info.push((left, lat.is_none() && chain.is_empty()));
        let lat = lat.unwrap_or(Lattice { anchor: cur, ..Default::default() });
        // no more rows than tokens may still be emitted (as a chain cycle's k <= max_emit): the rows then stay inside
        // the context the generation was admitted with (backend/task.rs), also in the last cycles before it is full
        let shape = d.shape(&t.s);
        grown.push(Grown::new(&d.model, &lat, &t.tree_acc, cap.min(left + 1), &chain, &shape)?);
    }
    let i = (k - 1).min(d.tree_cost.len() - 1);
    let rows = share(&grown.iter().collect::<Vec<_>>(), max_rows, &d.tree_cost[i]);
    let trees = grown.iter().zip(&rows).map(|(g, &n)| g.tree(n)).collect::<Result<Vec<_>>>()?;
    let mut probes: Vec<_> = parts.iter().map(|p| e.loop_probe_slot(p.0)).collect();
    let tv = Instant::now();
    let toks = {
        let x: Vec<_> = parts.iter().zip(&trees).map(|(p, t)| (p.0, &t.ids[..], &t.parents[..])).collect();
        e.forest_verify(&x)?
    };
    let mut walks = Vec::with_capacity(k);
    for (g, (slot, t)) in parts.iter_mut().enumerate() {
        let (left, tree, probe) = (info[g].0, &trees[g], &mut probes[g]);
        let mut ended = false;
        let mut stop = |out: &[u32]| {
            let x = *out.last().unwrap();
            if mtp::SpecBase::is_eos(&*e, x) || out.len() >= left {
                return true;
            }
            ended = probe.as_mut().is_some_and(|p| p.push(x));
            ended
        };
        let (path, emitted, dists) = if t.s.temperature <= 0.0 {
            let (p, o) = tree.walk(&toks[g], &mut stop);
            (p, o, None)
        } else {
            // the target's sampling distribution of each row reached (its logits after the row's path, every penalty
            // applied), as plain sampling would draw from
            let (r0, s, rng) = (e.forest_row(*slot).unwrap_or(0), &t.s, &mut t.rng);
            let dist = |r: usize| {
                let (cand, p) = super::pick::dist(&e.spec_logits(r0 + r), s);
                cand.iter().zip(p).map(|(&(_, i), x)| (e.vocab_map[i] as u32, x)).collect()
            };
            let (p, o, d) = tree.walk_sampled(dist, || rng.f64(), &mut stop);
            (p, o, Some(d))
        };
        walks.push((path, emitted, dists, ended));
    }
    e.forest_commit_rows(&walks.iter().map(|w| &w.0[..]).collect::<Vec<_>>())?;
    let verify_ms = tv.elapsed().as_secs_f64() * 1e3;
    let mut out = Vec::with_capacity(k);
    let mut asks = Vec::with_capacity(k);
    for (g, ((slot, t), (path, emitted, dists, ended))) in parts.iter_mut().zip(walks).enumerate() {
        let (tree, (left, bare)) = (&trees[g], info[g]);
        match &dists {
            None => tree.observe(&mut t.tree_acc, &path, &toks[g]),
            Some(d) => tree.observe_sampled(&mut t.tree_acc, &path, d),
        }
        t.tree_stats.add(tree, &path, emitted.len());
        let accepted = path.len() - 1;
        t.st.cycles += 1;
        t.st.drafted += tree.ids.len() - 1;
        t.st.accepted += accepted;
        if t.st.accept_hist.len() <= accepted {
            t.st.accept_hist.resize(accepted + 1, 0);
        }
        t.st.accept_hist[accepted] += 1;
        let more = !mtp::SpecBase::is_eos(e, *emitted.last().unwrap()) && emitted.len() < left && !ended;
        // the next proposal: one position past the deepest row of this tree
        if !bare {
            t.tree_depth = (tree.depth.iter().copied().max().unwrap_or(0) + 1).clamp(2, DEPTH);
        }
        // no proposal where the next pass is full of copied tokens (the draft's context still takes the path's
        // features)
        let mut propose = more;
        if let Some(l) = &mut t.lookup {
            emitted.iter().for_each(|&x| l.push(x));
            let rows = (max_rows / k).max(1).min(left - emitted.len() + 1);
            propose = more && !chain_fills(&t.tree_acc, rows, &d.tree_cost[i], &l.chain(CHAIN_DEPTH))?;
        }
        let f =
            e.forest_features(*slot).ok_or_else(|| Error("DFlash2: the pass captured no target features".into()))?;
        asks.push(Ask {
            slot: *slot,
            f: FeatRows { buf: f.buf, offset: f.offset, rows: emitted.len() },
            pos0: f.pos0,
            anchor: *emitted.last().unwrap(),
            drafts: if propose { t.tree_depth } else { 0 },
        });
        out.push((emitted, more));
    }
    let (td, p0) = (Instant::now(), d.model.prof);
    let proposed = asks.iter().filter(|a| a.drafts > 0).count();
    let Dfl { gpu, model, shared, emb, vmap, .. } = &mut *d;
    // (the sequences' states are committed behind the draft's pass, while the CPU plans the next trees)
    model.propose_all(gpu, &asks, emb, &shared.lm_head(), vmap, &|| e.forest_commit_states())?;
    let draft_ms = (proposed > 0).then(|| td.elapsed().as_secs_f64() * 1e3 / k as f64);
    let p1 = d.model.prof;
    if out.iter().any(|o| o.1) {
        d.tree_cost[i].observe(rows.iter().sum(), verify_ms, draft_ms);
    }
    let dt = cycle.elapsed().as_secs_f64();
    for (_, t) in parts.iter_mut() {
        let (cy, dp) = &mut t.dfl_prof;
        *cy += dt;
        dp.append += p1.append - p0.append;
        dp.forward += p1.forward - p0.forward;
        dp.cands += p1.cands - p0.cands;
        dp.walk += p1.walk - p0.walk;
    }
    let next = |a: &Ask| -> Result<Option<u32>> {
        Ok(if a.drafts > 0 { d.model.drafts(a.slot, 1)?.first().copied() } else { None })
    };
    out.into_iter().zip(&asks).map(|(o, a)| Ok(mtp::CycleOut { emitted: o.0, next_draft: next(a)? })).collect()
}
