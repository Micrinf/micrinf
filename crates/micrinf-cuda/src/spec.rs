// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Speculative decoding with the MTP head (micrinf-engine's mtp/cycle.rs on the CUDA engine):
//!
//! ```text
//! drafts  d1 = the last MTP step's draft, d2..dk chained MTP steps (their cache rows dropped again)
//! verify  base over [cur, d1..dk] in one pass (rows penalize the drafts before them)
//! accept  per row: the policy accepts the draft or emits its own token and ends the cycle
//! commit  base keeps the consumed prefix
//! update  MTP rows of the kept positions (verify bus rows + the emitted tokens) -> the next d1
//! ```
//! Greedy policy: a draft is accepted iff it equals the base's greedy token, so the output is exactly plain greedy
//! decoding. Sampling: [`spec_pick`] (accept the draft with its target probability, else sample the residual), which
//! keeps the plain sampling distribution.
use crate::engine::mtp::Src;
use crate::engine::{Engine, Step};
use crate::util::{Error, Result};

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// accepted drafts per cycle (index = count)
    pub hist: Vec<usize>,
    /// time in chained drafts, verify passes, MTP updates (s)
    pub draft_s: f64,
    pub verify_s: f64,
    pub update_s: f64,
}

impl SpecStats {
    /// mean tokens emitted per verify pass
    pub fn tokens_per_cycle(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            1.0 + self.accepted as f64 / self.cycles as f64
        }
    }
}

/// Per verify row `row`: `greedy` = the base's greedy token after it, `draft` = the draft the next row consumed (None
/// for the last row). None accepts the draft; Some(t) emits t and ends the cycle.
pub type RowPolicy<'a> = dyn FnMut(&Engine, usize, Step, Option<u32>) -> Result<Option<u32>> + 'a;

/// Greedy policy.
pub fn greedy(_: &Engine, _: usize, st: Step, draft: Option<u32>) -> Result<Option<u32>> {
    Ok(if draft == Some(st.token) { None } else { Some(st.token) })
}

/// One cycle after `cur` (the last emitted token, not yet consumed by the base) with first draft `d1`: returns the
/// emitted tokens (>= 1; each also added to the presence penalty), the next first draft, and whether the loop stop
/// (engine/repeat.rs) found a loop after one of the emitted tokens.
#[allow(clippy::too_many_arguments)]
pub fn cycle(
    e: &mut Engine,
    cur: u32,
    d1: u32,
    k: usize,
    max_emit: usize,
    eos: &[u32],
    policy: &mut RowPolicy,
    st: &mut SpecStats,
) -> Result<(Vec<u32>, u32, bool)> {
    if k == 0 || max_emit == 0 || k > e.kmax {
        return Err(Error(format!("cycle: k {k} (engine max {}), max_emit {max_emit}", e.kmax)));
    }
    let k = k.min(max_emit);
    let t0 = std::time::Instant::now();
    let mut d = vec![d1];
    if k > 1 {
        let off0 = e.mtp_offset();
        for _ in 1..k {
            let nd = e.mtp_chain(*d.last().unwrap())?.token;
            d.push(nd);
        }
        e.mtp_rewind(off0);
    }
    let t1 = std::time::Instant::now();
    let mut v = Vec::with_capacity(k + 1);
    v.push(cur);
    v.extend_from_slice(&d);
    let rows = e.verify(&v)?;
    let t2 = std::time::Instant::now();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0;
    for (i, &row) in rows.iter().enumerate() {
        let draft = d.get(i).copied();
        let (tok, stop) = match policy(e, i, row, draft)? {
            None => {
                accepted += 1;
                (draft.ok_or_else(|| Error("policy accepted a draft past the last row".into()))?, false)
            }
            Some(x) => (x, true),
        };
        emitted.push(tok);
        if stop || eos.contains(&tok) || emitted.len() >= max_emit {
            break;
        }
    }
    let keep = emitted.len();
    e.commit(keep)?;
    let mut looped = false;
    for &t in &emitted {
        e.penalty_add(t);
        looped = looped || (e.repeat_on() && crate::backend::loop_found(e));
    }
    // MTP rows of the consumed positions: verify bus row i + the token that followed it (always, so the MTP cache
    // covers every base position also when the generation ends here)
    let t3 = std::time::Instant::now();
    let nd = e.mtp_step(&emitted, Src::Base)?.token;
    st.cycles += 1;
    st.drafted += d.len();
    st.accepted += accepted;
    if st.hist.len() <= k {
        st.hist.resize(k + 1, 0);
    }
    st.hist[accepted] += 1;
    st.draft_s += (t1 - t0).as_secs_f64();
    st.verify_s += (t2 - t1).as_secs_f64();
    st.update_s += t3.elapsed().as_secs_f64();
    Ok((emitted, nd, looped))
}

/// Speculative-sampling decision for one row: `cand` / `p` the target distribution (vocabulary-A indices), `draft`
/// the draft's vocabulary-A index. None accepts the draft (probability p(draft)); otherwise a token sampled from the
/// residual (p without the draft, renormalized).
pub fn spec_pick(cand: &[(f32, usize)], p: &[f64], draft: Option<usize>, u1: f64, u2: f64) -> Option<usize> {
    let pd = draft.and_then(|x| cand.iter().position(|c| c.1 == x)).map(|j| p[j]).unwrap_or(0.0);
    if draft.is_some() && u1 < pd {
        return None;
    }
    let mut u = u2 * (1.0 - pd);
    let mut last = None;
    for (j, &x) in p.iter().enumerate() {
        // probability 0 (banned: -inf logits) is never picked, not even by the rounding fallback
        if Some(cand[j].1) == draft || x == 0.0 {
            continue;
        }
        last = Some(cand[j].1);
        if u < x {
            return last;
        }
        u -= x;
    }
    last.or(Some(cand[0].1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spec_pick_keeps_the_distribution() {
        let cand = vec![(0.0f32, 3usize), (0.0, 1), (0.0, 7), (0.0, 2)];
        let p = [0.5f64, 0.25, 0.15, 0.10];
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        for draft in [3usize, 7, 5] {
            let n = 400_000;
            let mut hist = std::collections::HashMap::new();
            for _ in 0..n {
                let (a, b) = (rnd(), rnd());
                let t = spec_pick(&cand, &p, Some(draft), a, b).unwrap_or(draft);
                *hist.entry(t).or_insert(0usize) += 1;
            }
            for (j, c) in cand.iter().enumerate() {
                let emp = *hist.get(&c.1).unwrap_or(&0) as f64 / n as f64;
                assert!((emp - p[j]).abs() < 4e-3, "draft {draft} token {}: {emp} vs {}", c.1, p[j]);
            }
        }
    }
}
