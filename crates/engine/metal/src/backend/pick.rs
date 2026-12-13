//! Token choice: sampling distributions, speculative sampling of MTP drafts and the RNG.

use super::*;

/// Token choice of a speculative cycle: greedy (accept a draft iff it is the base's greedy token: output identical
/// to plain greedy decoding) or speculative sampling with deterministic drafts (accept draft d with probability p(d)
/// under the target distribution p of the row; on rejection sample from p with d removed, renormalised; the bonus
/// row samples from p): every emitted token is distributed exactly as plain sampling from p. With a presence penalty
/// the verify row m's logits (and greedy token) already include it, for the tokens emitted before the cycle plus the
/// drafts of rows 1..=m (engine/penalty.rs): p is the penalized distribution plain decoding would use.
pub(super) struct Pick<'a> {
    pub(super) s: &'a Sampling,
    pub(super) rng: &'a mut Rng,
    pub(super) rev: &'a [i32],
    pub(super) greedy: bool,
    /// the loop stop ahead of the engine (DFlash2 cycles: they emit exactly plain decoding's tokens; None for MTP
    /// cycles, which end after the cycle's tokens)
    pub(super) probe: Option<LoopProbe>,
}

/// One row of speculative sampling over the distribution (cand, p) (from [`dist`]): with a draft index `d`, accept
/// it with probability p(d) (`None`), otherwise return a sample from p with d removed (renormalised); without a
/// draft, a sample from p. Emitted tokens are distributed exactly as p.
pub(super) fn spec_pick(cand: &[(f32, usize)], p: &[f64], draft: Option<usize>, rng: &mut Rng) -> Option<usize> {
    let pd = draft.and_then(|x| cand.iter().position(|c| c.1 == x)).map(|j| p[j]).unwrap_or(0.0);
    if draft.is_some() && rng.f64() < pd {
        return None;
    }
    let mut u = rng.f64() * (1.0 - pd);
    let mut last = None;
    for (j, &x) in p.iter().enumerate() {
        // probability 0 (banned / masked: -inf logits) is never picked, not even by the rounding fallback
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

/// What [`Pick`] reads from the base: the vocabulary-A logits (presence penalty included) of the first token after
/// a prefill and of each verify row, and the token id of a vocabulary-A index.
pub(super) trait RowLogits {
    fn first_logits(&self) -> Vec<f32>;
    fn row_logits(&self, row: usize) -> Vec<f32>;
    fn token(&self, index: usize) -> u32;
}

impl RowLogits for Engine {
    fn first_logits(&self) -> Vec<f32> {
        let row = self.spec_bus().map(|b| b.rows.saturating_sub(1)).unwrap_or(0);
        self.spec_logits(row)
    }
    fn row_logits(&self, row: usize) -> Vec<f32> {
        self.spec_logits(row)
    }
    fn token(&self, index: usize) -> u32 {
        self.vocab_map[index] as u32
    }
}

impl<B: RowLogits> Policy<B> for Pick<'_> {
    fn first(&mut self, base: &B, greedy: u32) -> u32 {
        if self.greedy {
            return greedy;
        }
        let (cand, p) = dist(&base.first_logits(), self.s);
        base.token(spec_pick(&cand, &p, None, self.rng).unwrap())
    }
    fn row(&mut self, base: &B, row: usize, greedy: u32, draft: Option<u32>) -> Option<u32> {
        if self.greedy {
            return if draft == Some(greedy) { None } else { Some(greedy) };
        }
        let (cand, p) = dist(&base.row_logits(row), self.s);
        self.row_dist(&cand, &p, draft, |i| base.token(i))
    }
    fn ends(&mut self, _base: &B, emitted: &[u32]) -> bool {
        match (self.probe.as_mut(), emitted.last()) {
            (Some(p), Some(&t)) => p.push(t),
            _ => false,
        }
    }
}

impl Pick<'_> {
    /// [`Policy::row`] (sampling) over the row's distribution from [`dist`], computed beforehand.
    pub(super) fn row_dist(
        &mut self,
        cand: &[(f32, usize)],
        p: &[f64],
        draft: Option<u32>,
        token: impl Fn(usize) -> u32,
    ) -> Option<u32> {
        // a draft outside vocabulary A has probability 0: always rejected (then sampled from p)
        let di = draft.map(|d| self.rev.get(d as usize).copied().unwrap_or(-1));
        match di {
            Some(x) if x < 0 => Some(token(spec_pick(cand, p, None, self.rng).unwrap())),
            _ => spec_pick(cand, p, di.map(|x| x as usize), self.rng).map(token),
        }
    }
}

/// The sampling distribution over vocabulary-A logits (temperature, top-k, top-p): candidates (scaled logit, index)
/// in descending order when truncated, and their probabilities (sum 1).
pub(super) fn dist(logits: &[f32], s: &Sampling) -> (Vec<(f32, usize)>, Vec<f64>) {
    let t = s.temperature.max(1e-6);
    let mut cand: Vec<(f32, usize)> = logits.iter().enumerate().map(|(i, &l)| (l / t, i)).collect();
    let k = if s.top_k > 0 { (s.top_k as usize).min(cand.len()) } else { cand.len() };
    if k < cand.len() || s.top_p < 1.0 {
        let kk = if s.top_p < 1.0 { cand.len().min(k.max(1)) } else { k };
        cand.select_nth_unstable_by(kk - 1, |a, b| b.0.total_cmp(&a.0));
        cand.truncate(kk);
        cand.sort_by(|a, b| b.0.total_cmp(&a.0));
    }
    let m = cand.iter().map(|c| c.0).fold(f32::NEG_INFINITY, f32::max);
    let mut p: Vec<f64> = cand.iter().map(|c| ((c.0 - m) as f64).exp()).collect();
    let z: f64 = p.iter().sum();
    p.iter_mut().for_each(|x| *x /= z);
    if s.top_p < 1.0 {
        // keep the smallest prefix whose mass reaches top_p (always the first)
        let mut acc = 0.0;
        let mut n = 0;
        for &x in &p {
            if n > 0 && acc >= s.top_p as f64 {
                break;
            }
            acc += x;
            n += 1;
        }
        p.truncate(n);
        cand.truncate(n);
        let z: f64 = p.iter().sum();
        p.iter_mut().for_each(|x| *x /= z);
    }
    (cand, p)
}

/// temperature / top-k / top-p sampling over vocabulary-A logits; returns the logit index.
pub(super) fn sample(logits: &[f32], s: &Sampling, rng: &mut Rng) -> usize {
    let (cand, p) = dist(logits, s);
    let mut u = rng.f64();
    for (j, &x) in p.iter().enumerate() {
        if u < x {
            return cand[j].1;
        }
        u -= x;
    }
    // rounding: the last candidate of probability > 0 (banned / masked ones have 0)
    cand[p.iter().rposition(|&x| x > 0.0).unwrap_or(0)].1
}

/// splitmix64
pub(super) struct Rng(u64);
impl Rng {
    pub(super) fn new(seed: u64) -> Self {
        Rng(seed)
    }
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub(super) fn f64(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}
