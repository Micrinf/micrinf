//! How many drafts a cycle verifies. A verify row costs ~0.3-0.6 of a decode step here (its routed experts are its
//! own), so drafts that are unlikely to be accepted slow decoding down: after every cycle the controller re-estimates
//! the acceptance rate of each draft position and picks the draft count with the most expected tokens per unit of
//! time, possibly 0 (no draft: a plain step, probing a draft again every few cycles). The choice only changes speed,
//! never the output.

/// Relative cost of a verify pass of r rows (index r - 1; 1 = a decode step), measured on an M5 Air with the
/// 3.8bit model (median over real continuations: 23.8, 29.3, 38.7, 49.8, 59.0, 66.6, 76.2, 86.0 ms; step 23.9 ms;
/// 3-8 rows re-measured with the routed experts grouped by expert (kVExpAG / kVExpBG): 34.1, 39.5, 53.9, 58.6, 67.0,
/// 74.1 ms with a 24.5 ms step).
const VERIFY_COST: [f64; 8] = [1.0, 1.22, 1.39, 1.61, 2.2, 2.39, 2.73, 3.02];
/// Relative cost of one draft proposal (draft forward + candidates + selector) and of the context append alone.
const DRAFT_COST: f64 = 0.4;
const APPEND_COST: f64 = 0.05;
/// Weight of the history (per cycle) and the prior acceptance per position (as `PRIOR_N` observations).
const DECAY: f64 = 0.9;
const PRIOR: f64 = 0.75;
const PRIOR_N: f64 = 2.0;
/// Cycles without drafts before a probe with one draft.
const PROBE: usize = 8;

#[derive(Clone, Debug)]
pub struct DraftLen {
    max: usize,
    /// per draft position: decayed (tries, accepts) given that every earlier draft was accepted
    tries: Vec<f64>,
    accepts: Vec<f64>,
    /// cycles in a row without drafts
    idle: usize,
}

impl DraftLen {
    /// For blocks of at most `max` drafts.
    pub fn new(max: usize) -> DraftLen {
        let max = max.clamp(1, VERIFY_COST.len() - 1);
        DraftLen { max, tries: vec![0.0; max], accepts: vec![0.0; max], idle: 0 }
    }

    /// A cycle that verified `drafted` drafts accepted the first `accepted` of them.
    pub fn observe(&mut self, drafted: usize, accepted: usize) {
        // a cycle without drafts tells nothing: the estimates keep their weight (else the prior would take over
        // after a few such cycles and bring back drafts that were not paying off)
        if drafted == 0 {
            return;
        }
        for i in 0..self.max {
            self.tries[i] *= DECAY;
            self.accepts[i] *= DECAY;
        }
        // position i was tried when every draft before it was accepted
        for i in 0..drafted.min(self.max) {
            if i > accepted {
                break;
            }
            self.tries[i] += 1.0;
            if i < accepted {
                self.accepts[i] += 1.0;
            }
        }
    }

    fn p(&self, i: usize) -> f64 {
        (self.accepts[i] + PRIOR * PRIOR_N) / (self.tries[i] + PRIOR_N)
    }

    /// Expected tokens per unit of time with k drafts.
    fn rate(&self, k: usize) -> f64 {
        let (mut e, mut run) = (1.0, 1.0);
        for i in 0..k {
            run *= self.p(i);
            e += run;
        }
        e / (VERIFY_COST[k] + if k > 0 { DRAFT_COST } else { APPEND_COST })
    }

    /// The draft count of the next cycle (0..=max).
    pub fn choose(&mut self) -> usize {
        let best = (0..=self.max).max_by(|&a, &b| self.rate(a).total_cmp(&self.rate(b))).unwrap_or(0);
        if best > 0 {
            self.idle = 0;
            return best;
        }
        self.idle += 1;
        if self.idle >= PROBE {
            self.idle = 0;
            return 1;
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follows_acceptance() {
        let mut c = DraftLen::new(7);
        for _ in 0..40 {
            let k = c.choose();
            c.observe(k, k);
        }
        let k = c.choose();
        // (3 drafts: a 4-row pass costs 1.61 steps, the 5th row alone 0.59 more)
        assert!(k >= 3, "all drafts accepted: long blocks ({k})");
        for _ in 0..40 {
            let k = c.choose();
            c.observe(k, 0);
        }
        // nothing accepted: no drafts, but one probe with a single draft every PROBE cycles
        let ks: Vec<usize> = (0..PROBE).map(|_| c.choose()).collect();
        assert_eq!(ks.iter().filter(|&&k| k == 1).count(), 1, "{ks:?}");
        assert!(ks.iter().all(|&k| k <= 1), "{ks:?}");
    }
}
