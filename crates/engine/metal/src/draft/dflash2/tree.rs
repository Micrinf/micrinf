//! Tree drafts: instead of the selector's one path through a proposal's lattice (top candidates per position), a
//! tree of up to 16 nodes (`TREE_MAX_ROWS`) that branches where the draft is unsure, verified in one pass
//! (run/tree.rs).
use std::cmp::Ordering;
use std::collections::BinaryHeap;

use super::{DraftModel, Lattice, RANK};
use crate::device::gpu::{Error, Result};

/// Candidate children per node.
pub const KIDS: usize = 4;
/// Draft positions of a block (depth of a tree).
pub const DEPTH: usize = super::MAX_BLOCK - 1;
/// q bins of the acceptance model.
const QB: usize = 10;
/// Prior weight (labels) and per-cycle decay of the acceptance model.
const PRIOR_W: f64 = 4.0;
const DECAY: f64 = 0.995;
/// Prior: logit p = PRIOR_SLOPE logit(q) + PRIOR_B[depth - 1], fitted (maximum likelihood) on our own tree-cycle labels
/// of the 3.8-bit trellis model (15664 labels of 9 prompts, en / ko / code / prose; held-out log-loss on 6 other
/// prompts 0.213, a per-bin table 0.235).
const PRIOR_SLOPE: f64 = 0.633;
const PRIOR_B: [f64; DEPTH] = [-0.702, -0.805, -0.683, -0.591, -0.695, -0.568, -0.304];

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

/// Builder (best first): a node's candidate children are the next position's top candidates scored by the selector
/// after the node's token (`unary + pair`, [`DraftModel::edge_scores`]); `q` = their softmax, the best [`KIDS`].
/// A child's chance to be the target's token given its parent was is estimated online ([`AcceptModel`], by depth
/// and q); siblings' estimates are capped so that they sum to at most 1 and never exceed an earlier sibling's, and a
/// node's score is its path's product, so scores never grow along a path and the nodes taken best first always form
/// a tree. The row count is the one with the most expected tokens per unit of time ([`TreeCost`]: measured verify
/// cost by rows). Rows are numbered in preorder with the better child first: the best path is rows 0..d (the
/// selector's walk), whose commit moves nothing.
///
/// Acceptance (greedy, exact): from the root follow the child whose token is the target's greedy token after the
/// current row; the emitted tokens are those tokens plus the target's token after the last row reached (the bonus).
/// Every candidate child of a node on that walk is a label for the model (accepted iff it is the target's token).
///
/// Sampled trees (requests with temperature > 0): the same builder over the candidates' q after the request's
/// temperature / top-k / top-p ([`Sampled`]), so a child's estimate is the chance that the target's sampled token is
/// that child; the walk ([`TreeDraft::walk_sampled`]) is multi-draft speculative sampling over the deterministic
/// children (recursive residual rejection): every emitted token is distributed exactly as plain sampling. Labels are
/// soft: every candidate child of a walked row with its target probability.
///
/// The request's sampling transform, applied to a node's candidate scores when a sampled tree is built (the target
/// samples with the same temperature / top-k / top-p).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampled {
    pub temperature: f32,
    /// 0: off
    pub top_k: u32,
    /// 1: off
    pub top_p: f32,
}

/// How a tree is built: candidate children per node and, for a sampled request, its sampling transform.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shape {
    pub kids: usize,
    pub sampled: Option<Sampled>,
}

impl Default for Shape {
    fn default() -> Self {
        Shape { kids: KIDS, sampled: None }
    }
}

/// Per (depth, q bin): decayed (tries, accepts) of a child given that its parent was the target's.
#[derive(Clone, Debug)]
pub struct AcceptModel {
    tries: [[f64; QB]; DEPTH],
    accepts: [[f64; QB]; DEPTH],
    /// prompt-lookup chain children (propose.rs), at any depth: decayed (tries, accepts)
    chain: (f64, f64),
}

impl Default for AcceptModel {
    fn default() -> Self {
        AcceptModel { tries: [[0.0; QB]; DEPTH], accepts: [[0.0; QB]; DEPTH], chain: (0.0, 0.0) }
    }
}

/// Deepest prompt-lookup chain row (the tree passes' depth limit), the chain's prior chance per token and what a label
/// keeps of its weight with each later one: the last hundred tokens count.
pub const CHAIN_DEPTH: usize = 15;
const CHAIN_PRIOR: f64 = 0.9;
const CHAIN_DECAY: f64 = 0.99;

fn bin(q: f32) -> usize {
    ((q.clamp(0.0, 1.0) * QB as f32) as usize).min(QB - 1)
}

impl AcceptModel {
    /// Estimated chance that a child at `depth` (1..) with softmax confidence `q` is the target's token.
    pub fn p(&self, depth: usize, q: f32) -> f64 {
        let d = depth.clamp(1, DEPTH) - 1;
        let prior = 1.0 / (1.0 + (-(PRIOR_SLOPE * logit(q as f64) + PRIOR_B[d])).exp());
        let b = bin(q);
        (self.accepts[d][b] + PRIOR_W * prior) / (self.tries[d][b] + PRIOR_W)
    }

    /// Estimated chance that a prompt-lookup chain child is the target's token, given that its parent was: one for all
    /// depths, because a copy that held for a few tokens mostly goes on, and rows that are never tried teach nothing.
    pub fn p_chain(&self) -> f64 {
        let (t, a) = self.chain;
        (a + PRIOR_W * CHAIN_PRIOR) / (t + PRIOR_W)
    }

    /// One label of a chain child: the chance `x` that it is the target's token (0 or 1 in a greedy walk).
    pub fn observe_chain(&mut self, x: f64) {
        let (t, a) = self.chain;
        self.chain = (t * CHAIN_DECAY + 1.0, a * CHAIN_DECAY + x.clamp(0.0, 1.0));
    }

    /// One soft label (sampled trees): the child's chance `x` to be emitted (its target probability).
    pub fn observe_p(&mut self, depth: usize, q: f32, x: f64) {
        let d = depth.clamp(1, DEPTH) - 1;
        let b = bin(q);
        self.tries[d][b] += 1.0;
        self.accepts[d][b] += x.clamp(0.0, 1.0);
    }

    /// One label.
    pub fn observe(&mut self, depth: usize, q: f32, accepted: bool) {
        let d = depth.clamp(1, DEPTH) - 1;
        let b = bin(q);
        self.tries[d][b] += 1.0;
        if accepted {
            self.accepts[d][b] += 1.0;
        }
    }

    /// Ages the labels (once per cycle).
    pub fn decay(&mut self) {
        for d in 0..DEPTH {
            for b in 0..QB {
                self.tries[d][b] *= DECAY;
                self.accepts[d][b] *= DECAY;
            }
        }
    }
}

/// Relative cost of a cycle: verify passes of r rows (`verify[r - 1]`, commit included) plus the draft's proposal.
/// Starts from the measured tables (decode steps) and, with [`TreeCost::observe`], becomes the store's own measured
/// cost in ms: per row count a running mean of the cycles' verify time, the rows not seen yet from the table scaled by
/// the observed ms per table step, made non-decreasing in rows; the draft's running mean time.
#[derive(Clone, Debug)]
pub struct TreeCost {
    pub verify: Vec<f64>,
    pub draft: f64,
    prior: Vec<f64>,
    draft_prior: f64,
    /// per rows: (running mean ms, weight)
    obs: Vec<(f64, f64)>,
    /// running mean of ms per table step, of the draft's ms
    unit: Option<f64>,
    draft_ms: Option<f64>,
    online: bool,
}

/// Weight of a cycle in the running means; samples at which a row count's own mean replaces the scaled table.
const COST_ALPHA: f64 = 0.1;
const COST_FULL: f64 = 8.0;

/// Tree verify cost of the default arithmetic (verify pass + commit, in decode steps of 25 ms; rows 1..=16) on an M5
/// Air with the 3.8-bit model, from real answers with a forced row count: passes of 24.7 / 30.5 / 32.9 / 39.2 / 44.9 /
/// 74.2 ms at 1 / 3 / 4 / 6 / 8 / 16 rows, linear in between; the online costs of [`TreeCost::observe`] take over from
/// it.
pub const TREE_COST: [f64; 16] =
    [1.02, 1.15, 1.26, 1.36, 1.48, 1.61, 1.72, 1.84, 1.98, 2.13, 2.28, 2.42, 2.57, 2.72, 2.86, 3.01];

/// Exact tree verify cost with A1 (`MICRINF_C8_FA=2`, see [`TreeCost::new`]; verify pass + commit, in decode steps) on
/// an M5 Air with the 3.8-bit trellis model (trellis experts in the half2 order, dense tensors in the A1 canonical
/// order): tree passes of a greedy chain of up to 8 rows plus siblings, interleaved with decode steps (step 27-28 ms):
/// (rows, steps) at measured row counts, linear in between ([`TreeCost::new`]). Up to 16 rows the mean of five runs
/// with the half2 experts (7, 10, 14 rows: the canonical-order table moved by its neighbours' difference); 20+ rows the
/// canonical-order table (the experts' order moves those by less than the run-to-run noise). Passes 29.3 / 38.3 / 47.6
/// / 70.5 / 93.5 / 119.3 / 216.1 ms at 1 / 4 / 8 / 16 / 20 / 32 / 64 rows; rows 17+ pay a second 16-row tile of every
/// dense kernel.
pub const TREE_COST_A1: [(usize, f64); 20] = [
    (1, 1.07),
    (2, 1.22),
    (3, 1.36),
    (4, 1.42),
    (5, 1.54),
    (6, 1.62),
    (7, 1.68),
    (8, 1.74),
    (10, 1.98),
    (12, 2.18),
    (14, 2.37),
    (16, 2.59),
    (20, 3.37),
    (24, 3.70),
    (28, 3.98),
    (32, 4.30),
    (40, 5.39),
    (48, 5.96),
    (56, 7.08),
    (64, 7.79),
];

impl TreeCost {
    /// The measured costs of the tree passes of the engine's arithmetic: [`TREE_COST`] by default, [`TREE_COST_A1`]
    /// when the trellis dense tensors take the A1 order (`MICRINF_C8_FA=2`, whose multi-row passes are cheaper from ~6
    /// rows). `MICRINF_TREE_COST=pre` / `a1` picks a table explicitly.
    pub fn new() -> TreeCost {
        let a1 = match std::env::var("MICRINF_TREE_COST").as_deref() {
            Ok("a1") => true,
            Ok("pre") => false,
            // (the A1 order's multi-row passes are cheaper on the matrix units only)
            _ => crate::run::c8_fa() == 2 && crate::device::choose::units(),
        };
        if !a1 {
            return TreeCost::fixed(TREE_COST.to_vec(), 0.25);
        }
        let k: &[(usize, f64)] = &TREE_COST_A1;
        let verify = (1..=k[k.len() - 1].0)
            .map(|r| {
                let j = k.iter().position(|&(n, _)| n >= r).unwrap();
                let (n1, c1) = k[j];
                if n1 == r || j == 0 {
                    return c1;
                }
                let (n0, c0) = k[j - 1];
                c0 + (c1 - c0) * (r - n0) as f64 / (n1 - n0) as f64
            })
            .collect();
        TreeCost::fixed(verify, 0.4)
    }

    /// Costs `verify` (by rows) and `draft`, updated online by [`TreeCost::observe`].
    pub fn fixed(verify: Vec<f64>, draft: f64) -> TreeCost {
        TreeCost {
            prior: verify.clone(),
            obs: vec![(0.0, 0.0); verify.len()],
            verify,
            draft,
            draft_prior: draft,
            unit: None,
            draft_ms: None,
            online: true,
        }
    }

    /// One cycle's measured times: a verify (+ commit) pass of `rows` rows took `verify_ms`, the draft's proposal
    /// `draft_ms` (None: skipped). Updates the costs (no-op with `MICRINF_TREE_ONLINE=0`).
    pub fn observe(&mut self, rows: usize, verify_ms: f64, draft_ms: Option<f64>) {
        if !self.online || rows == 0 || rows > self.prior.len() || verify_ms.is_nan() || verify_ms <= 0.0 {
            return;
        }
        let ewma = |m: Option<f64>, x: f64| Some(m.map_or(x, |m| m + COST_ALPHA * (x - m)));
        self.unit = ewma(self.unit, verify_ms / self.prior[rows - 1]);
        if let Some(x) = draft_ms {
            self.draft_ms = ewma(self.draft_ms, x.max(0.0));
        }
        let o = &mut self.obs[rows - 1];
        o.0 = if o.1 == 0.0 { verify_ms } else { o.0 + COST_ALPHA * (verify_ms - o.0) };
        o.1 += 1.0;
        let unit = self.unit.unwrap();
        let mut run = 0.0f64;
        for (r, v) in self.verify.iter_mut().enumerate() {
            let (m, w) = self.obs[r];
            let w = (w / COST_FULL).min(1.0);
            run = run.max(w * m + (1.0 - w) * self.prior[r] * unit);
            *v = run;
        }
        // (before the first proposal: the table's, in the same unit)
        self.draft = self.draft_ms.unwrap_or(self.draft_prior * unit);
    }
}

impl Default for TreeCost {
    fn default() -> Self {
        TreeCost::new()
    }
}

impl TreeCost {
    /// The default costs with the overrides `MICRINF_TREE_DRAFT` (proposal cost in decode steps) and
    /// `MICRINF_TREE_SCALE` (multiplies the cost of the rows beyond the first) for tuning.
    pub fn from_env() -> TreeCost {
        let mut c = TreeCost::new();
        let num =
            |k: &str| std::env::var(k).ok().and_then(|v| v.parse::<f64>().ok()).filter(|x| x.is_finite() && *x >= 0.0);
        if let Some(d) = num("MICRINF_TREE_DRAFT") {
            (c.draft, c.draft_prior) = (d, d);
        }
        c.online = std::env::var("MICRINF_TREE_ONLINE").map_or(true, |v| v != "0");
        if let Some(s) = num("MICRINF_TREE_SCALE") {
            let base = c.verify[0];
            for v in &mut c.verify {
                *v = base + (*v - base) * s;
            }
            c.prior = c.verify.clone();
        }
        c
    }
}

/// Tree cycles of a generation (sums).
#[derive(Clone, Debug, Default)]
pub struct TreeStats {
    pub cycles: usize,
    pub rows: usize,
    /// deepest row
    pub depth: usize,
    /// expected tokens (1 + the rows' estimates) and emitted tokens
    pub expected: f64,
    pub emitted: usize,
    /// walks that left rows 0..d (the selector's own path)
    pub off: usize,
    /// walks whose first step took a child (any / row 1 = the selector's own first draft) and trees with a child
    pub first: usize,
    pub first_top: usize,
    pub with_kids: usize,
}

impl TreeStats {
    pub fn add(&mut self, t: &TreeDraft, path: &[usize], emitted: usize) {
        self.cycles += 1;
        self.rows += t.ids.len();
        self.depth += t.depth.iter().copied().max().unwrap_or(0);
        self.expected += t.est.iter().sum::<f64>();
        self.emitted += emitted;
        self.off += path.iter().enumerate().any(|(d, &r)| r != d) as usize;
        if t.ids.len() > 1 {
            self.with_kids += 1;
            self.first += (path.len() > 1) as usize;
            self.first_top += (path.len() > 1 && path[1] == 1) as usize;
        }
    }
}

/// A tree of draft rows for [`crate::run::Engine::spec_verify_tree`].
#[derive(Clone, Debug, Default)]
pub struct TreeDraft {
    /// row tokens (row 0: the anchor) and parents (-1 for row 0)
    pub ids: Vec<u32>,
    pub parents: Vec<i32>,
    pub depth: Vec<usize>,
    /// estimated chance that the row is reached (its path's product)
    pub est: Vec<f64>,
    /// per row: its candidate children (token, q), best first (labels after the walk)
    pub kids: Vec<Vec<(u32, f32)>>,
    /// per row: its prompt-lookup chain child's token, if it has one (labels after the walk)
    pub chain: Vec<Option<u32>>,
}

impl TreeDraft {
    /// Children of `row`.
    pub fn children(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        (0..self.ids.len()).filter(move |&c| self.parents[c] == row as i32)
    }

    /// Greedy walk over the verify pass's greedy tokens `toks` (one per row): the path of rows from the root and
    /// the emitted tokens (each row's target token; the walk goes on through the child holding it). `stop(emitted)`
    /// ends the walk after a token (EOS, budget, loop stop).
    pub fn walk(&self, toks: &[u32], mut stop: impl FnMut(&[u32]) -> bool) -> (Vec<usize>, Vec<u32>) {
        let (mut path, mut out) = (vec![0usize], Vec::new());
        let mut row = 0;
        loop {
            let t = toks[row];
            out.push(t);
            if stop(&out) {
                break;
            }
            match self.children(row).find(|&c| self.ids[c] == t) {
                Some(c) => {
                    path.push(c);
                    row = c;
                }
                None => break,
            }
        }
        (path, out)
    }

    /// Labels of a walk: every candidate child of a row on `path` against the target token after that row.
    pub fn observe(&self, acc: &mut AcceptModel, path: &[usize], toks: &[u32]) {
        acc.decay();
        for &r in path {
            for &(tok, q) in &self.kids[r] {
                acc.observe(self.depth[r] + 1, q, tok == toks[r]);
            }
            if let Some(c) = self.chain.get(r).copied().flatten() {
                acc.observe_chain((c == toks[r]) as u8 as f64);
            }
        }
    }

    /// Sampled walk: speculative sampling over the tree's deterministic drafts with recursive residual rejection
    /// (multi-draft speculative sampling). At row r with the target's sampling distribution `dist(r)` ((token,
    /// probability) pairs, each token once) the row's children c1, c2, ... (row order) are tried in turn: c_i is
    /// accepted with probability p(c_i) / (1 - p(c_1) - ... - p(c_(i-1))) and the walk goes on at its row; when every
    /// child is rejected the token is drawn from p without the children (renormalised) and the walk ends; at a row
    /// without children the token is drawn from p (the bonus). Every emitted token is distributed exactly as p after
    /// its path (child c_i is emitted with probability p(c_i), any other token t with p(t)): the output is
    /// distributed as plain sampling. `u()` is a uniform [0, 1) source; `stop(emitted)` as in [`TreeDraft::walk`].
    /// Returns the path, the emitted tokens and the distributions of the path's rows (labels).
    #[allow(clippy::type_complexity)]
    pub fn walk_sampled(
        &self,
        mut dist: impl FnMut(usize) -> Vec<(u32, f64)>,
        mut u: impl FnMut() -> f64,
        mut stop: impl FnMut(&[u32]) -> bool,
    ) -> (Vec<usize>, Vec<u32>, Vec<Vec<(u32, f64)>>) {
        let (mut path, mut out, mut dists) = (vec![0usize], Vec::new(), Vec::new());
        let mut row = 0;
        loop {
            let p = dist(row);
            let kids: Vec<usize> = self.children(row).collect();
            // the children's target probabilities (one pass over p)
            let mut pk = vec![0.0f64; kids.len()];
            for &(t, x) in &p {
                if let Some(j) = kids.iter().position(|&c| self.ids[c] == t) {
                    pk[j] = x;
                }
            }
            let mut rem = 1.0f64;
            let mut next = None;
            let mut last_tried = None;
            for (j, &c) in kids.iter().enumerate() {
                let pc = pk[j];
                if pc <= 0.0 {
                    continue;
                }
                last_tried = Some(c);
                if u() * rem < pc {
                    next = Some(c);
                    break;
                }
                rem -= pc;
            }
            let tok = match next {
                Some(c) => self.ids[c],
                None => {
                    // a token from p without the children (rem: its mass)
                    let excluded = |t: u32| kids.iter().any(|&c| self.ids[c] == t);
                    let mut x = u() * rem;
                    let mut pick = None;
                    for &(t, q) in &p {
                        if q <= 0.0 || excluded(t) {
                            continue;
                        }
                        pick = Some(t);
                        if x < q {
                            break;
                        }
                        x -= q;
                    }
                    match (pick, last_tried) {
                        (Some(t), _) => t,
                        // rounding: the children held all of p and each was rejected: the last one tried
                        (None, Some(c)) => {
                            next = Some(c);
                            self.ids[c]
                        }
                        (None, None) => p.first().map_or(self.ids[row], |x| x.0),
                    }
                }
            };
            dists.push(p);
            out.push(tok);
            if stop(&out) {
                break;
            }
            match next {
                Some(c) => {
                    path.push(c);
                    row = c;
                }
                None => break,
            }
        }
        (path, out, dists)
    }

    /// Soft labels of a sampled walk: every candidate child of a row on `path` with its target probability after
    /// that row (`dists`, from [`TreeDraft::walk_sampled`]).
    pub fn observe_sampled(&self, acc: &mut AcceptModel, path: &[usize], dists: &[Vec<(u32, f64)>]) {
        acc.decay();
        for (&r, p) in path.iter().zip(dists) {
            let pr = |t: u32| p.iter().find(|x| x.0 == t).map_or(0.0, |x| x.1);
            for &(tok, q) in &self.kids[r] {
                acc.observe_p(self.depth[r] + 1, q, pr(tok));
            }
            if let Some(c) = self.chain.get(r).copied().flatten() {
                acc.observe_chain(pr(c));
            }
        }
    }
}

#[derive(PartialEq)]
struct Entry {
    score: f64,
    seq: usize,
    parent: usize,
    tok: u32,
    /// the chain index of this child's own chain child (it continues the prompt-lookup chain)
    chain: Option<usize>,
}
impl Eq for Entry {}
impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        // best score first; ties: pushed first
        self.score.total_cmp(&o.score).then(o.seq.cmp(&self.seq))
    }
}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Candidate children of a node from the selector scores `s` of the next position's candidates `tokens` (in
/// candidate order): their q (softmax) and capped estimates at `depth` + 1, best first.
pub fn kids_of(acc: &AcceptModel, tokens: &[u32], s: &[f32], depth: usize) -> Vec<(u32, f32, f64)> {
    kids_shaped(acc, tokens, s, depth, &Shape::default())
}

/// The candidates' q over `order` (best first): the softmax of the scores, or for a sampled request the
/// distribution the request's sampling transform makes of them (scores / temperature, the best top-k, the smallest
/// prefix whose mass reaches top-p, renormalised; the others 0), as the target samples.
fn q_of(s: &[f32], order: &[usize], sampled: Option<&Sampled>) -> Vec<f64> {
    let t = sampled.map_or(1.0, |x| x.temperature.max(1e-6)) as f64;
    let mut keep = order.len();
    if let Some(x) = sampled.filter(|x| x.top_k > 0) {
        keep = keep.min(x.top_k as usize);
    }
    let m = s.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut q = vec![0.0f64; s.len()];
    for &i in &order[..keep] {
        q[i] = ((s[i] - m) as f64 / t).exp();
    }
    // (sum in candidate order: greedy q as the plain softmax, bit for bit)
    let z: f64 = q.iter().sum();
    for &i in &order[..keep] {
        q[i] /= z;
    }
    if let Some(top_p) = sampled.map(|x| x.top_p as f64).filter(|&p| p < 1.0) {
        let (mut acc, mut n) = (0.0, 0);
        for &i in &order[..keep] {
            if n > 0 && acc >= top_p {
                break;
            }
            acc += q[i];
            n += 1;
        }
        for &i in &order[n..keep] {
            q[i] = 0.0;
        }
        for &i in &order[..n] {
            q[i] /= acc;
        }
    }
    q
}

/// [`kids_of`] with `shape.kids` candidates, over the sampled q of `shape.sampled` (see [`q_of`]).
pub fn kids_shaped(acc: &AcceptModel, tokens: &[u32], s: &[f32], depth: usize, shape: &Shape) -> Vec<(u32, f32, f64)> {
    let mut order: Vec<usize> = (0..s.len().min(tokens.len())).collect();
    // best score first, ties: candidate order (the walk's choice first)
    order.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then(a.cmp(&b)));
    let qs = q_of(s, &order, shape.sampled.as_ref());
    let (mut left, mut bound) = (1.0f64, 1.0f64);
    let mut out = Vec::with_capacity(shape.kids);
    for &i in order.iter().take(shape.kids.max(1)) {
        let q = qs[i] as f32;
        let p = acc.p(depth + 1, q).min(left).min(bound);
        left -= p;
        bound = p;
        out.push((tokens[i], q, p));
    }
    out
}

/// Builds the tree of the lattice `lat` (anchor = row 0): up to `max_rows` rows taken best first, the row count with
/// the most expected tokens per unit of `cost`.
pub fn build(
    model: &DraftModel,
    lat: &Lattice,
    acc: &AcceptModel,
    max_rows: usize,
    cost: &TreeCost,
    chain: &[u32],
) -> Result<TreeDraft> {
    build_shaped(model, lat, acc, max_rows, cost, chain, &Shape::default())
}

/// [`build`] for a request with tree shape `shape` (sampled requests: estimates over the sampled q).
pub fn build_shaped(
    model: &DraftModel,
    lat: &Lattice,
    acc: &AcceptModel,
    max_rows: usize,
    cost: &TreeCost,
    chain: &[u32],
    shape: &Shape,
) -> Result<TreeDraft> {
    let g = Grown::new(model, lat, acc, max_rows.min(cost.verify.len()), chain, shape)?;
    let n = share(&[&g], max_rows, cost)[0];
    g.tree(n)
}

/// Whether copied tokens (the prompt-lookup chain `chain`) are worth at least three quarters of the rows of a pass on
/// their own: they are then nearly always right, and the draft's proposal for that cycle costs more than it adds.
pub fn chain_fills(acc: &AcceptModel, max_rows: usize, cost: &TreeCost, chain: &[u32]) -> Result<bool> {
    let max_rows = max_rows.min(crate::run::TREE_MAX_ROWS);
    Ok(4 * build_with(|_, _| Ok(None), 0, acc, max_rows, cost, chain)?.ids.len() >= 3 * max_rows)
}

/// [`build`] over a scoring function: `scores(prev, depth)` = the candidates of position `depth` (0-based below the
/// root) and their selector scores after the token `prev` (None: no such position). `chain`: tokens predicted after
/// the anchor by prompt lookup (propose.rs): chain token i is offered as a child of the node that holds chain token
/// i - 1 (the root for i = 0), estimated by [`AcceptModel::p_chain`]; a draft candidate with the same token takes the
/// better of the two estimates and continues the chain.
pub fn build_with(
    scores: impl Fn(u32, usize) -> Result<Option<(Vec<u32>, Vec<f32>)>>,
    anchor: u32,
    acc: &AcceptModel,
    max_rows: usize,
    cost: &TreeCost,
    chain: &[u32],
) -> Result<TreeDraft> {
    build_with_shape(scores, anchor, acc, max_rows, cost, chain, &Shape::default())
}

/// [`build_with`] with candidate children and q per `shape` ([`kids_shaped`]).
pub fn build_with_shape(
    scores: impl Fn(u32, usize) -> Result<Option<(Vec<u32>, Vec<f32>)>>,
    anchor: u32,
    acc: &AcceptModel,
    max_rows: usize,
    cost: &TreeCost,
    chain: &[u32],
    shape: &Shape,
) -> Result<TreeDraft> {
    let g = grow(scores, anchor, acc, max_rows.min(cost.verify.len()), chain, shape)?;
    let n = share(&[&g], max_rows, cost)[0];
    g.tree(n)
}

/// (token, parent, depth, score, candidate children, chain child)
type Node = (u32, i32, usize, f64, Vec<(u32, f32)>, Option<u32>);

/// The nodes a tree may have in the order taken, best first: every prefix is a tree.
pub struct Grown {
    nodes: Vec<Node>,
}

impl Grown {
    /// The candidates of the lattice `lat` (see [`build_with`]), at most `max_rows`.
    pub fn new(
        model: &DraftModel,
        lat: &Lattice,
        acc: &AcceptModel,
        max_rows: usize,
        chain: &[u32],
        shape: &Shape,
    ) -> Result<Grown> {
        let scores = |prev: u32, depth: usize| -> Result<Option<(Vec<u32>, Vec<f32>)>> {
            let Some(c) = lat.cands.get(depth) else { return Ok(None) };
            if c.tokens.is_empty() || lat.proj.len() < (depth + 1) * RANK {
                return Ok(None);
            }
            let s = model.edge_scores(prev, c, &lat.proj[depth * RANK..(depth + 1) * RANK])?;
            Ok(Some((c.tokens.clone(), s)))
        };
        grow(scores, lat.anchor, acc, max_rows, chain, shape)
    }
}

/// The rows each of `trees` gets in a pass they share (at least its root): the rows of all of them are taken best
/// first, up to `max_rows` in all, as many as give the most expected tokens per unit of `cost` (the pass of all rows
/// and one proposal per tree).
pub fn share(trees: &[&Grown], max_rows: usize, cost: &TreeCost) -> Vec<usize> {
    let k = trees.len();
    let max_rows = max_rows.clamp(k, crate::run::TREE_MAX_ROWS.max(k)).min(cost.verify.len().max(k));
    let mut n = vec![1usize; k];
    let mut sum = k as f64;
    let per = |rows: usize, sum: f64| sum / (cost.verify[rows.min(cost.verify.len()) - 1] + k as f64 * cost.draft);
    let mut best = (per(k, sum), n.clone());
    for rows in k + 1..=max_rows {
        // (a node's score is at most its parent's and the one's taken before it: the next one of a tree is its best)
        let next =
            (0..k)
                .filter_map(|g| trees[g].nodes.get(n[g]).map(|x| (g, x.3)))
                .reduce(|a, b| if b.1 > a.1 { b } else { a });
        let Some((g, p)) = next else { break };
        n[g] += 1;
        sum += p;
        let r = per(rows, sum);
        if r > best.0 {
            best = (r, n.clone());
        }
    }
    best.1
}

fn grow(
    scores: impl Fn(u32, usize) -> Result<Option<(Vec<u32>, Vec<f32>)>>,
    anchor: u32,
    acc: &AcceptModel,
    max_rows: usize,
    chain: &[u32],
    shape: &Shape,
) -> Result<Grown> {
    let max_rows = max_rows.clamp(1, crate::run::TREE_MAX_ROWS);
    let mut nodes: Vec<Node> = Vec::with_capacity(max_rows);
    let mut heap = BinaryHeap::new();
    let mut seq = 0;
    let mut take = |nodes: &mut Vec<Node>,
                    heap: &mut BinaryHeap<Entry>,
                    tok: u32,
                    parent: i32,
                    depth: usize,
                    score: f64,
                    ci: Option<usize>| {
        let k = match scores(tok, depth)? {
            Some((t, s)) => kids_shaped(acc, &t, &s, depth, shape),
            None => Vec::new(),
        };
        // this node's chain child, if the chain continues here and fits the depth limit
        let ct = ci.filter(|&i| i < chain.len() && depth < CHAIN_DEPTH).map(|i| (i, chain[i]));
        let pc = acc.p_chain();
        let me = nodes.len();
        for &(t, _, p) in &k {
            let on = ct.filter(|&(_, c)| c == t);
            let p = if on.is_some() { p.max(pc) } else { p };
            heap.push(Entry { score: score * p, seq, parent: me, tok: t, chain: on.map(|(i, _)| i + 1) });
            seq += 1;
        }
        if let Some((i, c)) = ct.filter(|&(_, c)| k.iter().all(|&(t, _, _)| t != c)) {
            heap.push(Entry { score: score * pc, seq, parent: me, tok: c, chain: Some(i + 1) });
            seq += 1;
        }
        nodes.push((tok, parent, depth, score, k.iter().map(|&(t, q, _)| (t, q)).collect(), ct.map(|(_, c)| c)));
        Ok::<(), Error>(())
    };
    take(&mut nodes, &mut heap, anchor, -1, 0, 1.0, (!chain.is_empty()).then_some(0))?;
    while nodes.len() < max_rows {
        let Some(e) = heap.pop() else { break };
        let d = nodes[e.parent].2 + 1;
        take(&mut nodes, &mut heap, e.tok, e.parent as i32, d, e.score, e.chain)?;
    }
    Ok(Grown { nodes })
}

impl Grown {
    /// The tree of the first `n` nodes.
    pub fn tree(&self, n: usize) -> Result<TreeDraft> {
        let nodes = &self.nodes;
        let n = n.clamp(1, nodes.len());
        // preorder, the earlier-taken (better) child first
        let mut kid_rows: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, nd) in nodes.iter().enumerate().take(n).skip(1) {
            kid_rows[nd.1 as usize].push(i);
        }
        let mut order = Vec::with_capacity(n);
        let mut stack = vec![0usize];
        while let Some(i) = stack.pop() {
            order.push(i);
            for &c in kid_rows[i].iter().rev() {
                stack.push(c);
            }
        }
        let mut row_of = vec![0usize; n];
        for (r, &i) in order.iter().enumerate() {
            row_of[i] = r;
        }
        let mut t = TreeDraft::default();
        for &i in &order {
            let nd = &nodes[i];
            t.ids.push(nd.0);
            t.parents.push(if nd.1 < 0 { -1 } else { row_of[nd.1 as usize] as i32 });
            t.depth.push(nd.2);
            t.est.push(nd.3);
            t.kids.push(nd.4.clone());
            t.chain.push(nd.5);
        }
        if t.parents.iter().enumerate().any(|(r, &p)| p >= r as i32) {
            return Err(Error("tree draft: rows out of order".into()));
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(ids: &[u32], parents: &[i32]) -> TreeDraft {
        TreeDraft {
            ids: ids.to_vec(),
            parents: parents.to_vec(),
            depth: vec![0; ids.len()],
            est: vec![1.0; ids.len()],
            kids: vec![Vec::new(); ids.len()],
            chain: vec![None; ids.len()],
        }
    }

    /// splitmix64 uniform [0, 1)
    fn uniform(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    #[test]
    fn sampled_walk_keeps_the_target_distribution() {
        // tokens 0..5; the target's next-token distribution depends on the last token (after 3 all of it on 4: row
        // 3's child 4 holds all of p, its sibling 0 has p 0)
        const P: [[f64; 5]; 5] = [
            [0.05, 0.4, 0.1, 0.3, 0.15],
            [0.3, 0.05, 0.5, 0.1, 0.05],
            [0.2, 0.2, 0.2, 0.2, 0.2],
            [0.0, 0.0, 0.0, 0.0, 1.0],
            [0.6, 0.1, 0.1, 0.1, 0.1],
        ];
        let next = |t: u32| -> Vec<(u32, f64)> { (0..5).map(|j| (j as u32, P[t as usize][j])).collect() };
        // root 0: children 1 (row 1), 3 (row 3), 2 (row 6, p 0.1); 1 -> 2 (row 2); 3 -> 4 (row 4), 0 (row 5, p 0)
        let t = tree(&[0, 1, 2, 3, 4, 0, 2], &[-1, 0, 1, 0, 3, 3, 0]);
        let n = 300_000;
        let mut seed = 7u64;
        let mut counts = vec![0usize; 125];
        for _ in 0..n {
            let (path, mut out, dists) = t.walk_sampled(|r| next(t.ids[r]), || uniform(&mut seed), |o| o.len() >= 3);
            assert_eq!(dists.len(), out.len());
            assert!(path.len() == out.len() || path.len() == out.len() - 1 + (out.len() == 3) as usize);
            // plain sampling for the rest
            while out.len() < 3 {
                let p = next(*out.last().unwrap());
                let mut x = uniform(&mut seed);
                let mut tok = 4;
                for (tk, q) in p {
                    if x < q {
                        tok = tk;
                        break;
                    }
                    x -= q;
                }
                out.push(tok);
            }
            counts[(out[0] * 25 + out[1] * 5 + out[2]) as usize] += 1;
        }
        let mut chi = 0.0;
        let mut cells = 0;
        for (i, &c) in counts.iter().enumerate() {
            let (a, b, d) = (i / 25, i / 5 % 5, i % 5);
            let e = n as f64 * P[0][a] * P[a][b] * P[b][d];
            if e == 0.0 {
                assert_eq!(c, 0, "impossible sequence {a} {b} {d} emitted");
                continue;
            }
            chi += (c as f64 - e).powi(2) / e;
            cells += 1;
        }
        // chi-square, cells - 1 degrees of freedom: below the 0.999 quantile (about df + 3.1 sqrt(2 df))
        let df = (cells - 1) as f64;
        assert!(chi < df + 3.1 * (2.0 * df).sqrt(), "chi-square {chi:.1} over {cells} cells");
        // the walk takes the children it can: row 3's children hold all of p after 3
        let (path, out, _) = t.walk_sampled(|r| next(t.ids[r]), || 0.99, |_| false);
        assert_eq!(out[0], 4);
        assert_eq!(path, vec![0]);
    }

    #[test]
    fn sampled_q_follows_the_request_transform() {
        let s = [3.0f32, 1.0, 2.0, 0.0];
        let tokens = [10u32, 11, 12, 13];
        let acc = AcceptModel::default();
        // greedy: the plain softmax
        let g = kids_of(&acc, &tokens, &s, 0);
        let z: f64 = s.iter().map(|&x| ((x - 3.0) as f64).exp()).sum();
        assert_eq!(g.iter().map(|k| k.0).collect::<Vec<_>>(), vec![10, 12, 11, 13]);
        assert_eq!(g[1].1, ((-1.0f64).exp() / z) as f32);
        // temperature 0.5, top-k 3, top-p 0.9: softmax of 2 s over the best 3, then the prefix reaching 0.9
        let sh = Shape { kids: 3, sampled: Some(Sampled { temperature: 0.5, top_k: 3, top_p: 0.9 }) };
        let k = kids_shaped(&acc, &tokens, &s, 0, &sh);
        assert_eq!(k.len(), 3);
        let e = [1.0f64, (-2.0f64).exp(), (-4.0f64).exp()];
        let z3: f64 = e.iter().sum();
        // best two: 0.867 + 0.117 >= 0.9: the third is cut, the two renormalised
        let a = e[0] / z3 + e[1] / z3;
        assert!((k[0].1 as f64 - e[0] / z3 / a).abs() < 1e-6);
        assert!((k[1].1 as f64 - e[1] / z3 / a).abs() < 1e-6);
        assert_eq!(k[2].1, 0.0);
        // estimates: non-increasing, summing to at most 1
        assert!(k.windows(2).all(|w| w[0].2 >= w[1].2));
        assert!(k.iter().map(|x| x.2).sum::<f64>() <= 1.0 + 1e-12);
    }

    #[test]
    fn online_cost_from_cycles() {
        let mut c = TreeCost::new();
        let prior = c.verify.clone();
        // cycles of 4 rows at 2 x the table's step-relative cost (in ms: 20 ms per table step)
        for _ in 0..40 {
            c.observe(4, 20.0 * prior[3] * 1.1, Some(6.0));
        }
        // the seen row count is its own mean, the others the table scaled by the observed ms per step (22 ms)
        assert!((c.verify[3] - 22.0 * prior[3]).abs() < 1e-6 * c.verify[3]);
        assert!((c.verify[0] - 22.0 * prior[0]).abs() < 1e-6);
        assert!((c.draft - 6.0).abs() < 1e-9);
        // a cheaper-than-the-table row count does not make larger trees cheaper than smaller ones
        for _ in 0..40 {
            c.observe(8, 1.0, None);
        }
        assert!(c.verify.windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn walk_follows_target_tokens() {
        // root 10; children 11 (row 1), 12 (row 3); 11 -> 13 (row 2); 12 -> 14 (row 4)
        let t = tree(&[10, 11, 13, 12, 14], &[-1, 0, 1, 0, 3]);
        // target after root = 12 (second child), after row 3 = 14, after row 4 = 99 (bonus)
        let (p, out) = t.walk(&[12, 0, 0, 14, 99], |_| false);
        assert_eq!(p, vec![0, 3, 4]);
        assert_eq!(out, vec![12, 14, 99]);
        // no child matches: the root's token is the bonus
        let (p, out) = t.walk(&[50, 0, 0, 0, 0], |_| false);
        assert_eq!((p, out), (vec![0], vec![50]));
        // a stop after the first token keeps the path at the root
        let (p, out) = t.walk(&[11, 13, 7, 0, 0], |o| o.len() == 1);
        assert_eq!((p, out), (vec![0], vec![11]));
        let (p, out) = t.walk(&[11, 13, 7, 0, 0], |_| false);
        assert_eq!((p, out), (vec![0, 1, 2], vec![11, 13, 7]));
    }

    /// 3 positions, 5 candidates each; the scores make token 100 + 10 d the clear best at depth d after any token
    /// and the second choice close only at depth 1
    fn lattice(prev: u32, depth: usize) -> Result<Option<(Vec<u32>, Vec<f32>)>> {
        if depth >= 3 {
            return Ok(None);
        }
        let toks: Vec<u32> = (0..5).map(|j| 100 + 10 * depth as u32 + j).collect();
        let gap = if depth == 1 { 0.2 } else { 4.0 };
        let s = (0..5).map(|j| if j == 0 { 5.0 } else { 5.0 - gap - j as f32 + (prev % 2) as f32 * 0.01 }).collect();
        Ok(Some((toks, s)))
    }

    #[test]
    fn builder_takes_a_tree_best_first_in_preorder() {
        let acc = AcceptModel::default();
        // free rows: everything up to 16 rows is taken
        let cost = TreeCost::fixed(vec![1.0; 16], 0.0);
        let t = build_with(lattice, 7, &acc, 16, &cost, &[]).unwrap();
        assert!(t.ids.len() > 3 && t.ids.len() <= 16);
        assert_eq!(t.ids[0], 7);
        assert_eq!(t.parents[0], -1);
        // the best path (the walk) is rows 0..3
        assert_eq!(&t.ids[..4], &[7, 100, 110, 120]);
        assert_eq!(&t.parents[..4], &[-1, 0, 1, 2]);
        for r in 1..t.ids.len() {
            let p = t.parents[r] as usize;
            assert!(p < r);
            assert_eq!(t.depth[r], t.depth[p] + 1);
            // a path's estimate never grows
            assert!(t.est[r] <= t.est[p] + 1e-12);
        }
        // the close second choice at depth 2 (after row 1) is branched on before weak ones elsewhere
        assert!(t.children(1).any(|c| t.ids[c] == 111), "{t:?}");
        // expensive rows: the root alone
        let dear = TreeCost::fixed((1..=16).map(|r| r as f64 * 10.0).collect(), 0.0);
        assert_eq!(build_with(lattice, 7, &acc, 16, &dear, &[]).unwrap().ids.len(), 1);
    }

    #[test]
    fn builder_adds_the_lookup_chain() {
        let mut acc = AcceptModel::default();
        // a reliable chain: 110 continues the draft's best (100) and runs past the lattice (3 positions) with 55 66
        for _ in 0..40 {
            acc.observe_chain(1.0);
        }
        let cost = TreeCost::fixed(vec![1.0; 16], 0.0);
        let t = build_with(lattice, 7, &acc, 16, &cost, &[100, 999, 120, 55, 66]).unwrap();
        // 100 is the draft's own child (not duplicated), its chain child 999 is a new row, and the chain goes on past
        // the lattice under it
        assert_eq!(t.ids.iter().filter(|&&x| x == 100).count(), 1);
        let r999 = t.ids.iter().position(|&x| x == 999).expect("chain row");
        assert_eq!(t.ids[t.parents[r999] as usize], 100);
        assert_eq!(t.chain[t.parents[r999] as usize], Some(999));
        let r120 = t.children(r999).find(|&c| t.ids[c] == 120).expect("chain continues");
        let r55 = t.children(r120).find(|&c| t.ids[c] == 55).expect("past the lattice");
        assert!(t.children(r55).any(|c| t.ids[c] == 66));
        // labels: every chain child on the walk
        let mut a2 = AcceptModel::default();
        let before = a2.p_chain();
        let mut toks = vec![0u32; t.ids.len()];
        toks[0] = 100;
        let r100 = t.parents[r999] as usize;
        toks[r100] = 999;
        (toks[r999], toks[r120], toks[r55]) = (120, 55, 66);
        let (path, _) = t.walk(&toks, |_| false);
        t.observe(&mut a2, &path, &toks);
        assert!(a2.p_chain() > before);
    }

    #[test]
    fn a_reliable_chain_fills_the_pass() {
        let chain: Vec<u32> = (0..CHAIN_DEPTH as u32).collect();
        let cost = TreeCost::fixed(TREE_COST.to_vec(), 0.25);
        let rows = |acc: &AcceptModel| build_with(|_, _| Ok(None), 7, acc, 16, &cost, &chain).unwrap().ids.len();
        let mut acc = AcceptModel::default();
        assert!(rows(&acc) >= 8, "before any label");
        // two copies that held to the end: also the rows that were not tried before count on it
        for _ in 0..16 {
            acc.observe_chain(1.0);
        }
        assert_eq!(rows(&acc), 16);
        assert!(chain_fills(&acc, 16, &cost, &chain).unwrap());
        assert!(!chain_fills(&acc, 16, &cost, &chain[..10]).unwrap(), "too short");
        // copies that break after a token or two: a few rows, and the draft is wanted again
        for _ in 0..12 {
            acc.observe_chain(1.0);
            acc.observe_chain(0.0);
        }
        assert!(rows(&acc) < 8);
        assert!(!chain_fills(&acc, 16, &cost, &chain).unwrap());
    }

    #[test]
    fn model_learns_and_prior_is_monotone() {
        let mut a = AcceptModel::default();
        for d in 1..=DEPTH {
            assert!(a.p(d, 0.9) > a.p(d, 0.5) && a.p(d, 0.5) > a.p(d, 0.1), "depth {d}");
        }
        for _ in 0..200 {
            a.observe(2, 0.35, false);
        }
        assert!(a.p(2, 0.35) < 0.05);
        assert!(a.p(1, 0.35) > 0.1);
    }
}
