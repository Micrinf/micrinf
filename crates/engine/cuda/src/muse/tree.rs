//! Tree drafts and prompt lookup on the host (after the Metal engine's draft/tree.rs and qwen4/dflash2/propose.rs, as the
//! muse-cuda-3080 runner ported them): a tree of up to 16 rows that branches where the draft is unsure, grown best first
//! from the draft's candidates scored by the selector after each node's token, with an online acceptance model; prompt
//! lookup offers the continuation of an earlier occurrence of the context's end as a chain. Rows are in preorder with the
//! better child first. Acceptance is greedy and exact: the output stays the model's.
use std::collections::{BinaryHeap, HashMap};

const KIDS: usize = 4;
const DEPTH: usize = 7;
pub const MAX_ROWS: usize = 16;
const QB: usize = 10;
pub const CHAIN_DEPTH: usize = 15;
/// Tokens a prompt-lookup match needs.
pub const LOOKUP_MIN: usize = 8;
const PRIOR_W: f64 = 4.0;
const DECAY: f64 = 0.995;
const PRIOR_SLOPE: f64 = 0.633;
const CHAIN_PRIOR: f64 = 0.9;
const CHAIN_DECAY: f64 = 0.99;
const PRIOR_B: [f64; DEPTH] = [-0.702, -0.805, -0.683, -0.591, -0.695, -0.568, -0.304];

fn logit(p: f64) -> f64 {
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}
fn bin(q: f32) -> usize {
    ((q.clamp(0.0, 1.0) * QB as f32) as usize).min(QB - 1)
}

/// Per (depth, q bin): decayed (tries, accepts) of a child given that its parent was the target's token; and the same for
/// lookup chains.
#[derive(Clone)]
pub struct AcceptModel {
    tries: [[f64; QB]; DEPTH],
    accepts: [[f64; QB]; DEPTH],
    chain_t: f64,
    chain_a: f64,
}

impl Default for AcceptModel {
    fn default() -> Self {
        AcceptModel { tries: [[0.0; QB]; DEPTH], accepts: [[0.0; QB]; DEPTH], chain_t: 0.0, chain_a: 0.0 }
    }
}

impl AcceptModel {
    pub fn p(&self, depth: usize, q: f32) -> f64 {
        let d = depth.clamp(1, DEPTH) - 1;
        let prior = 1.0 / (1.0 + (-(PRIOR_SLOPE * logit(q as f64) + PRIOR_B[d])).exp());
        let b = bin(q);
        (self.accepts[d][b] + PRIOR_W * prior) / (self.tries[d][b] + PRIOR_W)
    }
    pub fn p_chain(&self) -> f64 {
        (self.chain_a + PRIOR_W * CHAIN_PRIOR) / (self.chain_t + PRIOR_W)
    }
    pub fn observe(&mut self, depth: usize, q: f32, ok: bool) {
        let (d, b) = (depth.clamp(1, DEPTH) - 1, bin(q));
        for i in 0..DEPTH {
            for j in 0..QB {
                self.tries[i][j] *= DECAY;
                self.accepts[i][j] *= DECAY;
            }
        }
        self.tries[d][b] += 1.0;
        self.accepts[d][b] += if ok { 1.0 } else { 0.0 };
    }
    pub fn observe_chain(&mut self, ok: bool) {
        self.chain_t = self.chain_t * CHAIN_DECAY + 1.0;
        self.chain_a = self.chain_a * CHAIN_DECAY + if ok { 1.0 } else { 0.0 };
    }
}

/// Prompt lookup: the continuation of the earlier occurrence of the context's end with the longest match (at least `min`
/// tokens; ties: the latest), followed through up to PLACES earlier places.
pub struct Lookup {
    hist: Vec<u32>,
    last: HashMap<u64, u32>,
    before: Vec<u32>,
    pub min: usize,
}

const PLACES: usize = 32;
const COMPARED: usize = 64;
const NONE: u32 = u32::MAX;

impl Lookup {
    pub fn new(min: usize) -> Lookup {
        Lookup { hist: Vec::new(), last: HashMap::new(), before: Vec::new(), min }
    }
    pub fn len(&self) -> usize {
        self.hist.len()
    }
    pub fn is_empty(&self) -> bool {
        self.hist.is_empty()
    }
    pub fn push(&mut self, tok: u32) {
        self.hist.push(tok);
        let n = self.hist.len();
        let mut b = NONE;
        if n >= self.min {
            let mut h = 0u64;
            for &t in &self.hist[n - self.min..] {
                h = h.rotate_left(5) ^ t as u64;
                h = h.wrapping_mul(0x9E3779B97F4A7C15);
            }
            match self.last.get_mut(&h) {
                Some(at) => {
                    b = *at;
                    *at = (n - 1) as u32;
                }
                None => {
                    self.last.insert(h, (n - 1) as u32);
                }
            }
        }
        self.before.push(b);
    }
    pub fn chain(&self, max: usize) -> Vec<u32> {
        let n = self.hist.len();
        let mut out = Vec::new();
        if n == 0 {
            return out;
        }
        let matching = |end: usize| {
            let mut m = 0;
            while m < COMPARED && m <= end && self.hist[end - m] == self.hist[n - 1 - m] {
                m += 1;
            }
            m
        };
        let (mut best, mut from) = (0, 0);
        let mut at = *self.before.last().unwrap();
        for _ in 0..PLACES {
            if at == NONE || best == COMPARED {
                break;
            }
            let m = matching(at as usize);
            if m >= self.min.min(COMPARED) && m > best {
                best = m;
                from = at as usize + 1;
            }
            at = self.before[at as usize];
        }
        while best > 0 && out.len() < max {
            let i = from + out.len();
            out.push(if i < n { self.hist[i] } else { out[i - n] });
        }
        out
    }
}

/// Verify time per row count (ms, index rows - 1) plus one proposal: rows are chosen for the most expected tokens per unit
/// of time (measured on the RTX 3080).
pub struct Cost {
    pub verify_ms: [f64; MAX_ROWS],
    pub draft_ms: f64,
    pub ctx_ms: f64,
}

impl Default for Cost {
    fn default() -> Self {
        Cost {
            verify_ms: [16.1, 19.4, 19.8, 20.1, 20.4, 20.7, 20.9, 21.1, 21.9, 22.1, 22.2, 22.3, 22.4, 22.6, 22.7, 22.9],
            draft_ms: 4.4,
            ctx_ms: 0.4,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Node {
    pub tok: u32,
    pub parent: i32,
    pub depth: usize,
    pub score: f64,
    pub kids: Vec<(u32, f32)>,
    pub chain_tok: i64,
}

/// The rows of a tree in preorder (better child first).
#[derive(Clone, Debug, Default)]
pub struct Rows {
    pub tok: Vec<u32>,
    pub parent: Vec<i32>,
    pub depth: Vec<usize>,
    pub chain_tok: Vec<i64>,
    /// the candidate children (token, q) of each row (the acceptance model's labels)
    pub kids: Vec<Vec<(u32, f32)>>,
}

impl Rows {
    pub fn len(&self) -> usize {
        self.tok.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tok.is_empty()
    }
    /// The tokens of row `row`'s branch below the root (the root's excluded), in order.
    pub fn branch(&self, row: usize) -> Vec<u32> {
        let mut out = Vec::new();
        let mut r = row;
        while self.parent[r] >= 0 {
            out.push(self.tok[r]);
            r = self.parent[r] as usize;
        }
        out.reverse();
        out
    }

    /// The children of `row`, in row order (the better first).
    pub fn children(&self, row: usize) -> impl Iterator<Item = usize> + '_ {
        (row + 1..self.len()).filter(move |&c| self.parent[c] == row as i32)
    }

    /// Per row: [depth, ancestor row at depth 0 .. depth] (`width` ints).
    pub fn table(&self, width: usize) -> Vec<i32> {
        let mut t = vec![0i32; self.len() * width];
        for r in 0..self.len() {
            t[r * width] = self.depth[r] as i32;
            let mut x = r;
            for d in (0..=self.depth[r]).rev() {
                t[r * width + 1 + d] = x as i32;
                x = if self.parent[x] < 0 { 0 } else { self.parent[x] as usize };
            }
        }
        t
    }
}

/// Children of a node: the candidates' softmax (q) over the selector scores, the best KIDS, estimates capped so that they
/// sum to at most 1 and never exceed an earlier sibling's.
fn kids_of(acc: &AcceptModel, toks: &[u32], sc: &[f32], depth: usize) -> Vec<(u32, f32, f64)> {
    let mx = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = sc.iter().map(|&v| (v as f64 - mx as f64).exp()).collect();
    let sum: f64 = e.iter().sum();
    let mut ord: Vec<usize> = (0..toks.len()).collect();
    ord.sort_by(|&a, &b| e[b].partial_cmp(&e[a]).unwrap_or(std::cmp::Ordering::Equal));
    let (mut left, mut bound) = (1.0f64, 1.0f64);
    let mut out = Vec::new();
    for &i in ord.iter().take(KIDS) {
        let q = (e[i] / sum) as f32;
        let p = acc.p(depth, q).min(left).min(bound);
        left -= p;
        bound = p;
        out.push((toks[i], q, p));
    }
    out
}

#[derive(PartialEq)]
struct Entry {
    score: f64,
    seq: usize,
    parent: usize,
    tok: u32,
    chain: i64,
}
impl Eq for Entry {}
impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Entry {
    /// the best score first; ties: the earlier entry first
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        self.score.partial_cmp(&o.score).unwrap_or(std::cmp::Ordering::Equal).then(o.seq.cmp(&self.seq))
    }
}

/// Grows a tree best first: `scores(prev, depth)` gives the candidates of draft position `depth` (0-based below the root)
/// and their selector scores after `prev` (None: no more positions). `chain`: lookup tokens after the anchor.
pub fn grow(
    scores: &mut dyn FnMut(u32, usize) -> Option<(Vec<u32>, Vec<f32>)>,
    anchor: u32,
    acc: &AcceptModel,
    max_rows: usize,
    chain: &[u32],
) -> Vec<Node> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut heap = BinaryHeap::new();
    let mut seq = 0;
    let mut take = |tok: u32,
                    parent: i32,
                    depth: usize,
                    score: f64,
                    ci: i64,
                    nodes: &mut Vec<Node>,
                    heap: &mut BinaryHeap<Entry>| {
        let k = scores(tok, depth).map(|(t, s)| kids_of(acc, &t, &s, depth + 1)).unwrap_or_default();
        let has_chain = ci >= 0 && (ci as usize) < chain.len() && depth < CHAIN_DEPTH;
        let ctok = if has_chain { chain[ci as usize] as i64 } else { -1 };
        let pc = acc.p_chain();
        let me = nodes.len();
        let mut chain_in_kids = false;
        for &(t, _, p) in &k {
            let on = has_chain && t as i64 == ctok;
            chain_in_kids |= on;
            heap.push(Entry {
                score: score * if on { p.max(pc) } else { p },
                seq,
                parent: me,
                tok: t,
                chain: if on { ci + 1 } else { -1 },
            });
            seq += 1;
        }
        if has_chain && !chain_in_kids {
            heap.push(Entry { score: score * pc, seq, parent: me, tok: ctok as u32, chain: ci + 1 });
            seq += 1;
        }
        nodes.push(Node {
            tok,
            parent,
            depth,
            score,
            kids: k.iter().map(|&(t, q, _)| (t, q)).collect(),
            chain_tok: ctok,
        });
    };
    take(anchor, -1, 0, 1.0, if chain.is_empty() { -1 } else { 0 }, &mut nodes, &mut heap);
    while nodes.len() < max_rows {
        let Some(e) = heap.pop() else { break };
        let depth = nodes[e.parent].depth + 1;
        take(e.tok, e.parent as i32, depth, e.score, e.chain, &mut nodes, &mut heap);
    }
    nodes
}

/// How many of the grown nodes (best first) give the most expected tokens per unit of time.
pub fn choose_rows(nodes: &[Node], cost: &Cost, proposal: bool) -> usize {
    let (mut sum, mut best_r, mut best) = (1.0f64, -1.0f64, 1);
    for n in 1..=nodes.len() {
        if n > 1 {
            sum += nodes[n - 1].score;
        }
        let t = cost.verify_ms[n - 1] + if proposal { cost.draft_ms + cost.ctx_ms } else { 0.0 };
        if sum / t > best_r {
            best_r = sum / t;
            best = n;
        }
    }
    best
}

/// The tree of the first `n` nodes in preorder (better child first).
pub fn rows_of(nodes: &[Node], n: usize) -> Rows {
    let n = n.clamp(1, nodes.len());
    let mut kid: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, nd) in nodes.iter().enumerate().take(n).skip(1) {
        kid[nd.parent as usize].push(i);
    }
    let (mut order, mut stack) = (Vec::with_capacity(n), vec![0usize]);
    while let Some(i) = stack.pop() {
        order.push(i);
        for &c in kid[i].iter().rev() {
            stack.push(c);
        }
    }
    let mut row_of = vec![0usize; n];
    for (r, &i) in order.iter().enumerate() {
        row_of[i] = r;
    }
    let mut rows = Rows::default();
    for &i in &order {
        let nd = &nodes[i];
        rows.tok.push(nd.tok);
        rows.parent.push(if nd.parent < 0 { -1 } else { row_of[nd.parent as usize] as i32 });
        rows.depth.push(nd.depth);
        rows.chain_tok.push(nd.chain_tok);
        rows.kids.push(nd.kids.clone());
    }
    rows
}

/// A chain (a lookup chain, or no drafts) as rows.
pub fn chain_rows(anchor: u32, drafts: &[u32]) -> Rows {
    let mut r =
        Rows { tok: vec![anchor], parent: vec![-1], depth: vec![0], chain_tok: vec![-1], kids: vec![Vec::new()] };
    for (i, &t) in drafts.iter().enumerate() {
        r.tok.push(t);
        r.parent.push(i as i32);
        r.depth.push(i + 1);
        r.chain_tok.push(-1);
        r.kids.push(Vec::new());
    }
    r
}

/// The greedy walk: from the root follow the child whose token is the target's token after the current row.
pub fn walk(r: &Rows, target: &[u32]) -> Vec<usize> {
    let mut path = vec![0usize];
    let mut row = 0;
    loop {
        let next = (row + 1..r.len()).find(|&c| r.parent[c] == row as i32 && r.tok[c] == target[row]);
        let Some(c) = next else { break };
        path.push(c);
        row = c;
    }
    path
}

/// The walk of speculative sampling (multi-draft, recursive residual rejection; the Metal engine's
/// `TreeDraft::walk_sampled`): at row r with the target's distribution `dist(r)` the children c1, c2, ... are tried in
/// turn, c_i accepted with probability p(c_i) / (1 - p(c_1) - ... - p(c_(i-1))); when all are rejected the token is drawn
/// from p without them and the walk ends; a row without children draws from p. Every emitted token is distributed as
/// plain sampling would draw it. `u()`: uniform in [0, 1). Returns the path and the token after each of its rows.
pub fn walk_sampled(
    r: &Rows,
    dist: &mut dyn FnMut(usize) -> Vec<(u32, f64)>,
    u: &mut dyn FnMut() -> f64,
) -> (Vec<usize>, Vec<u32>) {
    let (mut path, mut out) = (vec![0usize], Vec::new());
    let mut row = 0;
    loop {
        let p = dist(row);
        let kids: Vec<usize> = r.children(row).collect();
        let mut pk = vec![0.0f64; kids.len()];
        for &(t, x) in &p {
            if let Some(j) = kids.iter().position(|&c| r.tok[c] == t) {
                pk[j] = x;
            }
        }
        let (mut rem, mut next, mut last_tried) = (1.0f64, None, None);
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
            Some(c) => r.tok[c],
            None => {
                // a token from p without the children (rem: its mass)
                let excluded = |t: u32| kids.iter().any(|&c| r.tok[c] == t);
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
                        r.tok[c]
                    }
                    (None, None) => p.first().map_or(r.tok[row], |x| x.0),
                }
            }
        };
        out.push(tok);
        match next {
            Some(c) => {
                path.push(c);
                row = c;
            }
            None => return (path, out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lookup_finds_the_longest_earlier_match() {
        let mut lk = Lookup::new(3);
        for t in [1, 2, 3, 4, 5, 9, 1, 2, 3] {
            lk.push(t);
        }
        assert_eq!(lk.chain(3), vec![4, 5, 9]);
        let mut none = Lookup::new(3);
        for t in [1, 2, 3, 4] {
            none.push(t);
        }
        assert!(none.chain(4).is_empty());
    }

    #[test]
    fn trees_walk_and_tables() {
        let acc = AcceptModel::default();
        // position d's candidates: 10 d + 1 .. 10 d + 4 with falling scores
        let mut scores = |_prev: u32, d: usize| {
            (d < 4).then(|| ((1..=4).map(|c| (10 * d + c) as u32).collect(), vec![4.0, 2.0, 1.0, 0.5]))
        };
        let nodes = grow(&mut scores, 7, &acc, 8, &[]);
        assert_eq!(nodes.len(), 8);
        let rows = rows_of(&nodes, 8);
        assert_eq!(rows.tok[0], 7);
        assert_eq!(rows.tok[1], 1, "the best child first");
        let t = rows.table(17);
        for r in 0..rows.len() {
            let d = rows.depth[r];
            assert_eq!(t[r * 17] as usize, d);
            assert_eq!(t[r * 17 + 1], 0, "every row descends from the root");
            assert_eq!(t[r * 17 + 1 + d] as usize, r, "the last ancestor is the row itself");
        }
        // the target follows the best path for two steps, then leaves the tree
        let mut target = vec![0u32; rows.len()];
        target[0] = 1;
        let r1 = (0..rows.len()).find(|&r| rows.tok[r] == 1).unwrap();
        target[r1] = 11;
        let path = walk(&rows, &target);
        assert_eq!(path.len(), 3);
        assert_eq!(rows.tok[path[2]], 11);
        let chain = chain_rows(5, &[6, 7]);
        assert_eq!(walk(&chain, &[6, 7, 8]), vec![0, 1, 2]);
    }

    /// A certain target (probability 1 on one token) makes the sampled walk the greedy one.
    #[test]
    fn a_certain_target_walks_greedily() {
        let rows = chain_rows(5, &[6, 7, 8]);
        let target = [6u32, 7, 9, 1];
        let mut dist = |r: usize| vec![(target[r], 1.0f64)];
        let mut n = 0.25;
        let mut u = || {
            n = (n + 0.37) % 1.0;
            n
        };
        let (path, out) = walk_sampled(&rows, &mut dist, &mut u);
        assert_eq!(path, vec![0, 1, 2]);
        assert_eq!(out, vec![6, 7, 9]);
        assert_eq!(rows.branch(2), vec![6, 7]);
    }

    /// Speculative sampling's walk emits tokens distributed as plain sampling: the first token as the root's p whatever
    /// the drafted children, the next one after an accepted child as that child's distribution.
    #[test]
    fn the_sampled_walk_keeps_the_target_distribution() {
        // root 0 with children 1, 2, 3 (the draft's guesses, best first); child 1 has the child 4
        let rows = Rows {
            tok: vec![9, 1, 4, 2, 3],
            parent: vec![-1, 0, 1, 0, 0],
            depth: vec![0, 1, 2, 1, 1],
            chain_tok: vec![-1; 5],
            kids: vec![Vec::new(); 5],
        };
        let p_root = [0.10, 0.30, 0.05, 0.25, 0.20, 0.10];
        let p_after_1 = [0.40, 0.0, 0.10, 0.0, 0.30, 0.20];
        let dist_of = |p: &[f64]| p.iter().enumerate().filter(|x| *x.1 > 0.0).map(|(t, &q)| (t as u32, q)).collect();
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut u = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
        };
        let n = 200_000;
        let (mut first, mut second) = ([0usize; 6], [0usize; 6]);
        for _ in 0..n {
            let mut dist = |r: usize| if rows.tok[r] == 1 { dist_of(&p_after_1) } else { dist_of(&p_root) };
            let (path, out) = walk_sampled(&rows, &mut dist, &mut u);
            assert_eq!(path.len(), out.len());
            first[out[0] as usize] += 1;
            if out[0] == 1 {
                second[out[1] as usize] += 1;
            }
        }
        let l1 = |counts: &[usize; 6], p: &[f64; 6]| {
            let total: usize = counts.iter().sum();
            counts.iter().zip(p).map(|(&c, &q)| (c as f64 / total as f64 - q).abs()).sum::<f64>()
        };
        assert!(l1(&first, &p_root) < 0.01, "first token: {first:?}");
        assert!(l1(&second, &p_after_1) < 0.015, "after child 1: {second:?}");
    }

    #[test]
    fn rows_pay_for_their_time() {
        let nodes: Vec<Node> = (0..16)
            .map(|i| Node {
                tok: i,
                parent: if i == 0 { -1 } else { i as i32 - 1 },
                depth: i as usize,
                score: 0.9f64.powi(i as i32),
                kids: vec![],
                chain_tok: -1,
            })
            .collect();
        let n = choose_rows(&nodes, &Cost::default(), true);
        assert!(n > 4 && n <= 16);
        let poor: Vec<Node> = nodes.iter().map(|n| Node { score: 0.01, ..n.clone() }).collect();
        assert_eq!(choose_rows(&poor, &Cost::default(), true), 1);
    }
}
