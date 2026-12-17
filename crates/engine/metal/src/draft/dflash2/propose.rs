//! What a DFlash2 cycle proposes besides the draft's own block: the draft count chosen per cycle ([`DraftLen`]) and the
//! prompt lookup rows ([`Lookup`]).
//!
//! Also the draft's candidates and the candidate selector's walk (below the lookup).
use super::checkpoint::Dt;
use crate::device::gpu::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::sync::Mutex;

/// Tokens of an earlier occurrence that must match the end of the context.
const MIN_MATCH: usize = 8;
/// Earlier occurrences compared, the latest first, and the tokens compared of each.
const PLACES: usize = 32;
const COMPARED: usize = 64;
const NONE: u32 = u32::MAX;

/// The limit in use (None: off).
pub fn min_match() -> Option<usize> {
    match std::env::var("MICRINF_TREE_LOOKUP").ok().and_then(|v| v.parse().ok()) {
        Some(0) => None,
        Some(n) if n >= 3 => Some(n),
        _ => Some(MIN_MATCH),
    }
}

/// Prompt lookup for tree drafts: the tokens that followed an earlier occurrence of the end of the context (prompt and
/// generated text), offered to the tree builder (tree.rs) as a chain next to the draft's candidates. Its rows are
/// estimated by their own acceptance statistics (tree::AcceptModel) and verified like any other row: the output stays
/// the model's. Only an occurrence where at least [`MIN_MATCH`] tokens match is offered: with three, the next token is
/// right about half the time in a summary. Of several the longest match counts: code repeats short pieces everywhere,
/// and the latest place is often another line. MICRINF_TREE_LOOKUP: 0 turns the lookup off, n >= 3 sets the limit.
///
/// The context's tokens and, for every position, the latest earlier one whose last `min` tokens are the same.
#[derive(Clone, Debug, Default)]
pub struct Lookup {
    hist: Vec<u32>,
    /// hash of `min` tokens -> the position of the last of them, the latest time
    last: HashMap<u64, u32>,
    /// the position before that with the same hash ([`NONE`]: none)
    before: Vec<u32>,
    min: usize,
}

impl Lookup {
    /// `min`: tokens that must match.
    pub fn new(context: &[u32], min: usize) -> Lookup {
        let mut l = Lookup { min, ..Lookup::default() };
        context.iter().for_each(|&t| l.push(t));
        l
    }

    /// Appends a token of the context.
    pub fn push(&mut self, tok: u32) {
        self.hist.push(tok);
        let n = self.hist.len();
        let before = if n >= self.min {
            let key = self.hist[n - self.min..]
                .iter()
                .fold(0u64, |h, &t| (h.rotate_left(5) ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.last.insert(key, n as u32 - 1)
        } else {
            None
        };
        self.before.push(before.unwrap_or(NONE));
    }

    /// Up to `max` tokens predicted after the context: the continuation of the earlier occurrence of its end with the
    /// longest match (ties: the latest), empty without one of `min` tokens.
    pub fn chain(&self, max: usize) -> Vec<u32> {
        let n = self.hist.len();
        let matching = |end: usize| {
            let same = |&k: &usize| self.hist[end - k] == self.hist[n - 1 - k];
            (0..COMPARED.min(end + 1)).take_while(same).count()
        };
        let (mut best, mut from) = (0, 0);
        let mut at = self.before.last().copied().unwrap_or(NONE);
        for _ in 0..PLACES {
            if at == NONE || best == COMPARED {
                break;
            }
            let m = matching(at as usize);
            // (the hash only finds the place)
            if m >= self.min.min(COMPARED) && m > best {
                (best, from) = (m, at as usize + 1);
            }
            at = self.before[at as usize];
        }
        let mut out = Vec::with_capacity(max);
        // (a copy that reaches the end of the context goes on with its own tokens: a repeated pattern)
        while best > 0 && out.len() < max {
            let i = from + out.len();
            out.push(if i < n { self.hist[i] } else { out[i - n] });
        }
        out
    }
}

/// Relative cost of a verify pass of r rows (index r - 1; 1 = a decode step), measured on an M5 Air with the
/// 3.8bit model (median over real continuations: 23.8, 29.3, 38.7, 49.8, 59.0, 66.6, 76.2, 86.0 ms; step 23.9 ms;
/// 3-8 rows re-measured with the routed experts grouped by expert (experts_up_grouped_verify /
/// experts_down_grouped_verify): 34.1, 39.5, 53.9, 58.6, 67.0, 74.1 ms with a 24.5 ms step).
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

/// How many drafts a cycle verifies. A verify row costs ~0.3-0.6 of a decode step here (its routed experts are its
/// own), so drafts that are unlikely to be accepted slow decoding down: after every cycle the controller re-estimates
/// the acceptance rate of each draft position and picks the draft count with the most expected tokens per unit of
/// time, possibly 0 (no draft: a plain step, probing a draft again every few cycles). The choice only changes speed,
/// never the output.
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
mod adapt_tests {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_continues_an_earlier_occurrence() {
        // 1 2 3 4 5 ... 1 2 3 9 ... 1 2 3: the latest earlier "1 2 3" was followed by 9 7
        let l = Lookup::new(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 9, 7, 1, 2, 3], 3);
        assert_eq!(l.chain(2), vec![9, 7]);
        // past the end of the context it goes on with itself
        assert_eq!(l.chain(7), vec![9, 7, 1, 2, 3, 9, 7]);
        assert_eq!(Lookup::new(&[5, 6, 5, 6, 5, 6], 3).chain(4), vec![5, 6, 5, 6]);
        // no earlier occurrence
        assert!(Lookup::new(&[1, 2, 3, 8], 3).chain(4).is_empty());
        assert!(Lookup::new(&[5], 3).chain(4).is_empty());
        assert!(Lookup::new(&[], 3).chain(4).is_empty());
    }

    #[test]
    fn only_long_matches_are_offered() {
        // 1 .. 7 match, the tokens before them (9 and 8) do not
        let c = [9, 1, 2, 3, 4, 5, 6, 7, 50, 51, 8, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(Lookup::new(&c, 7).chain(2), vec![50, 51]);
        assert!(Lookup::new(&c, 8).chain(2).is_empty());
        // a match that reaches the start of the context
        let c = [1, 2, 3, 4, 60, 1, 2, 3, 4];
        assert_eq!(Lookup::new(&c, 4).chain(1), vec![60]);
        assert!(Lookup::new(&c, 5).chain(1).is_empty());
    }

    #[test]
    fn the_longest_match_wins() {
        // "3 4 5" three times before: the first with 1 2 ahead of it, as at the end
        let c = [1, 2, 3, 4, 5, 70, 0, 3, 4, 5, 80, 9, 3, 4, 5, 90, 1, 2, 3, 4, 5];
        assert_eq!(Lookup::new(&c, 3).chain(1), vec![70]);
        // equally long ones: the latest
        assert_eq!(Lookup::new(&c[2..], 3).chain(1), vec![90]);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// The draft's candidates and the candidate selector's walk (CPU): per draft position the top-k tokens of the target
// lm_head's logits (unary logits), then one path through them from the anchor token, scored with the selector's
// low-rank codebooks (SGLang `CandidateSelector.build_lattice` / `sample_path`, greedy rows).

/// The k largest of `(value, index)` pairs, largest first; ties: lower index first. NaN values are never chosen.
pub fn top_k(vals: impl Iterator<Item = (f32, u32)>, k: usize) -> Vec<(f32, u32)> {
    let better = |a: &(f32, u32), b: &(f32, u32)| a.0 > b.0 || (a.0 == b.0 && a.1 < b.1);
    let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
    if k == 0 {
        return best;
    }
    for v in vals {
        if v.0.is_nan() || (best.len() == k && !better(&v, &best[k - 1])) {
            continue;
        }
        let at = best.iter().position(|b| better(&v, b)).unwrap_or(best.len());
        best.insert(at, v);
        best.truncate(k);
    }
    best
}

/// Candidates of one draft position: token ids and their unary logits, best first.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Candidates {
    pub tokens: Vec<u32>,
    pub unary: Vec<f32>,
}

/// a . b, summed in 8 lanes
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (x, y) in a.chunks_exact(8).zip(b.chunks_exact(8)) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    let k = a.len() / 8 * 8;
    s.iter().sum::<f32>() + a[k..].iter().zip(&b[k..]).map(|(x, y)| x * y).sum::<f32>()
}

/// Rows that [`Codebooks`] keeps (1 KB each); all are forgotten when they are full.
const ROWS: usize = 4096;

/// The selector's predecessor / successor codebooks ([vocab, rank] BF16 each), read row by row from the checkpoint
/// (a cycle reads at most (block - 1) (top-k + 1) rows of each: no copy of the 2 x 127 MB tables is kept, only of the
/// rows used last, [`ROWS`]).
pub struct Codebooks {
    /// file offset of a row -> its values
    seen: Mutex<HashMap<u64, Box<[f32]>>>,
    file: File,
    pred: u64,
    succ: u64,
    vocab: usize,
    rank: usize,
    dt: Dt,
}

impl Codebooks {
    /// Codebooks [vocab][rank] of dtype `dt` at file offsets `pred` / `succ`.
    pub fn new(file: File, pred: u64, succ: u64, vocab: usize, rank: usize, dt: Dt) -> Codebooks {
        Codebooks { seen: Mutex::default(), file, pred, succ, vocab, rank, dt }
    }

    /// Starts the reads of the candidates' successor rows that are not kept: they come from the SSD together, not
    /// one after the other when their scores are asked for.
    pub fn expect(&self, cands: &[Candidates]) {
        let len = self.dt.size() * self.rank;
        let seen = self.seen.lock().unwrap();
        for &t in cands.iter().flat_map(|c| &c.tokens) {
            let at = self.succ + t as u64 * len as u64;
            if !seen.contains_key(&at) {
                let r = libc::radvisory { ra_offset: at as i64, ra_count: len as i32 };
                // SAFETY: an open file and a valid argument; the call only fills the file cache
                unsafe { libc::fcntl(self.file.as_raw_fd(), libc::F_RDADVISE, &r) };
            }
        }
    }

    /// `f` on the row of `token` in the table at `base`.
    fn row<R>(&self, base: u64, token: u32, f: impl FnOnce(&[f32]) -> R) -> Result<R> {
        if token as usize >= self.vocab {
            return Err(Error(format!("selector: token {token} outside the codebook")));
        }
        let len = self.dt.size() * self.rank;
        let at = base + token as u64 * len as u64;
        let mut seen = self.seen.lock().unwrap();
        if let Some(r) = seen.get(&at) {
            return Ok(f(r));
        }
        let (mut raw, mut row) = (vec![0u8; len], vec![0f32; self.rank].into_boxed_slice());
        self.file.read_exact_at(&mut raw, at)?;
        self.dt.decode(&raw, &mut row);
        if seen.len() >= ROWS {
            seen.clear();
        }
        Ok(f(seen.entry(at).or_insert(row)))
    }

    /// pred[prev] * proj
    fn after(&self, prev: u32, proj: &[f32]) -> Result<Vec<f32>> {
        self.row(self.pred, prev, |p| p.iter().zip(proj).map(|(a, b)| a * b).collect())
    }

    /// Scores of the candidates `c` after `prev` with projection row `proj` (len rank): `unary[c] + sum_r pred[prev][r]
    /// * proj[r] * succ[c][r]` (the walk's scores, the same float operations).
    pub fn scores(&self, prev: u32, c: &Candidates, proj: &[f32]) -> Result<Vec<f32>> {
        let r = self.rank;
        if proj.len() < r {
            return Err(Error("selector: projection row".into()));
        }
        let pa = self.after(prev, &proj[..r])?;
        c.tokens.iter().zip(&c.unary).map(|(&t, &u)| Ok(u + self.row(self.succ, t, |s| dot(&pa, s))?)).collect()
    }

    /// Greedy walk: `prev = anchor`; at position i every candidate c scores `unary[i][c] + sum_r pred[prev][r] *
    /// proj[i][r] * succ[c][r]`; the first best candidate (the candidates are in unary order) becomes the draft and
    /// the next `prev`. `proj` holds the positions' `hidden_projection` rows ([positions][rank]).
    pub fn walk(&self, anchor: u32, cands: &[Candidates], proj: &[f32]) -> Result<Vec<u32>> {
        let r = self.rank;
        if proj.len() < cands.len() * r {
            return Err(Error("selector: projection rows".into()));
        }
        let mut prev = anchor;
        let mut path = Vec::with_capacity(cands.len());
        for (i, c) in cands.iter().enumerate() {
            if c.tokens.is_empty() {
                return Err(Error("selector: no candidates".into()));
            }
            let mut best = (f32::NEG_INFINITY, c.tokens[0]);
            for (&t, s) in c.tokens.iter().zip(self.scores(prev, c, &proj[i * r..(i + 1) * r])?) {
                if s > best.0 {
                    best = (s, t);
                }
            }
            prev = best.1;
            path.push(prev);
        }
        Ok(path)
    }
}

#[cfg(test)]
mod select_tests {
    use super::*;

    #[test]
    fn top_k_order_and_ties() {
        let v = [(1.0, 5), (3.0, 9), (3.0, 2), (f32::NAN, 1), (-1.0, 0), (2.0, 7)];
        assert_eq!(top_k(v.iter().copied(), 3), vec![(3.0, 2), (3.0, 9), (2.0, 7)]);
        assert_eq!(top_k(v.iter().copied(), 10).len(), 5);
        assert!(top_k(v.iter().copied(), 0).is_empty());
    }

    fn book(rows: &[[f32; 2]]) -> (File, Vec<u8>) {
        let mut bytes = Vec::new();
        for r in rows {
            for &x in r {
                bytes.extend_from_slice(&((x.to_bits() >> 16) as u16).to_le_bytes());
            }
        }
        let path = std::env::temp_dir().join(format!("micrinf-codebook-{}", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let f = File::open(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        (f, bytes)
    }

    #[test]
    fn walk_follows_pair_scores() {
        // vocab 4, rank 2; pred rows at 0, succ rows at 16 bytes
        let pred = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0]];
        let succ = [[0.0, 0.0], [4.0, 0.0], [0.0, 4.0], [1.0, 1.0]];
        let (f, _) = book(&[pred, succ].concat());
        let cb = Codebooks::new(f, 0, 16, 4, 2, Dt::Bf16);
        let cands = vec![
            // from anchor 0 (pred [1, 0]): token 1 gets +4, token 2 +0 -> 1 wins despite the lower unary
            Candidates { tokens: vec![2, 1], unary: vec![1.0, 0.0] },
            // from 1 (pred [0, 1]): token 2 gets +4
            Candidates { tokens: vec![1, 2], unary: vec![1.0, 0.0] },
            // from 2 (pred [1, 1]), projection zero: unary decides, first of equal scores
            Candidates { tokens: vec![3, 0], unary: vec![0.5, 0.5] },
        ];
        let proj = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0];
        assert_eq!(cb.walk(0, &cands, &proj).unwrap(), vec![1, 2, 3]);
    }
}
