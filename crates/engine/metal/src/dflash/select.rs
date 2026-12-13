//! The draft's candidates and the candidate selector's walk (CPU): per draft position the top-k tokens of the target
//! lm_head's logits (unary logits), then one path through them from the anchor token, scored with the selector's
//! low-rank codebooks (SGLang `CandidateSelector.build_lattice` / `sample_path`, greedy rows).
use std::fs::File;
use std::os::unix::fs::FileExt;

use super::checkpoint::Dt;
use crate::gpu::{Error, Result};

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

/// The selector's predecessor / successor codebooks ([vocab, rank] BF16 each), read row by row from the checkpoint
/// (a cycle reads at most (block - 1) (top-k + 1) rows of each: no copy of the 2 x 127 MB tables is kept).
pub struct Codebooks {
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
        Codebooks { file, pred, succ, vocab, rank, dt }
    }

    fn row(&self, base: u64, token: u32, out: &mut [f32]) -> Result<()> {
        if token as usize >= self.vocab {
            return Err(Error(format!("selector: token {token} outside the codebook")));
        }
        let row = self.dt.size() * self.rank;
        let mut raw = vec![0u8; row];
        self.file.read_exact_at(&mut raw, base + token as u64 * row as u64)?;
        self.dt.decode(&raw, &mut out[..self.rank]);
        Ok(())
    }

    /// Scores of the candidates `c` after `prev` with projection row `proj` (len rank): `unary[c] + sum_r pred[prev][r]
    /// * proj[r] * succ[c][r]` (the walk's scores, the same float operations).
    pub fn scores(&self, prev: u32, c: &Candidates, proj: &[f32]) -> Result<Vec<f32>> {
        let r = self.rank;
        if proj.len() < r {
            return Err(Error("selector: projection row".into()));
        }
        let (mut pa, mut sb) = (vec![0f32; r], vec![0f32; r]);
        self.row(self.pred, prev, &mut pa)?;
        for (a, p) in pa.iter_mut().zip(&proj[..r]) {
            *a *= p;
        }
        let mut out = Vec::with_capacity(c.tokens.len());
        for (&t, &u) in c.tokens.iter().zip(&c.unary) {
            self.row(self.succ, t, &mut sb)?;
            out.push(u + pa.iter().zip(&sb).map(|(a, b)| a * b).sum::<f32>());
        }
        Ok(out)
    }

    /// Greedy walk: `prev = anchor`; at position i every candidate c scores `unary[i][c] + sum_r pred[prev][r] *
    /// proj[i][r] * succ[c][r]`; the first best candidate (the candidates are in unary order) becomes the draft and
    /// the next `prev`. `proj` holds the positions' `hidden_projection` rows ([positions][rank]).
    pub fn walk(&self, anchor: u32, cands: &[Candidates], proj: &[f32]) -> Result<Vec<u32>> {
        let r = self.rank;
        if proj.len() < cands.len() * r {
            return Err(Error("selector: projection rows".into()));
        }
        let (mut pa, mut sb) = (vec![0f32; r], vec![0f32; r]);
        let mut prev = anchor;
        let mut path = Vec::with_capacity(cands.len());
        for (i, c) in cands.iter().enumerate() {
            if c.tokens.is_empty() {
                return Err(Error("selector: no candidates".into()));
            }
            self.row(self.pred, prev, &mut pa)?;
            for (a, p) in pa.iter_mut().zip(&proj[i * r..(i + 1) * r]) {
                *a *= p;
            }
            let mut best = (f32::NEG_INFINITY, c.tokens[0]);
            for (&t, &u) in c.tokens.iter().zip(&c.unary) {
                self.row(self.succ, t, &mut sb)?;
                let s = u + pa.iter().zip(&sb).map(|(a, b)| a * b).sum::<f32>();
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
mod tests {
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
