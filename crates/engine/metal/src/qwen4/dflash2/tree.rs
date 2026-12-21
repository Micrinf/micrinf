//! Qwen4's use of the shared tree builder (`draft::tree`): the lattice of its DFlash2 draft as the scoring function, and
//! the verify costs measured on its passes.
use super::{DraftModel, Lattice, RANK};
use crate::device::gpu::Result;
use crate::draft::tree::{grow, share, AcceptModel, Grown, Shape, TreeCost, TreeDraft};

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

/// The measured costs of the tree passes of the engine's arithmetic: [`TREE_COST`] by default, [`TREE_COST_A1`]
/// when the trellis dense tensors take the A1 order (`MICRINF_C8_FA=2`, whose multi-row passes are cheaper from ~6
/// rows). `MICRINF_TREE_COST=pre` / `a1` picks a table explicitly.
pub fn tree_cost() -> TreeCost {
    let a1 = match std::env::var("MICRINF_TREE_COST").as_deref() {
        Ok("a1") => true,
        Ok("pre") => false,
        // (the A1 order's multi-row passes are cheaper on the matrix units only)
        _ => crate::qwen4::run::c8_fa() == 2 && crate::device::choose::units(),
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
    let g = grown(model, lat, acc, max_rows.min(cost.verify.len()), chain, shape)?;
    let n = share(&[&g], max_rows, cost)[0];
    g.tree(n)
}

/// The candidates of the lattice `lat` (see [`build_with`](crate::draft::tree::build_with)), at most `max_rows`.
pub fn grown(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draft::tree::{build_with, chain_fills, CHAIN_DEPTH, DEPTH, MAX_ROWS};

    /// The shared builder's limits are the ones of Qwen4's passes.
    #[test]
    fn limits_are_the_passes() {
        assert_eq!(DEPTH, super::super::MAX_BLOCK - 1);
        assert_eq!(MAX_ROWS, crate::qwen4::run::TREE_MAX_ROWS);
    }

    #[test]
    fn online_cost_from_cycles() {
        let mut c = tree_cost();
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
}
