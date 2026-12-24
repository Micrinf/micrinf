//! Merged passes: the decode cycles of several sequences in one pass of the target ([`Model::forward_merged_trees`]). A
//! decode pass reads every weight once whatever its rows (up to 16), so the sequences that decode together share that
//! read instead of taking turns at it.
//!
//! Without the draft every sequence has one row, its anchor: it gets the token its own decode step gives (the same
//! bits, so the same token, greedy or sampled with its own random numbers). With the draft (every sequence of the pass
//! drafts), each sequence drafts `16 / sequences - 1` tokens at most (4 sequences: 3 each), all in one block pass of the
//! draft. A sequence with a fixed number of drafts verifies a line of them, as its own line cycle would. A sequence with
//! trees (the adaptive count) verifies a tree over its candidates and its prompt lookup's chain, as its own tree cycle
//! would; the trees share the rows the lines leave (16 in all), taken best first across them
//! ([`crate::draft::tree::share`]), so a sequence whose drafts are likely right gets more rows and none makes the pass
//! longer. Greedy: the same tokens as without drafts; sampled: speculative sampling, the same distribution. The kept
//! rows go into the draft's contexts in one pass ([`crate::muse::draft::Draft::propose_blocks`],
//! [`crate::muse::draft::Draft::push_rows`]), each row with the bits of its own sequence's pass.
use std::time::Instant;

use micrinf_engine_common::{Error, Result};

use crate::draft::tree::{share, TreeDraft, CHAIN_DEPTH};
use crate::muse::draft::{Block, ContextRows, Lattice, BLOCK};
use crate::muse::engine::{room_for_drafts, tree_cost, Engine, Event, ADAPTIVE};
use crate::muse::model::MAX_ROWS;
use crate::muse::task::{Step, Task, CYCLE_ROWS};

/// Drafts in merged passes (`MICRINF_MUSE_MERGED_DRAFTS=0`: one row per sequence, to compare).
fn merged_drafts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_MUSE_MERGED_DRAFTS").map_or(true, |v| v != "0"))
}

/// Trees in merged passes for the sequences with the adaptive count (`MICRINF_MUSE_MERGED_TREES=0`: lines, to compare).
fn merged_trees() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_MUSE_MERGED_TREES").map_or(true, |v| v != "0"))
}

/// Whether a sequence of a merged pass got its room: an error making it (no memory for a cold sequence's buffers) leaves
/// that sequence out of the pass as one without room, so that the others go on; its own next unit meets the error again
/// and ends its generation with it.
fn room(reserved: Result<bool>, q: usize) -> bool {
    reserved.unwrap_or_else(|e| {
        eprintln!("sequence {q}: no room for a merged pass ({}): it waits", e.0);
        false
    })
}

/// Most drafts of one sequence in a merged pass of `n` sequences: the pass has [`MAX_ROWS`] rows in all.
pub fn drafts_per_seq(n: usize) -> usize {
    (MAX_ROWS / n.max(1)).clamp(1, BLOCK) - 1
}

/// The rows the trees of a merged pass share: what the other sequences' rows leave of the pass's (at least one per tree).
fn tree_budget(other_rows: usize, trees: usize) -> usize {
    MAX_ROWS.saturating_sub(other_rows).max(trees)
}

/// Per row of a tree from position `pos`: its position and the rows it sees (its ancestors and itself), as
/// [`crate::muse::model::Model::forward_tree`] takes them.
fn tree_rows(t: &TreeDraft, pos: usize) -> Vec<[u32; 2]> {
    let mut rows: Vec<[u32; 2]> = Vec::with_capacity(t.ids.len());
    for (i, &p) in t.parents.iter().enumerate() {
        let above = if p < 0 { 0 } else { rows[p as usize][1] };
        rows.push([(pos + t.depth[i]) as u32, above | 1 << i]);
    }
    rows
}

impl Engine {
    /// One merged decode cycle of the tasks `parts` (sequence, its task; distinct sequences, each decoding). Per
    /// sequence: `More`, `Done` or `Blocked` (no room for its rows: it was left out of the pass). `on_event` gets the
    /// sequence of every event. The selected sequence afterwards is the last one of the pass.
    pub fn merged(
        &mut self,
        parts: &mut [(usize, &mut Task)],
        on_event: &mut dyn FnMut(usize, Event),
    ) -> Result<Vec<Step>> {
        let n = parts.len();
        let mut out = vec![Step::More; n];
        for (q, t) in parts.iter() {
            if t.anchor().is_none() {
                return Err(Error(format!("sequence {q} is not decoding")));
            }
            if parts.iter().filter(|p| p.0 == *q).count() > 1 {
                return Err(Error(format!("sequence {q} is twice in a merged pass")));
            }
        }
        // drafts when every sequence of the pass drafts (a constrained one never does)
        let lines = merged_drafts()
            && self.draft.is_some()
            && parts.iter().all(|(_, t)| t.drafts > 0 && !t.sampler.plain())
            && drafts_per_seq(n) > 0;
        // the room of each sequence, its drafts, whether its rows are a tree and the rows its cache has room for (a
        // sequence without room is left out of the pass)
        let (mut ks, mut at) = (vec![None::<usize>; n], vec![0; n]);
        let (mut tree, mut fits) = (vec![false; n], vec![0; n]);
        for (g, (q, t)) in parts.iter_mut().enumerate() {
            self.select(*q)?;
            let pos = self.kv.len;
            let trees = lines && merged_trees() && self.model.trees() && t.drafts == ADAPTIVE;
            let want = match (lines, trees) {
                (false, _) => 0,
                (true, true) => drafts_per_seq(n),
                (true, false) => {
                    let k = if t.drafts == ADAPTIVE { t.length.next() } else { t.drafts.min(BLOCK - 1) };
                    k.min(drafts_per_seq(n))
                }
            };
            // (a tree may have more rows than drafts: the room of a cycle, as for one sequence)
            let need = if trees { pos + CYCLE_ROWS } else { pos + 1 + want };
            let need = need.min(self.capacity()).max(pos + 1);
            if !room(self.reserve(need), *q) {
                out[g] = Step::Blocked(need);
                continue;
            }
            let k = room_for_drafts(want, self.kv.capacity, pos);
            ks[g] = Some(k);
            tree[g] = trees && k > 0;
            fits[g] = (self.kv.capacity - pos).min(BLOCK);
            at[g] = pos;
        }
        let in_pass: Vec<usize> = (0..n).filter(|&g| ks[g].is_some()).collect();
        if in_pass.is_empty() {
            return Ok(out);
        }
        let qs: Vec<usize> = in_pass.iter().map(|&g| parts[g].0).collect();
        // the blocks: each sequence's anchor and its drafts, proposed in one draft pass for all
        let mut rows: Vec<Vec<u32>> = in_pass.iter().map(|&g| vec![parts[g].1.anchor().expect("checked")]).collect();
        let mut alts: Vec<Vec<u32>> = vec![Vec::new(); in_pass.len()];
        let mut lats: Vec<Option<Lattice>> = vec![None; in_pass.len()];
        let drafting: Vec<usize> = (0..in_pass.len()).filter(|&j| ks[in_pass[j]].is_some_and(|k| k > 0)).collect();
        if !drafting.is_empty() {
            let t0 = Instant::now();
            let dq: Vec<usize> = drafting.iter().map(|&j| qs[j]).collect();
            let props = self.with_draft_contexts(&dq, |d, model, ctxs| {
                let mut blocks: Vec<Block> = ctxs
                    .iter_mut()
                    .zip(&drafting)
                    .map(|(ctx, &j)| Block {
                        ctx,
                        anchor: rows[j][0],
                        pos: at[in_pass[j]],
                        drafts: ks[in_pass[j]].unwrap(),
                    })
                    .collect();
                let props = d.propose_blocks(model, &mut blocks)?;
                // (a tree is built over its sequence's candidates)
                let lat = |(b, &j): (&Block, &usize)| tree[in_pass[j]].then(|| b.ctx.lattice().clone());
                Ok(props.into_iter().zip(blocks.iter().zip(&drafting).map(lat)).collect::<Vec<_>>())
            })?;
            for (&j, (p, lat)) in drafting.iter().zip(props) {
                if lat.is_none() {
                    rows[j].extend_from_slice(&p.tokens[..ks[in_pass[j]].unwrap()]);
                }
                alts[j] = p.alts;
                lats[j] = lat;
            }
            // the trees: each one's nodes best first, then the rows the lines leave taken best first across them
            let line_rows: usize = (0..in_pass.len()).filter(|&j| lats[j].is_none()).map(|j| rows[j].len()).sum();
            let mut grown = Vec::new();
            for (j, lat) in lats.iter().enumerate() {
                let Some(lat) = lat else { continue };
                let t = &mut *parts[in_pass[j]].1;
                let chain = t.lookup.as_ref().map_or(Vec::new(), |l| l.chain(CHAIN_DEPTH));
                t.st.chained += usize::from(!chain.is_empty());
                grown.push((j, self.grow_nodes(lat, rows[j][0], fits[in_pass[j]], &t.sampler, &chain)?));
            }
            let refs: Vec<_> = grown.iter().map(|(_, g)| g).collect();
            let shares =
                if refs.is_empty() { vec![] } else { share(&refs, tree_budget(line_rows, refs.len()), &tree_cost()) };
            let mut trees: Vec<Option<TreeDraft>> = vec![None; in_pass.len()];
            for ((j, g), r) in grown.iter().zip(shares) {
                let t = g.tree(r)?;
                rows[*j] = t.ids.clone();
                trees[*j] = Some(t);
            }
            let draft_s = t0.elapsed().as_secs_f64() / drafting.len() as f64;
            for &j in &drafting {
                parts[in_pass[j]].1.st.draft_s += draft_s;
            }
            return self.verify_merged(parts, on_event, &in_pass, &qs, &at, rows, alts, trees, out);
        }
        let trees = vec![None; in_pass.len()];
        self.verify_merged(parts, on_event, &in_pass, &qs, &at, rows, alts, trees, out)
    }

    /// The rest of a merged cycle: the pass over every sequence's rows (`rows[j]`, a tree when `trees[j]` holds one), each
    /// sequence's verify (the drafts it accepts and its next token), the draft's contexts, the tokens.
    #[allow(clippy::too_many_arguments)]
    fn verify_merged(
        &mut self,
        parts: &mut [(usize, &mut Task)],
        on_event: &mut dyn FnMut(usize, Event),
        in_pass: &[usize],
        qs: &[usize],
        at: &[usize],
        rows: Vec<Vec<u32>>,
        alts: Vec<Vec<u32>>,
        trees: Vec<Option<TreeDraft>>,
        mut out: Vec<Step>,
    ) -> Result<Vec<Step>> {
        let blocks: Vec<&[u32]> = rows.iter().map(|x| &x[..]).collect();
        let shapes: Vec<Option<Vec<[u32; 2]>>> =
            in_pass.iter().zip(&trees).map(|(&g, t)| t.as_ref().map(|t| tree_rows(t, at[g]))).collect();
        let shapes: Vec<Option<&[[u32; 2]]>> = shapes.iter().map(Option::as_deref).collect();
        let t0 = Instant::now();
        self.with_caches(qs, |model, kvs| model.forward_merged_trees(kvs, &blocks, &shapes))?;
        let verify_s = t0.elapsed().as_secs_f64() / qs.len() as f64;
        // each sequence's verify of its line or tree: the drafts it accepts, its next token and the tokens it keeps (a
        // tree's kept rows move to the first rows of its block, in its cache and in the features)
        let mut row0 = Vec::with_capacity(qs.len());
        let mut kept = Vec::with_capacity(qs.len());
        let mut kept_ids: Vec<Vec<u32>> = Vec::with_capacity(qs.len());
        let mut r = 0;
        for (j, &g) in in_pass.iter().enumerate() {
            let (block, k) = (blocks[j], blocks[j].len() - 1);
            row0.push(r);
            if let Some(tr) = &trees[j] {
                let (path, next) = self.walk_tree(tr, r, &mut parts[g].1.sampler);
                let t = &mut *parts[g].1;
                let a = path.len() - 1;
                t.st.verify_s += verify_s;
                t.st.cycles += 1;
                t.st.accepted += a;
                self.select(qs[j])?;
                self.model.keep_path_at(&mut self.kv, at[g], &path, r);
                kept_ids.push(path.iter().map(|&p| tr.ids[p]).collect());
                kept.push((a, next));
            } else {
                let t = &mut *parts[g].1;
                kept.push(if k == 0 {
                    (0, t.sampler.pick(&self.row_logits(r)))
                } else {
                    let (a, next) = self.accept_line(t, block, r);
                    t.st.verify_s += verify_s;
                    t.st.cycles += 1;
                    t.st.accepted += a;
                    t.length.note(a);
                    if a < k {
                        t.st.rejected += 1;
                        t.st.runner_up += usize::from(alts[j].get(a) == Some(&next));
                    }
                    (a, next)
                });
                kept_ids.push(block.to_vec());
            }
            r += block.len();
        }
        // the draft's contexts take the rows each sequence keeps, in one pass for all
        if self.draft.is_some() {
            let t0 = Instant::now();
            let feats = self.model.features().expect("capture").clone();
            self.with_draft_contexts(qs, |d, model, ctxs| {
                let mut parts: Vec<ContextRows> = ctxs
                    .iter_mut()
                    .enumerate()
                    .map(|(j, ctx)| ContextRows { ctx, row0: row0[j], rows: kept[j].0 + 1, pos0: at[in_pass[j]] })
                    .collect();
                d.push_rows(model, (&feats).into(), r, &mut parts)
            })?;
            let context_s = t0.elapsed().as_secs_f64() / qs.len() as f64;
            for &g in in_pass {
                parts[g].1.st.context_s += context_s;
            }
        }
        // the tokens: the accepted drafts, then the next token
        for (j, &g) in in_pass.iter().enumerate() {
            let (q, t) = &mut parts[g];
            let (a, next) = kept[j];
            self.select(*q)?;
            self.kv.len = at[g] + a + 1;
            let ev = &mut |e| on_event(*q, e);
            let ended = self.emit_drafts(t, &kept_ids[j], a, at[g], ev);
            out[g] = t.go_on(ended, next, ev);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A merged pass of up to four sequences fits the 16 rows of a pass, every sequence with its anchor.
    #[test]
    fn a_sequence_whose_room_fails_is_left_out() {
        assert!(room(Ok(true), 0));
        assert!(!room(Ok(false), 1));
        assert!(!room(Err(Error("no memory".into())), 2), "an error leaves it out, it does not end the pass");
    }

    /// Four sequences' trees over candidates of depth 3 (what a merged pass of four drafts), alone and beside lines: the rows
    /// they get fill what is left of the 16 and never more, each tree keeps its root, and a confident sequence its line.
    #[test]
    fn the_trees_of_a_merged_pass_share_its_rows() {
        use crate::draft::tree::{grow, AcceptModel, Shape};
        let acc = AcceptModel::default();
        // sequence g: candidates 10g.. at every depth below 3, the first one's score `sure[g]` above the others
        let sure = [8.0f32, 1.0, 0.5, 0.2];
        let grown: Vec<_> = (0..4)
            .map(|g| {
                let scores = move |_: u32, d: usize| {
                    let toks: Vec<u32> = (0..16).map(|c| (100 * g + 16 * d + c) as u32).collect();
                    let s: Vec<f32> = (0..16).map(|c| if c == 0 { sure[g] } else { -(c as f32) * 0.1 }).collect();
                    Ok((d < 3).then_some((toks, s)))
                };
                grow(scores, g as u32, &acc, 16, &[], &Shape::default()).unwrap()
            })
            .collect();
        let refs: Vec<_> = grown.iter().collect();
        for lines in [0usize, 4, 8] {
            let budget = tree_budget(lines, refs.len());
            let n = share(&refs, budget, &tree_cost());
            assert!(n.iter().all(|&r| r >= 1), "{n:?}: every tree keeps its root");
            assert!(n.iter().sum::<usize>() <= budget && lines + budget <= MAX_ROWS, "{n:?} beside {lines} line rows");
            assert_eq!(n.iter().sum::<usize>(), budget, "{n:?}: a flat cost fills the pass");
            if lines == 0 {
                // (taken best first: the confident sequence's whole line comes before the others' doubtful branches)
                assert!(n[0] >= 4, "{n:?}: the confident sequence keeps its line of 3 drafts");
            }
            for (g, &r) in grown.iter().zip(&n) {
                let t = g.tree(r).unwrap();
                assert!(t.depth.iter().all(|&d| d <= 3), "a tree never goes deeper than its candidates");
                let rows = tree_rows(&t, 1000);
                assert_eq!(rows[0], [1000, 1], "the root at the position, seeing itself");
                for (i, &p) in t.parents.iter().enumerate().skip(1) {
                    assert_eq!(rows[i][1], rows[p as usize][1] | 1 << i, "a row sees its parent's rows and itself");
                    assert_eq!(rows[i][0] as usize, 1000 + t.depth[i]);
                }
            }
        }
        assert_eq!(tree_budget(15, 2), 2, "at least the roots");
    }

    #[test]
    fn the_lines_of_a_merged_pass_fit_its_rows() {
        assert_eq!(drafts_per_seq(1), BLOCK - 1);
        assert_eq!(drafts_per_seq(2), 7);
        assert_eq!(drafts_per_seq(3), 4);
        assert_eq!(drafts_per_seq(4), 3);
        for n in 1..=crate::muse::seqs::MAX_SEQS {
            assert!(n * (drafts_per_seq(n) + 1) <= MAX_ROWS);
        }
    }
}
