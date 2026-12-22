//! Merged passes: the decode cycles of several sequences in one pass of the target ([`Model::forward_merged`]). A
//! decode pass reads every weight once whatever its rows (up to 16), so the sequences that decode together share that
//! read instead of taking turns at it.
//!
//! Without the draft every sequence has one row, its anchor: it gets the token its own decode step gives (the same
//! bits, so the same token, greedy or sampled with its own random numbers). With the draft (every sequence of the pass
//! drafts), each sequence has its anchor and a line of drafts, `16 / sequences - 1` of them at most (4 sequences: 3
//! each); each line is verified as its own line cycle would verify it (greedy: the same tokens as without drafts;
//! sampled: speculative sampling, the same distribution). The draft proposes the lines of all sequences in one block
//! pass and takes their kept rows into their contexts in one pass ([`crate::muse::draft::Draft::propose_blocks`],
//! [`crate::muse::draft::Draft::push_rows`]), each row with the bits of its own sequence's pass.
use std::time::Instant;

use micrinf_engine_common::{Error, Result};

use crate::muse::draft::{Block, ContextRows, BLOCK};
use crate::muse::engine::{room_for_drafts, Engine, Event, ADAPTIVE};
use crate::muse::model::MAX_ROWS;
use crate::muse::task::{Step, Task};

/// Drafts in merged passes (`MICRINF_MUSE_MERGED_DRAFTS=0`: one row per sequence, to compare).
fn merged_drafts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_MUSE_MERGED_DRAFTS").map_or(true, |v| v != "0"))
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
        // the room of each sequence and its drafts (a sequence without room is left out of the pass)
        let (mut ks, mut at) = (vec![None::<usize>; n], vec![0; n]);
        for (g, (q, t)) in parts.iter_mut().enumerate() {
            self.select(*q)?;
            let pos = self.kv.len;
            let want = if lines {
                let k = if t.drafts == ADAPTIVE { t.length.next() } else { t.drafts.min(BLOCK - 1) };
                k.min(drafts_per_seq(n))
            } else {
                0
            };
            let need = (pos + 1 + want).min(self.capacity()).max(pos + 1);
            if !room(self.reserve(need), *q) {
                out[g] = Step::Blocked(need);
                continue;
            }
            ks[g] = Some(room_for_drafts(want, self.kv.capacity, pos));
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
                d.propose_blocks(model, &mut blocks)
            })?;
            let draft_s = t0.elapsed().as_secs_f64() / drafting.len() as f64;
            for (&j, p) in drafting.iter().zip(props) {
                rows[j].extend_from_slice(&p.tokens[..ks[in_pass[j]].unwrap()]);
                alts[j] = p.alts;
                parts[in_pass[j]].1.st.draft_s += draft_s;
            }
        }
        let blocks: Vec<&[u32]> = rows.iter().map(|x| &x[..]).collect();
        let t0 = Instant::now();
        self.with_caches(&qs, |model, kvs| model.forward_merged(kvs, &blocks))?;
        let verify_s = t0.elapsed().as_secs_f64() / qs.len() as f64;
        // each sequence's verify of its line: the drafts it accepts and its next token
        let mut row0 = Vec::with_capacity(qs.len());
        let mut kept = Vec::with_capacity(qs.len());
        let mut r = 0;
        for (j, &g) in in_pass.iter().enumerate() {
            let t = &mut *parts[g].1;
            let (block, k) = (blocks[j], blocks[j].len() - 1);
            row0.push(r);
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
            r += block.len();
        }
        // the draft's contexts take the rows each sequence keeps, in one pass for all
        if self.draft.is_some() {
            let t0 = Instant::now();
            let feats = self.model.features().expect("capture").clone();
            self.with_draft_contexts(&qs, |d, model, ctxs| {
                let mut parts: Vec<ContextRows> = ctxs
                    .iter_mut()
                    .enumerate()
                    .map(|(j, ctx)| ContextRows { ctx, row0: row0[j], rows: kept[j].0 + 1, pos0: at[in_pass[j]] })
                    .collect();
                d.push_rows(model, (&feats).into(), r, &mut parts)
            })?;
            let context_s = t0.elapsed().as_secs_f64() / qs.len() as f64;
            for &g in &in_pass {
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
            let ended = self.emit_drafts(t, blocks[j], a, at[g], ev);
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
