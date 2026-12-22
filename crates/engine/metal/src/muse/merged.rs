//! Merged passes: the decode cycles of several sequences in one pass of the target ([`Model::forward_merged`]). A
//! decode pass reads every weight once whatever its rows (up to 16), so the sequences that decode together share that
//! read instead of taking turns at it.
//!
//! Without the draft every sequence has one row, its anchor: it gets the token its own decode step gives (the same
//! bits, so the same token, greedy or sampled with its own random numbers). With the draft (every sequence of the pass
//! drafts), each sequence has its anchor and a line of drafts, `16 / sequences - 1` of them at most (4 sequences: 3
//! each); each line is verified as its own line cycle would verify it (greedy: the same tokens as without drafts;
//! sampled: speculative sampling, the same distribution). The draft's passes stay one per sequence (the draft is small).
use std::time::Instant;

use micrinf_engine_common::{Error, Result};

use crate::muse::draft::BLOCK;
use crate::muse::engine::{room_for_drafts, Engine, Event, ADAPTIVE};
use crate::muse::model::MAX_ROWS;
use crate::muse::task::{Step, Task};

/// Drafts in merged passes (`MICRINF_MUSE_MERGED_DRAFTS=0`: one row per sequence, to compare).
fn merged_drafts() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("MICRINF_MUSE_MERGED_DRAFTS").map_or(true, |v| v != "0"))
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
        // the rows of each sequence that has room: its anchor and its drafts
        let mut rows: Vec<Option<Vec<u32>>> = vec![None; n];
        let (mut alts, mut at): (Vec<Vec<u32>>, Vec<usize>) = (vec![Vec::new(); n], vec![0; n]);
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
            if !self.reserve(need)? {
                out[g] = Step::Blocked(need);
                continue;
            }
            let k = room_for_drafts(want, self.kv.capacity, pos);
            let anchor = t.anchor().expect("checked");
            let mut block = vec![anchor];
            if k > 0 {
                let t0 = Instant::now();
                let d = self.draft.as_mut().expect("checked");
                let prop = d.propose(&mut self.model, anchor, pos, k)?;
                block.extend_from_slice(&prop.tokens[..k]);
                alts[g] = prop.alts;
                t.st.draft_s += t0.elapsed().as_secs_f64();
            }
            rows[g] = Some(block);
            at[g] = pos;
        }
        let in_pass: Vec<usize> = (0..n).filter(|&g| rows[g].is_some()).collect();
        if in_pass.is_empty() {
            return Ok(out);
        }
        let qs: Vec<usize> = in_pass.iter().map(|&g| parts[g].0).collect();
        let blocks: Vec<&[u32]> = in_pass.iter().map(|&g| rows[g].as_deref().unwrap()).collect();
        let t0 = Instant::now();
        self.with_caches(&qs, |model, kvs| model.forward_merged(kvs, &blocks))?;
        let verify_s = t0.elapsed().as_secs_f64() / qs.len() as f64;
        let mut row0 = 0;
        for (j, &g) in in_pass.iter().enumerate() {
            let (q, t) = &mut parts[g];
            let block = blocks[j];
            self.select(*q)?;
            let ev = &mut |e| on_event(*q, e);
            let k = block.len() - 1;
            out[g] = if k == 0 {
                if let Some(d) = &mut self.draft {
                    let feats = self.model.features().expect("capture").clone();
                    let from = crate::device::gpu::Arg { buf: &feats, offset: row0 * self.model.feature_row_bytes() };
                    d.push_context_from(&mut self.model, from, 1, at[g])?;
                }
                let next = t.sampler.pick(&self.row_logits(row0));
                t.go_on(None, next, ev)
            } else {
                let (a, next) = self.accept_line(t, block, row0);
                t.st.verify_s += verify_s;
                t.st.cycles += 1;
                t.st.accepted += a;
                t.length.note(a);
                if a < k {
                    t.st.rejected += 1;
                    t.st.runner_up += usize::from(alts[g].get(a) == Some(&next));
                }
                self.kv.len = at[g] + a + 1;
                let ended = self.emit_accepted(t, block, a, at[g], row0, ev)?;
                t.go_on(ended, next, ev)
            };
            row0 += block.len();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A merged pass of up to four sequences fits the 16 rows of a pass, every sequence with its anchor.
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
