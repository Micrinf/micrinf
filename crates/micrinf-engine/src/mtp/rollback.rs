//! Rollback rules of a speculative verify pass (the reference `Model::spec_commit` and the spec paths of
//! `deltanet`, `ple`, `attention`, `hidden`), as pure functions the engine applies to its buffers. A verify pass
//! consumes S tokens ids[0..S) at positions pos0..pos0+S; `commit(keep)` must leave every state as if only
//! ids[0..keep) had been consumed.
//!
//! | state | kept during verify | after commit(keep) |
//! |---|---|---|
//! | DeltaNet state + conv state (30 layers) | the state after each token t (S copies: the fused `kDeltaStep` run token by token, input state t-1 -> output slot t) | slot keep - 1 ([`state_slot`]) |
//! | attention K/V, indexer keys (10 layers) | KV offset before the pass `off0` (rows off0.. written) | offset off0 + keep ([`kv_offset_after`]); rows past it are stale and overwritten later |
//! | indexer group keys | groups done `ng_done` | min(ng_done, offset / ratio) ([`groups_done_after`]): a group completed by a rejected token is recomputed |
//! | PLE conv state (layer 1) | state before the pass (Lc = 9 rows) + the pass's S new conv input rows | last Lc rows of [prev; rows[..keep]] ([`ple_conv_after`]) |
//! | n-gram context (last n - 1 = 2 tokens) | context before the pass | last n - 1 of [ctx0; ids[..keep]] ([`ngram_ctx_after`]) |
//! | MTP cache | (drafter) offset before chained drafts | rewound before verify; then one row per accepted position |
//!
//! The DeltaNet states need no copy when the engine keeps S + 1 state slots per layer and swaps the "current" index
//! ([`StateSlots`]); the PLE conv state is 9 x 8192 fp16 (144 KiB): a host copy between command buffers is enough.

/// Which per-token state slot (0-based, slot t = state after ids[t]) becomes current after keeping `keep` tokens.
pub fn state_slot(keep: usize) -> usize {
    assert!(keep >= 1, "keep >= 1 (the first verify token is always the base's own)");
    keep - 1
}

/// KV offset after the commit.
pub fn kv_offset_after(off0: usize, keep: usize) -> usize {
    off0 + keep
}

/// Indexer groups that stay valid: those completed by kept tokens only.
pub fn groups_done_after(ng_done: usize, offset: usize, ratio: usize) -> usize {
    ng_done.min(offset / ratio)
}

/// n-gram context (the last `n1` = ngram - 1 token ids) after keeping ids[..keep], from the context before the pass.
pub fn ngram_ctx_after(ctx0: &[i64], ids: &[u32], keep: usize, n1: usize) -> Vec<i64> {
    let mut hist: Vec<i64> = ctx0.to_vec();
    hist.extend(ids[..keep].iter().map(|&t| t as i64));
    let s = hist.len().saturating_sub(n1);
    hist[s..].to_vec()
}

/// PLE conv state after keeping `keep` of the pass's conv input rows: the last `lc` rows of [prev (lc rows); rows[..keep]]
/// (rows of `width` elements, row-major).
pub fn ple_conv_after<T: Copy>(prev: &[T], rows: &[T], keep: usize, lc: usize, width: usize) -> Vec<T> {
    assert_eq!(prev.len(), lc * width, "prev: lc rows");
    assert!(rows.len() >= keep * width, "rows: at least keep rows");
    let mut cin: Vec<T> = Vec::with_capacity((lc + keep) * width);
    cin.extend_from_slice(prev);
    cin.extend_from_slice(&rows[..keep * width]);
    cin[keep * width..].to_vec()
}

/// Per-layer recurrent state slots without copies: `slots` buffers per layer (>= S + 1); `cur` holds the committed
/// state. A verify pass of S tokens reads slot `cur` for token 0 and writes token t's state to slot
/// `scratch(t)`; commit(keep) makes `scratch(keep - 1)` current.
#[derive(Clone, Debug)]
pub struct StateSlots {
    pub slots: usize,
    pub cur: usize,
}

impl StateSlots {
    pub fn new(slots: usize) -> Self {
        assert!(slots >= 2);
        StateSlots { slots, cur: 0 }
    }
    /// slot written by verify token t (never the current one while t < slots - 1)
    pub fn scratch(&self, t: usize) -> usize {
        assert!(t < self.slots - 1, "verify pass longer than the slots allow");
        (self.cur + 1 + t) % self.slots
    }
    /// slot read by verify token t
    pub fn input(&self, t: usize) -> usize {
        if t == 0 {
            self.cur
        } else {
            self.scratch(t - 1)
        }
    }
    pub fn commit(&mut self, keep: usize) {
        self.cur = self.scratch(state_slot(keep));
    }
}

/// Everything a verify pass records for its commit (host side; the per-token states live in the engine's buffers).
#[derive(Clone, Debug, Default)]
pub struct SpecLog {
    /// KV offset (tokens consumed) before the pass
    pub off0: usize,
    /// n-gram context before the pass
    pub ctx0: Vec<i64>,
    /// indexer groups done before the pass (per attention layer, the same for all)
    pub ng_done0: usize,
    /// tokens of the pass
    pub ids: Vec<u32>,
}

impl SpecLog {
    pub fn begin(off0: usize, ctx0: &[i64], ng_done0: usize, ids: &[u32]) -> Self {
        SpecLog { off0, ctx0: ctx0.to_vec(), ng_done0, ids: ids.to_vec() }
    }
    /// (new offset, new n-gram context, groups done) after keeping `keep` tokens
    pub fn commit(&self, keep: usize, n1: usize, ratio: usize, ng_done_now: usize) -> (usize, Vec<i64>, usize) {
        assert!(keep >= 1 && keep <= self.ids.len());
        let off = kv_offset_after(self.off0, keep);
        (off, ngram_ctx_after(&self.ctx0, &self.ids, keep, n1), groups_done_after(ng_done_now, off, ratio))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_ctx() {
        assert_eq!(ngram_ctx_after(&[5, 6], &[7, 8, 9], 1, 2), vec![6, 7]);
        assert_eq!(ngram_ctx_after(&[5, 6], &[7, 8, 9], 3, 2), vec![8, 9]);
        assert_eq!(ngram_ctx_after(&[], &[7, 8, 9], 1, 2), vec![7]);
    }

    #[test]
    fn ple_conv() {
        // lc 3 rows of width 2
        let prev = [1, 1, 2, 2, 3, 3];
        let rows = [4, 4, 5, 5, 6, 6];
        assert_eq!(ple_conv_after(&prev, &rows, 1, 3, 2), vec![2, 2, 3, 3, 4, 4]);
        assert_eq!(ple_conv_after(&prev, &rows, 3, 3, 2), vec![4, 4, 5, 5, 6, 6]);
    }

    #[test]
    fn slots_never_overwrite_current() {
        let mut s = StateSlots::new(4);
        for keep in [1, 3, 2, 1, 3, 3] {
            let cur = s.cur;
            for t in 0..3 {
                assert_ne!(s.scratch(t), cur);
                if t > 0 {
                    assert_eq!(s.input(t), s.scratch(t - 1));
                }
            }
            let want = s.scratch(keep - 1);
            s.commit(keep);
            assert_eq!(s.cur, want);
        }
    }

    #[test]
    fn groups() {
        assert_eq!(groups_done_after(10, 41, 4), 10);
        assert_eq!(groups_done_after(11, 43, 4), 10); // group 10 (tokens 40..43) completed by a rejected token
    }
}
