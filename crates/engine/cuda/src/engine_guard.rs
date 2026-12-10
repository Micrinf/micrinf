// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Banned tokens and the repetition guard (DRY penalty, loop stop) on the CUDA engine: micrinf-engine's
//! engine/penalty.rs host side, with the words in a buffer of their own (`act.gd`, read by pen_topk / pen_argmax next
//! to the presence words `pen` and the script-switch words `scr`). The rules (which matches count, breakers, exempt
//! tokens, the loop stop) are micrinf-engine's engine/repeat.rs, compiled in as is (`engine::repeat`).
//!
//! | word            | content                                                                              |
//! |-----------------|--------------------------------------------------------------------------------------|
//! | 0               | banned tokens on ([`Engine::ban_set`]); 0 = off                                      |
//! | 1               | the once token: vocabulary-A index (u32::MAX = none)                                 |
//! | 2 .. 10         | 8 row flags: row m also bans the once token                                          |
//! | 10              | DRY penalty on ([`Engine::repeat_reset`]); 0 = off                                   |
//! | 11 .. 19        | 8 row counts: DRY entries of row m (at most 16)                                      |
//! | 19 .. 275       | 8 rows x 16 entries (vocabulary-A index, amount as f32 bits): subtracted in row m    |
//! | 275 ..          | bitmap over vocabulary A (W words): the tokens banned in this response               |
//!
//! Banned entries are ranked last in stage 1 of the two-stage lm_head and set to -inf in the final logits: probability
//! 0 in greedy and sampled decoding, with MTP too (a draft of a banned token has probability 0 in its verify row, so it
//! is always rejected). The once token (`</think>`) is allowed until it is generated and banned after it; its row flags
//! follow the drafts like the script-switch flags. The DRY penalty is a per-token constant of the presence penalty's
//! kind (s += D), so the two-stage candidate argument holds unchanged; row m's list is computed from the response plus
//! the drafts 1..=m ([`History::penalties`]), as plain decoding would, so MTP greedy output equals plain greedy output
//! and speculative sampling keeps the penalized distribution. Everything off: the kernels run the previous path, the
//! words are not uploaded again.
use super::repeat::{History, Repeat, MAX_ENTRIES};
use super::*;

/// rows with once-token flags and DRY lists (rows past it: never)
const ROWS: usize = 8;
const W_BAN: usize = 0;
const W_ONCE: usize = 1;
const W_ONCE_ROWS: usize = 2;
const W_DRY: usize = W_ONCE_ROWS + ROWS;
const W_DRY_N: usize = W_DRY + 1;
const W_DRY_E: usize = W_DRY_N + ROWS;
/// words before the ban bitmap (GD_BITMAP in kernels.cu)
pub(super) const GD_HEAD: usize = W_DRY_E + ROWS * 2 * MAX_ENTRIES;
const _: () = assert!(GD_HEAD == 275);

/// Host state of the guard words.
pub(super) struct Guard {
    /// words [0, GD_HEAD)
    head: Vec<u32>,
    head_dirty: bool,
    /// the ban bitmap (W words) and whether it changed since the upload
    map: Vec<u32>,
    map_dirty: bool,
    /// vocabulary-A indices set in the bitmap
    banned: Vec<usize>,
    /// the once token (token id) and whether it was generated in this response
    once: Option<u32>,
    once_done: bool,
    /// repetition guard of this response and its token history (None: off)
    repeat: Repeat,
    history: Option<History>,
}

impl Guard {
    pub(super) fn new(words: usize) -> Guard {
        let mut head = vec![0u32; GD_HEAD];
        head[W_ONCE] = u32::MAX;
        Guard {
            head,
            head_dirty: false,
            map: vec![0; words],
            map_dirty: false,
            banned: Vec::new(),
            once: None,
            once_done: false,
            repeat: Repeat::default(),
            history: None,
        }
    }

    /// The initial device words (everything off).
    pub(super) fn words(&self) -> Vec<u32> {
        let mut w = self.head.clone();
        w.extend_from_slice(&self.map);
        w
    }

    /// Batched decode (engine_batch.rs): the head words, the ban bitmap, and whether each changed since the flags
    /// were last cleared.
    pub(super) fn parts(&self) -> (&[u32], &[u32], bool, bool) {
        (&self.head, &self.map, self.head_dirty, self.map_dirty)
    }
    pub(super) fn set_dirty(&mut self, on: bool) {
        self.head_dirty = on;
        self.map_dirty = on;
    }

    /// The head words with row `m`'s once flag and DRY list as row 0's (a merged pass's draft row m of a sequence,
    /// whose penalty words are read as row 0: engine_multi.rs).
    pub(super) fn head_as_row0(&self, m: usize) -> Vec<u32> {
        let mut h = self.head.clone();
        let m = m.min(ROWS - 1);
        h[W_ONCE_ROWS] = self.head[W_ONCE_ROWS + m];
        h[W_DRY_N] = self.head[W_DRY_N + m];
        let e = 2 * MAX_ENTRIES;
        h[W_DRY_E..W_DRY_E + e].copy_from_slice(&self.head[W_DRY_E + e * m..W_DRY_E + e * (m + 1)]);
        h
    }

    fn set_head(&mut self, i: usize, v: u32) {
        if self.head[i] != v {
            self.head[i] = v;
            self.head_dirty = true;
        }
    }
}

impl Engine {
    /// Uploads the guard words changed since the last pass.
    pub(super) fn guard_sync(&mut self) -> Result<()> {
        let g = &mut self.guard;
        if g.head_dirty {
            self.act.gd.write(0, as_bytes(&g.head))?;
            g.head_dirty = false;
        }
        if g.map_dirty {
            self.act.gd.write(GD_HEAD * 4, as_bytes(&g.map))?;
            g.map_dirty = false;
        }
        Ok(())
    }

    /// Starts a response whose tokens may not include `ids` (every step), nor `once` after it was generated
    /// (probability 0, greedy and sampled; EOS is never banned). Empty and None: nothing banned (the kernels' previous
    /// path).
    pub fn ban_set(&mut self, ids: &[u32], once: Option<u32>) {
        let eos = self.vocab_index(self.cfg.eos as u32);
        let idx = |t: u32| self.vocab_index(t).filter(|&i| Some(i) != eos);
        let once_i = once.and_then(idx);
        let new: Vec<usize> = ids.iter().filter_map(|&t| idx(t)).collect();
        let g = &mut self.guard;
        if g.banned != new {
            for &i in &g.banned {
                g.map[i / 32] &= !(1 << (i % 32));
            }
            for &i in &new {
                g.map[i / 32] |= 1 << (i % 32);
            }
            g.map_dirty = true;
            g.banned = new;
        }
        g.set_head(W_BAN, (!g.banned.is_empty() || once_i.is_some()) as u32);
        g.set_head(W_ONCE, once_i.map_or(u32::MAX, |i| i as u32));
        for m in 0..ROWS {
            g.set_head(W_ONCE_ROWS + m, 0);
        }
        g.once = once_i.and(once);
        g.once_done = false;
    }

    /// Starts a response with the repetition guard `r` (off when the engine has no token texts): the DRY penalty on
    /// its tokens and the history the loop stop ([`Engine::looped`]) checks.
    pub fn repeat_reset(&mut self, r: Repeat) {
        let on = r.on() && self.text.is_some();
        let g = &mut self.guard;
        g.repeat = r;
        g.history = on.then(History::default);
        g.set_head(W_DRY, (on && r.dry()) as u32);
        for m in 0..ROWS {
            g.set_head(W_DRY_N + m, 0);
        }
    }

    /// The loop stop: Some(description: the pattern's length and repeats, not its text, which is the user's) when the
    /// response ends in a pattern repeated `Repeat::loop_stop` times (engine/repeat.rs).
    pub fn looped(&self) -> Option<String> {
        let g = &self.guard;
        let p = g.history.as_ref()?.looped(g.repeat.loop_stop)?;
        Some(format!("{p}-token pattern repeated {} times", g.repeat.loop_stop))
    }

    /// The repetition guard of this response (the history is on: DRY or loop stop asked and token texts present).
    pub fn repeat_on(&self) -> bool {
        self.guard.history.is_some()
    }

    /// `token` was generated: the history and the once token; the rows of the next pass follow (no drafts).
    pub(super) fn guard_add(&mut self, token: u32) {
        if self.guard.history.is_none() && self.guard.once.is_none() {
            return;
        }
        if let Some(h) = &mut self.guard.history {
            h.push(token, token_text(&self.text, token));
        }
        let g = &mut self.guard;
        if g.once == Some(token) && !g.once_done {
            // banned from now on: every row's flag, and the bitmap
            g.once_done = true;
            if let Some(i) = self.pen_rev.get(token as usize).copied().filter(|&i| i >= 0).map(|i| i as usize) {
                g.map[i / 32] |= 1 << (i % 32);
                g.map_dirty = true;
                g.banned.push(i);
            }
        }
        self.guard_rows(&[]);
    }

    /// Once-token flags and DRY lists of a pass whose row m follows `drafts[..m]` (row 0: the response so far; rows
    /// past the drafts see all of them).
    pub(super) fn guard_rows(&mut self, drafts: &[u32]) {
        if let Some(o) = self.guard.once {
            for m in 0..ROWS {
                let f = self.guard.once_done || drafts[..m.min(drafts.len())].contains(&o);
                self.guard.set_head(W_ONCE_ROWS + m, f as u32);
            }
        }
        if self.guard.head[W_DRY] == 0 {
            return;
        }
        let Some(h) = self.guard.history.as_ref() else { return };
        let text = &self.text;
        let d: Vec<(u32, &[u8])> = drafts.iter().map(|&t| (t, token_text(text, t))).collect();
        let lists: Vec<Vec<(u32, f32)>> =
            (0..=d.len().min(ROWS - 1)).map(|m| h.penalties(&self.guard.repeat, &d[..m])).collect();
        for m in 0..ROWS {
            let list = &lists[m.min(lists.len() - 1)];
            let e0 = W_DRY_E + 2 * MAX_ENTRIES * m;
            let mut n = 0;
            for &(t, a) in list {
                // a token outside vocabulary A is never produced: nothing to penalize
                if let Some(i) = self.pen_rev.get(t as usize).copied().filter(|&i| i >= 0) {
                    self.guard.set_head(e0 + 2 * n, i as u32);
                    self.guard.set_head(e0 + 2 * n + 1, a.to_bits());
                    n += 1;
                }
            }
            self.guard.set_head(W_DRY_N + m, n as u32);
        }
    }
}
