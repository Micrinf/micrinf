// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The lm_head of a decode pass (one row, several rows, one row per sequence) with the presence and script-switch
//! penalties, and the banned tokens and the repetition guard (host side).
//!
use crate::run::repeat::{History, Repeat, MAX_ENTRIES};
use crate::run::*;

impl Engine {
    /// Two-stage lm_head + presence / script-switch penalty + greedy pick of `n` rows of act.mixed -> act.out[2 r ..]
    /// (row r also penalizes the verify drafts pen[1 .. 1 + r], and its script flag is scr[1 + r]).
    pub(crate) fn enc_lm(&self, n: usize) -> Result<()> {
        self.enc_lm_v(n, self.vocab_a)
    }

    /// The lm_head of a batched pass: as [`Engine::enc_lm`], each row with its own penalty words (run/batch.rs).
    pub(crate) fn enc_lm_batch(&self, n: usize) -> Result<()> {
        let b = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
        self.enc_lm_w(n, self.vocab_a, b.words_at())
    }

    /// As [`Engine::enc_lm`] over the first `v` rows of vocabulary A only (MTP drafts: `MICRINF_MTP_VOCAB`).
    pub(crate) fn enc_lm_v(&self, n: usize, v: usize) -> Result<()> {
        let a = &self.act;
        self.enc_lm_w(n, v, (a.pen.ptr, a.scr.ptr, a.gd.ptr, 0))
    }

    /// `words`: (pen, scr, gd, row stride in words; 0: one set for all rows, row m = verify row m).
    pub(crate) fn enc_lm_w(&self, n: usize, v: usize, words: (u64, u64, u64, usize)) -> Result<()> {
        let a = &self.act;
        let nu = n as u32;
        // rotated rows of the final hidden state for the trellis-coded stages (stage 1: region 0, stage 2: region 1)
        let xr1 = self.lm_xr.ptr;
        let xr2 = if self.lm_same_signs { xr1 } else { self.lm_xr.at(64 * H * 4) };
        if n > 64 {
            return Err(Error(format!("lm_head of {n} rows (at most 64)")));
        }
        if let Some(t) = &self.lm1t {
            let rp = TrRotP { x: a.mixed.ptr, sg: t.sg.ptr, out: xr1, xrs: H as i32 };
            self.k("tr_rot_rows", [nu, 1, 1], [256, 1, 1], 0, &rp)?;
            for (o, c) in tr_chunks(n, 8) {
                let p = Lm1tP {
                    w: t.w.ptr,
                    sc: t.sc.ptr,
                    xr: xr1 + (o * H * 4) as u64,
                    y: a.logits.at(o * v * 2),
                    n: v as i32,
                    ldy: v as i32,
                    tn: t.tn,
                };
                let kn = match c {
                    1 => "lm1t_r1",
                    2 => "lm1t_r2",
                    3 => "lm1t_r3",
                    4 => "lm1t_r4",
                    _ => "lm1t_r8",
                };
                self.k(kn, [v.div_ceil(32) as u32, 1, 1], [256, 1, 1], 0, &p)?;
            }
        } else if let Some(w) = &self.lm1h {
            // stage 1 trellis-coded: the FP16 rows of vocabulary A's first v entries
            self.gemv(&HLin { w: w.ptr, n: v, k: H }, a.mixed.ptr, a.logits.ptr, None, n, H, v)?;
        }
        let nb = v.div_ceil(BLOCK);
        let (pen, scr, gd, rs) = words;
        let rs = rs as i32;
        // the token groups: after the Latin bitmap of act.scr (of vocabulary A, not of the `v` of an MTP draft)
        let grp = a.scr.at(scr_row_words(self.vocab_a) * 4);
        let p = PenTopkP {
            approx: a.logits.ptr,
            pen,
            scr,
            gd,
            grp,
            cand: a.cand.ptr,
            v: v as i32,
            prs: rs,
            srs: rs,
            grs: rs,
        };
        self.k("pen_topk", [nb as u32, nu, 1], [256, 1, 1], 0, &p)?;
        let l8 = self.lm8;
        if l8.tn != 0 && (!self.lm_same_signs || self.lm1t.is_none()) {
            let rp = TrRotP { x: a.mixed.ptr, sg: l8.b, out: xr2, xrs: H as i32 };
            self.k("tr_rot_rows", [nu, 1, 1], [256, 1, 1], 0, &rp)?;
        }
        for r in 0..n {
            let (m, idx) = match &a.iota {
                // MICRINF_LM_EXACT=1 (evaluation): every row exact
                Some(io) => (v, io.ptr),
                None => (nb * TOPK, a.cand.at(r * nb * TOPK * 4)),
            };
            if l8.tn != 0 {
                let p = Lm2tP {
                    xr: xr2 + (r * H * 4) as u64,
                    w: l8.w,
                    sc: l8.s,
                    idx,
                    logits: a.logits.at(r * v * 2),
                    m: m as i32,
                    tn: l8.tn as i32,
                };
                self.k("lm2t_scatter", [m.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                continue;
            }
            let p = Q8RowsP {
                x: a.mixed.at(r * H * 2),
                w: l8.w,
                s: l8.s,
                b: l8.b,
                idx,
                logits: a.logits.at(r * v * 2),
                m: m as i32,
            };
            self.k("h_rows_scatter", [m.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
        }
        let p = PenArgmaxP {
            vmap: a.vmap.ptr,
            pen,
            scr,
            gd,
            grp,
            logits: a.logits.ptr,
            out: a.out.ptr,
            v: v as i32,
            vp: v as i32,
            prs: rs,
            srs: rs,
            grs: rs,
        };
        self.k("pen_argmax", [1, nu, 1], [1024, 1, 1], 0, &p)
    }

    /// Uploads the penalty words changed since the last pass (presence bitmap / drafts, script-switch header, banned
    /// tokens and DRY lists).
    pub(crate) fn pen_sync(&mut self) -> Result<()> {
        if self.pen_dirty {
            self.act.pen.write(0, as_bytes(&self.pen_h))?;
            self.pen_dirty = false;
        }
        if self.scr_dirty {
            self.act.scr.write(0, as_bytes(&self.scr_h[..]))?;
            self.scr_dirty = false;
        }
        self.guard_sync()
    }

    // ------------------------------------------------------------------------------------------------- penalty
    /// Starts a new response with presence penalty `p` and script-switch penalty `b` (micrinf-engine engine/script.rs;
    /// 0 = off, also without token texts): clears the bitmap; nothing generated yet, so no row is script-flagged.
    pub fn penalty_reset(&mut self, p: f32, b: f32) {
        let p = if p.is_finite() { p } else { 0.0 };
        let b = if b.is_finite() && self.text.is_some() { b } else { 0.0 };
        if self.pen_on {
            self.pen_h[PEN_HEAD..].fill(0);
        }
        self.pen_h[0] = p.to_bits();
        self.pen_h[1..PEN_HEAD].fill(u32::MAX);
        self.pen_on = p != 0.0;
        self.pen_dirty = true;
        let h = std::array::from_fn(|i| if i == 0 { b.to_bits() } else { 0 });
        if self.scr_h != h {
            self.scr_h = h;
            self.scr_dirty = true;
        }
        self.script = (b != 0.0).then(script::Script::default);
        self.foreign = false;
    }

    /// Turns on the foreign-script penalty of the response [`Engine::penalty_reset`] started (micrinf-engine
    /// engine/script.rs; off when F is 0 or the engine has no token texts). Call it before the response's first token.
    pub fn foreign_set(&mut self, f: script::Foreign) {
        if !(f.penalty.is_finite() && f.penalty != 0.0 && self.text.is_some()) {
            return;
        }
        self.scr_h[1 + SCR_ROWS] = f.penalty.to_bits();
        self.scr_h[2 + SCR_ROWS] = f.weak.to_bits();
        self.scr_h[3 + SCR_ROWS] = f.allow;
        self.scr_dirty = true;
        self.script.get_or_insert_with(script::Script::default).allow(f.allow);
        self.foreign = true;
        self.script_flags(&[]);
    }

    /// Script-switch flags (and foreign-script masks) of the next pass: row m follows the texts of `drafts[..m]` after
    /// the response so far (row 0: the response so far). No effect while the penalty is off.
    pub(crate) fn script_flags(&mut self, drafts: &[u32]) {
        let Some(st) = &self.script else { return };
        let text = &self.text;
        let f: [bool; SCR_ROWS] = st.row_flags(drafts.iter().map(|&d| token_text(text, d)));
        for (w, f) in self.scr_h[1..1 + SCR_ROWS].iter_mut().zip(f) {
            if *w != f as u32 {
                *w = f as u32;
                self.scr_dirty = true;
            }
        }
        if self.foreign {
            let m: [u32; SCR_ROWS] = st.row_masks(drafts.iter().map(|&d| token_text(text, d)));
            if self.scr_h[SCR_MASKS..] != m {
                self.scr_h[SCR_MASKS..].copy_from_slice(&m);
                self.scr_dirty = true;
            }
        }
    }

    /// Vocabulary-A index of a token id (None: not in vocabulary A).
    pub fn vocab_index(&self, token: u32) -> Option<usize> {
        self.pen_rev.get(token as usize).copied().filter(|&i| i >= 0).map(|i| i as usize)
    }

    /// Marks `token` as generated in this response (presence bitmap; the script-switch text state, which sets the
    /// flags of the next pass; the repetition guard's history and the once token, ops/head.rs).
    pub fn penalty_add(&mut self, token: u32) {
        if let Some(st) = &mut self.script {
            st.push(token_text(&self.text, token));
            self.script_flags(&[]);
        }
        self.guard_add(token);
        if !self.pen_on {
            return;
        }
        if let Some(&i) = self.pen_rev.get(token as usize) {
            if i >= 0 {
                let i = i as usize;
                self.pen_h[PEN_HEAD + i / 32] |= 1 << (i % 32);
                self.pen_dirty = true;
            }
        }
    }
}

// ---- banned tokens and the repetition guard
// Banned tokens and the repetition guard (DRY penalty, loop stop) on the CUDA engine: micrinf-engine's
// engine/penalty.rs host side, with the words in a buffer of their own (`act.gd`, read by pen_topk / pen_argmax next
// to the presence words `pen` and the script-switch words `scr`). The rules (which matches count, breakers, exempt
// tokens, the loop stop) are micrinf-engine's engine/repeat.rs, compiled in as is (`engine::repeat`).
//
// | word            | content                                                                              |
// |-----------------|--------------------------------------------------------------------------------------|
// | 0               | banned tokens on ([`Engine::ban_set`]); 0 = off                                      |
// | 1               | the once token: vocabulary-A index (u32::MAX = none)                                 |
// | 2 .. 10         | 8 row flags: row m also bans the once token                                          |
// | 10              | DRY penalty on ([`Engine::repeat_reset`]); 0 = off                                   |
// | 11 .. 19        | 8 row counts: DRY entries of row m (at most 16)                                      |
// | 19 .. 275       | 8 rows x 16 entries (vocabulary-A index, amount as f32 bits): subtracted in row m    |
// | 275 ..          | bitmap over vocabulary A (W words): the tokens banned in this response               |
//
// Banned entries are ranked last in stage 1 of the two-stage lm_head and set to -inf in the final logits: probability
// 0 in greedy and sampled decoding, with MTP too (a draft of a banned token has probability 0 in its verify row, so it
// is always rejected). The once token (`</think>`) is allowed until it is generated and banned after it; its row flags
// follow the drafts like the script-switch flags. The DRY penalty is a per-token constant of the presence penalty's
// kind (s += D), so the two-stage candidate argument holds unchanged; row m's list is computed from the response plus
// the drafts 1..=m ([`History::penalties`]), as plain decoding would, so MTP greedy output equals plain greedy output
// and speculative sampling keeps the penalized distribution. Everything off: the kernels run the previous path, the
// words are not uploaded again.

/// rows with once-token flags and DRY lists (rows past it: never)
const ROWS: usize = 8;
const W_BAN: usize = 0;
const W_ONCE: usize = 1;
const W_ONCE_ROWS: usize = 2;
const W_DRY: usize = W_ONCE_ROWS + ROWS;
const W_DRY_N: usize = W_DRY + 1;
const W_DRY_E: usize = W_DRY_N + ROWS;
/// words before the ban bitmap (GD_BITMAP in head.cuh)
pub(crate) const GD_HEAD: usize = W_DRY_E + ROWS * 2 * MAX_ENTRIES;
const _: () = assert!(GD_HEAD == 275);

/// Host state of the guard words.
pub(crate) struct Guard {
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
    pub(crate) fn new(words: usize) -> Guard {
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
    pub(crate) fn words(&self) -> Vec<u32> {
        let mut w = self.head.clone();
        w.extend_from_slice(&self.map);
        w
    }

    /// Batched decode (run/batch.rs): the head words, the ban bitmap, and whether each changed since the flags
    /// were last cleared.
    pub(crate) fn parts(&self) -> (&[u32], &[u32], bool, bool) {
        (&self.head, &self.map, self.head_dirty, self.map_dirty)
    }
    pub(crate) fn set_dirty(&mut self, on: bool) {
        self.head_dirty = on;
        self.map_dirty = on;
    }

    /// The head words with row `m`'s once flag and DRY list as row 0's (a merged pass's draft row m of a sequence,
    /// whose penalty words are read as row 0: run/merged.rs).
    pub(crate) fn head_as_row0(&self, m: usize) -> Vec<u32> {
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
    pub(crate) fn guard_sync(&mut self) -> Result<()> {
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
    pub(crate) fn guard_add(&mut self, token: u32) {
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
    pub(crate) fn guard_rows(&mut self, drafts: &[u32]) {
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
