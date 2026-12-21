//! The lm_head's two stages for one row, several rows and merged rows, and the response penalties (presence, script
//! switch, ban, DRY): their state and the inputs of the lm_head kernels.
use crate::qwen4::ops::dense::*;
use crate::qwen4::run::repeat::{History, Repeat, MAX_ENTRIES};
use crate::qwen4::run::script::{latin_initial, token_group, Foreign, Script};
use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;
use std::mem::swap;

/// words before the bitmap
pub(crate) const HEAD: usize = 16;
/// verify drafts that fit in the header
pub(crate) const MAX_DRAFTS: usize = HEAD - 1;
/// rows with a script-switch / once-token flag, DRY entries and a path mask (rows past it: never penalized, never
/// ban the once token); the kernels' FL. Verify passes stay within it: chains have at most MAX_DRAFTS + 1 rows, trees
/// at most TREE_MAX_ROWS.
const FLAGS: usize = 16;
const _: () = assert!(crate::qwen4::run::TREE_MAX_ROWS <= FLAGS && crate::qwen4::run::VERIFY_BLOCK_ROWS <= FLAGS);

/// Presence penalty (OpenAI / vLLM semantics): every token id generated at least once in the current response
/// (thinking + answer, not the prompt) has `P` subtracted from its logit before temperature / top-k / top-p and
/// before the greedy pick.
///
/// State: one GPU buffer of u32 words, written by the host between steps (the GPU is idle then):
///
/// | words       | content                                                                                    |
/// |-------------|--------------------------------------------------------------------------------------------|
/// | 0           | `P` (f32 bits); 0 = off: the kernels are then exactly the unpenalized ones                 |
/// | 1 .. 16     | verify drafts: vocabulary-A index of the input of verify row 1 + e (u32::MAX = none)       |
/// | 16 ..       | bitmap over vocabulary A (V bits = W = ceil(V / 32) words): tokens generated in this response |
/// | 16 + W      | allowed-token mask on (constrained decoding, [`Engine::mask_set`]); 0 = off                |
/// | 17 + W ..   | bitmap over vocabulary A (W words): the tokens allowed at the next step                    |
/// | 17 + 2W     | script-switch penalty `B` (f32 bits); 0 = off                                              |
/// | 18 + 2W ..  | 16 row flags: row m penalizes the Latin-initial tokens (engine/script.rs)                  |
/// | 34 + 2W ..  | bitmap over vocabulary A (W words): the Latin-initial tokens (static, from the tokenizer)   |
/// | 34 + 3W     | banned tokens on ([`Engine::ban_set`]); 0 = off                                            |
/// | 35 + 3W     | the once token: vocabulary-A index (u32::MAX = none)                                       |
/// | 36 + 3W ..  | 16 row flags: row m also bans the once token                                               |
/// | 52 + 3W ..  | bitmap over vocabulary A (W words): the tokens banned in this response                     |
/// | 52 + 4W     | DRY penalty on ([`Engine::repeat_reset`]); 0 = off                                         |
/// | 53 + 4W ..  | 16 row counts: DRY entries of row m (at most 16)                                           |
/// | 69 + 4W ..  | 16 rows x 16 entries (vocabulary-A index, amount as f32 bits): subtracted in row m (repeat.rs) |
/// | 581 + 4W .. | 16 row path masks: row m penalizes the drafts e (words 1 + e) whose bit e is set           |
/// | 597 + 4W    | foreign-script penalty `F` (f32 bits); 0 = off                                             |
/// | 598 + 4W    | its weaker amount `Fw` (f32 bits) for the allowed groups                                   |
/// | 599 + 4W    | the allowed groups (the request's own scripts): they get `Fw` instead of `F`               |
/// | 600 + 4W .. | 16 row masks: row m penalizes the tokens of the groups whose bit is set (engine/script.rs) |
/// | 616 + 4W .. | 4 bits per vocabulary-A entry (ceil(V / 8) words): the script group the token starts (static) |
///
/// Row m of a chain pass sees the bitmap plus drafts 1..=m (a decode step is row 0: the bitmap only); a row of a tree
/// pass (run/tree.rs) the drafts on its path. The bitmap holds the emitted tokens only, so rejected drafts are never
/// recorded.
///
/// Where it applies (the two-stage lm_head, see `Engine::enc_lm` / `vlm`): `head_penalty_topk` ranks the 4-bit stage-1
/// scores after the penalty (approx - P for penalized entries), the exact INT8 rows are scattered over the candidates
/// unchanged, and `head_penalty_argmax` subtracts P from every penalized entry of the final logits (exact or
/// approximate) in place before the argmax. Since the same constant shift is applied to the coarse and the exact score
/// of a token, the candidate set is the per-block top 64 of the penalized coarse scores, i.e. the two-stage head run on
/// the penalized logit vector: the final top-k is what a full-vocabulary penalized top-k gives under the same condition
/// as without a penalty (4-bit error below the gap between a block's k-th and 65th score), and every token of it
/// carries its exact INT8 logit. Penalizing only the final logits would not: tokens that enter the top-k because
/// penalized ones drop out (a block whose unpenalized top 64 is mostly penalized tokens) would not be candidates, and
/// would be ranked and sampled with their 4-bit approximations (tests/penalty_kernels.rs builds such a case).
///
/// The allowed-token mask works the same way: `head_penalty_topk` ranks a disallowed entry below every allowed one, so
/// the stage-1 candidates are the per-block top 64 of the allowed entries (each with its exact INT8 logit after stage
/// 2), and `head_penalty_argmax` sets every disallowed entry of the final logits to -inf before the argmax: neither the
/// greedy pick nor the host's sampling (which reads these logits) can choose a disallowed token. The mask is written by
/// the host before each step (decode steps only: constrained generations do not use MTP, see backend.rs).
///
/// The script-switch penalty (engine/script.rs) is one more constant shift of the same kind: `B` is added to the
/// shift of every Latin-initial entry of a row whose flag is set (both kernels: s = P if presence-penalized, + B if
/// Latin; fp16(float(x) - s)), so the candidate argument above holds for it unchanged. The host sets the flag of row
/// 0 from the text state after every emitted token, and before a verify pass the flag of row m from the state after
/// the drafts 1..=m, so every row sees the flag plain decoding would see at that position.
///
/// Banned tokens (special tokens a chat response must not contain, chosen by the server) are disallowed entries of
/// the same kind as the mask's, in every step and every row: probability 0 in greedy and sampled decoding, with MTP
/// too (a draft of a banned token has probability 0 in its verify row, so it is always rejected). The once token
/// (`</think>`) is allowed until it is generated and banned after it: its row flags are set like the script-switch
/// flags (row m: generated before the pass or among the drafts 1..=m).
///
/// The foreign-script penalty (engine/script.rs) is another shift of the same kind: `F` (`Fw` for an allowed group) is
/// added to the shift of every entry whose group (4 bits, from the tokenizer) has its bit set in the row's mask; the
/// host sets the masks as the script-switch flags.
///
/// The DRY penalty (engine/repeat.rs) is a per-token constant of the same kind: row m subtracts the amount of each of
/// its entries (s += D), computed by the host from the response plus the drafts 1..=m.
pub(crate) struct Penalty {
    pub(crate) buf: Buffer,
    /// token id -> vocabulary-A index (-1: not in vocabulary A)
    rev: Vec<i32>,
    /// vocabulary-A index -> token id
    vmap: Vec<i32>,
    /// vocabulary-A index of EOS (allowed when a mask allows no vocabulary-A token)
    eos: usize,
    words: usize,
    /// a penalty is set (bitmap words may be non-zero)
    on: bool,
    /// token id -> text bytes (None: no tokenizer given, the script-switch penalty stays off)
    text: Option<TokenBytes>,
    /// text state of the response while the script-switch or the foreign-script penalty is on
    script: Option<Script>,
    /// the foreign-script penalty is on
    foreign: bool,
    /// vocabulary-A indices set in the ban bitmap
    banned: Vec<usize>,
    /// the once token (token id) and whether it was generated in this response
    once: Option<u32>,
    once_done: bool,
    /// repetition guard of this response and its token history (None: off)
    repeat: Repeat,
    history: Option<History>,
}

impl Penalty {
    pub(crate) fn new(
        gpu: &Gpu,
        vocab_map: &[i32],
        vocab: usize,
        eos: i64,
        text: Option<TokenBytes>,
    ) -> Result<Penalty> {
        let words = vocab_map.len().div_ceil(32);
        let fw = HEAD + 4 * words + 5 + 4 * FLAGS + 2 * FLAGS * MAX_ENTRIES;
        let mut init = vec![0u32; fw + 3 + FLAGS + vocab_map.len().div_ceil(8)];
        init[1..HEAD].fill(u32::MAX);
        if let Some(tb) = &text {
            let lat = &mut init[HEAD + 2 * words + 2 + FLAGS..];
            for (i, &t) in vocab_map.iter().enumerate() {
                if tb.0.get(t as usize).is_some_and(|b| latin_initial(b)) {
                    lat[i / 32] |= 1 << (i % 32);
                }
            }
            let groups = &mut init[fw + 3 + FLAGS..];
            for (i, &t) in vocab_map.iter().enumerate() {
                let g = tb.0.get(t as usize).map_or(0, |b| token_group(b)) as u32;
                groups[i / 8] |= g << (4 * (i % 8));
            }
        }
        let mut rev = vec![-1i32; vocab.max(1)];
        for (i, &t) in vocab_map.iter().enumerate() {
            if t >= 0 && (t as usize) < rev.len() {
                rev[t as usize] = i as i32;
            }
        }
        let eos = vocab_map.iter().position(|&t| t as i64 == eos).unwrap_or(0);
        Ok(Penalty {
            buf: gpu.buffer_from(&init)?,
            rev,
            vmap: vocab_map.to_vec(),
            eos,
            words,
            on: false,
            text,
            script: None,
            foreign: false,
            banned: Vec::new(),
            once: None,
            once_done: false,
            repeat: Repeat::default(),
            history: None,
        })
    }

    /// A penalty state for another sequence (context/seq.rs): same vocabulary and texts, nothing set.
    pub(crate) fn fresh(&self, gpu: &Gpu) -> Result<Penalty> {
        let eos = self.vmap.get(self.eos).copied().unwrap_or(0) as i64;
        Penalty::new(gpu, &self.vmap, self.rev.len(), eos, self.text.clone())
    }

    /// word of the DRY flag (then the row counts and the row entries)
    fn dry_word(&self) -> usize {
        self.ban_word() + 2 + FLAGS + self.words
    }

    /// word of the row path masks (after the DRY entries)
    fn mask_word(&self) -> usize {
        self.dry_word() + 1 + FLAGS + 2 * MAX_ENTRIES * FLAGS
    }

    /// word of the foreign-script penalty F (then Fw, the allowed groups, the row masks and the token groups)
    fn foreign_word(&self) -> usize {
        self.mask_word() + FLAGS
    }

    /// vocabulary-A index of `token` (u32::MAX: outside vocabulary A)
    fn vidx(&self, token: u32) -> u32 {
        match self.rev.get(token as usize) {
            Some(&i) if i >= 0 => i as u32,
            _ => u32::MAX,
        }
    }

    /// DRY entries of row `m` of a pass when the row follows `drafts` (the response so far, then these).
    fn set_dry_row(&self, m: usize, drafts: &[u32]) {
        let Some(h) = self.history.as_ref().filter(|_| self.repeat.dry()) else { return };
        let dw = self.dry_word();
        let w = self.words();
        let d: Vec<(u32, &[u8])> = drafts.iter().map(|&t| (t, self.bytes(t))).collect();
        let list = h.penalties(&self.repeat, &d);
        let e0 = dw + 1 + FLAGS + 2 * MAX_ENTRIES * m;
        let mut n = 0;
        for &(t, a) in &list {
            if let Some(&i) = self.rev.get(t as usize).filter(|&&i| i >= 0) {
                w[e0 + 2 * n] = i as u32;
                w[e0 + 2 * n + 1] = a.to_bits();
                n += 1;
            }
        }
        w[dw + 1 + m] = n as u32;
    }

    /// DRY entries of a pass whose row m follows `drafts[..m]` (row 0: the response so far).
    fn set_dry(&self, drafts: &[u32]) {
        let Some(h) = self.history.as_ref().filter(|_| self.repeat.dry()) else { return };
        let dw = self.dry_word();
        let w = self.words();
        let d: Vec<(u32, &[u8])> = drafts.iter().map(|&t| (t, self.bytes(t))).collect();
        for m in 0..FLAGS {
            // rows past the drafts see all of them (the same list)
            if m <= d.len() {
                let list = h.penalties(&self.repeat, &d[..m.min(d.len())]);
                let e0 = dw + 1 + FLAGS + 2 * MAX_ENTRIES * m;
                let mut n = 0;
                for &(t, a) in &list {
                    // a token outside vocabulary A is never produced: nothing to penalize
                    if let Some(&i) = self.rev.get(t as usize).filter(|&&i| i >= 0) {
                        w[e0 + 2 * n] = i as u32;
                        w[e0 + 2 * n + 1] = a.to_bits();
                        n += 1;
                    }
                }
                w[dw + 1 + m] = n as u32;
            } else {
                w.copy_within(dw + 1 + m - 1..dw + 1 + m, dw + 1 + m);
                let e = dw + 1 + FLAGS + 2 * MAX_ENTRIES * m;
                w.copy_within(e - 2 * MAX_ENTRIES..e, e);
            }
        }
    }

    /// word of the ban flag (then the once token, its row flags and the ban bitmap)
    fn ban_word(&self) -> usize {
        HEAD + 3 * self.words + 2 + FLAGS
    }

    /// Once-token flags of a pass whose row m follows `drafts[..m]` (row 0: generated so far).
    fn set_ban_flags(&self, drafts: &[u32]) {
        let Some(o) = self.once else { return };
        let f0 = self.ban_word() + 2;
        for (m, w) in self.words()[f0..f0 + FLAGS].iter_mut().enumerate() {
            *w = (self.once_done || drafts[..m.min(drafts.len())].contains(&o)) as u32;
        }
    }

    /// word of the script-switch penalty B (then the row flags)
    fn script_word(&self) -> usize {
        HEAD + 2 * self.words + 1
    }

    fn bytes(&self, token: u32) -> &[u8] {
        bytes(&self.text, token)
    }

    /// Row flags (and foreign-script masks) of a pass whose row m follows `drafts[..m]` (row 0: the text so far).
    fn set_flags(&self, drafts: &[u32]) {
        let Some(s) = &self.script else { return };
        let f0 = self.script_word() + 1;
        let flags: [bool; FLAGS] = s.row_flags(drafts.iter().map(|&d| self.bytes(d)));
        for (w, f) in self.words()[f0..f0 + FLAGS].iter_mut().zip(flags) {
            *w = f as u32;
        }
        if self.foreign {
            let f0 = self.foreign_word() + 3;
            let masks: [u32; FLAGS] = s.row_masks(drafts.iter().map(|&d| self.bytes(d)));
            self.words()[f0..f0 + FLAGS].copy_from_slice(&masks);
        }
    }

    /// The penalty words in the shared GPU buffer (interior mutability of GPU memory, as `Buffer::as_mut_slice`).
    #[allow(clippy::mut_from_ref)]
    fn words(&self) -> &mut [u32] {
        // SAFETY: written only between GPU passes (synchronous decode / verify)
        unsafe { self.buf.as_mut_slice::<u32>() }
    }
}

/// See [`Engine::loop_probe`].
pub struct LoopProbe {
    history: History,
    reps: u32,
    text: Option<TokenBytes>,
}

impl LoopProbe {
    /// Records `token` as emitted; true when the response now ends in a loop ([`Engine::looped`] after it).
    pub fn push(&mut self, token: u32) -> bool {
        self.history.push(token, bytes(&self.text, token));
        self.history.looped(self.reps).is_some()
    }
}

fn bytes(text: &Option<TokenBytes>, token: u32) -> &[u8] {
    text.as_ref().and_then(|t| t.0.get(token as usize)).map(|b| &b[..]).unwrap_or(&[])
}

impl Engine {
    /// Starts a response with presence penalty `p` and script-switch penalty `b` (engine/script.rs; 0 = off, also
    /// when the engine has no token texts): no token generated yet.
    pub fn penalty_reset(&mut self, p: f32, b: f32) {
        let p = if p.is_finite() { p } else { 0.0 };
        let b = if b.is_finite() && self.pen.text.is_some() { b } else { 0.0 };
        let pen = &mut self.pen;
        let w = pen.words();
        if pen.on {
            w[HEAD..HEAD + pen.words].fill(0);
        }
        w[0] = p.to_bits();
        w[1..HEAD].fill(u32::MAX);
        let sw = pen.script_word();
        w[sw] = b.to_bits();
        w[sw + 1..sw + 1 + FLAGS].fill(0);
        let fw = pen.foreign_word();
        w[fw..fw + 3 + FLAGS].fill(0);
        pen.on = p != 0.0;
        pen.script = (b != 0.0).then(Script::default);
        pen.foreign = false;
    }

    /// Turns on the foreign-script penalty of the response [`Engine::penalty_reset`] started (engine/script.rs; off
    /// when F is 0 or the engine has no token texts). Call it before the response's first token.
    pub fn foreign_set(&mut self, f: Foreign) {
        let pen = &mut self.pen;
        if !(f.penalty.is_finite() && f.penalty != 0.0 && pen.text.is_some()) {
            return;
        }
        let fw = pen.foreign_word();
        let w = pen.words();
        w[fw] = f.penalty.to_bits();
        w[fw + 1] = f.weak.to_bits();
        w[fw + 2] = f.allow;
        pen.script.get_or_insert_with(Script::default).allow(f.allow);
        pen.foreign = true;
    }

    /// Records `token` as generated in this response (no effect when the penalty is off or the token is outside
    /// vocabulary A, which the lm_head never produces), and in the text state of the script-switch penalty (the
    /// flag of the next step).
    pub fn penalty_add(&mut self, token: u32) {
        let pen = &mut self.pen;
        if let Some(h) = &mut pen.history {
            h.push(token, bytes(&pen.text, token));
            pen.set_dry(&[]);
        }
        if let Some(s) = &mut pen.script {
            s.push(bytes(&pen.text, token));
            pen.set_flags(&[]);
        }
        if pen.once == Some(token) && !pen.once_done {
            // banned from now on: every row's flag, and the bitmap (so a mask that allows only it falls back to EOS)
            pen.once_done = true;
            pen.set_ban_flags(&[]);
            let i = pen.rev[token as usize] as usize;
            pen.words()[pen.ban_word() + 2 + FLAGS + i / 32] |= 1 << (i % 32);
            pen.banned.push(i);
        }
        let pen = &self.pen;
        if !pen.on {
            return;
        }
        if let Some(&i) = pen.rev.get(token as usize) {
            if i >= 0 {
                let i = i as usize;
                pen.words()[HEAD + i / 32] |= 1 << (i % 32);
            }
        }
    }

    /// Starts a response with the repetition guard `r` (engine/repeat.rs; off when the engine has no token texts):
    /// the DRY penalty on its tokens and the history the loop stop ([`Engine::looped`]) checks.
    pub fn repeat_reset(&mut self, r: Repeat) {
        let pen = &mut self.pen;
        let on = r.on() && pen.text.is_some();
        pen.repeat = r;
        pen.history = on.then(History::default);
        let dw = pen.dry_word();
        let w = pen.words();
        w[dw] = (on && r.dry()) as u32;
        w[dw + 1..dw + 1 + FLAGS].fill(0);
    }

    /// A copy of the loop stop's state ([`Engine::looped`]) that tokens can be pushed to ahead of the engine: a
    /// speculative cycle stops emitting at the token plain decoding would stop at (None: loop stop off).
    pub fn loop_probe(&self) -> Option<LoopProbe> {
        let pen = &self.pen;
        let h = pen.history.as_ref().filter(|_| pen.repeat.loop_stop > 0)?;
        Some(LoopProbe { history: h.clone(), reps: pen.repeat.loop_stop, text: pen.text.clone() })
    }

    /// The loop stop: Some(description: the pattern's length and repeats, not its text, which is the user's) when the
    /// response ends in a pattern repeated `Repeat::loop_stop` times (engine/repeat.rs).
    pub fn looped(&self) -> Option<String> {
        let pen = &self.pen;
        let p = pen.history.as_ref()?.looped(pen.repeat.loop_stop)?;
        Some(format!("{p}-token pattern repeated {} times", pen.repeat.loop_stop))
    }

    /// Starts a response whose tokens may not include `ids` (every step), nor `once` after it was generated
    /// (probability 0, greedy and sampled; EOS is never banned). Empty and None: nothing banned (the kernels' previous
    /// path).
    pub fn ban_set(&mut self, ids: &[u32], once: Option<u32>) {
        let pen = &mut self.pen;
        let bw = pen.ban_word();
        let idx = |t: u32| pen.rev.get(t as usize).copied().filter(|&i| i >= 0 && i as usize != pen.eos);
        let once_i = once.and_then(idx);
        let new: Vec<usize> = ids.iter().filter_map(|&t| idx(t)).map(|i| i as usize).collect();
        let w = pen.words();
        let map = &mut w[bw + 2 + FLAGS..];
        for &i in &pen.banned {
            map[i / 32] &= !(1 << (i % 32));
        }
        for &i in &new {
            map[i / 32] |= 1 << (i % 32);
        }
        w[bw] = (!new.is_empty() || once_i.is_some()) as u32;
        w[bw + 1] = once_i.map_or(u32::MAX, |i| i as u32);
        w[bw + 2..bw + 2 + FLAGS].fill(0);
        pen.banned = new;
        pen.once = once_i.and(once);
        pen.once_done = false;
    }

    /// Constrained decoding: only the token ids set in `allowed` (bit t % 32 of word t / 32) may be chosen by the next
    /// step (greedy or sampled); `None`: any token. Converted here to a bitmap over vocabulary A (~0.07 ms); if it
    /// allows no vocabulary-A token that is not banned ([`Engine::ban_set`]), EOS is allowed instead.
    pub fn mask_set(&mut self, allowed: Option<&[u32]>) {
        let pen = &self.pen;
        let (base, n) = (HEAD + pen.words, pen.words);
        let ban = pen.ban_word() + 2 + FLAGS;
        let w = pen.words();
        let Some(a) = allowed else {
            w[base] = 0;
            return;
        };
        let (head, tail) = w.split_at_mut(ban);
        let m = &mut head[base + 1..base + 1 + n];
        let mut any = 0;
        for ((word, ids), &banned) in m.iter_mut().zip(pen.vmap.chunks(32)).zip(&tail[..n]) {
            // branch-free (~70 µs for the whole vocabulary)
            let mut bits = 0u32;
            for (j, &t) in ids.iter().enumerate() {
                let t = t as u32;
                bits |= ((a.get(t as usize / 32).copied().unwrap_or(0) >> (t % 32)) & 1) << j;
            }
            *word = bits;
            any |= bits & !banned;
        }
        if any == 0 {
            m[pen.eos / 32] |= 1 << (pen.eos % 32);
        }
        w[base] = 1;
    }

    /// The presence penalty set by [`Engine::penalty_reset`].
    pub fn penalty(&self) -> f32 {
        f32::from_bits(self.pen.words()[0])
    }

    /// Verify drafts: row m of the next verify pass also penalizes `drafts[..m]` (the inputs of rows 1..=m), and its
    /// script-switch flag is the one after them. Empty for verify passes over prompt tokens.
    pub(crate) fn penalty_drafts(&mut self, drafts: &[u32]) {
        let pen = &self.pen;
        pen.set_flags(drafts);
        pen.set_ban_flags(drafts);
        pen.set_dry(drafts);
        let w = pen.words();
        w[1..HEAD].fill(u32::MAX);
        let am = pen.mask_word();
        for (m, x) in w[am..am + FLAGS].iter_mut().enumerate() {
            *x = (1u32 << m.min(MAX_DRAFTS)) - 1;
        }
        if !pen.on {
            return;
        }
        for (e, &d) in drafts.iter().take(MAX_DRAFTS).enumerate() {
            w[1 + e] = pen.vidx(d);
        }
    }

    /// Tree verify pass (run/tree.rs): `ids[r]` is the input of row r, `paths[m]` the rows >= 1 on row m's path
    /// in order (its ancestors below the root, then m itself unless m is the root). Row m penalizes the inputs of
    /// those rows, and its script-switch flag, once-token flag and DRY entries are the ones after their texts.
    pub(crate) fn penalty_tree(&mut self, ids: &[u32], paths: &[Vec<usize>]) {
        let pen = &self.pen;
        let toks: Vec<Vec<u32>> = paths.iter().take(FLAGS).map(|p| p.iter().map(|&r| ids[r]).collect()).collect();
        if let Some(s) = &pen.script {
            let f0 = pen.script_word() + 1;
            let w = pen.words();
            for (m, t) in toks.iter().enumerate() {
                w[f0 + m] = s.flag_after(t.iter().map(|&d| pen.bytes(d))) as u32;
            }
            if pen.foreign {
                let f0 = pen.foreign_word() + 3;
                for (m, t) in toks.iter().enumerate() {
                    w[f0 + m] = s.mask_after(t.iter().map(|&d| pen.bytes(d)));
                }
            }
        }
        if let Some(o) = pen.once {
            let f0 = pen.ban_word() + 2;
            let w = pen.words();
            for (m, t) in toks.iter().enumerate() {
                w[f0 + m] = (pen.once_done || t.contains(&o)) as u32;
            }
        }
        for (m, t) in toks.iter().enumerate() {
            pen.set_dry_row(m, t);
        }
        let w = pen.words();
        w[1..HEAD].fill(u32::MAX);
        let am = pen.mask_word();
        w[am..am + FLAGS].fill(0);
        for (m, p) in paths.iter().take(FLAGS).enumerate() {
            w[am + m] = p.iter().filter(|&&r| (1..=MAX_DRAFTS).contains(&r)).fold(0u32, |a, &r| a | 1 << (r - 1));
        }
        if !pen.on {
            return;
        }
        for (e, &d) in ids.iter().skip(1).take(MAX_DRAFTS).enumerate() {
            w[1 + e] = pen.vidx(d);
        }
    }
}

impl Engine {
    pub(crate) fn enc_head(&self, enc: &Recorder) -> Result<()> {
        self.enc_hyper(enc, &self.mixer)?;
        self.enc_lm(enc)
    }

    /// two-stage lm_head of act.mixed -> act.logits with the presence penalty (ops/head.rs), greedy pick -> act.out
    pub(crate) fn enc_lm(&self, enc: &Recorder) -> Result<()> {
        let a = &self.act;
        let v = self.vocab_a;
        let nb = v.div_ceil(BLOCK);
        let tb: TArgs = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        let select = |enc: &Recorder| -> Result<()> {
            let args = [Arg::from(&a.logits), Arg::from(&self.pen.buf), Arg::from(&a.cand)];
            self.d(enc, "head_penalty_topk", &tb, &args, [nb * 256, 1, 1], [256, 1, 1])?;
            enc.barrier();
            Ok(())
        };
        let [x, lg, cd] = [&a.mixed, &a.logits, &a.cand].map(Arg::from);
        self.c8_lm(enc, x, lg, cd, nb * TOPK, select)?;
        let ta: TArgs = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        let args = [Arg::from(&a.vmap), Arg::from(&self.pen.buf), Arg::from(&a.logits), Arg::from(&a.out)];
        self.d(enc, "head_penalty_argmax", &ta, &args, [1024, 1, 1], [1024, 1, 1])
    }

    /// lm_head stage 1 of the `s` rows of vf.mixed -> vf.logits: the trellis `s1` (x' rows at vf.c8x; stage 2's own x'
    /// MMAX H halves further on when its signs differ)
    pub(crate) fn lm_stage1_rows(&self, enc: &Recorder, s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let s1 = &self.lm_s1;
        enc.barrier();
        let (xr, dm, x) = (Arg::from(&vf.c8x), Arg::from(&vf.dummy), Arg::from(&vf.mixed));
        if !self.lm_share {
            let x2 = Arg { buf: &vf.c8x, offset: TMAX * H * 2 };
            let sg = self.wa(self.lm8.c8.sg);
            self.d(enc, "dense_trellis_rotate", &t_c8rot(H, 1, 0), &[x, sg, x, x2, dm], [256, s, 1], [256, 1, 1])?;
        }
        self.c8_rot_rows(enc, s1, 0, x, xr, s)?;
        self.c8_mv_rows(enc, s1, xr, Arg::from(&vf.logits), s)
    }

    /// lm_head stage 2: the exact logits of the `m` candidates vf.cand (MPR per row) of the rows into vf.exact
    pub(crate) fn lm_stage2_rows(&self, enc: &Recorder, m: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let l8 = self.lm8;
        let x2 = Arg { buf: &vf.c8x, offset: if self.lm_share { 0 } else { TMAX * H * 2 } };
        let (t, g) = t_c8rows_m(m, vf.mpr, H, l8.bits);
        let args = [self.wa(l8.w), self.wa(l8.s), x2, Arg::from(&vf.cand), Arg::from(&vf.exact)];
        self.d(enc, "head_rescore_rows", &t, &args, g, [256, 1, 1])
    }

    /// The lm_head over the pass's `s` rows; `pens`: (first row, rows, guards) of each sequence.
    pub(crate) fn vlm(&self, enc: &Recorder, pens: &[(usize, usize, &head::Penalty)], s: usize) -> Result<()> {
        let vf = self.vf.as_ref().unwrap();
        let v = self.vocab_a;
        self.lm_stage1_rows(enc, s)?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TA = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        for &(r0, n, pen) in pens {
            let args = [at(&vf.logits, r0 * v * 2), Arg::from(&pen.buf), at(&vf.cand, r0 * vf.mpr * 4)];
            self.vd(enc, "head_penalty_topk", &tb, &args, [nb * 256, n, 1], [256, 1, 1])?;
        }
        enc.barrier();
        let m = s * vf.mpr;
        self.lm_stage2_rows(enc, m)?;
        enc.barrier();
        let tsc: TA = vec![("MPR", i(vf.mpr as i64)), ("VP", i(v as i64))];
        self.vd(
            enc,
            "draft_mtp_scatter",
            &tsc,
            &[Arg::from(&vf.exact), Arg::from(&vf.cand), Arg::from(&vf.logits)],
            [m, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let ta: TA = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        for &(r0, n, pen) in pens {
            let args =
                [Arg::from(&self.act.vmap), Arg::from(&pen.buf), at(&vf.logits, r0 * v * 2), at(&vf.out, r0 * 8)];
            self.vd(enc, "head_penalty_argmax", &ta, &args, [1024, n, 1], [1024, 1, 1])?;
        }
        Ok(())
    }

    /// Bits per weight of the trellis stage-1 head (3 or 4): the `CK` of its kernels, for the MTP head and the DFlash 2
    /// draft that read it.
    pub fn lm_s1_bits(&self) -> usize {
        self.lm_s1.bits
    }

    /// The trellis lm_head stages 1 (`s1` scan of every row -> logits) and 2 (exact rows of the candidates `cand`
    /// into the logits), with the candidate selection `select` (encoded between them by the caller) in between.
    pub(crate) fn c8_lm(
        &self,
        enc: &Recorder,
        x: Arg,
        logits: Arg,
        cand: Arg,
        m: usize,
        select: impl FnOnce(&Recorder) -> Result<()>,
    ) -> Result<()> {
        let s1 = &self.lm_s1;
        let a = &self.act;
        let rot = t_c8rot(H, 1, 0);
        let xr = |j: usize| Arg { buf: &a.xlm, offset: j * H * 2 };
        let inv = Arg::from(&a.inv);
        self.d(enc, "dense_trellis_rotate", &rot, &[x, self.wa(s1.c8.sg), x, xr(0), inv], [256, 1, 1], [256, 1, 1])?;
        let second = !self.lm_share;
        if second {
            self.d(
                enc,
                "dense_trellis_rotate",
                &rot,
                &[x, self.wa(self.lm8.c8.sg), x, xr(1), inv],
                [256, 1, 1],
                [256, 1, 1],
            )?;
        }
        enc.barrier();
        let (t, g) = t_c8mvn(s1, 1);
        self.d(enc, "dense_trellis_matvec_rows", &t, &[self.wa(s1.w), self.wa(s1.s), xr(0), logits], g, [256, 1, 1])?;
        enc.barrier();
        select(enc)?;
        let l8 = &self.lm8;
        let (t, g) = t_c8rows(m, l8.bits);
        let x2 = xr(second as usize);
        self.d(enc, "head_rescore", &t, &[self.wa(l8.w), self.wa(l8.s), x2, cand, logits], g, [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    /// n-gram context of sequence `slot` (selected: the engine's, else its parked one).
    pub(crate) fn slot_ctx_mut(&mut self, slot: usize) -> &mut Vec<i64> {
        if slot == self.slot {
            &mut self.ngram.ctx
        } else {
            &mut self.parked[slot].as_mut().unwrap().ctx
        }
    }

    /// Runs `f` with sequence `slot`'s penalty state as the engine's.
    pub(crate) fn with_slot_pen<R>(&mut self, slot: usize, f: impl FnOnce(&mut Engine) -> R) -> R {
        if slot == self.slot {
            return f(self);
        }
        swap(&mut self.pen, &mut self.parked[slot].as_mut().unwrap().pen);
        let r = f(self);
        swap(&mut self.pen, &mut self.parked[slot].as_mut().unwrap().pen);
        r
    }

    /// [`Engine::penalty_add`] on sequence `slot`'s penalty state (selected or parked): the host-side record of an
    /// emitted token after a merged pass.
    pub fn penalty_add_slot(&mut self, slot: usize, token: u32) {
        self.with_slot_pen(slot, |e| e.penalty_add(token));
    }

    /// [`Engine::loop_probe`] of sequence `slot`.
    pub fn loop_probe_slot(&mut self, slot: usize) -> Option<LoopProbe> {
        self.with_slot_pen(slot, |e| e.loop_probe())
    }

    /// [`Engine::looped`] of sequence `slot`.
    pub fn looped_slot(&mut self, slot: usize) -> Option<String> {
        self.with_slot_pen(slot, |e| e.looped())
    }
}
