//! The draft / verify / commit cycle of speculative decoding with the MTP head (greedy), over an abstract base engine
//! ([`SpecBase`]) and drafter ([`Drafter`]); a port of the reference `generate_mtp`.
//! The rollback rules of a verify pass (the reference `Model::spec_commit`) follow the cycle, below.
use std::borrow::BorrowMut;

use crate::device::gpu::{Buffer, Error, Gpu, Result};

use super::head::{Bus, MtpCache, MtpHead};
use super::weights::{Embeddings, LmHead};

/// Pre-mixer residual bus rows of the base model's last pass (fp16 [rows][8192], row r at offset + r * 16384).
#[derive(Clone, Copy)]
pub struct BusView<'a> {
    pub buf: &'a Buffer,
    pub offset: usize,
    pub rows: usize,
}

/// Target features of the rows of the base's last prefill / verify call, for a DFlash2 draft (src/draft/dflash2): fp16
/// [rows][5 x 2048] at `buf` + `offset`; row r is position `pos0 + r`.
#[derive(Clone, Copy)]
pub struct Features<'a> {
    pub buf: &'a Buffer,
    pub offset: usize,
    pub rows: usize,
    pub pos0: usize,
}

/// Speculative decoding with the MTP head (greedy), a port of the reference `generate_mtp`:
///
/// ```text
/// prefill (chunks): base over the chunk (bus of every position kept) -> MTP rows of the chunk (bus[p], x[p+1])
/// cycle:  drafts  d1 = argmax of the last MTP pass; d2..dk chained (MTP step on the previous MTP bus + d_{j-1},
///                 cache rows appended then dropped: rewind to the offset before the chain)
///         verify  base over [cur, d1..dk] in one pass (S = k + 1), per-token recurrent states kept
///         accept  a = number of leading drafts equal to the base's greedy tokens t[0..k)
///         commit  base keeps a + 1 tokens (DeltaNet / conv state of token a, KV offset, PLE conv, n-gram context)
///         emit    t[0..=a]
///         update  MTP rows of the accepted positions (verify bus rows 0..=a, tokens t[0..=a]) -> next d1
/// ```
/// Invariant: after every update the MTP cache has exactly one row per base position (`Drafter::offset() ==` base
/// position count); chained rows never survive a cycle.
///
/// The engine side is the [`SpecBase`] trait, the draft side [`Drafter`]; [`MtpDrafter`] is
/// the real one (an [`MtpHead`] + its cache), tests/mtp_cycle.rs drives the loop with mocks.
///
/// What speculative decoding needs from the base decode engine.
pub trait SpecBase {
    fn is_eos(&self, token: u32) -> bool;
    /// Rows per [`SpecBase::prefill`] call (the generate loop splits the prompt into chunks of this size).
    fn chunk(&self) -> usize;
    /// Consumes `ids` (appended to the context). With `last`, returns the greedy next token after the last id.
    /// Afterwards [`SpecBase::bus`] holds the pre-mixer bus of each of these positions.
    fn prefill(&mut self, ids: &[u32], last: bool) -> Result<Option<u32>>;
    /// Speculative verify: consumes `ids` = [cur, d1..dk] (S = k + 1 <= 4) in one pass, keeping what
    /// [`SpecBase::commit`] needs to roll back to any prefix (per-token DeltaNet + conv states, KV offset before the
    /// pass, PLE conv state before the pass + the pass's PLE conv rows, n-gram context before the pass). Returns the
    /// greedy next token after each row (len S); [`SpecBase::bus`] holds the S bus rows.
    fn verify(&mut self, ids: &[u32]) -> Result<Vec<u32>>;
    /// Keeps the first `keep` (1..=S) tokens of the last verify pass: the context becomes context-before + ids[..keep]
    /// (see super::rollback for the per-state rules).
    fn commit(&mut self, ids: &[u32], keep: usize) -> Result<()>;
    /// Bus rows of the last prefill / verify call (None: mock without GPU state).
    fn bus(&self) -> Option<BusView<'_>>;
    /// Captured target features of the last prefill / verify call's rows (None: not captured, e.g. MTP mode).
    fn features(&self) -> Option<Features<'_>> {
        None
    }
    /// Optional fast path for K/V-only MTP rows of a prefill chunk (GEMMs instead of multi-row GEMVs): appends the
    /// MTP cache rows of bus rows 0..ids.len() (approximately: not bit-exact with [`MtpHead::step`]) and returns true,
    /// or returns false when not supported (the drafter then runs [`MtpHead::step`]).
    fn mtp_kv_rows(&self, _head: &MtpHead, _cache: &mut MtpCache, _emb: &dyn Embeddings, _ids: &[u32]) -> Result<bool> {
        Ok(false)
    }
}

/// The draft model side of the cycle.
pub trait Drafter<B: SpecBase + ?Sized> {
    /// MTP rows for the first `next.len()` positions of the base's last prefill / verify pass: row r takes bus row r
    /// and `next[r]`, the token that followed that position. Appends `next.len()` cache rows. With `draft`, returns
    /// the argmax of the last row (the next d1) and keeps its output bus for [`Drafter::chain`].
    fn update(&mut self, base: &B, next: &[u32], draft: bool) -> Result<Option<u32>>;
    /// Chained draft: one MTP step on the previous MTP step's last output bus row with token `token` (appends one
    /// cache row; the caller rewinds). Returns the draft.
    fn chain(&mut self, token: u32) -> Result<u32>;
    /// MTP cache rows filled.
    fn offset(&self) -> usize;
    /// Drops cache rows >= `offset`.
    fn rewind(&mut self, offset: usize);
    /// The drafts of one cycle: `first` (returned by the last [`Drafter::update`]) followed by up to `k - 1` more.
    /// Default (MTP): chained steps from `first`, whose cache rows are dropped again. A block drafter returns (a
    /// prefix of) the block its last update proposed.
    fn drafts(&mut self, first: u32, k: usize) -> Result<Vec<u32>> {
        let mut d = vec![first];
        if k > 1 {
            let off0 = self.offset();
            for _ in 1..k {
                let nd = self.chain(*d.last().unwrap())?;
                d.push(nd);
            }
            self.rewind(off0);
        }
        Ok(d)
    }
}

#[derive(Clone, Debug, Default)]
pub struct SpecStats {
    pub cycles: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// histogram of accepted drafts per cycle (index = a)
    pub accept_hist: Vec<usize>,
}

impl SpecStats {
    /// mean tokens emitted per verify pass (1 + accepted / cycles)
    pub fn tokens_per_cycle(&self) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            1.0 + self.accepted as f64 / self.cycles as f64
        }
    }
}

/// Number of leading drafts equal to the base's greedy tokens (t[i] = base's token after row i of [cur, d...]).
pub fn accept_len(drafts: &[u32], targets: &[u32]) -> usize {
    drafts.iter().zip(targets).take_while(|(d, t)| d == t).count()
}

/// How the emitted tokens of a cycle are chosen from the base's verify rows (greedy: [`Greedy`]; sampling: the
/// engine backend's speculative-sampling policy).
pub trait Policy<B: ?Sized> {
    /// The first token after the prompt (`greedy` = the base's greedy token after its last prompt row).
    fn first(&mut self, base: &B, greedy: u32) -> u32;
    /// Row `row` of the last verify pass (`greedy` = base's greedy token after it, `draft` = the draft that the next
    /// row consumed, None for the last row): `None` accepts the draft, `Some(t)` emits `t` and ends the cycle.
    fn row(&mut self, base: &B, row: usize, greedy: u32, draft: Option<u32>) -> Option<u32>;
    /// Whether the generation ends after `emitted`'s last token although it is not EOS (a stop that plain decoding
    /// would make right after that token, e.g. the loop stop): the cycle then commits and emits nothing after it.
    /// Default: never.
    fn ends(&mut self, _base: &B, _emitted: &[u32]) -> bool {
        false
    }
}

/// Greedy decoding: accept a draft iff it equals the base's greedy token.
pub struct Greedy;

impl<B: ?Sized> Policy<B> for Greedy {
    fn first(&mut self, _: &B, greedy: u32) -> u32 {
        greedy
    }
    fn row(&mut self, _: &B, _: usize, greedy: u32, draft: Option<u32>) -> Option<u32> {
        if draft == Some(greedy) {
            None
        } else {
            Some(greedy)
        }
    }
}

/// Prefill phase: the prompt in chunks of `base.chunk()` rows, each followed by the MTP rows of its positions (the
/// last one with the first emitted token `policy.first(..)`). `progress(done, total)` after every chunk; `cancel` is
/// polled before each chunk (`Ok(None)`: cancelled, the chunks done so far stay consumed, MTP rows included).
/// Returns (first token, first draft).
pub fn prefill<B: SpecBase, D: Drafter<B>, P: Policy<B>>(
    base: &mut B,
    drafter: &mut D,
    prompt: &[u32],
    policy: &mut P,
    progress: &mut dyn FnMut(usize, usize),
    cancel: &dyn Fn() -> bool,
) -> Result<Option<(u32, u32)>> {
    prefill_stops(base, drafter, prompt, policy, progress, cancel, &[], &mut |_, _| Ok(()))
}

/// As [`prefill`], also ending a chunk at every position of `stops` (0 < p < prompt.len()) and calling
/// `at_stop(base, p)` there, once the base has consumed `prompt[..p]` and the MTP rows of those positions are in
/// (state checkpoints at message boundaries).
#[allow(clippy::too_many_arguments)]
pub fn prefill_stops<B: SpecBase, D: Drafter<B>, P: Policy<B>>(
    base: &mut B,
    drafter: &mut D,
    prompt: &[u32],
    policy: &mut P,
    progress: &mut dyn FnMut(usize, usize),
    cancel: &dyn Fn() -> bool,
    stops: &[usize],
    at_stop: &mut dyn FnMut(&mut B, usize) -> Result<()>,
) -> Result<Option<(u32, u32)>> {
    if prompt.is_empty() {
        return Err(Error("prefill: empty prompt".into()));
    }
    // (stats off: the process-wide phase is left alone, so parallel unit tests do not flip it under stats' own test)
    let _phase = crate::stats::on().then(crate::stats::prefill_scope);
    let n = prompt.len();
    let chunk = base.chunk().max(1);
    let mut s = 0;
    while s < n {
        if cancel() {
            return Ok(None);
        }
        let mut e = (s + chunk).min(n);
        if let Some(&p) = stops.iter().filter(|&&p| p > s && p < e).min() {
            e = p;
        }
        if e < n {
            base.prefill(&prompt[s..e], false)?;
            drafter.update(base, &prompt[s + 1..e + 1], false)?;
            if stops.contains(&e) {
                at_stop(base, e)?;
            }
            progress(e, n);
        } else {
            let g = base.prefill(&prompt[s..e], true)?.ok_or_else(|| Error("prefill returned no token".into()))?;
            let g0 = policy.first(base, g);
            let mut next = prompt[s + 1..n].to_vec();
            next.push(g0);
            let d = drafter.update(base, &next, true)?.ok_or_else(|| Error("MTP update returned no draft".into()))?;
            return Ok(Some((g0, d)));
        }
        s = e;
    }
    unreachable!()
}

/// Result of one [`cycle`].
#[derive(Clone, Debug)]
pub struct CycleOut {
    /// emitted tokens (>= 1); the base consumed `cur` and all of them but the last
    pub emitted: Vec<u32>,
    /// next first draft (None when the cycle ended the generation: EOS or `max_emit` reached)
    pub next_draft: Option<u32>,
}

/// One speculative cycle after `cur` (the last emitted token, not yet consumed by the base) with first draft `d1`:
/// chained drafts up to `k`, verify [cur, d1..dk], policy per row, commit of the consumed prefix, MTP rows of the
/// consumed positions (with the next draft unless the cycle emitted EOS or `max_emit` tokens). Afterwards the MTP
/// cache has one row per base position.
#[allow(clippy::too_many_arguments)]
pub fn cycle<B: SpecBase, D: Drafter<B>, P: Policy<B>>(
    base: &mut B,
    drafter: &mut D,
    cur: u32,
    d1: u32,
    k: usize,
    max_emit: usize,
    policy: &mut P,
    st: &mut SpecStats,
) -> Result<CycleOut> {
    if k == 0 || max_emit == 0 {
        return Err(Error("cycle: k and max_emit must be >= 1".into()));
    }
    // no more drafts than tokens may still be emitted (the verify rows then stay inside the context budget)
    let k = k.min(max_emit);
    // drafts: d1 from the last draft pass, then the rest (chained MTP steps, or the rest of a DFlash2 block)
    let d = drafter.drafts(d1, k)?;
    if d.is_empty() || d.len() > k || d[0] != d1 {
        return Err(Error(format!("drafter returned {} drafts for k = {k}", d.len())));
    }
    let k = d.len();
    let mut v = Vec::with_capacity(k + 1);
    v.push(cur);
    v.extend_from_slice(&d);
    let t = base.verify(&v)?;
    if t.len() != v.len() {
        return Err(Error(format!("verify returned {} tokens for {} rows", t.len(), v.len())));
    }
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted = 0;
    let mut stop = false;
    let mut ended = false;
    for (i, &ti) in t.iter().enumerate() {
        let draft = d.get(i).copied();
        let tok = match policy.row(base, i, ti, draft) {
            None => {
                let dt = draft.ok_or_else(|| Error("policy accepted a draft past the last row".into()))?;
                accepted += 1;
                dt
            }
            Some(x) => {
                stop = true;
                x
            }
        };
        emitted.push(tok);
        if base.is_eos(tok) || emitted.len() >= max_emit {
            break;
        }
        if policy.ends(base, &emitted) {
            ended = true;
            break;
        }
        if stop {
            break;
        }
    }
    let keep = emitted.len();
    base.commit(&v, keep)?;
    st.cycles += 1;
    st.drafted += d.len();
    st.accepted += accepted;
    if st.accept_hist.len() <= k {
        st.accept_hist.resize(k + 1, 0);
    }
    st.accept_hist[accepted.min(k)] += 1;
    let last = *emitted.last().unwrap();
    let more = !base.is_eos(last) && emitted.len() < max_emit && !ended;
    // MTP rows of the consumed positions: bus row i of the verify pass + the token that followed it
    let nd = drafter.update(base, &emitted, more)?;
    Ok(CycleOut { emitted, next_draft: if more { nd } else { None } })
}

/// Greedy generation of up to `max_new` tokens after `prompt` with `k` drafts per cycle (k >= 1). The output is
/// identical to plain greedy decoding of the base (every emitted token is a base greedy token). `on_token` sees each
/// token as soon as it is known.
pub fn generate<B: SpecBase, D: Drafter<B>>(
    base: &mut B,
    drafter: &mut D,
    prompt: &[u32],
    max_new: usize,
    k: usize,
    mut on_token: impl FnMut(u32),
) -> Result<(Vec<u32>, SpecStats)> {
    if prompt.is_empty() || max_new == 0 {
        return Err(Error("generate: empty prompt or max_new 0".into()));
    }
    if k == 0 {
        return Err(Error("generate: k must be >= 1".into()));
    }
    let mut st = SpecStats { accept_hist: vec![0; k + 1], ..Default::default() };
    let (g0, mut dlast) = prefill(base, drafter, prompt, &mut Greedy, &mut |_, _| {}, &|| false)?.unwrap();
    let mut out = vec![g0];
    on_token(g0);
    let mut cur = g0;
    while out.len() < max_new && !base.is_eos(cur) {
        let c = cycle(base, drafter, cur, dlast, k, max_new - out.len(), &mut Greedy, &mut st)?;
        for &tok in &c.emitted {
            out.push(tok);
            on_token(tok);
        }
        cur = *out.last().unwrap();
        match c.next_draft {
            Some(d) => dlast = d,
            None => break,
        }
    }
    Ok((out, st))
}

/// Minimum K/V-only rows for [`SpecBase::mtp_kv_rows`] (fewer go through the exact multi-row step).
pub const KV_GEMM_MIN: usize = 64;

/// The real drafter: an [`MtpHead`], its KV cache and the shared base parts (lm_head, embeddings).
pub struct MtpDrafter<'a, C: BorrowMut<MtpCache> = MtpCache> {
    pub gpu: &'a Gpu,
    pub head: &'a mut MtpHead,
    /// the MTP KV cache (owned, or `&mut MtpCache` to keep it across calls: [`MtpDrafter::with_cache`])
    pub cache: C,
    pub lm: LmHead<'a>,
    pub emb: &'a dyn Embeddings,
    /// row of the head's output bus that the next chained step continues from
    last_row: Option<usize>,
    pub gpu_s: f64,
    pub steps: usize,
}

impl<'a> MtpDrafter<'a, MtpCache> {
    pub fn new(gpu: &'a Gpu, head: &'a mut MtpHead, lm: LmHead<'a>, emb: &'a dyn Embeddings) -> Result<Self> {
        let cache = MtpCache::new(gpu, head.opts.cap, head.opts.kv)?;
        Ok(MtpDrafter { gpu, head, cache, lm, emb, last_row: None, gpu_s: 0.0, steps: 0 })
    }
}

impl<'a, 'c> MtpDrafter<'a, &'c mut MtpCache> {
    /// A drafter over an existing cache (kept by the caller between generations: one row per base position).
    pub fn with_cache(
        gpu: &'a Gpu,
        head: &'a mut MtpHead,
        cache: &'c mut MtpCache,
        lm: LmHead<'a>,
        emb: &'a dyn Embeddings,
    ) -> Self {
        MtpDrafter { gpu, head, cache, lm, emb, last_row: None, gpu_s: 0.0, steps: 0 }
    }
}

impl<C: BorrowMut<MtpCache>> MtpDrafter<'_, C> {
    /// Row of the head's output bus a chained step continues from (kept by a caller that rebuilds the drafter per
    /// cycle).
    pub fn last_row(&self) -> Option<usize> {
        self.last_row
    }
    pub fn set_last_row(&mut self, r: Option<usize>) {
        self.last_row = r;
    }
}

impl<B: SpecBase + ?Sized, C: BorrowMut<MtpCache>> Drafter<B> for MtpDrafter<'_, C> {
    fn update(&mut self, base: &B, next: &[u32], draft: bool) -> Result<Option<u32>> {
        let bus = base.bus().ok_or_else(|| Error("MtpDrafter: the base exposes no bus".into()))?;
        let rows = next.len();
        if rows == 0 {
            return Err(Error("MTP update over no rows".into()));
        }
        if rows > bus.rows {
            return Err(Error(format!("MTP update over {rows} rows, base bus has {}", bus.rows)));
        }
        // prefill chunks without a draft: K/V only; otherwise the last row runs the whole layer + lm_head
        let (full, lg) = if draft { (rows - 1, rows - 1) } else { (rows, rows) };
        if full >= KV_GEMM_MIN {
            // long K/V-only prefix through the base's GEMM path, then the rest (the draft row) through the step
            let t = std::time::Instant::now();
            if base.mtp_kv_rows(self.head, self.cache.borrow_mut(), self.emb, &next[..full])? {
                self.gpu_s += t.elapsed().as_secs_f64();
                if !draft {
                    self.last_row = None;
                    return Ok(None);
                }
                let o = self.head.step(
                    self.gpu,
                    &self.lm,
                    self.emb,
                    self.cache.borrow_mut(),
                    Bus::Ext(bus.buf, bus.offset + full * 16384),
                    &next[full..],
                    0,
                    0,
                )?;
                self.gpu_s += o.gpu_s;
                self.steps += 1;
                self.last_row = Some(0);
                return Ok(Some(o.argmax[0].1));
            }
        }
        let o = self.head.step(
            self.gpu,
            &self.lm,
            self.emb,
            self.cache.borrow_mut(),
            Bus::Ext(bus.buf, bus.offset),
            next,
            full,
            lg,
        )?;
        self.gpu_s += o.gpu_s;
        self.steps += 1;
        self.last_row = if draft { Some(rows - 1) } else { None };
        Ok(if draft { Some(o.argmax[0].1) } else { None })
    }

    fn chain(&mut self, token: u32) -> Result<u32> {
        let row = self.last_row.ok_or_else(|| Error("MTP chain without a previous full step".into()))?;
        let o =
            self.head.step(self.gpu, &self.lm, self.emb, self.cache.borrow_mut(), Bus::Prev(row), &[token], 0, 0)?;
        self.gpu_s += o.gpu_s;
        self.steps += 1;
        self.last_row = Some(0);
        Ok(o.argmax[0].1)
    }

    fn offset(&self) -> usize {
        self.cache.borrow().offset
    }

    fn rewind(&mut self, offset: usize) {
        self.cache.borrow_mut().rewind(offset);
    }
}

// ------------------------------------------------------------------------------------------------------------------
// Rollback rules of a speculative verify pass (the reference `Model::spec_commit` and the spec paths of
// `deltanet`, `ple`, `attention`, `hidden`), as pure functions the engine applies to its buffers. A verify pass
// consumes S tokens ids[0..S) at positions pos0..pos0+S; `commit(keep)` must leave every state as if only
// ids[0..keep) had been consumed.

/// | state | kept during verify | after commit(keep) |
/// |---|---|---|
/// | DeltaNet state + conv state (30 layers) | the state after each token t (S copies: the fused `deltanet_step` run token by token, input state t-1 -> output slot t) | slot keep - 1 ([`state_slot`]) |
/// | attention K/V, indexer keys (10 layers) | KV offset before the pass `off0` (rows off0.. written) | offset off0 + keep ([`kv_offset_after`]); rows past it are stale and overwritten later |
/// | indexer group keys | groups done `ng_done` | min(ng_done, offset / ratio) ([`groups_done_after`]): a group completed by a rejected token is recomputed |
/// | PLE conv state (layer 1) | state before the pass (Lc = 9 rows) + the pass's S new conv input rows | last Lc rows of [prev; rows[..keep]] ([`ple_conv_after`]) |
/// | n-gram context (last n - 1 = 2 tokens) | context before the pass | last n - 1 of [ctx0; ids[..keep]] ([`ngram_ctx_after`]) |
/// | MTP cache | (drafter) offset before chained drafts | rewound before verify; then one row per accepted position |
///
/// The DeltaNet states need no copy when the engine keeps S + 1 state slots per layer and swaps the "current" index
/// ([`StateSlots`]); the PLE conv state is 9 x 8192 fp16 (144 KiB): a host copy between command buffers is enough.
///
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
mod rollback_tests {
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
