//! Speculative decoding with a DFlash2 block-diffusion draft (`incoai/Qwen4-35B-A3B-DFlash2`, Apache-2.0): the draft
//! proposes a whole block of tokens in one forward pass, the target verifies the block in one multi-row pass, and the
//! output is exactly the target's (greedy: token for token; sampled: the target's distribution).
//!
//! # The algorithm (as pinned down from SGLang `models/dflash.py` + `speculative/dflash_worker_v2.py` and
//! TensorRT-Edge-LLM `models/dflash2`, `kernels/speculative/dflash2*.cu`)
//!
//! Context features. For every committed target position the target's outputs of layers `target_layer_ids` =
//! [19, 23, 27, 31, 35] are captured and concatenated (5 x 2048). For Qwen4 (4 hyper-connection streams) SGLang
//! captures, at the start of layer l + 1, the attention hyper-connection's *mixed* output (after the PLE, i.e. the
//! 2048-wide attention input of layer l + 1): engine layers 20, 24, 28, 32, 36 ([`DraftConfig::capture_layers`]).
//! The draft projects them once per position: `h = hidden_norm(fc(features))` (fc: 10240 -> 2048, RMSNorm), and
//! every draft layer turns `h` into its context K / V with its own `k_proj` + `k_norm` + RoPE at that position and
//! `v_proj` (no input norm, no convolution). Context rows are never recomputed: they live in a per-sequence ring of
//! `sliding_window` (2048) positions.
//!
//! Block. With the last emitted token `a` (the anchor, not yet consumed by the target) at position p, the block is
//! the target's embeddings of `[a, MASK x 7]` (MASK = `mask_token_id` 248077; this release ships no
//! `mask_embedding`, so the target table's row is used, as SGLang does) at positions p .. p + 7. Each of the 5 layers:
//! ```text
//! a = input_layernorm(x); c = attention_conv.kernel_projection(a)            -> [2 sides][2 taps][128 groups]
//! a = conv(a, c[0], base[0]); x = x + conv(o_proj(attn(a)), c[1], base[1])
//! m = post_attention_layernorm(x); c = mlp_conv.kernel_projection(m)
//! m = conv(m, c[0], base'[0]); x = x + conv(down(silu(gate(m)) * up(m)), c[1], base'[1])
//! conv(h, c, b)[t, ch] = (b[0, ch] + c[t, 0, ch / 16]) h[t, ch] + (t >= 1) (b[1, ch] + c[t, 1, ch / 16]) h[t - 1, ch]
//! ```
//! ("two-tap dynamic convolution": per token, taps of the token itself and its predecessor inside the block, a base
//! kernel per channel plus a correction per group of 16 channels computed from the sublayer's normed input).
//! Attention: 16 query / 2 KV heads of 128, q_norm / k_norm, neox RoPE (theta 1e7), scale 1/sqrt(128); a query at
//! position q sees the context rows at positions in (q - 2048, p) and the block rows 0..t (causal: `is_causal`).
//! Output: `hn = norm(x)`; rows 1..7 are the drafted positions.
//!
//! Candidates and selector. Each drafted row's logits come from the *target's* lm_head; the top 16 are the row's
//! candidates with their logits ("unary"). `proj = candidate_selector.hidden_projection(hn)` (2048 -> 256). Starting
//! from prev = anchor, position i scores candidate c with `unary[i][c] + <pred[prev] * proj[i], succ[c]>`
//! (`predecessor_codebook` / `successor_codebook`, [vocab, 256]) and takes the best (first on ties); prev becomes it.
//! The 7 chosen tokens are the drafts.
//!
//! Draft count. The block is causal, so a proposal of k < 7 drafts runs only rows 0..k and gives the same drafts as
//! the full block. A verify row costs a good part of a decode step on this engine (its routed experts are its own),
//! so by default the count is chosen per cycle from the measured acceptance ([`adapt::DraftLen`]), 0 included.
//!
//! Verify / accept (greedy): the target runs [anchor, d1..d7] (8 rows) at positions p .. p + 7; d_i is accepted
//! while it equals the target's greedy token after row i - 1; with a accepted drafts the emitted tokens are d1..da
//! and the target's token after row a (the bonus), and a + 1 rows are committed. Their features (rows 0..a) are
//! appended to the draft context; the bonus is the next anchor at p + a + 1. Sampling: the drafts are deterministic,
//! so the engine's speculative sampling (accept d with probability p(d), else sample p without d) keeps the target
//! distribution exactly (SGLang's stochastic selector walk is not needed for that and is not implemented).
//!
//! State per sequence: the ring (K / V per layer, a position tag per slot) and the position after its last row.
//! Nothing of the draft is rolled back: only committed rows are appended, and rows that do not continue the ring
//! (the sequence was reset, restored, or advanced without a draft pass) clear it first. A stale or missing context
//! only lowers acceptance, never changes the output.
//!
//! Points where the sources were not explicit and how they are resolved:
//! - which tensor is a Qwen4 "layer output" with 4 hyper-connection streams: SGLang `qwen4_exp.py` (capture after
//!   `attn_boundary.prepare` of layer l + 1, `Qwen3VLForConditionalGeneration.set_dflash_layers_to_capture` adds 1);
//! - block attention mask: `is_causal: true` in the config, SGLang `AttentionType.DECODER` for it (the TensorRT
//!   builder's Qwen3.8 drafts use the opposite, non-causal; this checkpoint does not);
//! - sliding window: HF semantics, the window includes the query (SGLang passes `sliding_window - 1` as window_left);
//! - RoPE angles: float32 inv_freq and float32 angle, as HF / SGLang build their cos / sin caches;
//! - precision: the matrices quantized at load to INT8 (MLX affine, groups of 128: half the weight reads of BF16;
//!   the PyTorch oracle with the same rounding agrees to ~1e-4), norms and conv kernels in BF16, float32
//!   activations (the residual stream reaches ~3e6, past fp16), the target's 4-bit + INT8 two-stage lm_head for the
//!   candidates (SGLang uses the served target head);
//! - selector ties: first candidate in unary order (torch argmax); TensorRT prefers the lower token id;
//! - candidates are the target head's vocabulary A only (tokens outside it can never be the target's choice).
pub mod adapt;
pub mod checkpoint;
pub mod config;
pub mod draft;
pub mod lookup;
pub mod select;
pub mod tree;

pub use adapt::DraftLen;
pub use checkpoint::Checkpoint;
pub use config::DraftConfig;
pub use draft::{Ask, DraftModel, FeatRows, Lattice, FEAT};
pub use select::{Candidates, Codebooks};

use crate::gpu::{Error, Gpu, Result};
use crate::mtp::cycle::{Drafter, SpecBase};
use crate::mtp::{Embeddings, LmHead};

/// Draft hidden size, attention heads, KV heads, head size, selector rank / top-k, captured target layers.
pub const H: usize = 2048;
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 128;
pub const RANK: usize = 256;
pub const TOPK: usize = 16;
pub const NF: usize = 5;
/// Largest block (anchor + drafts) the target verifies in one pass (`engine::VERIFY_BLOCK_ROWS`).
pub const MAX_BLOCK: usize = 8;

/// The draft side of the speculative cycle (`mtp::cycle`) for sequence `slot`: [`Drafter::update`] appends the
/// committed rows' features to the context and, when a draft is wanted, proposes the next block; [`Drafter::drafts`]
/// hands out that block.
pub struct DFlashDrafter<'a> {
    pub gpu: &'a Gpu,
    pub model: &'a mut DraftModel,
    pub slot: usize,
    pub lm: LmHead<'a>,
    pub emb: &'a dyn Embeddings,
    /// vocabulary-A index -> token id
    pub vmap: &'a [i32],
    /// drafts proposed per block (0: none, 1..block_size)
    pub drafts: usize,
}

impl<'a> DFlashDrafter<'a> {
    pub fn new(
        gpu: &'a Gpu,
        model: &'a mut DraftModel,
        slot: usize,
        lm: LmHead<'a>,
        emb: &'a dyn Embeddings,
        vmap: &'a [i32],
        drafts: usize,
    ) -> Self {
        DFlashDrafter { gpu, model, slot, lm, emb, vmap, drafts }
    }

    /// [`Drafter::update`] over the committed rows' features `f`.
    pub fn follow(&mut self, f: crate::mtp::Features, next: &[u32], draft: bool) -> Result<Option<u32>> {
        let rows = next.len();
        if rows == 0 || rows > f.rows {
            return Err(Error(format!("DFlash2 update over {rows} rows, the base captured {}", f.rows)));
        }
        let fr = FeatRows { buf: f.buf, offset: f.offset, rows };
        self.model.forget(self.slot);
        if !draft || self.drafts == 0 {
            self.model.append(self.gpu, self.slot, fr, f.pos0)?;
            return Ok(None);
        }
        let anchor = next[rows - 1];
        let (pos, k) = (f.pos0 + rows, self.drafts);
        let (m, g) = (&mut *self.model, self.gpu);
        let block = m.append_propose(g, self.slot, fr, f.pos0, anchor, pos, k, self.emb, &self.lm, self.vmap)?;
        Ok(block.first().copied())
    }
}

impl<B: SpecBase + ?Sized> Drafter<B> for DFlashDrafter<'_> {
    fn update(&mut self, base: &B, next: &[u32], draft: bool) -> Result<Option<u32>> {
        let f = base.features().ok_or_else(|| Error("DFlash2: the base captured no target features".into()))?;
        self.follow(f, next, draft)
    }

    fn drafts(&mut self, first: u32, k: usize) -> Result<Vec<u32>> {
        let block = self.model.drafts(self.slot, k)?;
        if block.first() != Some(&first) {
            return Err(Error("DFlash2: drafts requested for another block".into()));
        }
        Ok(block)
    }

    fn chain(&mut self, _token: u32) -> Result<u32> {
        Err(Error("DFlash2 drafts whole blocks (no chained steps)".into()))
    }

    fn offset(&self) -> usize {
        self.model.next_pos(self.slot)
    }

    fn rewind(&mut self, _offset: usize) {}
}
