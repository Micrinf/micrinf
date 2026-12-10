//! Long-context (128K tokens and beyond) prefill attention for the 10 full-attention layers: the QSA indexer (top-512 of
//! the T / 4 pooled group keys per query row) and the sparse attention over each row's selected groups. Used by
//! src/prefill for chunks whose context exceeds 2051 tokens; the kernels are in kernels/longctx_prefill.metal
//! (helpers in longctx_header.metal) and are instantiated by src/prefill/kernels.rs:
//!
//! | kernel | what | grid |
//! |---|---|---|
//! | `kLcPfScoreNax` | S x ng scores on the NAX tiles, relu + head sum fused | (ng / 128, S / 16) x 256 |
//! | `kLcPfSelect` (LIST) | per-row top-512 (or all nv <= 512 valid groups) -> per-row sorted group ids | S x 1024 |
//! | `kLcPfGatherAttn` | per-(query, kv head) gather of exactly its tokens (2048 + tail), output gate | (S, 2) x 64 |
//!
//! Decode uses the engine's own sparse kernels (kIdxScore, kIdxTopk, kSdpa with SPARSE, kernels/attn.metal).
//!
//! Selection order: descending score, exact ties by lower group index (what MLX argpartition does: a stable sort of
//! -score). Scores are float32 dots in a different order than MLX's matmul, so groups whose scores differ by a few ulps
//! at the top-512 boundary can swap.
//!
//! All kernels take the int32 parameter block [`Params`] (`lp`), so one encoded command sequence serves any T.

/// Selected groups per query (indexer_budget 2048 / indexer_compress_ratio 4).
pub const KG: usize = 512;
/// Tokens per group.
pub const RATIO: usize = 4;
/// Indexer head dim, query heads.
pub const ID: usize = 128;
pub const IH: usize = 4;
/// Attention: query heads, kv heads, head dim, rotary dims.
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
pub const RD: usize = 64;
/// Groups of a 128K context (the selection itself has no limit: tests/longctx_select.rs checks 1M tokens).
pub const MAX_GROUPS: usize = 32768;
/// Query rows per block of `kLcPfSelect`.
pub const PF_BQ: usize = 16;
/// Simdgroups per (query, kv head) threadgroup of `kLcPfGatherAttn`.
pub const GATHER_NSG: usize = 2;

use crate::gpu::Buffer;

/// Helpers shared by the long-context kernels (a library header).
pub const HEADER: &str = include_str!("../../kernels/longctx_header.metal");

/// The int32 parameter block every long-context kernel reads (`lp` in the Metal sources).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Params {
    /// tokens in the cache after the chunk (off + S)
    pub t: i32,
    /// complete groups: floor((off + S) / 4)
    pub ng: i32,
    /// KV cache capacity (rows per kv head)
    pub cap: i32,
    /// unused by the prefill kernels (fixed slots of the block layout)
    pub nsel: i32,
    pub ch: i32,
    pub nsplit: i32,
    pub g0: i32,
    pub g1: i32,
    /// query rows, position of row 0, row strides of the selection words and lists
    pub s: i32,
    pub off: i32,
    pub wstride: i32,
    pub ustride: i32,
    /// row stride of the score matrix (ng)
    pub sstride: i32,
}

impl Params {
    /// Prefill chunk: `s` query rows at positions off .. off + s - 1 (`s` a multiple of 16), cache capacity `cap`.
    pub fn prefill(s: usize, off: usize, cap: usize) -> Self {
        let ng = (off + s) / RATIO;
        Params {
            t: (off + s) as i32,
            ng: ng as i32,
            cap: cap as i32,
            s: s as i32,
            off: off as i32,
            wstride: ng as i32,
            ustride: ng as i32,
            sstride: ng as i32,
            ..Default::default()
        }
    }

    pub fn as_array(&self) -> [i32; 16] {
        let p = self;
        [p.t, p.ng, p.cap, p.nsel, p.ch, p.nsplit, p.g0, p.g1, p.s, p.off, p.wstride, p.ustride, p.sstride, 0, 0, 0]
    }

    /// Writes the block into `buf` at element offset `at` (16 int32 per block).
    ///
    /// # Safety
    /// The GPU must not be using `buf`.
    pub unsafe fn write(&self, buf: &Buffer, at: usize) {
        // SAFETY: the GPU does not use `buf` (this function's contract); a temporary view, bounds checked
        unsafe { buf.as_mut_slice::<i32>()[at..at + 16].copy_from_slice(&self.as_array()) };
    }
}
