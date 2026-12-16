//! Per-layer weight views (offsets into the arena and the expert banks), per-layer state, activations and decode
//! step variants.

use super::*;

// ------------------------------------------------------------------ weights
/// A quantized linear in the arena: INT8 / INT4 (MLX affine g128: `w` weight, `s` scales, `b` biases) or a trellis
/// tensor (`c8`: `w` words (rows4 or rows1), `s` f32 row scales, the signs in [`C8Lin`]).
#[derive(Clone, Copy, Debug)]
pub(super) struct QLin {
    pub(super) w: usize,
    pub(super) s: usize,
    pub(super) b: usize,
    pub(super) n: usize,
    pub(super) k: usize,
    pub(super) bits: usize,
    pub(super) c8: Option<C8Lin>,
}
/// The trellis part of a [`QLin`] (src/c8.rs).
#[derive(Clone, Copy, Debug)]
pub(super) struct C8Lin {
    /// i8 signs of the input rotation (a second tensor's right after, K further on)
    pub(super) sg: usize,
    /// rows of the first tensor (fused pairs: rows n0.. read the second tensor's x'); n for one tensor
    pub(super) n0: usize,
    /// bits per weight of the second tensor of a fused pair whose tensors have different rates (0: the same as the
    /// first's `QLin::bits`)
    pub(super) bits2: usize,
    /// a fused pair whose tensors share their signs (`signs_shared_with`): one x' serves both
    pub(super) one_x: bool,
}
impl QLin {
    /// The `CK` of the trellis dense kernels (kernels/c8.metal DenseCodec): the bits per weight of the tensor; a fused
    /// pair of two rates: the first tensor's, and the second's shifted left by 4.
    pub(super) fn ck(&self) -> usize {
        self.bits | self.c8.map_or(0, |c| c.bits2 << 4)
    }
}
impl QLin {
    /// the 4-bit lm_head copy's view (lm4 buffers bound separately)
    pub(super) fn lm4(n: usize) -> QLin {
        QLin { w: 0, s: 0, b: 0, n, k: H, bits: 4, c8: None }
    }
}
#[derive(Clone, Copy, Debug)]
pub(super) struct HLin {
    pub(super) w: usize,
    pub(super) n: usize,
    pub(super) k: usize,
}

pub(super) struct HyperW {
    pub(super) norm: usize,
    pub(super) down: QLin,
    pub(super) up: QLin,
    pub(super) inject: Option<HLin>,
}
pub(super) struct LinW {
    pub(super) qkvz: QLin,
    pub(super) ba: HLin,
    pub(super) conv_w: usize,
    pub(super) alog: usize,
    pub(super) dtb: usize,
    pub(super) nw: usize,
    pub(super) out: QLin,
}
pub(super) struct AttnW {
    pub(super) q: QLin,
    pub(super) kv: HLin,
    pub(super) iqk: HLin,
    pub(super) qn: usize,
    pub(super) kn: usize,
    pub(super) iqn: usize,
    pub(super) ikn: usize,
    pub(super) o: QLin,
}
pub(super) struct PleW {
    pub(super) key: HLin,
    pub(super) val: HLin,
    pub(super) norm_key: usize,
    pub(super) norm_query: usize,
    pub(super) norm_conv: usize,
    pub(super) conv_w: usize,
}
pub(super) struct SpecialExpert {
    pub(super) e: i32,
    pub(super) gu: Buffer,
    pub(super) dn: Buffer,
}
pub(super) struct MoeW {
    pub(super) router: HLin,
    pub(super) sgu: QLin,
    pub(super) sdown: QLin,
    pub(super) sgate: usize,
    pub(super) bank: LayerBank,
    pub(super) special: Option<SpecialExpert>,
}
pub(super) enum Mixer {
    Lin(LinW),
    Attn(AttnW),
}
pub(super) struct LayerW {
    pub(super) ple: Option<PleW>,
    pub(super) attn_hc: HyperW,
    pub(super) mixer: Mixer,
    pub(super) mlp_hc: HyperW,
    pub(super) moe: MoeW,
}

// ------------------------------------------------------------------ state
pub(super) struct LayerState {
    /// DeltaNet: state [NV][DV][DK] f32 (in place), conv state ping-pong [2][3][CD] fp16
    pub(super) st: Option<Buffer>,
    pub(super) conv: Option<[Buffer; 2]>,
    /// attention: K, V [NKV][CAP][HD], indexer keys [CAP][128], group keys [CAP/4][128]
    pub(super) kc: Option<Buffer>,
    pub(super) vc: Option<Buffer>,
    pub(super) ik: Option<Buffer>,
    pub(super) kg: Option<Buffer>,
}

/// Activations and small per-token buffers (shared by all layers; stages are separated by barriers).
pub(super) struct Act {
    pub(super) hx: Buffer,
    pub(super) inv: Buffer,
    pub(super) dn: Buffer,
    pub(super) bi: Buffer,
    pub(super) mixed: Buffer,
    pub(super) inj: Buffer,
    pub(super) qkvz: Buffer,
    pub(super) ba: Buffer,
    pub(super) hout: Buffer,
    pub(super) qg: Buffer,
    pub(super) kv: Buffer,
    pub(super) qk: Buffer,
    pub(super) q: Buffer,
    pub(super) og: Buffer,
    /// the parts of the attention sums (kAttnKeys)
    pub(super) part: Buffer,
    pub(super) iq: Buffer,
    pub(super) sc: Buffer,
    pub(super) toks: Buffer,
    pub(super) rl: Buffer,
    pub(super) idx: Buffer,
    pub(super) w: Buffer,
    pub(super) xh: Buffer,
    pub(super) h: Buffer,
    pub(super) y: Buffer,
    pub(super) sgu: Buffer,
    pub(super) sh: Buffer,
    pub(super) sg: Buffer,
    pub(super) spgu: Buffer,
    pub(super) spa: Buffer,
    pub(super) spy: Buffer,
    pub(super) emb: Buffer,
    pub(super) emb_row: Buffer,
    pub(super) knr: Buffer,
    pub(super) kn: Buffer,
    pub(super) qn: Buffer,
    pub(super) val: Buffer,
    pub(super) gv: Buffer,
    pub(super) gvn: Buffer,
    pub(super) ple: [Buffer; 2],
    pub(super) logits: Buffer,
    /// x' of the final hidden state for a trellis lm_head (stage 1, then stage 2 when its signs differ) [2][H]
    pub(super) xlm: Buffer,
    /// x' of a trellis hyper down (kC8HyperX) [8192] fp16
    pub(super) c8h: Buffer,
    pub(super) cand: Buffer,
    pub(super) out: Buffer,
    /// per-token int params: [pos, attention keys, group to finish, groups, T, 0, 0, 0]
    pub(super) prm: Buffer,
    /// float constants: [log2(theta), 1/sqrt(hd), sqrt(hidden), sqrt(128), theta]
    pub(super) fc: Buffer,
    /// deltanet [eps, eps / dk, 1 / sqrt(dk)]
    pub(super) dprm: Buffer,
    /// per layer [special expert id or -1, 0]
    pub(super) spprm: Buffer,
    pub(super) dh: Buffer,
    /// the row count 1 (kA1Q8's nr in decode steps)
    pub(super) one: Buffer,
    /// 0 ..= SCORE_ROWS (the row counts of kIdxScores)
    pub(super) counts: Buffer,
    pub(super) vmap: Buffer,
}

/// What differs between the recorded command lists of two decode steps: everything else (position, KV length,
/// group count, token, n-gram row, experts) lives in GPU buffers, so a variant's list is recorded once and replayed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(super) struct Variant {
    /// sequence (engine/seq.rs: its state buffers and KV offsets are bound)
    pub(super) slot: usize,
    /// conv-state ping-pong parity
    pub(super) par: usize,
    /// sparse attention (context > 2051 tokens): indexer scoring + top-k
    pub(super) sparse: bool,
    /// this token completes an indexer group (its pooled key is computed)
    pub(super) group_done: bool,
    /// tiered KV (engine/tiered.rs): the selection among resident pages, mapped to slot rows
    pub(super) tier: bool,
}
