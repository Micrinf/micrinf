//! Prefill kernel signatures (kernels/prefill_*.metal bodies) and their library builder.
//!
//! Same scheme as [`crate::specs`] (MLX-style bodies wrapped by [`crate::mlx_kernel`]), kept separate so the decode
//! engine's spec table is not touched. Every prefill library starts with the MLX steel NAX header
//! (`kNaxHeader`, kernels/nax.metal) and the prefill helpers (`kPfHeader`).
use crate::gpu::{Arg, Encoder, Gpu, Pipeline, Recorder, Result};

/// Where prefill dispatches go: a live encoder ([`Encoder`]) or a [`Recorder`].
pub trait Enc {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()>;
    fn barrier(&self);
}

impl Enc for Encoder<'_> {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        Encoder::dispatch(self, p, args, grid, tg)
    }
    fn barrier(&self) {
        Encoder::barrier(self)
    }
}

impl Enc for Recorder {
    fn dispatch(&self, p: &Pipeline, args: &[Arg], grid: [usize; 3], tg: [usize; 3]) -> Result<()> {
        Recorder::dispatch(self, p, args, grid, tg)
    }
    fn barrier(&self) {
        Recorder::barrier(self)
    }
}

use crate::kernels::{nax, own, trellis};
use crate::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};

use Dtype::{F16, F32, I32, I8, U32, U8};

/// One prefill kernel body and its signature.
#[derive(Debug)]
pub struct PfSpec {
    pub name: &'static str,
    pub inputs: &'static [(&'static str, Dtype)],
    pub outputs: &'static [(&'static str, Dtype)],
    pub tparams: &'static [&'static str],
    pub body: &'static str,
    /// inputs in the `constant` address space (small parameter blocks)
    pub constant: &'static [&'static str],
    /// grid / threadgroup, for reference
    pub launch: &'static str,
}

pub static PF_Q8_GEMM: PfSpec = PfSpec {
    name: "pf_q8_gemm",
    inputs: &[("x", F16), ("w", U32), ("s", F16), ("b", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "WM"],
    body: own::kPfQ8Gemm,
    constant: &["prm"],
    launch: "grid (N/64*WM*32, ceil(M/BM), 1) tg (WM*32, 1, 1); prm = [M]",
};

/// A trellis dense tensor (src/c8.rs, rows4) dequantized to fp16 in the original domain (kernels/c8.metal kC8Deq):
/// the trellis projections of a prefill chunk run as fp16 GEMMs on this copy.
pub static PF_C8_DEQ: PfSpec = PfSpec {
    name: "pf_c8_deq",
    inputs: &[("w", U32), ("sc", F32), ("sg_", I8)],
    outputs: &[("out", F16)],
    tparams: &["K", "N", "N0", "CK"],
    body: own::kC8Deq,
    constant: &[],
    launch: "grid (N * 256, 1, 1) tg (256, 1, 1)",
};

/// x' = H (signs * x) of the chunk's rows for one tensor or a fused pair, in kC8Nax's column order (kernels/c8.metal
/// kPfC8Rot).
pub static PF_C8_ROT: PfSpec = PfSpec {
    name: "pf_c8_rot",
    inputs: &[("x", F16), ("sg_", I8), ("prm", I32)],
    outputs: &[("xr", F16)],
    tparams: &["K", "NT"],
    body: own::kPfC8Rot,
    constant: &[],
    launch: "grid (NT * 256, rows, 1) tg (256, 1, 1)",
};

/// A trellis dense tensor's prefill GEMM on x' (kernels/c8.metal kC8Nax: MLX's staged NAX GEMM with the W tile
/// decoded into threadgroup memory).
pub static PF_C8_NAX: PfSpec = PfSpec {
    name: "pf_c8_nax",
    inputs: &[("x", F16), ("w", U32), ("sc", F32), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["C", "N", "YS", "XS", "BM", "BN", "NSG"],
    body: own::kC8Nax,
    constant: &[],
    launch: "grid ((N / BN) * 32 NSG, ceil(rows / BM), 1) tg (32 NSG, 1, 1), BM 64 BN 64 NSG 4",
};

pub static PF_F16_GEMM: PfSpec = PfSpec {
    name: "pf_f16_gemm",
    inputs: &[("x", F16), ("w", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "WM"],
    body: own::kPfF16Gemm,
    constant: &["prm"],
    launch: "grid (N/64*WM*32, ceil(M/BM), 1) tg (WM*32, 1, 1); prm = [M]",
};

pub static PF_GDN_PREP: PfSpec = PfSpec {
    name: "pf_gdn_prep",
    inputs: &[
        ("qkvz", F16),
        ("ba", F16),
        ("cst", F16),
        ("cw", F16),
        ("alog", F16),
        ("dtb", F16),
        ("prm", I32),
        ("prmf", F32),
    ],
    outputs: &[("q", F16), ("k", F16), ("v", F16), ("g", F32), ("beta", F32), ("ncst", F16)],
    tparams: &["NK", "NV", "DK", "DV"],
    body: own::kPfGdnPrep,
    constant: &["prm", "prmf"],
    launch: "grid (S*1024, 1, 1) tg (1024, 1, 1); prm = [S], prmf = [reps, inv]",
};

pub static PF_GDN_CHUNK: PfSpec = PfSpec {
    name: "pf_gdn_chunk",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("g", F32), ("beta", F32), ("st", F32), ("prm", I32)],
    outputs: &[("y", F16), ("nst", F32)],
    tparams: &["Dk", "Dv", "Hk", "Hv", "C"],
    body: own::kPfGdnChunk,
    constant: &["prm"],
    launch: "grid (32, Dv/16, Hv) tg (32, 4, 1); prm = [T]",
};

/// The delta rule in two parts on the simple tiles, 32 tokens a step: without the state, then with it.
pub static PF_GDN_PRE: PfSpec = PfSpec {
    name: "pf_gdn_pre",
    inputs: &[("q", F16), ("k", F16), ("g", F32), ("beta", F32), ("prm", I32)],
    outputs: &[("pre", F32)],
    tparams: &["Dk", "Hk", "Hv"],
    body: own::kPfGdnPre,
    constant: &["prm"],
    launch: "grid (32, ceil(T / 32), Hv) tg (32, 1, 1)",
};
pub static PF_GDN_SCAN: PfSpec = PfSpec {
    name: "pf_gdn_scan",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("pre", F32), ("st", F32), ("prm", I32)],
    outputs: &[("y", F16), ("nst", F32)],
    tparams: &["Dk", "Dv", "Hk", "Hv"],
    body: own::kPfGdnScan,
    constant: &["prm"],
    launch: "grid (128 Dv / 32, Hv, 1) tg (128, 1, 1)",
};

pub static PF_GDN_OUT: PfSpec = PfSpec {
    name: "pf_gdn_out",
    inputs: &[("y", F16), ("qkvz", F16), ("nw", F16), ("prm", I32), ("prmf", F32)],
    outputs: &[("hout", F16)],
    tparams: &["NK", "NV", "DK", "DV"],
    body: own::kPfGdnOut,
    constant: &["prm", "prmf"],
    launch: "grid (32, NV, S) tg (32, 1, 1); prmf = [eps]",
};

pub static PF_ATTN_PREP: PfSpec = PfSpec {
    name: "pf_attn_prep",
    inputs: &[("qg", F16), ("kv", F16), ("qk", F16), ("qn", F16), ("kn", F16), ("prm", I32), ("rb", F32), ("pt", I32)],
    outputs: &[("q", F16), ("kc", F16), ("vc", F16), ("ik", F16)],
    tparams: &["NH", "NKV", "HD", "RD", "CAP", "ID", "IH", "KQ", "LP"],
    body: own::kPfAttnPrep,
    constant: &["prm", "rb"],
    launch: "grid (HD/4*(NH+NKV), S, 1) tg (HD/4, 1, 1); prm = [S, off], rb = [log2(theta)]",
};

pub static PF_ATTN: PfSpec = PfSpec {
    name: "pf_attn",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("qg", F16), ("mask", U8), ("prm", I32), ("sc", F32), ("pt", I32)],
    outputs: &[("og", F16)],
    tparams: &["NH", "NKV", "D", "CAP", "BQ", "BK", "WM", "WN", "CAUSAL", "MASK", "KQ", "LP"],
    body: own::kPfAttn,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S/BQ)*WM*WN*32, NH, 1) tg (WM*WN*32, 1, 1); prm = [S, off + S, off, mask row stride]",
};

/// The cache's keys and values of a short prefix as contiguous fp16 rows, and the causal attention that reads them
/// (kPfAttnTile).
pub static PF_KV_COPY: PfSpec = PfSpec {
    name: "pf_kv_copy",
    inputs: &[("kc", F16), ("vc", F16), ("prm", I32), ("pt", I32)],
    outputs: &[("o", F16)],
    tparams: &["NKV", "D", "CAP", "ROWS", "KQ", "LP"],
    body: own::kPfKvCopy,
    constant: &["prm"],
    launch: "grid (D / 8, rows rounded up to 128, 2 NKV) tg (D / 8, 1, 1); prm = [S, off + S]",
};
pub static PF_ATTN_TILE: PfSpec = PfSpec {
    name: "pf_attn_tile",
    inputs: &[("q", F16), ("kv", F16), ("qg", F16), ("prm", I32), ("sc", F32)],
    outputs: &[("og", F16)],
    tparams: &["NH", "NKV", "D", "ROWS"],
    body: own::kPfAttnTile,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S / 64) * 256, NH, 1) tg (256, 1, 1); prm = [S, off + S, off]",
};

/// The groups of large chunks' sparse attention: the group keys in order, the scores, per token the last of its best
/// groups, per block of 4 tokens the union of their groups.
pub static PF_KEY_COPY: PfSpec = PfSpec {
    name: "pf_key_copy",
    inputs: &[("kg", F16), ("pt", I32)],
    outputs: &[("out", F16)],
    tparams: &["LP"],
    body: own::kPfKeyCopy,
    constant: &[],
    launch: "grid (32, ng, 1) tg (32, 1, 1)",
};
pub static PF_SCORES: PfSpec = PfSpec {
    name: "pf_scores",
    inputs: &[("iq", F16), ("kg", F16), ("lp", I32)],
    outputs: &[("sc", F32)],
    tparams: &[],
    body: own::kPfScores,
    constant: &["lp"],
    launch: "grid (ceil(ng / 128) * 128, ceil(S / 16), 1) tg (128, 1, 1)",
};
pub static PF_LIMITS: PfSpec = PfSpec {
    name: "pf_limits",
    inputs: &[("sc", F32), ("lp", I32)],
    outputs: &[("lim", I32)],
    tparams: &["KG"],
    body: own::kPfLimits,
    constant: &["lp"],
    launch: "grid (S * 1024, 1, 1) tg (1024, 1, 1)",
};
pub static PF_BLOCK_GROUPS: PfSpec = PfSpec {
    name: "pf_block_groups",
    inputs: &[("sc", F32), ("lim", I32), ("lp", I32)],
    outputs: &[("un", U32), ("cnt", I32)],
    tparams: &["STRIDE"],
    body: own::kPfBlockGroups,
    constant: &["lp"],
    launch: "grid (ceil(S / 4) * 1024, 1, 1) tg (1024, 1, 1)",
};
/// The sparse attention of 4 tokens at a time over the union of their groups (kPfAttnGroups), and what it reads.
pub static PF_QUERY_ROWS: PfSpec = PfSpec {
    name: "pf_query_rows",
    inputs: &[("q", F16), ("prm", I32)],
    outputs: &[("o", F16)],
    tparams: &["NH", "NKV", "D"],
    body: own::kPfQueryRows,
    constant: &["prm"],
    launch: "grid (D / 4, NH, S) tg (D / 4, NH, 1); prm = [S]",
};
pub static PF_ATTN_GROUPS: PfSpec = PfSpec {
    name: "pf_attn_groups",
    inputs: &[
        ("qr", F16),
        ("kc", F16),
        ("vc", F16),
        ("qg", F16),
        ("un", U32),
        ("cnt", I32),
        ("prm", I32),
        ("sc", F32),
        ("pt", I32),
    ],
    outputs: &[("og", F16)],
    tparams: &["NH", "NKV", "D", "CAP", "STRIDE", "KQ", "LP"],
    body: own::kPfAttnGroups,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S / 4) * 256, NKV, 1) tg (256, 1, 1); prm = [S, off + S, off]",
};

pub static PF_IDX_Q: PfSpec = PfSpec {
    name: "pf_idx_q",
    inputs: &[("qk", F16), ("qw", F16), ("prm", I32), ("rb", F32)],
    outputs: &[("iq", F16)],
    tparams: &["ID", "RD", "IH"],
    body: own::kPfIdxQ,
    constant: &["prm", "rb"],
    launch: "grid (32, IH, S) tg (32, 1, 1); prm = [S, off]",
};

pub static PF_IDX_GROUP_KEYS: PfSpec = PfSpec {
    name: "pf_idx_group_keys",
    inputs: &[("ik", F16), ("kw", F16), ("prm", I32), ("th", F32), ("pt", I32)],
    outputs: &[("kg", F16)],
    tparams: &["RD", "LP"],
    body: own::kPfIdxGroupKeys,
    constant: &["prm", "th"],
    launch: "grid (ceil((g1-g0)/8)*256, 1, 1) tg (256, 1, 1); prm = [g0, g1]",
};

// ---------------------------------------------------------------- glue (kernels/prefill_glue.metal)
pub static PF_HYPER_ACT: PfSpec = PfSpec {
    name: "pf_hyper_act",
    inputs: &[("dn", F16)],
    outputs: &[("a", F16)],
    tparams: &["D", "NS"],
    body: own::kPfHyperAct,
    constant: &[],
    launch: "grid (D, S, 1) tg (D, 1, 1)",
};

pub static PF_HYPER_MIX: PfSpec = PfSpec {
    name: "pf_hyper_mix",
    inputs: &[("up", F16), ("hn", F16), ("bi", F16)],
    outputs: &[("mixed", F16), ("inj", F16)],
    tparams: &["H", "NS", "COMB"],
    body: own::kPfHyperMix,
    constant: &[],
    launch: "grid (H, S, 1) tg (256, 1, 1)",
};

pub static PF_INJECT: PfSpec = PfSpec {
    name: "pf_inject",
    inputs: &[("y", F16), ("inj", F16)],
    outputs: &[("hx", F16)],
    tparams: &["H", "NS"],
    body: own::kPfInject,
    constant: &[],
    launch: "grid (H, S, 1) tg (256, 1, 1)",
};

pub static PF_PLE_GATE: PfSpec = PfSpec {
    name: "pf_ple_gate",
    inputs: &[("kn", F16), ("qn", F16), ("val", F16), ("sq", F32)],
    outputs: &[("gv", F16)],
    tparams: &["H", "NS"],
    body: own::kPfPleGate,
    constant: &[],
    launch: "grid (NS * 512, S, 1) tg (512, 1, 1)",
};

pub static PF_PLE_CONV: PfSpec = PfSpec {
    name: "pf_ple_conv",
    inputs: &[("st", F16), ("gvn", F16), ("gv", F16), ("cw", F16), ("prm", I32)],
    outputs: &[("hx", F16), ("nst", F16)],
    tparams: &["HC"],
    body: own::kPfPleConv,
    constant: &["prm"],
    launch: "grid (HC, S, 1) tg (256, 1, 1)",
};

pub static PF_ROUTER: PfSpec = PfSpec {
    name: "pf_router",
    inputs: &[("logits", F16)],
    outputs: &[("idx", I32), ("w", F16)],
    tparams: &["E", "TOPK"],
    body: own::kPfRouter,
    constant: &[],
    launch: "grid (64, S, 1) tg (64, 1, 1)",
};

pub static PF_MOE_TILES: PfSpec = PfSpec {
    name: "pf_moe_tiles",
    inputs: &[("idx", I32), ("emap", I32), ("prm", I32)],
    outputs: &[("tiles", I32), ("tok", I32), ("pw", I32), ("src", I32), ("cnt", I32)],
    tparams: &["TOPK", "NT", "TS"],
    body: own::kPfMoeTiles,
    constant: &["prm"],
    launch: "grid (1024, 1, 1) tg (1024, 1, 1)",
};

pub static PF_MOE_HAD: PfSpec = PfSpec {
    name: "pf_moe_had",
    inputs: &[("x", F16), ("sgn", F16), ("prm", I32)],
    outputs: &[("xs", F16)],
    tparams: &[],
    body: own::kPfMoeHad,
    constant: &["prm"],
    launch: "grid (128, ceil(S / 4), 1) tg (128, 1, 1)",
};

pub static PF_MOE_ACT: PfSpec = PfSpec {
    name: "pf_moe_act",
    inputs: &[("gu", F16), ("sdn", F16), ("cnt", I32)],
    outputs: &[("hh", F16)],
    tparams: &["I"],
    body: own::kPfMoeAct,
    constant: &[],
    launch: "grid (128, ceil(NR / 4), 1) tg (128, 1, 1)",
};

pub static PF_SWIGLU: PfSpec = PfSpec {
    name: "pf_swiglu",
    inputs: &[("gu", F16)],
    outputs: &[("a", F16)],
    tparams: &["I"],
    body: own::kPfSwiglu,
    constant: &[],
    launch: "grid (I, S, 1) tg (256, 1, 1)",
};

pub static PF_MOE_COMBINE: PfSpec = PfSpec {
    name: "pf_moe_combine",
    inputs: &[
        ("ye", F16),
        ("src", I32),
        ("w", F16),
        ("spy", F16),
        ("idx", I32),
        ("spe", I32),
        ("sg", F16),
        ("sh", F16),
        ("inj", F16),
    ],
    outputs: &[("hx", F16)],
    tparams: &["H", "NS", "KE", "SP"],
    body: own::kPfMoeCombine,
    constant: &[],
    launch: "grid (H, S, 1) tg (256, 1, 1)",
};

pub static PF_INJECT_RMS: PfSpec = PfSpec {
    name: "pf_inject_rms",
    inputs: &[("y", F16), ("inj", F16), ("w", F16)],
    outputs: &[("hx", F16), ("hn", F16)],
    tparams: &["H", "NS"],
    body: own::kPfInjectRms,
    constant: &[],
    launch: "grid (512 * S * NS, 1, 1) tg (512, 1, 1)",
};

pub static PF_MOE_COMBINE_RMS: PfSpec = PfSpec {
    name: "pf_moe_combine_rms",
    inputs: &[
        ("ye", F16),
        ("src", I32),
        ("w", F16),
        ("spy", F16),
        ("idx", I32),
        ("spe", I32),
        ("sg", F16),
        ("sh", F16),
        ("inj", F16),
        ("nw", F16),
    ],
    outputs: &[("hx", F16), ("hn", F16)],
    tparams: &["H", "NS", "KE", "SP"],
    body: own::kPfMoeCombineRms,
    constant: &[],
    launch: "grid (512, S, 1) tg (512, 1, 1)",
};

pub static PF_ROW_COPY: PfSpec = PfSpec {
    name: "pf_row_copy",
    inputs: &[("srcm", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["N"],
    body: own::kPfRowCopy,
    constant: &["prm"],
    launch: "grid (N, 1, 1) tg (256, 1, 1)",
};

/// The dense products of large chunks (kPfMm).
pub static PF_MM: PfSpec = PfSpec {
    name: "pf_mm",
    inputs: &[("x", F16), ("w", F16)],
    outputs: &[("y", F16)],
    tparams: &["K", "N"],
    body: own::kPfMm,
    constant: &[],
    launch: "grid (N, ceil(M / 64), 1) tg (128, 1, 1)",
};
/// The two products of a hyper-connection with what follows them, on kPfMm's tiles.
pub static PF_MM_DOWN: PfSpec = PfSpec { name: "pf_mm_down", body: own::kPfMmDown, ..PF_MM };
pub static PF_MM_MIX: PfSpec = PfSpec {
    name: "pf_mm_mix",
    inputs: &[("x", F16), ("w", F16), ("hn", F16), ("bi", F16)],
    outputs: &[("y", F16), ("inj", F16)],
    tparams: &["K", "INJ"],
    body: own::kPfMmMix,
    constant: &[],
    launch: "grid (2048, ceil(M / 32), 1) tg (128, 1, 1)",
};

pub static PF_THIN_GEMM: PfSpec = PfSpec {
    name: "pf_thin_gemm",
    inputs: &[("x", F16), ("w", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "SN", "KS"],
    body: own::kPfThinGemm,
    constant: &["prm"],
    launch: "grid (ceil(M/32) ceil(N/(32 SN)) * 32 SN KS, 1, 1) tg (32 SN KS, 1, 1)",
};

/// The engine's kRms (MLX rms_single_row, Qwen4 (1 + w)) for any number of rows.
pub static PF_RMS: PfSpec = PfSpec {
    name: "pf_rms",
    inputs: &[("x", F16), ("w", F16)],
    outputs: &[("y", F16)],
    tparams: &["AXIS", "XS", "YS", "WR"],
    body: own::kRms,
    constant: &[],
    launch: "grid (TG * R, 1, 1) tg (TG, 1, 1), TG = ceil(AXIS / 128) * 32",
};

/// The engine's kGemvF16 (MLX gemv, non-transposed): here the matrix is the chunk's activations [S, K] and the vector
/// a weight row (shared_expert_gate: mx::matmul with N = 1 runs MLX gemv with the activations as the matrix).
pub static PF_GEMV: PfSpec = PfSpec {
    name: "pf_gemv",
    inputs: &[("w", F16), ("x", F16), ("idx", I32), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "BN", "SM", "SN", "TM", "TN", "GATE", "RZ"],
    body: own::kGemvF16,
    constant: &[],
    launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
};

/// kernels/trellis.metal kGroupedNax2 (routed experts, one expert per tile of <= 64 rows; W rows decoded straight into
/// the NAX left operand; tg 32 NSW NSTK threads) with an early exit for tiles of 0 rows (the GPU-built worst-case tile
/// list) and for tiles of another part codec than `FMT`, the one this instance decodes.
pub static PF_GROUPED_NAX2: std::sync::LazyLock<PfSpec> = std::sync::LazyLock::new(|| {
    PfSpec {
    name: "pf_grouped_nax2",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["C", "R", "BM", "BN", "XK", "NSW", "NSTK", "XIND", "MINR", "FMT"],
    body: Box::leak(format!("  if (tiles[threadgroup_position_in_grid.y * 4 + 2] <= 0 || tiles[threadgroup_position_in_grid.y * 4 + 3] < MINR) return;\n  if (trellis_expert(emap, tiles[threadgroup_position_in_grid.y * 4]).f != FMT) return;\n{}", trellis::kGroupedNax2).into_boxed_str()),
    constant: &[],
    launch: "grid ((R / BN) * 32 NSW NSTK, NT, 1) tg (32 NSW NSTK, 1, 1), BM 64 BN 128 XK 64 NSW 8 NSTK 1; XIND: X row of tile row t = xi[t]",
}
});

/// routed experts with fewer than MINR rows in a chunk: column tiles on the ALU (kPfColA gate_up, kPfColB down)
pub static PF_COL_A: PfSpec = PfSpec {
    name: "pf_col_a",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["MINR", "FAST"],
    body: trellis::kPfColA,
    constant: &[],
    launch: "grid ((512 / 8) * 256, NT, 1) tg (256, 1, 1)",
};
pub static PF_COL_B: PfSpec = PfSpec {
    name: "pf_col_b",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["MINR", "FAST"],
    body: trellis::kPfColB,
    constant: &[],
    launch: "grid ((2048 * 4 / 256) * 256, NT, 1) tg (256, 1, 1)",
};

// ---------------------------------------------------------------- long context (kernels/longctx_prefill.metal)
pub static PF_LC_SCORE_NAX: PfSpec = PfSpec {
    name: "lc_pf_score_nax",
    inputs: &[("iq", F16), ("kg", F16), ("lp", I32), ("pt", I32)],
    outputs: &[("sc", F32)],
    tparams: &["LP"],
    body: own::kLcPfScoreNax,
    constant: &[],
    launch: "grid (ceil(ng / 128) * 256, ceil(S / 16), 1) tg (256, 1, 1)",
};

pub static PF_LC_SELECT_LIST: PfSpec = PfSpec {
    name: "lc_pf_select_list",
    inputs: &[("sc", F32), ("lp", I32)],
    outputs: &[("words", U32), ("rsel", I32)],
    tparams: &["KG", "BQ", "MAXG", "LIST"],
    body: own::kLcPfSelect,
    constant: &[],
    launch: "grid (S * 1024, 1, 1) tg (1024, 1, 1)",
};

pub static PF_LC_GATHER_ATTN: PfSpec = PfSpec {
    name: "lc_pf_gather_attn",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("qg", F16), ("rsel", I32), ("lp", I32), ("pt", I32)],
    outputs: &[("og", F16)],
    tparams: &["KG", "NSG", "KQ", "KVS", "QR", "LP"],
    body: own::kLcPfGatherAttn,
    constant: &[],
    launch: "grid (S * NSG * 32, 2, 1) tg (NSG * 32, 1, 1)",
};

/// One compiled instantiation.
pub struct PfInstance {
    pub host_name: String,
    pub function: String,
}

impl PfSpec {
    pub fn instance(&'static self, targs: &[i64]) -> PfInstance {
        assert_eq!(targs.len(), self.tparams.len(), "{}: template arguments", self.name);
        let targs: Vec<(&str, TArg)> = self.tparams.iter().zip(targs).map(|(n, v)| (*n, TArg::Int(*v))).collect();
        let k = MlxKernel {
            name: self.name,
            inputs: self.inputs,
            outputs: self.outputs,
            body: self.body,
            constant: self.constant,
        };
        assert!(!k.has_shape_params(), "{}: body uses _shape/_strides", self.name);
        PfInstance { host_name: k.host_name(&targs), function: k.function(&targs) }
    }

    /// The instance's host name only (no source text: cheap enough for every dispatch).
    pub fn host_name(&'static self, targs: &[i64]) -> String {
        let targs: Vec<(&str, TArg)> = self.tparams.iter().zip(targs).map(|(n, v)| (*n, TArg::Int(*v))).collect();
        let k = MlxKernel {
            name: self.name,
            inputs: self.inputs,
            outputs: self.outputs,
            body: self.body,
            constant: self.constant,
        };
        k.host_name(&targs)
    }
}

/// Full library source: MLX prelude, NAX header, trellis formats, codecs and bank layout (`store::metal_header` for
/// every part codec of the format table), prefill helpers (kPfHeader, kPfGdnOps), the functions.
pub fn source(instances: &[PfInstance]) -> String {
    source_for(instances, crate::store::trellis_codecs())
}

/// [`source`] with the trellis expert kernels for the part codecs `codecs` only (`store::codecs_of`).
pub fn source_for(instances: &[PfInstance], codecs: &[crate::codec::Codec]) -> String {
    let header = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
        nax::kNaxHeader,
        crate::store::metal_header(codecs),
        trellis::kHeader,
        trellis::kLib,
        own::HEADER,
        crate::c8::header_prefill(),
        crate::longctx::HEADER,
        own::kPfHeader,
        own::kPfGdnOps,
        own::kPfGlueHeader
    );
    let funcs: Vec<String> = instances.iter().map(|i| i.function.clone()).collect();
    library_source(&header, &funcs)
}

/// Compiles `instances` into one library (math settings of [`Gpu::compile`]); pipelines in order.
pub fn build(gpu: &Gpu, instances: &[PfInstance]) -> Result<Vec<Pipeline>> {
    build_for(gpu, instances, crate::store::trellis_codecs())
}

/// [`build`] with the trellis expert kernels for the part codecs `codecs` ([`source_for`]).
pub fn build_for(gpu: &Gpu, instances: &[PfInstance], codecs: &[crate::codec::Codec]) -> Result<Vec<Pipeline>> {
    let lib = gpu.compile(&source_for(instances, codecs))?;
    instances.iter().map(|i| gpu.pipeline(&lib, &i.host_name)).collect()
}

/// INT8 GEMM tile configuration: BM rows per threadgroup, WM simdgroups (BN = BK = 64).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GemmCfg {
    pub bm: usize,
    pub wm: usize,
}

impl GemmCfg {
    pub const fn new(bm: usize, wm: usize) -> Self {
        GemmCfg { bm, wm }
    }
    /// MLX's tile for M > 16 (affine_qmm_t_nax bm 64 bn 64 wm 4 wn 1), the fastest measured on the M5 for every
    /// prefill shape.
    pub fn pick(_k: usize, _n: usize) -> Self {
        GemmCfg::new(64, 4)
    }
    pub fn instance(&self, k: usize, n: usize) -> PfInstance {
        assert!(k.is_multiple_of(128) && n.is_multiple_of(64), "q8 GEMM needs K % 128 == 0 and N % 64 == 0");
        PF_Q8_GEMM.instance(&[k as i64, n as i64, self.bm as i64, self.wm as i64])
    }
    pub fn instance_f16(&self, k: usize, n: usize) -> PfInstance {
        assert!(k.is_multiple_of(64) && n.is_multiple_of(64), "fp16 GEMM needs K % 64 == 0 and N % 64 == 0");
        PF_F16_GEMM.instance(&[k as i64, n as i64, self.bm as i64, self.wm as i64])
    }
    pub fn launch(&self, m: usize, n: usize) -> ([usize; 3], [usize; 3]) {
        let t = self.wm * 32;
        ([n / 64 * t, m.div_ceil(self.bm), 1], [t, 1, 1])
    }
}

/// y[M, N] = x[M, K] W^T, fp16 W (N % 64 == 0). `prm` holds `[M]`.
pub fn f16_gemm(
    enc: &dyn Enc,
    p: &Pipeline,
    cfg: GemmCfg,
    m: usize,
    n: usize,
    x: Arg,
    w: Arg,
    prm: Arg,
    y: Arg,
) -> Result<()> {
    let (grid, tg) = cfg.launch(m, n);
    enc.dispatch(p, &[x, w, prm, y], grid, tg)
}

/// y[M, N] = x[M, K] W^T (INT8 g128). `prm` holds `[M]` (i32).
#[allow(clippy::too_many_arguments)]
pub fn q8_gemm(
    enc: &dyn Enc,
    p: &Pipeline,
    cfg: GemmCfg,
    m: usize,
    n: usize,
    x: Arg,
    w: [Arg; 3],
    prm: Arg,
    y: Arg,
) -> Result<()> {
    let (grid, tg) = cfg.launch(m, n);
    enc.dispatch(p, &[x, w[0], w[1], w[2], prm, y], grid, tg)
}
