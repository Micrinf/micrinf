//! Prefill kernel signatures (kernels/*_prefill.metal bodies) and their library builder.
use crate::device::gpu::{Arg, Encoder, Gpu, Pipeline, Recorder, Result};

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

use crate::kernels;
use crate::specs::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};

use Dtype::{F16, F32, I32, I8, U32, U8};

/// Same scheme as [`crate::specs`] (MLX-style bodies wrapped by [`crate::specs::mlx_kernel`]), kept separate so the decode
/// engine's spec table is not touched. Every prefill library starts with the MLX steel NAX header
/// (`nax_header`, kernels/nax.metal) and the prefill helpers (`prefill_mlx_header`).
///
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

/// A trellis dense tensor (weights/trellis.rs, rows4) dequantized to fp16 in the original domain (kernels/dense_prefill.metal dense_trellis_decode_prefill):
/// the trellis projections of a prefill chunk run as fp16 GEMMs on this copy.
pub static DENSE_TRELLIS_DECODE_PREFILL: PfSpec = PfSpec {
    name: "dense_trellis_decode_prefill",
    inputs: &[("w", U32), ("sc", F32), ("sg_", I8)],
    outputs: &[("out", F16)],
    tparams: &["K", "N", "N0", "CK"],
    body: kernels::dense_trellis_decode_prefill,
    constant: &[],
    launch: "grid (N * 256, 1, 1) tg (256, 1, 1)",
};

/// x' = H (signs * x) of the chunk's rows for one tensor or a fused pair, in dense_trellis_matmul_prefill_nax's column order (kernels/dense_prefill.metal
/// dense_trellis_rotate_prefill).
pub static DENSE_TRELLIS_ROTATE_PREFILL: PfSpec = PfSpec {
    name: "dense_trellis_rotate_prefill",
    inputs: &[("x", F16), ("sg_", I8), ("prm", I32)],
    outputs: &[("xr", F16)],
    tparams: &["K", "NT"],
    body: kernels::dense_trellis_rotate_prefill,
    constant: &[],
    launch: "grid (NT * 256, rows, 1) tg (256, 1, 1)",
};

/// A trellis dense tensor's prefill GEMM on x' (kernels/dense_prefill.metal dense_trellis_matmul_prefill_nax: MLX's staged NAX GEMM with the W tile
/// decoded into threadgroup memory).
pub static DENSE_TRELLIS_MATMUL_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_trellis_matmul_prefill_nax",
    inputs: &[("x", F16), ("w", U32), ("sc", F32), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["C", "N", "YS", "XS", "BM", "BN", "NSG", "CK"],
    body: kernels::dense_trellis_matmul_prefill_nax,
    constant: &[],
    launch: "grid ((N / BN) * 32 NSG, ceil(rows / BM), 1) tg (32 NSG, 1, 1), BM 64 BN 64 NSG 4; \
             CK the tensor's codec (8: C8)",
};

pub static DENSE_MATMUL_STAGED_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_staged_prefill_nax",
    inputs: &[("x", F16), ("w", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "WM"],
    body: kernels::dense_matmul_staged_prefill_nax,
    constant: &["prm"],
    launch: "grid (N/64*WM*32, ceil(M/BM), 1) tg (WM*32, 1, 1); prm = [M]",
};

pub static DELTANET_PREP_PREFILL: PfSpec = PfSpec {
    name: "deltanet_prep_prefill",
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
    body: kernels::deltanet_prep_prefill,
    constant: &["prm", "prmf"],
    launch: "grid (S*1024, 1, 1) tg (1024, 1, 1); prm = [S], prmf = [reps, inv]",
};

pub static DELTANET_CHUNK_PREFILL_NAX: PfSpec = PfSpec {
    name: "deltanet_chunk_prefill_nax",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("g", F32), ("beta", F32), ("st", F32), ("prm", I32)],
    outputs: &[("y", F16), ("nst", F32)],
    tparams: &["Dk", "Dv", "Hk", "Hv", "C"],
    body: kernels::deltanet_chunk_prefill_nax,
    constant: &["prm"],
    launch: "grid (32, Dv/16, Hv) tg (32, 4, 1); prm = [T]",
};

/// The delta rule in two parts on the simple tiles, 32 tokens a step: without the state, then with it.
pub static DELTANET_SCAN_PREP_PREFILL_NAX: PfSpec = PfSpec {
    name: "deltanet_scan_prep_prefill_nax",
    inputs: &[("q", F16), ("k", F16), ("g", F32), ("beta", F32), ("prm", I32)],
    outputs: &[("pre", F32)],
    tparams: &["Dk", "Hk", "Hv"],
    body: kernels::deltanet_scan_prep_prefill_nax,
    constant: &["prm"],
    launch: "grid (32, ceil(T / 32), Hv) tg (32, 1, 1)",
};
pub static DELTANET_SCAN_PREFILL_NAX: PfSpec = PfSpec {
    name: "deltanet_scan_prefill_nax",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("pre", F32), ("st", F32), ("prm", I32)],
    outputs: &[("y", F16), ("nst", F32)],
    tparams: &["Dk", "Dv", "Hk", "Hv"],
    body: kernels::deltanet_scan_prefill_nax,
    constant: &["prm"],
    launch: "grid (128 Dv / 32, Hv, 1) tg (128, 1, 1)",
};

pub static DELTANET_OUT_PREFILL: PfSpec = PfSpec {
    name: "deltanet_out_prefill",
    inputs: &[("y", F16), ("qkvz", F16), ("nw", F16), ("prm", I32), ("prmf", F32)],
    outputs: &[("hout", F16)],
    tparams: &["NK", "NV", "DK", "DV"],
    body: kernels::deltanet_out_prefill,
    constant: &["prm", "prmf"],
    launch: "grid (32, NV, S) tg (32, 1, 1); prmf = [eps]",
};

pub static ATTENTION_PREP_PREFILL: PfSpec = PfSpec {
    name: "attention_prep_prefill",
    inputs: &[
        ("qg", F16),
        ("kv", F16),
        ("qk", F16),
        ("qn", F16),
        ("kn", F16),
        ("prm", I32),
        ("rb", F32),
        ("pt", I32),
        ("rp", I32),
    ],
    outputs: &[("q", F16), ("kc", F16), ("vc", F16), ("ik", F16)],
    tparams: &["NH", "NKV", "HD", "RD", "CAP", "ID", "IH", "KQ", "LP"],
    body: kernels::attention_prep_prefill,
    constant: &["prm", "rb"],
    launch:
        "grid (HD/4*(NH+NKV), S, 1) tg (HD/4, 1, 1); prm = [S, off], rb = [log2(theta)], rp = [S][3] rope positions",
};

pub static ATTENTION_SPLIT_DIM_PREFILL_NAX: PfSpec = PfSpec {
    name: "attention_split_dim_prefill_nax",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("qg", F16), ("mask", U8), ("prm", I32), ("sc", F32), ("pt", I32)],
    outputs: &[("og", F16)],
    tparams: &["NH", "NKV", "D", "CAP", "BQ", "BK", "WM", "WN", "CAUSAL", "MASK", "KQ", "LP"],
    body: kernels::attention_split_dim_prefill_nax,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S/BQ)*WM*WN*32, NH, 1) tg (WM*WN*32, 1, 1); prm = [S, off + S, off, mask row stride]",
};

/// The cache's keys and values of a short prefix as contiguous fp16 rows, and the causal attention that reads them
/// (attention_tile_prefill_nax).
pub static ATTENTION_KV_COPY_PREFILL: PfSpec = PfSpec {
    name: "attention_kv_copy_prefill",
    inputs: &[("kc", F16), ("vc", F16), ("prm", I32), ("pt", I32)],
    outputs: &[("o", F16)],
    tparams: &["NKV", "D", "CAP", "ROWS", "KQ", "LP"],
    body: kernels::attention_kv_copy_prefill,
    constant: &["prm"],
    launch: "grid (D / 8, rows rounded up to 128, 2 NKV) tg (D / 8, 1, 1); prm = [S, off + S]",
};
pub static ATTENTION_TILE_PREFILL_NAX: PfSpec = PfSpec {
    name: "attention_tile_prefill_nax",
    inputs: &[("q", F16), ("kv", F16), ("qg", F16), ("prm", I32), ("sc", F32)],
    outputs: &[("og", F16)],
    tparams: &["NH", "NKV", "D", "ROWS"],
    body: kernels::attention_tile_prefill_nax,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S / 64) * 256, NH, 1) tg (256, 1, 1); prm = [S, off + S, off]",
};

/// The groups of large chunks' sparse attention: the group keys in order, the scores, per token the last of its best
/// groups, per block of 4 tokens the union of their groups.
pub static ATTENTION_KEY_COPY_PREFILL: PfSpec = PfSpec {
    name: "attention_key_copy_prefill",
    inputs: &[("kg", F16), ("pt", I32)],
    outputs: &[("out", F16)],
    tparams: &["LP"],
    body: kernels::attention_key_copy_prefill,
    constant: &[],
    launch: "grid (32, ng, 1) tg (32, 1, 1)",
};
pub static ATTENTION_INDEXER_SCORES_PREFILL_NAX: PfSpec = PfSpec {
    name: "attention_indexer_scores_prefill_nax",
    inputs: &[("iq", F16), ("kg", F16), ("lp", I32)],
    outputs: &[("sc", F32)],
    tparams: &[],
    body: kernels::attention_indexer_scores_prefill_nax,
    constant: &["lp"],
    launch: "grid (ceil(ng / 128) * 128, ceil(S / 16), 1) tg (128, 1, 1)",
};
pub static ATTENTION_SELECT_LIMITS_PREFILL: PfSpec = PfSpec {
    name: "attention_select_limits_prefill",
    inputs: &[("sc", F32), ("lp", I32)],
    outputs: &[("lim", I32)],
    tparams: &["KG"],
    body: kernels::attention_select_limits_prefill,
    constant: &["lp"],
    launch: "grid (S * 1024, 1, 1) tg (1024, 1, 1)",
};
pub static ATTENTION_BLOCK_GROUPS_PREFILL: PfSpec = PfSpec {
    name: "attention_block_groups_prefill",
    inputs: &[("sc", F32), ("lim", I32), ("lp", I32)],
    outputs: &[("un", U32), ("cnt", I32)],
    tparams: &["STRIDE"],
    body: kernels::attention_block_groups_prefill,
    constant: &["lp"],
    launch: "grid (ceil(S / 4) * 1024, 1, 1) tg (1024, 1, 1)",
};
/// The sparse attention of 4 tokens at a time over the union of their groups (attention_blocked_sparse_prefill_nax),
/// and what it reads.
pub static ATTENTION_QUERY_ROWS_PREFILL: PfSpec = PfSpec {
    name: "attention_query_rows_prefill",
    inputs: &[("q", F16), ("prm", I32)],
    outputs: &[("o", F16)],
    tparams: &["NH", "NKV", "D"],
    body: kernels::attention_query_rows_prefill,
    constant: &["prm"],
    launch: "grid (D / 4, NH, S) tg (D / 4, NH, 1); prm = [S]",
};
pub static ATTENTION_BLOCKED_SPARSE_PREFILL_NAX: PfSpec = PfSpec {
    name: "attention_blocked_sparse_prefill_nax",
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
    body: kernels::attention_blocked_sparse_prefill_nax,
    constant: &["prm", "sc"],
    launch: "grid (ceil(S / 4) * 256, NKV, 1) tg (256, 1, 1); prm = [S, off + S, off]",
};

pub static ATTENTION_INDEXER_QUERY_PREFILL: PfSpec = PfSpec {
    name: "attention_indexer_query_prefill",
    inputs: &[("qk", F16), ("qw", F16), ("prm", I32), ("rb", F32), ("rp", I32)],
    outputs: &[("iq", F16)],
    tparams: &["ID", "RD", "IH"],
    body: kernels::attention_indexer_query_prefill,
    constant: &["prm", "rb"],
    launch: "grid (32, IH, S) tg (32, 1, 1); prm = [S, off]",
};

pub static ATTENTION_INDEXER_GROUP_KEYS_PREFILL: PfSpec = PfSpec {
    name: "attention_indexer_group_keys_prefill",
    inputs: &[("ik", F16), ("kw", F16), ("prm", I32), ("th", F32), ("pt", I32), ("rg", I32)],
    outputs: &[("kg", F16)],
    tparams: &["RD", "LP"],
    body: kernels::attention_indexer_group_keys_prefill,
    constant: &["prm", "th"],
    launch: "grid (ceil((g1-g0)/8)*256, 1, 1) tg (256, 1, 1); prm = [g0, g1], rg = [g1 - g0][3] rope positions of the groups' first tokens",
};

// ---------------------------------------------------------------- glue (kernels/experts_prefill.metal, hyper.metal)
pub static HYPER_ACT_PREFILL: PfSpec = PfSpec {
    name: "hyper_act_prefill",
    inputs: &[("dn", F16)],
    outputs: &[("a", F16)],
    tparams: &["D", "NS"],
    body: kernels::hyper_act_prefill,
    constant: &[],
    launch: "grid (D, S, 1) tg (D, 1, 1)",
};

pub static HYPER_MIX_PREFILL: PfSpec = PfSpec {
    name: "hyper_mix_prefill",
    inputs: &[("up", F16), ("hn", F16), ("bi", F16)],
    outputs: &[("mixed", F16), ("inj", F16)],
    tparams: &["H", "NS", "COMB"],
    body: kernels::hyper_mix_prefill,
    constant: &[],
    launch: "grid (H, S, 1) tg (256, 1, 1)",
};

pub static HYPER_PLE_GATE_PREFILL: PfSpec = PfSpec {
    name: "hyper_ple_gate_prefill",
    inputs: &[("kn", F16), ("qn", F16), ("val", F16), ("sq", F32)],
    outputs: &[("gv", F16)],
    tparams: &["H", "NS"],
    body: kernels::hyper_ple_gate_prefill,
    constant: &[],
    launch: "grid (NS * 512, S, 1) tg (512, 1, 1)",
};

pub static HYPER_PLE_CONV_PREFILL: PfSpec = PfSpec {
    name: "hyper_ple_conv_prefill",
    inputs: &[("st", F16), ("gvn", F16), ("gv", F16), ("cw", F16), ("prm", I32)],
    outputs: &[("hx", F16), ("nst", F16)],
    tparams: &["HC"],
    body: kernels::hyper_ple_conv_prefill,
    constant: &["prm"],
    launch: "grid (HC, S, 1) tg (256, 1, 1)",
};

pub static EXPERTS_ROUTER_PREFILL: PfSpec = PfSpec {
    name: "experts_router_prefill",
    inputs: &[("logits", F16)],
    outputs: &[("idx", I32), ("w", F16)],
    tparams: &["E", "TOPK"],
    body: kernels::experts_router_prefill,
    constant: &[],
    launch: "grid (64, S, 1) tg (64, 1, 1)",
};

pub static EXPERTS_TILES_PREFILL: PfSpec = PfSpec {
    name: "experts_tiles_prefill",
    inputs: &[("idx", I32), ("emap", I32), ("prm", I32)],
    outputs: &[("tiles", I32), ("tok", I32), ("pw", I32), ("src", I32), ("cnt", I32)],
    tparams: &["TOPK", "NT", "TS"],
    body: kernels::experts_tiles_prefill,
    constant: &["prm"],
    launch: "grid (1024, 1, 1) tg (1024, 1, 1)",
};

pub static EXPERTS_HADAMARD_PREFILL: PfSpec = PfSpec {
    name: "experts_hadamard_prefill",
    inputs: &[("x", F16), ("sgn", F16), ("prm", I32)],
    outputs: &[("xs", F16)],
    tparams: &[],
    body: kernels::experts_hadamard_prefill,
    constant: &["prm"],
    launch: "grid (128, ceil(S / 4), 1) tg (128, 1, 1)",
};

pub static EXPERTS_SWIGLU_HADAMARD_PREFILL: PfSpec = PfSpec {
    name: "experts_swiglu_hadamard_prefill",
    inputs: &[("gu", F16), ("sdn", F16), ("cnt", I32)],
    outputs: &[("hh", F16)],
    tparams: &["I"],
    body: kernels::experts_swiglu_hadamard_prefill,
    constant: &[],
    launch: "grid (128, ceil(NR / 4), 1) tg (128, 1, 1)",
};

pub static EXPERTS_SWIGLU_PREFILL: PfSpec = PfSpec {
    name: "experts_swiglu_prefill",
    inputs: &[("gu", F16)],
    outputs: &[("a", F16)],
    tparams: &["I"],
    body: kernels::experts_swiglu_prefill,
    constant: &[],
    launch: "grid (I, S, 1) tg (256, 1, 1)",
};

pub static EXPERTS_COMBINE_PREFILL: PfSpec = PfSpec {
    name: "experts_combine_prefill",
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
    body: kernels::experts_combine_prefill,
    constant: &[],
    launch: "grid (H, S, 1) tg (256, 1, 1)",
};

pub static HYPER_INJECT_RMS_PREFILL: PfSpec = PfSpec {
    name: "hyper_inject_rms_prefill",
    inputs: &[("y", F16), ("inj", F16), ("w", F16)],
    outputs: &[("hx", F16), ("hn", F16)],
    tparams: &["H", "NS"],
    body: kernels::hyper_inject_rms_prefill,
    constant: &[],
    launch: "grid (512 * S * NS, 1, 1) tg (512, 1, 1)",
};

pub static EXPERTS_COMBINE_RMS_PREFILL: PfSpec = PfSpec {
    name: "experts_combine_rms_prefill",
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
    body: kernels::experts_combine_rms_prefill,
    constant: &[],
    launch: "grid (512, S, 1) tg (512, 1, 1)",
};

pub static HYPER_ROW_COPY_PREFILL: PfSpec = PfSpec {
    name: "hyper_row_copy_prefill",
    inputs: &[("srcm", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["N"],
    body: kernels::hyper_row_copy_prefill,
    constant: &["prm"],
    launch: "grid (N, 1, 1) tg (256, 1, 1)",
};

/// The dense products of large chunks (dense_matmul_prefill_nax).
pub static DENSE_MATMUL_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_prefill_nax",
    inputs: &[("x", F16), ("w", F16)],
    outputs: &[("y", F16)],
    tparams: &["K", "N"],
    body: kernels::dense_matmul_prefill_nax,
    constant: &[],
    launch: "grid (N, ceil(M / 64), 1) tg (128, 1, 1)",
};
/// INT8 x INT8 products with the scales applied to the INT32 sums (the OCR image tower, with vision_rotate_quant).
pub static DENSE_MATMUL_INT8_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_int8_prefill_nax",
    inputs: &[("x", I8), ("w", I8), ("xs", F32), ("ws", F32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N"],
    body: kernels::dense_matmul_int8_prefill_nax,
    constant: &[],
    launch: "grid (N / 128 * 128, ceil(M / 64), 1) tg (128, 1, 1)",
};
/// The two products of a hyper-connection with what follows them, on dense_matmul_prefill_nax's tiles.
pub static DENSE_MATMUL_DOWN_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_down_prefill_nax",
    body: kernels::dense_matmul_down_prefill_nax,
    ..DENSE_MATMUL_PREFILL_NAX
};
pub static DENSE_MATMUL_MIX_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_mix_prefill_nax",
    inputs: &[("x", F16), ("w", F16), ("hn", F16), ("bi", F16)],
    outputs: &[("y", F16), ("inj", F16)],
    tparams: &["K", "INJ"],
    body: kernels::dense_matmul_mix_prefill_nax,
    constant: &[],
    launch: "grid (2048, ceil(M / 32), 1) tg (128, 1, 1)",
};

pub static DENSE_MATMUL_THIN_PREFILL_NAX: PfSpec = PfSpec {
    name: "dense_matmul_thin_prefill_nax",
    inputs: &[("x", F16), ("w", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "SN", "KS"],
    body: kernels::dense_matmul_thin_prefill_nax,
    constant: &["prm"],
    launch: "grid (ceil(M/32) ceil(N/(32 SN)) * 32 SN KS, 1, 1) tg (32 SN KS, 1, 1)",
};

/// The engine's hyper_rms (MLX rms_single_row, Qwen4 (1 + w)) for any number of rows.
pub static HYPER_RMS_PREFILL: PfSpec = PfSpec {
    name: "hyper_rms_prefill",
    inputs: &[("x", F16), ("w", F16)],
    outputs: &[("y", F16)],
    tparams: &["AXIS", "XS", "YS", "WR"],
    body: kernels::hyper_rms,
    constant: &[],
    launch: "grid (TG * R, 1, 1) tg (TG, 1, 1), TG = ceil(AXIS / 128) * 32",
};

/// The engine's dense_fp16_matvec (MLX gemv, non-transposed): here the matrix is the chunk's activations [S, K] and the
/// vector a weight row (shared_expert_gate: mx::matmul with N = 1 runs MLX gemv with the activations as the matrix).
pub static DENSE_FP16_MATVEC_PREFILL: PfSpec = PfSpec {
    name: "dense_fp16_matvec_prefill",
    inputs: &[("w", F16), ("x", F16), ("idx", I32), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "BN", "SM", "SN", "TM", "TN", "GATE", "RZ"],
    body: kernels::dense_fp16_matvec,
    constant: &[],
    launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
};

/// kernels/experts_prefill.metal experts_grouped_prefill_nax (routed experts, one expert per tile of <= 64 rows; W rows decoded straight into
/// the NAX left operand; tg 32 NSW NSTK threads) with an early exit for tiles of 0 rows (the GPU-built worst-case tile
/// list) and for tiles of another part codec than `FMT`, the one this instance decodes.
pub static EXPERTS_GROUPED_PREFILL_NAX: std::sync::LazyLock<PfSpec> = std::sync::LazyLock::new(|| {
    PfSpec {
    name: "experts_grouped_prefill_nax",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["C", "R", "BM", "BN", "XK", "NSW", "NSTK", "XIND", "MINR", "FMT"],
    body: Box::leak(format!("  if (tiles[threadgroup_position_in_grid.y * 4 + 2] <= 0 || tiles[threadgroup_position_in_grid.y * 4 + 3] < MINR) return;\n  if (trellis_expert(emap, tiles[threadgroup_position_in_grid.y * 4]).f != FMT) return;\n{}", kernels::experts_grouped_prefill_nax).into_boxed_str()),
    constant: &[],
    launch: "grid ((R / BN) * 32 NSW NSTK, NT, 1) tg (32 NSW NSTK, 1, 1), BM 64 BN 128 XK 64 NSW 8 NSTK 1; XIND: X row of tile row t = xi[t]",
}
});

/// experts_grouped_prefill_nax in INT8: `ts` the scales of the INT8 rows `x` (experts_rows_int8_prefill); PEAK the bits of the codebook's largest value.
pub static EXPERTS_GROUPED_INT8_PREFILL_NAX: std::sync::LazyLock<PfSpec> = std::sync::LazyLock::new(|| {
    let mut b = EXPERTS_GROUPED_PREFILL_NAX.body.to_string();
    for (from, to) in [
        // the largest value of the codebook -> 126
        ("  const uint tile = threadgroup_position_in_grid.y, n0", "  const float peak = as_type<float>(uint(PEAK));\n  const half QS = half(126.0f / peak);\n  threadgroup char* xc = (threadgroup char*)xs;\n  const uint tile = threadgroup_position_in_grid.y, n0"),
        ("NAXTile<float, FW, FT> Ct;", "NAXTile<int, FW, FT> Ct;"),
        ("half4 xr[XPT];", "char4 xr[XPT];"),
        ("const device half* xrp[XPT];", "const device int8_t* xrp[XPT];"),
        ("*((const device half4*)(xrp[j] + col)) : half4(0.0h)", "*((const device char4*)(xrp[j] + col)) : char4(0)"),
        ("*((threadgroup half4*)(xs + (buf * BM + r) * LD + q * 4))", "*((threadgroup char4*)(xc + (buf * BM + r) * LD + q * 4))"),
        ("const threadgroup half* xb = xs + (step & 1) * BM * LD;", "const threadgroup char* xb = xc + (step & 1) * BM * LD;"),
        ("NAXTile<half, FW, 1> At;", "NAXTile<int8_t, FW, 1> At;"),
        // (1536 + v has v in its low bits)
        ("for (uint j = 0; j < 4; ++j) At.frag_at(fw, 0)[i * 4 + j] = o[j];", "for (uint j = 0; j < 4; ++j) At.frag_at(fw, 0)[i * 4 + j] = int8_t(as_type<short4>(fma(o, half4(QS), half4(1536.0h)))[j]);"),
        ("NAXTile<half, 2, 1> Bt;", "NAXTile<int8_t, 2, 1> Bt;"),
        ("half4 v = *((const threadgroup half4*)(xb", "char4 v = *((const threadgroup char4*)(xb"),
        ("float scl = SB[n0 + rl];", "float scl = SB[n0 + rl] * (peak / 126.0f);"),
        ("for (uint j = 0; j < 4; ++j) ot[(tb + nn * 16 + fn + j) * LDO + rl] = half(fr[i * 4 + j] * scl);", "for (uint j = 0; j < 4; ++j) {\n          const int r = row0 + metal::min(int(tb + nn * 16 + fn + j), nr - 1);\n          ot[(tb + nn * 16 + fn + j) * LDO + rl] = half(float(fr[i * 4 + j]) * (scl * ts[XIND ? xi[r] : r]));\n        }"),
    ] {
        assert_eq!(b.matches(from).count(), 1, "experts_grouped_prefill_nax: {from}");
        b = b.replace(from, to);
    }
    PfSpec {
        name: "experts_grouped_int8_prefill_nax",
        inputs: &[("x", I8), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32), ("ts", F32)],
        tparams: &["C", "R", "BM", "BN", "XK", "NSW", "NSTK", "XIND", "MINR", "FMT", "PEAK"],
        body: Box::leak(b.into_boxed_str()),
        ..*EXPERTS_GROUPED_PREFILL_NAX
    }
});
pub static EXPERTS_ROWS_INT8_PREFILL: PfSpec = PfSpec {
    name: "experts_rows_int8_prefill",
    inputs: &[("x", F16)],
    outputs: &[("q", I8), ("ts", F32)],
    tparams: &["K"],
    body: crate::kernels::experts_rows_int8_prefill,
    constant: &[],
    launch: "grid (K / 8, rows, 1) tg (K / 8, 1, 1)",
};
/// routed experts with fewer than MINR rows in a chunk: column tiles on the ALU (experts_up_tiles_prefill gate_up,
/// experts_down_tiles_prefill down)
pub static EXPERTS_UP_TILES_PREFILL: PfSpec = PfSpec {
    name: "experts_up_tiles_prefill",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["MINR", "FAST"],
    body: kernels::experts_up_tiles_prefill,
    constant: &[],
    launch: "grid ((512 / 8) * 256, NT, 1) tg (256, 1, 1)",
};
pub static EXPERTS_DOWN_TILES_PREFILL: PfSpec = PfSpec {
    name: "experts_down_tiles_prefill",
    inputs: &[("x", F16), ("emap", I32), ("bv", U32), ("bs", F32), ("tiles", I32), ("xi", I32)],
    outputs: &[("y", F16)],
    tparams: &["MINR", "FAST"],
    body: kernels::experts_down_tiles_prefill,
    constant: &[],
    launch: "grid ((2048 * 4 / 256) * 256, NT, 1) tg (256, 1, 1)",
};

// ---------------------------------------------------------------- long context (kernels/attention_prefill.metal)
pub static ATTENTION_INDEXER_SCORES_PER_QUERY_PREFILL_NAX: PfSpec = PfSpec {
    name: "attention_indexer_scores_per_query_prefill_nax",
    inputs: &[("iq", F16), ("kg", F16), ("lp", I32), ("pt", I32)],
    outputs: &[("sc", F32)],
    tparams: &["LP"],
    body: kernels::attention_indexer_scores_per_query_prefill_nax,
    constant: &[],
    launch: "grid (ceil(ng / 128) * 256, ceil(S / 16), 1) tg (256, 1, 1)",
};

pub static ATTENTION_SELECT_PER_QUERY_PREFILL: PfSpec = PfSpec {
    name: "attention_select_per_query_prefill",
    inputs: &[("sc", F32), ("lp", I32)],
    outputs: &[("words", U32), ("rsel", I32)],
    tparams: &["KG", "BQ", "MAXG", "LIST"],
    body: kernels::attention_select_per_query_prefill,
    constant: &[],
    launch: "grid (S * 1024, 1, 1) tg (1024, 1, 1)",
};

pub static ATTENTION_PER_QUERY_GATHER_PREFILL: PfSpec = PfSpec {
    name: "attention_per_query_gather_prefill",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("qg", F16), ("rsel", I32), ("lp", I32), ("pt", I32)],
    outputs: &[("og", F16)],
    tparams: &["KG", "NSG", "KQ", "KVS", "QR", "LP"],
    body: kernels::attention_per_query_gather_prefill,
    constant: &[],
    launch: "grid (S * NSG * 32, 2, 1) tg (NSG * 32, 1, 1)",
};

/// The image tower's kernels (kernels/vision.metal; the products are dense_matmul_prefill_nax). `prm` is the image's
/// sizes (int32, see each body).
pub static VISION_EMBED_ADD: PfSpec = PfSpec {
    name: "vision_embed_add",
    inputs: &[("y", F16), ("bias", F16), ("pos", F16), ("idx", U32), ("wgt", F32), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &[],
    body: kernels::vision_embed_add,
    constant: &["prm"],
    launch: "grid (1152, rows, 1) tg (128, 1, 1)",
};
pub static VISION_LAYERNORM: PfSpec = PfSpec {
    name: "vision_layernorm",
    inputs: &[("h", F32), ("g", F16), ("b", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &["EPS_E"],
    body: kernels::vision_layernorm,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static VISION_WIDEN: PfSpec = PfSpec {
    name: "vision_widen",
    inputs: &[("x", F16), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &[],
    body: kernels::vision_widen,
    constant: &["prm"],
    launch: "grid (1152, rows, 1) tg (128, 1, 1)",
};
pub static VISION_QKV_ROPE: PfSpec = PfSpec {
    name: "vision_qkv_rope",
    inputs: &[("qkv", F16), ("bias", F16), ("cs", F32), ("prm", I32)],
    outputs: &[("q", F16), ("k", F16), ("v", F16)],
    tparams: &["LD"],
    body: kernels::vision_qkv_rope,
    constant: &["prm"],
    launch: "grid (576, NP, 1) tg (192, 1, 1)",
};
pub static VISION_ATTENTION_FLASH: PfSpec = PfSpec {
    name: "vision_attention_flash",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &[],
    body: kernels::vision_attention_flash,
    constant: &["prm"],
    launch: "grid (NP / 32 * 128, 16, 1) tg (128, 1, 1)",
};
pub static VISION_ATTENTION_FLASH_NAX: PfSpec = PfSpec {
    name: "vision_attention_flash_nax",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &[],
    body: kernels::vision_attention_flash_nax,
    constant: &["prm"],
    launch: "grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)",
};
pub static VISION_ATTENTION_PAD80_NAX: PfSpec = PfSpec {
    name: "vision_attention_pad80_nax",
    body: kernels::vision_attention_pad80_nax,
    ..VISION_ATTENTION_FLASH_NAX
};
pub static VISION_CAPTURE: PfSpec = PfSpec {
    name: "vision_capture",
    inputs: &[("src", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &[],
    body: kernels::vision_capture,
    constant: &["prm"],
    launch: "grid (K, rows, 1) tg (128, 1, 1)",
};
pub static VISION_ROTATE_QUANT: PfSpec = PfSpec {
    name: "vision_rotate_quant",
    inputs: &[("x", F16)],
    outputs: &[("xq", I8), ("xs", F32)],
    tparams: &["K"],
    body: kernels::vision_rotate_quant,
    constant: &[],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static VISION_QK_QUANTIZE: PfSpec = PfSpec {
    name: "vision_qk_quantize",
    inputs: &[("q", F16), ("k", F16), ("prm", I32)],
    outputs: &[("q8", I8), ("k8", I8), ("qs", F32), ("ks", F32)],
    tparams: &["LD"],
    body: kernels::vision_qk_quantize,
    constant: &["prm"],
    launch: "grid (NP, 16, 1) tg (64, 1, 1)",
};
pub static VISION_ATTENTION_Q8K_NAX: PfSpec = PfSpec {
    name: "vision_attention_q8k_nax",
    inputs: &[("q8", I8), ("k8", I8), ("qs", F32), ("ks", F32), ("v", F16), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &["LD"],
    body: kernels::vision_attention_q8k_nax,
    constant: &["prm"],
    launch: "grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)",
};
pub static VISION_ATTENTION_PV8_NAX: PfSpec = PfSpec {
    name: "vision_attention_pv8_nax",
    inputs: &[("q8", I8), ("k8", I8), ("qs", F32), ("ks", F32), ("v8", I8), ("vs", F32), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &["LD"],
    body: kernels::vision_attention_pv8_nax,
    constant: &["prm"],
    launch: "grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)",
};
pub static VISION_VALUES_SCALE: PfSpec = PfSpec {
    name: "vision_values_scale",
    inputs: &[("v", F16), ("prm", I32)],
    outputs: &[("vs", F32)],
    tparams: &["LD"],
    body: kernels::vision_values_scale,
    constant: &["prm"],
    launch: "grid (576, 16, 1) tg (576, 1, 1)",
};
pub static VISION_VALUES_QUANTIZE: PfSpec = PfSpec {
    name: "vision_values_quantize",
    inputs: &[("v", F16), ("vs", F32), ("prm", I32)],
    outputs: &[("v8", I8)],
    tparams: &["LD"],
    body: kernels::vision_values_quantize,
    constant: &["prm"],
    launch: "grid (LD, NP, 16) tg (LD, 1, 1)",
};
pub static VISION_RESIDUAL_ADD: PfSpec = PfSpec {
    name: "vision_residual_add",
    inputs: &[("y", F16), ("bias", F16), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &[],
    body: kernels::vision_residual_add,
    constant: &["prm"],
    launch: "grid (1152, N, 1) tg (128, 1, 1)",
};
/// In place: `x` is the only output (and is read).
pub static VISION_BIAS_GELU: PfSpec = PfSpec {
    name: "vision_bias_gelu",
    inputs: &[("bias", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &["C", "MODE"],
    body: kernels::vision_bias_gelu,
    constant: &["prm"],
    launch: "grid (C, rows, 1) tg (128, 1, 1)",
};
pub static VISION_BIAS_ADD: PfSpec = PfSpec {
    name: "vision_bias_add",
    inputs: &[("bias", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &["C"],
    body: kernels::vision_bias_add,
    constant: &["prm"],
    launch: "grid (C, rows, 1) tg (128, 1, 1)",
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
/// every part codec of the format table), prefill helpers (prefill_mlx_header, prefill_deltanet_ops_lib), the
/// functions.
pub fn source(instances: &[PfInstance]) -> String {
    source_for(instances, crate::qwen4::weights::store::trellis_codecs())
}

/// [`source`] with the trellis expert kernels for the part codecs `codecs` only (`store::codecs_of`).
pub fn source_for(instances: &[PfInstance], codecs: &[crate::qwen4::weights::codec::Codec]) -> String {
    let header = format!(
        "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
        kernels::nax_header,
        crate::qwen4::weights::store::metal_header(codecs),
        kernels::trellis_header,
        kernels::trellis_lib,
        kernels::kEngineHeader,
        crate::qwen4::weights::trellis::header_prefill(),
        crate::kernels::attention_header,
        kernels::prefill_mlx_header,
        kernels::prefill_deltanet_ops_lib,
        kernels::prefill_hadamard_header
    );
    let funcs: Vec<String> = instances.iter().map(|i| i.function.clone()).collect();
    library_source(&header, &funcs)
}

/// Compiles `instances` into one library (math settings of [`Gpu::compile`]); pipelines in order.
pub fn build(gpu: &Gpu, instances: &[PfInstance]) -> Result<Vec<Pipeline>> {
    build_for(gpu, instances, crate::qwen4::weights::store::trellis_codecs())
}

/// [`build`] with the trellis expert kernels for the part codecs `codecs` ([`source_for`]).
pub fn build_for(
    gpu: &Gpu,
    instances: &[PfInstance],
    codecs: &[crate::qwen4::weights::codec::Codec],
) -> Result<Vec<Pipeline>> {
    let lib = gpu.compile(&source_for(instances, codecs))?;
    instances.iter().map(|i| gpu.pipeline(&lib, &i.host_name)).collect()
}

/// GEMM tile configuration: BM rows per threadgroup, WM simdgroups (BN = BK = 64).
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
    pub fn instance_f16(&self, k: usize, n: usize) -> PfInstance {
        assert!(k.is_multiple_of(64) && n.is_multiple_of(64), "fp16 GEMM needs K % 64 == 0 and N % 64 == 0");
        DENSE_MATMUL_STAGED_PREFILL_NAX.instance(&[k as i64, n as i64, self.bm as i64, self.wm as i64])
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

pub mod longctx {
    //! Long-context (128K tokens and beyond) prefill attention for the 10 full-attention layers: the QSA indexer (top-512 of
    //! the T / 4 pooled group keys per query row) and the sparse attention over each row's selected groups. Used by
    //! run/chunk.rs for chunks whose context exceeds 2051 tokens; the kernels are in kernels/attention_prefill.metal
    //! (helpers: attention_header in kernels/attention.metal) and are instantiated by specs/prefill.rs:
    //!
    //! | kernel | what | grid |
    //! |---|---|---|
    //! | `attention_indexer_scores_per_query_prefill_nax` | S x ng scores on the NAX tiles, relu + head sum fused | (ng / 128, S / 16) x 256 |
    //! | `attention_select_per_query_prefill` (LIST) | per-row top-512 (or all nv <= 512 valid groups) -> per-row sorted group ids | S x 1024 |
    //! | `attention_per_query_gather_prefill` | per-(query, kv head) gather of exactly its tokens (2048 + tail), output gate | (S, 2) x 64 |
    //!
    //! Decode uses the engine's own sparse kernels (attention_indexer_scores_nax, attention_indexer_select, attention_keys_nax with SPARSE, kernels/attention.metal).
    //!
    //! Selection order: descending score, exact ties by lower group index (what MLX argpartition does: a stable sort of
    //! -score). Scores are float32 dots in a different order than MLX's matmul, so groups whose scores differ by a few ulps
    //! at the top-512 boundary can swap.
    //!
    //! All kernels take the int32 parameter block [`Params`] (`lp`), so one encoded command sequence serves any T.
    pub use micrinf_engine_common::model::{HD, ID, IH, KG, NH, NKV, RATIO, RD};
    /// Simdgroups per (query, kv head) threadgroup of `attention_per_query_gather_prefill`.
    pub const GATHER_NSG: usize = 2;

    use crate::device::gpu::Buffer;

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
}
