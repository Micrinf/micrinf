//! Muse Glimmer's image tower kernel signatures (kernels/vision_muse.metal); built with `specs::prefill::build`.
use super::mlx_kernel::Dtype::{F16, F32, I32, I8, U32};
use super::prefill::PfSpec;
use crate::kernels;

/// The weights of a trellis-coded matrix, decoded to fp16 (one block of a row per threadgroup).
pub static VISION_MUSE_DECODE: PfSpec = PfSpec {
    name: "vision_muse_decode",
    inputs: &[("words", U32), ("scale", F32), ("signs", I8), ("prm", I32)],
    outputs: &[("w16", F16)],
    tparams: &["NB", "BLK"],
    body: kernels::vision_muse_decode,
    constant: &["prm"],
    launch: "grid (128 * COLS / BLK, ROWS, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_EMBED: PfSpec = PfSpec {
    name: "vision_muse_embed",
    inputs: &[("y", F16), ("pos", F16), ("idx", U32), ("wgt", F32), ("g", F16), ("b", F16), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &[],
    body: kernels::vision_muse_embed,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_LAYERNORM: PfSpec = PfSpec {
    name: "vision_muse_layernorm",
    inputs: &[("h", F32), ("g", F16), ("b", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &[],
    body: kernels::vision_muse_layernorm,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_QKV_ROPE: PfSpec = PfSpec {
    name: "vision_muse_qkv_rope",
    inputs: &[("qkv", F16), ("bias", F16), ("cs", F32), ("prm", I32)],
    outputs: &[("q", F16), ("k", F16), ("v", F16)],
    tparams: &[],
    body: kernels::vision_muse_qkv_rope,
    constant: &["prm"],
    launch: "grid (768, NP, 1) tg (192, 1, 1)",
};
pub static VISION_MUSE_ATTENTION_WINDOW_NAX: PfSpec = PfSpec {
    name: "vision_muse_attention_window_nax",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("lo", I32), ("hi", I32), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &[],
    body: kernels::vision_muse_attention_window_nax,
    constant: &["prm"],
    launch: "grid (NP / 64 * 192, 16, 1) tg (192, 1, 1)",
};
pub static VISION_MUSE_RESIDUAL_ADD: PfSpec = PfSpec {
    name: "vision_muse_residual_add",
    inputs: &[("y", F16), ("bias", F16), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &["S"],
    body: kernels::vision_muse_residual_add,
    constant: &["prm"],
    launch: "grid (1536, N, 1) tg (128, 1, 1)",
};
/// In place: `x` is the only output (and is read).
pub static VISION_MUSE_BIAS_GELU: PfSpec = PfSpec {
    name: "vision_muse_bias_gelu",
    inputs: &[("bias", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &["C"],
    body: kernels::vision_muse_bias_gelu,
    constant: &["prm"],
    launch: "grid (C, rows, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_GELU: PfSpec = PfSpec {
    name: "vision_muse_gelu",
    inputs: &[("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &["C"],
    body: kernels::vision_muse_gelu,
    constant: &["prm"],
    launch: "grid (C, rows, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_MERGE_NORM: PfSpec = PfSpec {
    name: "vision_muse_merge_norm",
    inputs: &[("h", F32), ("g", F16), ("b", F16), ("windex", U32), ("prm", I32)],
    outputs: &[("xs", F16)],
    tparams: &[],
    body: kernels::vision_muse_merge_norm,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static VISION_MUSE_RMS_NORM: PfSpec = PfSpec {
    name: "vision_muse_rms_norm",
    inputs: &[("x", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &[],
    body: kernels::vision_muse_rms_norm,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
