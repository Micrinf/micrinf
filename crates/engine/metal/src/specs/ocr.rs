//! The OCR language model's kernel signatures (kernels/ocr.metal); built with `specs::prefill::build`.
use super::mlx_kernel::Dtype::{F16, F32, I32, I8, U32, U8};
use super::prefill::PfSpec;
use crate::kernels;

pub static OCR_RMS_NORM: PfSpec = PfSpec {
    name: "ocr_rms_norm",
    inputs: &[("h", F32), ("g", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &[],
    body: kernels::ocr_rms_norm,
    constant: &["prm"],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};
pub static OCR_QKV_ROPE_CACHE: PfSpec = PfSpec {
    name: "ocr_qkv_rope_cache",
    inputs: &[("qkv", F16), ("cs", F32), ("rowinfo", I32), ("ptab", I32), ("prm", I32)],
    outputs: &[("q", F16), ("kc", F16), ("vc", F16)],
    tparams: &[],
    body: kernels::ocr_qkv_rope_cache,
    constant: &["prm"],
    launch: "grid (1280, NP, 1) tg (64, 1, 1)",
};
pub static OCR_ATTENTION_PREFILL: PfSpec = PfSpec {
    name: "ocr_attention_prefill",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("rowinfo", I32), ("ptab", I32), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &[],
    body: kernels::ocr_attention_prefill,
    constant: &["prm"],
    launch: "grid (ceil(N / 32) * 128, 16, 1) tg (128, 1, 1)",
};
pub static OCR_ATTENTION_DECODE: PfSpec = PfSpec {
    name: "ocr_attention_decode",
    inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("rowinfo", I32), ("ptab", I32), ("prm", I32)],
    outputs: &[("po", F32), ("pml", F32)],
    tparams: &["S"],
    body: kernels::ocr_attention_decode,
    constant: &["prm"],
    launch: "grid (128, 16, NP * S) tg (128, 1, 1)",
};
pub static OCR_ATTENTION_MERGE: PfSpec = PfSpec {
    name: "ocr_attention_merge",
    inputs: &[("po", F32), ("pml", F32), ("prm", I32)],
    outputs: &[("attn", F16)],
    tparams: &["S"],
    body: kernels::ocr_attention_merge,
    constant: &["prm"],
    launch: "grid (128, 16, NP) tg (128, 1, 1)",
};
pub static OCR_RESIDUAL_ADD: PfSpec = PfSpec {
    name: "ocr_residual_add",
    inputs: &[("y", F16), ("prm", I32)],
    outputs: &[("h", F32)],
    tparams: &[],
    body: kernels::ocr_residual_add,
    constant: &["prm"],
    launch: "grid (1024, N, 1) tg (128, 1, 1)",
};
pub static OCR_SWIGLU: PfSpec = PfSpec {
    name: "ocr_swiglu",
    inputs: &[("gu", F16), ("prm", I32)],
    outputs: &[("x", F16)],
    tparams: &[],
    body: kernels::ocr_swiglu,
    constant: &["prm"],
    launch: "grid (3072, rows, 1) tg (128, 1, 1)",
};
pub static OCR_HEAD_ARGMAX: PfSpec = PfSpec {
    name: "ocr_head_argmax",
    inputs: &[("logits", F16), ("prm", I32)],
    outputs: &[("tok", U32)],
    tparams: &[],
    body: kernels::ocr_head_argmax,
    constant: &["prm"],
    launch: "grid (1024, N, 1) tg (1024, 1, 1)",
};
/// The products of a decode step's few rows (R <= 16): the weights read once, no matrix tile.
pub static OCR_MATMUL_ROWS: PfSpec = PfSpec {
    name: "ocr_matmul_rows",
    inputs: &[("x", F16), ("w", F16)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "R"],
    body: kernels::ocr_matmul_rows,
    constant: &[],
    launch: "grid (N / 16 * 128, 1, 1) tg (128, 1, 1)",
};

/// ocr_matmul_rows with 8-bit weights `w` (U8 [N][K]) and their group scales and biases (F16 [N][K / 128]).
pub static OCR_MATMUL_ROWS_INT8: PfSpec = PfSpec {
    name: "ocr_matmul_rows_int8",
    inputs: &[("x", F16), ("w", U8), ("s", F16), ("b", F16)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "R"],
    body: kernels::ocr_matmul_rows_int8,
    constant: &[],
    launch: "grid (N / 16 * 128, 1, 1) tg (128, 1, 1)",
};

/// The FP16 matrix of an 8-bit one, for the prefill's products.
pub static OCR_DEQUANT_INT8: PfSpec = PfSpec {
    name: "ocr_dequant_int8",
    inputs: &[("q", U8), ("s", F16), ("b", F16)],
    outputs: &[("w", F16)],
    tparams: &["K", "N"],
    body: kernels::ocr_dequant_int8,
    constant: &[],
    launch: "grid (K / 8, N, 1) tg (128, 1, 1)",
};

/// The product of a prefill (or of a step of many rows) with 8-bit weights, dequantized in the weight tile's load.
pub static OCR_MATMUL_INT8_PREFILL_NAX: PfSpec = PfSpec {
    name: "ocr_matmul_int8_prefill_nax",
    inputs: &[("x", F16), ("w", U8), ("s", F16), ("b", F16), ("prm", I32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "BM", "WM"],
    body: kernels::ocr_matmul_int8_prefill_nax,
    constant: &["prm"],
    launch: "grid (N / 64 * WM * 32, ceil(M / BM), 1) tg (WM * 32, 1, 1); prm = [M]",
};

/// The input of a product of the 8-bit x 8-bit model: rotated in blocks of 128 and quantized per row.
pub static OCR_LM_ROTATE_QUANT: PfSpec = PfSpec {
    name: "ocr_lm_rotate_quant",
    inputs: &[("x", F16)],
    outputs: &[("xq", I8), ("xr", F16), ("sx", F32)],
    tparams: &["K"],
    body: kernels::ocr_lm_rotate_quant,
    constant: &[],
    launch: "grid (128, rows, 1) tg (128, 1, 1)",
};

/// A few rows (R <= 16) times rotated int8 weights `w` (I8 [N][K], scale `sw` F32 [N]) on the rotated half rows `x`.
pub static OCR_LM_MATMUL_ROWS_Q8: PfSpec = PfSpec {
    name: "ocr_lm_matmul_rows_q8",
    inputs: &[("x", F16), ("w", I8), ("sw", F32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "R"],
    body: kernels::ocr_lm_matmul_rows_q8,
    constant: &[],
    launch: "grid (N / 16 * 128, 1, 1) tg (128, 1, 1)",
};

/// int8 x int8 on the matrix units: rows `xq` (scale `sx`) times rotated weights (scale `sw`), tiles of TM rows.
pub static OCR_LM_MATMUL_Q8_PREFILL_NAX: PfSpec = PfSpec {
    name: "ocr_lm_matmul_q8_prefill_nax",
    inputs: &[("xq", I8), ("w", I8), ("sx", F32), ("sw", F32)],
    outputs: &[("y", F16)],
    tparams: &["K", "N", "TM"],
    body: kernels::ocr_lm_matmul_q8_prefill_nax,
    constant: &[],
    launch: "grid (N / 128 * 128, ceil(M / TM), 1) tg (128, 1, 1)",
};

/// Rows of halves copied (the tests keep a product's input).
pub static OCR_LM_COPY_ROWS: PfSpec = PfSpec {
    name: "ocr_lm_copy_rows",
    inputs: &[("src", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["K"],
    body: kernels::ocr_lm_copy_rows,
    constant: &["prm"],
    launch: "grid (K, rows, 1) tg (128, 1, 1)",
};
