//! The page layout model's kernel signatures (kernels/layout.metal); built with `specs::prefill::build`.
use super::mlx_kernel::Dtype::{F16, F32, I32};
use super::prefill::PfSpec;
use crate::kernels;

pub static LAYOUT_IMAGE_INTERLEAVE: PfSpec = PfSpec {
    name: "layout_image_interleave",
    inputs: &[("img", F32), ("prm", I32)],
    outputs: &[("out", F16)],
    tparams: &[],
    body: kernels::layout_image_interleave,
    constant: &["prm"],
    launch: "grid (P, 1, 1) tg (256, 1, 1)",
};
pub static LAYOUT_CONV_IM2COL: PfSpec = PfSpec {
    name: "layout_conv_im2col",
    inputs: &[("src", F16), ("prm", I32)],
    outputs: &[("col", F16)],
    tparams: &["V"],
    body: kernels::layout_conv_im2col,
    constant: &["prm"],
    launch: "grid (Kpad / V, rows, 1) tg (64, 1, 1)",
};
pub static LAYOUT_CONV_BIAS_ACT: PfSpec = PfSpec {
    name: "layout_conv_bias_act",
    inputs: &[("y", F16), ("bias", F16), ("res", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["ACT", "RES"],
    body: kernels::layout_conv_bias_act,
    constant: &["prm"],
    launch: "grid (N, rows, 1) tg (64, 1, 1)",
};
pub static LAYOUT_CONV_DEPTHWISE: PfSpec = PfSpec {
    name: "layout_conv_depthwise",
    inputs: &[("src", F16), ("w", F16), ("bias", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["ACT"],
    body: kernels::layout_conv_depthwise,
    constant: &["prm"],
    launch: "grid (C, Ho * Wo, 1) tg (64, 1, 1)",
};
pub static LAYOUT_POOL_MAX: PfSpec = PfSpec {
    name: "layout_pool_max",
    inputs: &[("src", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &[],
    body: kernels::layout_pool_max,
    constant: &["prm"],
    launch: "grid (C, H * W, 1) tg (32, 1, 1)",
};
pub static LAYOUT_COPY_UPSAMPLE: PfSpec = PfSpec {
    name: "layout_copy_upsample",
    inputs: &[("src", F16), ("prm", I32)],
    outputs: &[("dst", F16)],
    tparams: &["UP"],
    body: kernels::layout_copy_upsample,
    constant: &["prm"],
    launch: "grid (C, H * W, 1) tg (64, 1, 1)",
};
pub static LAYOUT_ADD_ROWS: PfSpec = PfSpec {
    name: "layout_add_rows",
    inputs: &[("x", F16), ("y", F16), ("prm", I32)],
    outputs: &[("out", F16)],
    tparams: &[],
    body: kernels::layout_add_rows,
    constant: &["prm"],
    launch: "grid (C, rows, 1) tg (64, 1, 1)",
};
pub static LAYOUT_LAYERNORM: PfSpec = PfSpec {
    name: "layout_layernorm",
    inputs: &[("y", F16), ("bias", F16), ("res", F16), ("g", F16), ("b", F16), ("mask", F32), ("prm", I32)],
    outputs: &[("out", F16)],
    tparams: &["RES", "MASK"],
    body: kernels::layout_layernorm,
    constant: &["prm"],
    launch: "grid (32, rows, 1) tg (32, 1, 1)",
};
pub static LAYOUT_ATTENTION: PfSpec = PfSpec {
    name: "layout_attention",
    inputs: &[("q", F16), ("k", F16), ("v", F16), ("prm", I32)],
    outputs: &[("out", F16)],
    tparams: &[],
    body: kernels::layout_attention,
    constant: &["prm"],
    launch: "grid (128, N, 8) tg (128, 1, 1)",
};
pub static LAYOUT_DEFORM_SAMPLE: PfSpec = PfSpec {
    name: "layout_deform_sample",
    inputs: &[("value", F16), ("ow", F16), ("rect", F32), ("prm", I32)],
    outputs: &[("out", F16)],
    tparams: &[],
    body: kernels::layout_deform_sample,
    constant: &["prm"],
    launch: "grid (256, Q, 1) tg (32, 1, 1)",
};
pub static LAYOUT_QUERY_HEADS: PfSpec = PfSpec {
    name: "layout_query_heads",
    inputs: &[("cls_y", F16), ("cls_bias", F16), ("box_y", F16), ("box_bias", F16), ("anchor", F32), ("prm", I32)],
    outputs: &[("cls", F32), ("coord", F32), ("score", F32)],
    tparams: &[],
    body: kernels::layout_query_heads,
    constant: &["prm"],
    launch: "grid (rows, 1, 1) tg (64, 1, 1)",
};
pub static LAYOUT_TOPK: PfSpec = PfSpec {
    name: "layout_topk",
    inputs: &[("score", F32), ("prm", I32)],
    outputs: &[("idx", I32)],
    tparams: &[],
    body: kernels::layout_topk,
    constant: &["prm"],
    launch: "grid (1024, 1, 1) tg (1024, 1, 1)",
};
pub static LAYOUT_QUERY_GATHER: PfSpec = PfSpec {
    name: "layout_query_gather",
    inputs: &[("mem", F16), ("idx", I32), ("coord", F32), ("prm", I32)],
    outputs: &[("target", F16), ("quad", F32)],
    tparams: &[],
    body: kernels::layout_query_gather,
    constant: &["prm"],
    launch: "grid (256, rows, 1) tg (64, 1, 1)",
};
pub static LAYOUT_REFERENCE_STEP: PfSpec = PfSpec {
    name: "layout_reference_step",
    inputs: &[("delta", F16), ("bias", F16), ("init", F32), ("prm", I32)],
    outputs: &[("quad", F32), ("pos", F16), ("rect", F32), ("hist", F32)],
    tparams: &["INIT"],
    body: kernels::layout_reference_step,
    constant: &["prm"],
    launch: "grid (n, 1, 1) tg (64, 1, 1)",
};
pub static LAYOUT_ORDER_PAIR_SCORES: PfSpec = PfSpec {
    name: "layout_order_pair_scores",
    inputs: &[("qk", F16), ("prm", I32)],
    outputs: &[("out", F32)],
    tparams: &["ANTI"],
    body: kernels::layout_order_pair_scores,
    constant: &["prm"],
    launch: "grid (n, n, 1) tg (32, 4, 1)",
};
pub static LAYOUT_ORDER_ADJACENCY: PfSpec = PfSpec {
    name: "layout_order_adjacency",
    inputs: &[("succ", F32), ("prm", I32)],
    outputs: &[("adj", F32)],
    tparams: &[],
    body: kernels::layout_order_adjacency,
    constant: &["prm"],
    launch: "grid (128, n, 1) tg (128, 1, 1)",
};
pub static LAYOUT_ORDER_PRODUCT: PfSpec = PfSpec {
    name: "layout_order_product",
    inputs: &[("a", F32), ("b", F32), ("s", F32), ("prm", I32)],
    outputs: &[("out", F32)],
    tparams: &[],
    body: kernels::layout_order_product,
    constant: &["prm", "s"],
    launch: "grid (n, n, 1) tg (32, 4, 1)",
};
pub static LAYOUT_ORDER_FUSE: PfSpec = PfSpec {
    name: "layout_order_fuse",
    inputs: &[("adj", F32), ("p1", F32), ("p2", F32), ("rel", F32), ("wt", F32), ("prm", I32)],
    outputs: &[("out", F32)],
    tparams: &[],
    body: kernels::layout_order_fuse,
    constant: &["prm", "wt"],
    launch: "grid (n, n, 1) tg (32, 4, 1)",
};

/// Every kernel of the layout model (the source-listing test uses it).
pub fn all() -> Vec<&'static PfSpec> {
    vec![
        &LAYOUT_IMAGE_INTERLEAVE,
        &LAYOUT_CONV_IM2COL,
        &LAYOUT_CONV_BIAS_ACT,
        &LAYOUT_CONV_DEPTHWISE,
        &LAYOUT_POOL_MAX,
        &LAYOUT_COPY_UPSAMPLE,
        &LAYOUT_ADD_ROWS,
        &LAYOUT_LAYERNORM,
        &LAYOUT_ATTENTION,
        &LAYOUT_DEFORM_SAMPLE,
        &LAYOUT_QUERY_HEADS,
        &LAYOUT_TOPK,
        &LAYOUT_QUERY_GATHER,
        &LAYOUT_REFERENCE_STEP,
        &LAYOUT_ORDER_PAIR_SCORES,
        &LAYOUT_ORDER_ADJACENCY,
        &LAYOUT_ORDER_PRODUCT,
        &LAYOUT_ORDER_FUSE,
    ]
}
