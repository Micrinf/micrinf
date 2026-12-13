//! Signatures of the decode kernels as data: MLX kernel name, input and output names with their dtypes, header,
//! template parameters. [`KernelSpec::instance`] turns one into a full Metal kernel via [`crate::mlx_kernel`];
//! [`build`] compiles a set of instances into one library.
//!
//! Dtypes that follow the activation dtype (`OutT`) are fixed to fp16 inputs: the decode activations are fp16
//! everywhere these kernels run. Outputs whose dtype MLX takes from a `typename` template argument are [`Out::Param`].
use crate::codec::Codec;
use crate::gpu::{Gpu, Pipeline, Result};
use crate::kernels::{deltanet, own as ek, trellis};
use crate::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};

use Dtype::{F16, F32, I32, I8, U32};
use Out::T as O;

/// Output element type: fixed, or the value of a `typename` template parameter.
#[derive(Clone, Copy, Debug)]
pub enum Out {
    T(Dtype),
    Param(&'static str),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TKind {
    Int,
    Bool,
    Type,
}

/// The `header` argument of the call site.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Header {
    None,
    /// the trellis format table, codecs and bank layout (`store::metal_header` for the library's codec set), then
    /// kernels/trellis.metal `kLib` (seg_dot)
    Lib,
    /// the engine's own helpers (kernels/engine_header.metal)
    Engine,
    /// [`Header::Lib`] after the MLX steel NAX header (kernels/nax.metal)
    LibNax,
    /// the MTP helpers (kernels/mtp_header.metal) and the MLX steel NAX header
    MtpNax,
    /// [`Header::MtpNax`] and the A1 helpers (kernels/verify.metal kA1Lib)
    MtpNaxA1,
    /// the trellis dense tensors (src/c8.rs `header`): Lib, Engine, the C8 / stage-1 codec types and kC8Header
    C8,
    /// [`Header::C8`] after the MLX steel NAX header, with the A1 NAX helpers (kCanLib)
    C8Nax,
}

impl Header {
    /// The header texts, the trellis ones for the part codecs `codecs` (`store::metal_header`).
    pub fn parts(self, codecs: &[Codec]) -> Vec<&'static str> {
        match self {
            Header::None => vec![],
            Header::Lib => vec![crate::store::metal_header(codecs), trellis::kLib],
            Header::Engine => vec![crate::kernels::own::HEADER],
            Header::MtpNax => vec![crate::kernels::own::kMtpHeader, crate::kernels::nax::kNaxHeader],
            Header::MtpNaxA1 => {
                vec![crate::kernels::own::kMtpHeader, crate::kernels::nax::kNaxHeader, crate::kernels::own::kA1Lib]
            }
            Header::LibNax => {
                vec![
                    crate::kernels::nax::kNaxHeader,
                    crate::store::metal_header(codecs),
                    trellis::kLib,
                    trellis::kCanLib,
                ]
            }
            Header::C8 => {
                vec![
                    crate::store::metal_header(codecs),
                    trellis::kLib,
                    crate::kernels::own::HEADER,
                    crate::c8::header(),
                ]
            }
            Header::C8Nax => {
                vec![
                    crate::kernels::nax::kNaxHeader,
                    crate::store::metal_header(codecs),
                    trellis::kLib,
                    trellis::kCanLib,
                    crate::kernels::own::HEADER,
                    crate::c8::header(),
                ]
            }
        }
    }
}

#[derive(Debug)]
pub struct KernelSpec {
    /// identifier of the body (`kExpA`)
    pub source: &'static str,
    /// MLX kernel name (first argument of `metal_kernel`)
    pub name: &'static str,
    /// what it computes in the engine
    pub call_site: &'static str,
    pub inputs: &'static [(&'static str, Dtype)],
    pub outputs: &'static [(&'static str, Out)],
    pub header: Header,
    pub tparams: &'static [(&'static str, TKind)],
    pub body: &'static str,
    /// grid / threadgroup, for reference
    pub launch: &'static str,
}

use TKind::{Bool as B, Int as N, Type as T};

/// Inputs of the fused expert kernels (gate/up, down): the activations, the router's expert ids, then the layer's bank
/// (`store::LayerBank`: per-expert map, one projection's values and row scales; any mix of trellis formats).
const EXP_A_IN: &[(&str, Dtype)] = &[("xh", F16), ("idx", I32), ("emap", I32), ("gv", U32), ("gs", F32)];
const EXP_B_IN: &[(&str, Dtype)] = &[("h", F16), ("sdn", F16), ("idx", I32), ("emap", I32), ("dv", U32), ("ds", F32)];

/// Inputs of the decode GEMVs of a trellis dense tensor: words (rows4), row scales, signs of the input rotation.
const C8_W: [(&str, Dtype); 3] = [("w", U32), ("sc", F32), ("sg_", I8)];

pub static SPECS: &[KernelSpec] = &[
    // ------------------------------------------------------------------ kernels/c8.metal (trellis dense tensors)
    KernelSpec {
        source: "kC8Mv",
        name: "c8_mv",
        call_site: "trellis dense Linear, decode (rotation per threadgroup; XF 1: shared expert swiglu input)",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("x", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("N0", N), ("XF", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8Mv,
        launch: "grid (ceil(N / (8 RP 32 / L)) * 256, 1, 1) tg (256, 1, 1), L = min(K / 128, 32)",
    },
    KernelSpec {
        source: "kC8MvInject",
        name: "c8_mv_inject",
        call_site: "trellis dense out_proj / o_proj + hyper inject, decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("x", F16), ("h0", F16), ("inj", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("NS", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8MvInject,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8HyperDown",
        name: "c8_hyper_down",
        call_site: "trellis dense hyper-connection rms + down, decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("hx", F16), ("nw", F16)],
        outputs: &[("y", O(F16)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8HyperDown,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8HyperZ",
        name: "c8_hyper_z",
        call_site: "trellis dense hyper-connection down, decode step 1: rms + per-stream FWHT",
        inputs: &[C8_W[2], ("hx", F16), ("nw", F16)],
        outputs: &[("z", O(F32)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[],
        body: ek::kC8HyperZ,
        launch: "grid (4 * 256, 1, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8HyperDownZ",
        name: "c8_hyper_down_z",
        call_site: "trellis dense hyper-connection down, decode step 2: cross-stream FWHT spans + rows",
        inputs: &[C8_W[0], C8_W[1], ("z", F32)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8HyperDownZ,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8HyperUp",
        name: "c8_hyper_up",
        call_site: "trellis dense hyper-connection up + mix (+ inj), decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("dn", F16), ("hx", F16), ("nw", F16), ("inv", F32), ("bi", F16)],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("H", N), ("NS", N), ("COMB", B), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8HyperUp,
        launch: "grid (ceil(H / (8 RP 32 / (L NS))) * 256, 1, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8Rot",
        name: "c8_rot",
        call_site: "trellis dense input rotation of R rows (multi-row passes, lm_head, prefill)",
        inputs: &[("x", F16), ("sg_", I8), ("nw", F16)],
        outputs: &[("xr", O(F16)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[("K", N), ("NT", N), ("XF", N)],
        body: ek::kC8Rot,
        launch: "grid (NT * 256, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8MvN",
        name: "c8_mv_n",
        call_site: "trellis dense Linear of R rows of x' (verify / merged passes, lm_head stage 1)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("N0", N), ("R", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8MvN,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8MvNInject",
        name: "c8_mv_n_inject",
        call_site: "trellis dense out_proj / o_proj + inject of R rows of x' (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("h0", F16), ("inj", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("NS", N), ("R", N), ("RP", N), ("CK", N), ("FA", N)],
        body: ek::kC8MvNInject,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8Can",
        name: "c8_can",
        call_site: "A1: trellis dense Linear (+ inject) of R rows of x' on the neural accelerators (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("nr", I32), ("h0", F16), ("inj", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8Nax,
        tparams: &[("K", N), ("N", N), ("N0", N), ("CK", N), ("EPI", N), ("NS", N)],
        body: ek::kC8Can,
        launch: "grid (32 NSG, ceil(N / 16), ceil(R / 16)) tg (32 NSG, 1, 1)",
    },
    KernelSpec {
        source: "kC8HyperMix",
        name: "c8_hyper_mix",
        call_site: "trellis dense hyper-connection mix of R rows (verify / merged passes)",
        inputs: &[("up", F16), ("hx", F16), ("nw", F16), ("inv", F32), ("bi", F16)],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::C8,
        tparams: &[("H", N), ("NS", N), ("COMB", B)],
        body: ek::kC8HyperMix,
        launch: "grid (H, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8RowsM",
        name: "c8_rows_m",
        call_site: "trellis lm_head stage 2 of R rows (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("idx", I32)],
        outputs: &[("exact", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("M", N), ("MPR", N), ("XS", N), ("CK", N), ("FA", N)],
        body: ek::kC8RowsM,
        launch: "grid (ceil(M / (8 32 / L)) * 256, 1, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8Rows",
        name: "c8_rows",
        call_site: "trellis lm_head stage 2 (rows1 rescoring rows)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("idx", I32)],
        outputs: &[("logits", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("M", N), ("CK", N), ("FA", N)],
        body: ek::kC8Rows,
        launch: "grid (ceil(M / (8 32 / L)) * 256, 1, 1) tg (256, 1, 1)",
    },
    // ------------------------------------------------------------------ kernels/trellis.metal
    KernelSpec {
        source: "kExpA",
        name: "experts_a",
        call_site: "routed experts, decode (gate/up + swiglu)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("XDIV", N)],
        body: trellis::kExpA,
        launch:
            "grid ((512/(8*RP))*256, K, 1) tg (256,1,1), RP 4, XDIV K (decode: pair k reads input row k / XDIV = 0)",
    },
    KernelSpec {
        source: "kExpAW",
        name: "experts_aw",
        call_site: "routed experts, decode (gate/up + swiglu), MW rows per lane",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("MW", N), ("XDIV", N)],
        body: trellis::kExpAW,
        launch: "grid ((512/(8*MW))*256, K, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kExpB",
        name: "experts_b",
        call_site: "routed experts, decode (down)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: trellis::kExpB,
        launch: "grid ((2048*4/(256*RB))*256, K, 1) tg (256,1,1), RB 4",
    },
    KernelSpec {
        source: "kExpBW",
        name: "experts_bw",
        call_site: "routed experts, decode (down), MW rows per thread",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("MW", N)],
        body: trellis::kExpBW,
        launch: "grid ((2048*4/(256*MW))*256, K, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kVExpA",
        name: "v_experts_a",
        call_site: "routed experts, verify (gate/up + swiglu, one decode per distinct expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: trellis::kVExpA,
        launch: "grid ((512/(8*RP))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        source: "kVExpB",
        name: "v_experts_b",
        call_site: "routed experts, verify (down, one decode per distinct expert)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: trellis::kVExpB,
        launch: "grid ((2048*4/(256*RB))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        source: "kVExpAN",
        name: "v_experts_an",
        call_site: "routed experts, merged pass of R rows (gate/up + swiglu, one decode per distinct expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("R", N)],
        body: trellis::kVExpAN,
        launch: "grid ((512/(8*RP))*256, 8 R, 1) tg (256,1,1), R <= 4 rows",
    },
    KernelSpec {
        source: "kVExpBN",
        name: "v_experts_bn",
        call_site: "routed experts, merged pass of R rows (down, one decode per distinct expert)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N), ("R", N)],
        body: trellis::kVExpBN,
        launch: "grid ((2048*4/(256*RB))*256, 8 R, 1) tg (256,1,1), R <= 4 rows",
    },
    KernelSpec {
        source: "kVExpAG",
        name: "v_experts_ag",
        call_site: "routed experts, verify pass of R rows (gate/up + swiglu, grouped by expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("R", N)],
        body: trellis::kVExpAG,
        launch: "grid ((512/(8*RP))*256, 8 R, 1) tg (256,1,1), R <= 16 rows, <= 8 rows per decode",
    },
    KernelSpec {
        source: "kVHad",
        name: "v_experts_had",
        call_site: "routed experts, verify pass: down-projection inputs (signs + Hadamard)",
        inputs: &[("h", F16), ("sdn", F16)],
        outputs: &[("hs", Out::T(F16))],
        header: Header::Lib,
        tparams: &[],
        body: trellis::kVHad,
        launch: "grid (256, pairs/8, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kVExpBG",
        name: "v_experts_bg",
        call_site: "routed experts, verify pass of R rows (down, grouped by expert)",
        inputs: &[("hs", F16), ("idx", I32), ("emap", I32), ("dv", U32), ("ds", F32)],
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N), ("R", N)],
        body: trellis::kVExpBG,
        launch: "grid ((2048*4/(256*RB))*256, 8 R, 1) tg (256,1,1), R <= 16 rows, <= 8 rows per decode",
    },
    KernelSpec {
        source: "kXGroup",
        name: "x_group",
        call_site: "routed experts, grouped verify pass: the picks grouped into expert tiles",
        inputs: &[("idx", I32)],
        outputs: &[("gp", Out::T(U32)), ("stiles", Out::T(U32)), ("ctiles", Out::T(U32)), ("cnt", Out::T(U32))],
        header: Header::None,
        tparams: &[("R", N), ("SMIN", N), ("CAP", N)],
        body: trellis::kXGroup,
        launch: "grid (256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kXGather",
        name: "x_gather",
        call_site: "routed experts, grouped verify pass: the grouped picks' input rows",
        inputs: &[("x", F16), ("gp", U32)],
        outputs: &[("out", Out::T(F16))],
        header: Header::None,
        tparams: &[("W", N), ("DIV", N)],
        body: trellis::kXGather,
        launch: "grid (W/8, picks, 1) tg (W/8,1,1)",
    },
    KernelSpec {
        source: "kXColA",
        name: "x_col_a",
        call_site: "routed experts, grouped verify pass: column tiles (gate/up + swiglu, exact)",
        inputs: &[("xh", F16), ("gp", U32), ("ctiles", U32), ("cnt", U32), ("emap", I32), ("gv", U32), ("gs", F32)],
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: trellis::kXColA,
        launch: "grid ((512/(8*RP))*256, tiles, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kXColB",
        name: "x_col_b",
        call_site: "routed experts, grouped verify pass: column tiles (down, exact)",
        inputs: &[("hs", F16), ("gp", U32), ("ctiles", U32), ("cnt", U32), ("emap", I32), ("dv", U32), ("ds", F32)],
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: trellis::kXColB,
        launch: "grid ((2048*4/(256*RB))*256, tiles, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kXCanA",
        name: "x_can_a",
        call_site: "routed experts, exact verify pass: A1 canonical tiles on the neural accelerators (gate/up + swiglu)",
        inputs: &[("gx", F16), ("gp", U32), ("stiles", U32), ("cnt", U32), ("emap", I32), ("gv", U32), ("gs", F32)],
        outputs: &[("h", Out::T(F16))],
        header: Header::LibNax,
        tparams: &[],
        body: trellis::kXCanA,
        launch: "grid (64*512, tiles, 1) tg (512,1,1)",
    },
    KernelSpec {
        source: "kXCanB",
        name: "x_can_b",
        call_site: "routed experts, exact verify pass: A1 canonical tiles on the neural accelerators (down)",
        inputs: &[("ghs", F16), ("gp", U32), ("stiles", U32), ("cnt", U32), ("emap", I32), ("dv", U32), ("ds", F32)],
        outputs: &[("y", Out::T(F16))],
        header: Header::LibNax,
        tparams: &[],
        body: trellis::kXCanB,
        launch: "grid (32*512, tiles, 1) tg (512,1,1)",
    },
    KernelSpec {
        source: "kRouterTopK",
        name: "router_topk",
        call_site: "router softmax + top-k",
        inputs: &[("logits", F16)],
        outputs: &[("idx", Out::T(I32)), ("w", Out::Param("OutT"))],
        header: Header::None,
        tparams: &[("E", N), ("K", N), ("OutT", T)],
        body: trellis::kRouterTopK,
        launch: "grid (E,1,1) tg (E,1,1)",
    },
    // ------------------------------------------------------------------ kernels/deltanet.metal
    KernelSpec {
        source: "kDeltaStep",
        name: "deltanet_step",
        call_site: "Gated DeltaNet decode step",
        inputs: &[
            ("qkvz", F16),
            ("ba", F16),
            ("cst", F16),
            ("cw", F16),
            ("alog", F16),
            ("dtb", F16),
            ("nw", F16),
            ("st", F32),
            ("prm", F32),
        ],
        outputs: &[("hout", Out::T(F16)), ("nst", Out::T(F32)), ("ncst", Out::T(F16))],
        header: Header::None,
        tparams: &[("NK", N), ("NV", N), ("DK", N), ("DV", N)],
        body: deltanet::kDeltaStep,
        launch: "grid (NV*1024,1,1) tg (1024,1,1); prm (3 floats) is `constant`",
    },
    // ------------------------------------------------------------------ kernels/*.metal (bit-exact with the MLX
    // ops they replace, checked against MLX during development)
    KernelSpec {
        source: "kQmv",
        name: "qmv",
        call_site: "engine: Linear (MLX qmv_fast, affine g128 8/4-bit)",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BITS", N)],
        body: ek::kQmv,
        launch: "grid (32, N/4, 1) tg (32, 2, 1)",
    },
    KernelSpec {
        source: "kA1Q8",
        name: "a1_q8",
        call_site: "engine (A1): INT8 linears of a decode step on the neural accelerators in the canonical order",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("MB", N), ("SPLIT", N), ("ORD", N), ("W16", B)],
        body: ek::kA1Q8,
        launch: "grid (128, ceil(N/64), 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kA1Q8A",
        name: "a1_q8a",
        call_site: "engine (A1): INT8 linears of a decode step, ALU twin of kA1Q8 (group partials order)",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("NR", N), ("W16", B)],
        body: ek::kA1Q8A,
        launch: "grid (128, ceil(N/(4 RS)), 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kDfLm4N",
        name: "df_lm4n",
        call_site: "engine (A1): the 4-bit lm_head stage of a decode step on the neural accelerators",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNax,
        tparams: &[("K", N), ("N", N), ("MB", N), ("ORD", N)],
        body: ek::kDfLm4N,
        launch: "grid (128, ceil(N/64), 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kDfLm4A",
        name: "df_lm4a",
        call_site: "engine (A1): the 4-bit lm_head stage of a decode step, ALU twin of kDfLm4N (group partials order)",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNax,
        tparams: &[("K", N), ("N", N)],
        body: ek::kDfLm4A,
        launch: "grid (128, ceil(N/(4 RS)), 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kA1HDown",
        name: "a1_hdown",
        call_site: "engine (A1): hyper-connection down projection on the neural accelerators",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("hn", F16), ("nw", F16), ("nr", I32)],
        outputs: &[("act", O(F16)), ("inv_out", O(F32))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("SPLIT", N), ("HNF", B), ("MB", N), ("ORD", N)],
        body: ek::kA1HDown,
        launch: "grid (32 SPLIT, N/16, 1) tg (32 SPLIT,1,1)",
    },
    KernelSpec {
        source: "kA1HDownA",
        name: "a1_hdowna",
        call_site: "engine (A1): hyper-connection down projection of a decode step, ALU twin of kA1HDown",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("hn", F16), ("nw", F16), ("nr", I32)],
        outputs: &[("act", O(F16)), ("inv_out", O(F32))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("SPLIT", N)],
        body: ek::kA1HDownA,
        launch: "grid (32 SPLIT, N/SPLIT, 1) tg (32 SPLIT,1,1)",
    },
    KernelSpec {
        source: "kA1HUp",
        name: "a1_hup",
        call_site: "engine (A1): hyper-connection up projection + mix on the neural accelerators",
        inputs: &[
            ("uw", U32),
            ("us", F16),
            ("ub", F16),
            ("act", F16),
            ("hn", F16),
            ("bi", F16),
            ("nw", F16),
            ("inv", F32),
            ("nr", I32),
        ],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("H", N), ("COMB", B), ("HNF", B), ("MB", N)],
        body: ek::kA1HUp,
        launch: "grid (128, H/16, 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kVHnRows",
        name: "v_hn_rows",
        call_site: "engine (A1): the hyper-connection 1/rms and hn of the decode row",
        inputs: &[("hx", F16), ("nw", F16)],
        outputs: &[("inv_out", O(F32)), ("hn", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N)],
        body: ek::kVHnRows,
        launch: "grid (256, 1, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kQmvInject",
        name: "qmv_inject",
        call_site: "engine: out_proj / o_proj + hyper inject",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("h0", F16), ("inj", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("NS", N)],
        body: ek::kQmvInject,
        launch: "grid (32, N/4, 1) tg (32, 2, 1)",
    },
    KernelSpec {
        source: "kQmvHyperUp",
        name: "qmv_hyper_up",
        call_site: "engine: hyper-connection up + mix (+ inj)",
        inputs: &[
            ("uw", U32),
            ("us", F16),
            ("ub", F16),
            ("dn", F16),
            ("hx", F16),
            ("nw", F16),
            ("inv", F32),
            ("bi", F16),
        ],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("H", N), ("NS", N), ("COMB", B)],
        body: ek::kQmvHyperUp,
        launch: "grid (32, H, 1) tg (32, 2, 1)",
    },
    KernelSpec {
        source: "kQmvHyperDown",
        name: "qmv_hyper_down",
        call_site: "engine: hyper-connection rms + down",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("hx", F16), ("nw", F16)],
        outputs: &[("y", O(F16)), ("inv_out", O(F32))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("SPLIT", N)],
        body: ek::kQmvHyperDown,
        launch: "grid (32*SPLIT, N/4, 1) tg (32*SPLIT, 1, 1)",
    },
    KernelSpec {
        source: "kGemvHn",
        name: "gemv_hn",
        call_site: "engine: hyper-connection rms + block inject",
        inputs: &[("w", F16), ("hx", F16), ("nw", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("RZ", B)],
        body: ek::kGemvHn,
        launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
    },
    KernelSpec {
        source: "kQmvSwiglu",
        name: "qmv_swiglu",
        call_site: "engine: shared expert down",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("gu", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N)],
        body: ek::kQmvSwiglu,
        launch: "grid (32, N/4, 1) tg (32, 2, 1)",
    },
    KernelSpec {
        source: "kGemvF16",
        name: "gemv_f16",
        call_site: "engine: fp16 Linear (MLX gemv)",
        inputs: &[("w", F16), ("x", F16), ("idx", I32), ("prm", I32)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("GATE", B), ("RZ", B)],
        body: ek::kGemvF16,
        launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
    },
    KernelSpec {
        source: "kDot",
        name: "dot",
        call_site: "engine: shared_expert_gate (MLX dot_product)",
        inputs: &[("a", F16), ("b", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("OUT_SIG", B), ("YS", N)],
        body: ek::kDot,
        launch: "grid (512,1,1) tg (512,1,1)",
    },
    KernelSpec {
        source: "kRms",
        name: "rms",
        call_site: "engine: Model::rms",
        inputs: &[("x", F16), ("w", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("AXIS", N), ("XS", N), ("YS", N), ("WR", N)],
        body: ek::kRms,
        launch: "grid (TG*R,1,1) tg (TG,1,1)",
    },
    KernelSpec {
        source: "kAttnPrep",
        name: "attn_prep",
        call_site: "engine: q/k norm + RoPE + KV append",
        inputs: &[
            ("qg", F16),
            ("kv", F16),
            ("qk", F16),
            ("qn", F16),
            ("kn", F16),
            ("prm", I32),
            ("rb", F32),
            ("pt", I32),
        ],
        outputs: &[("q", O(F16)), ("kc", O(F16)), ("vc", O(F16)), ("ik", O(F16))],
        header: Header::Engine,
        tparams: &[("NH", N), ("NKV", N), ("HD", N), ("RD", N), ("CAP", N), ("ID", N), ("IH", N), ("KQ", N), ("LP", N), ("WR", B)],
        body: ek::kAttnPrep,
        launch: "grid ((NH+NKV)*64,1,1) tg (64,1,1); KQ: KV cache format (0 fp16, 32 / 64 INT8 group size); WR: K/V row prm[5] (tiered)",
    },
    KernelSpec {
        source: "kSdpa",
        name: "sdpa",
        call_site: "engine: decode attention (MLX sdpa_vector) + gate",
        inputs: &[
            ("q", F16),
            ("kc", F16),
            ("vc", F16),
            ("qg", F16),
            ("tok", I32),
            ("prm", I32),
            ("sc", F32),
            ("pt", I32),
        ],
        outputs: &[("og", O(F16))],
        header: Header::Engine,
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("CAP", N), ("SPARSE", B), ("KQ", N), ("LP", N)],
        body: ek::kSdpa,
        launch: "grid (NH*1024,1,1) tg (1024,1,1)",
    },
    KernelSpec {
        source: "kHadamardSin",
        name: "hadamard_sin",
        call_site: "engine: xh = H(x * sin) (MLX hadamard_n 2048)",
        inputs: &[("x", F16), ("sgn", F16)],
        outputs: &[("xh", O(F16))],
        header: Header::Engine,
        tparams: &[("RZ", B)],
        body: ek::kHadamardSin,
        launch: "grid (128,1,1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kIdxGroupKey",
        name: "idx_group_key",
        call_site: "engine: indexer group key",
        inputs: &[("ik", F16), ("kw", F16), ("prm", I32), ("th", F32), ("pt", I32)],
        outputs: &[("kg", O(F16))],
        header: Header::Engine,
        tparams: &[("ID", N), ("RD", N), ("LP", N)],
        body: ek::kIdxGroupKey,
        launch: "grid (32,1,1) tg (32,1,1)",
    },
    KernelSpec {
        source: "kIdxQ",
        name: "idx_q",
        call_site: "engine: indexer query",
        inputs: &[("qk", F16), ("qw", F16), ("prm", I32), ("rb", F32)],
        outputs: &[("iq", O(F16))],
        header: Header::Engine,
        tparams: &[("ID", N), ("RD", N)],
        body: ek::kIdxQ,
        launch: "grid (IH*32,1,1) tg (32,1,1)",
    },
    KernelSpec {
        source: "kIdxScore",
        name: "idx_score",
        call_site: "engine: indexer scores",
        inputs: &[("iq", F16), ("kg", F16), ("prm", I32), ("isq", F32), ("pt", I32)],
        outputs: &[("sc", O(F32))],
        header: Header::Engine,
        tparams: &[("ID", N), ("IH", N), ("LP", N)],
        body: ek::kIdxScore,
        launch: "grid (32*ceil(ng/8)*8,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kIdxTopk",
        name: "idx_topk",
        call_site: "engine: indexer top-k -> tokens",
        inputs: &[("sc", F32), ("prm", I32), ("pt", I32)],
        outputs: &[("toks", O(I32))],
        header: Header::Engine,
        tparams: &[("KG", N), ("LP", N)],
        body: ek::kIdxTopk,
        launch: "grid (1024,1,1) tg (1024,1,1)",
    },
    KernelSpec {
        source: "kIdxScoreRes",
        name: "idx_score_res",
        call_site: "kvtier: indexer scores restricted to resident pages (tiered decode, engine/tiered.rs)",
        inputs: &[("iq", F16), ("kg", F16), ("prm", I32), ("isq", F32), ("ptab", I32)],
        outputs: &[("sc", O(F32)), ("scr", O(F32))],
        header: Header::Engine,
        tparams: &[("ID", N), ("IH", N), ("P", N)],
        body: ek::kIdxScoreRes,
        launch: "grid (32*ceil(ng/8)*8,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kPageMap",
        name: "page_map",
        call_site: "kvtier: selected tokens -> slot pool rows (paged decode)",
        inputs: &[("tok", I32), ("ptab", I32), ("prm", I32)],
        outputs: &[("phys", O(I32))],
        header: Header::Engine,
        tparams: &[("P", N), ("SR", N)],
        body: ek::kPageMap,
        launch: "grid (ceil(n/256)*256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kEmbed",
        name: "embed",
        call_site: "engine: token row -> bus",
        inputs: &[("row", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::Engine,
        tparams: &[("H", N), ("NS", N)],
        body: ek::kEmbed,
        launch: "grid (H,1,1)",
    },
    KernelSpec {
        source: "kMoeCombine",
        name: "moe_combine",
        call_site: "engine: MoE sum + shared + inject",
        inputs: &[
            ("y", F16),
            ("w", F16),
            ("sh", F16),
            ("sg", F16),
            ("inj", F16),
            ("h0", F16),
            ("spy", F16),
            ("idx", I32),
            ("prm", I32),
        ],
        outputs: &[("hx", O(F16))],
        header: Header::Engine,
        tparams: &[("H", N), ("NS", N), ("KE", N), ("SP", B)],
        body: ek::kMoeCombine,
        launch: "grid (H,1,1)",
    },
    KernelSpec {
        source: "kSwiglu",
        name: "swiglu",
        call_site: "engine: FP16 expert activation (gated)",
        inputs: &[("gu", F16), ("idx", I32), ("prm", I32)],
        outputs: &[("a", O(F16))],
        header: Header::Engine,
        tparams: &[("I", N)],
        body: ek::kSwiglu,
        launch: "grid (I,1,1)",
    },
    KernelSpec {
        source: "kBlockTopkR",
        name: "block_topk_r",
        call_site: "engine: lm_head stage 1 candidates (radix select)",
        inputs: &[("approx", F16)],
        outputs: &[("cand", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: ek::kBlockTopkR,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kQ8RowsScatter",
        name: "q8_rows_scatter",
        call_site: "engine: lm_head stage 2 exact rows",
        inputs: &[("x", F16), ("w", U32), ("s", F16), ("b", F16), ("idx", I32)],
        outputs: &[("logits", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("M", N)],
        body: ek::kQ8RowsScatter,
        launch: "grid (((M+7)/8)*256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kArgmax",
        name: "argmax",
        call_site: "engine: greedy token",
        inputs: &[("logits", F16), ("vmap", I32)],
        outputs: &[("out", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N)],
        body: ek::kArgmax,
        launch: "grid (1024,1,1) tg (1024,1,1)",
    },
    KernelSpec {
        source: "kPenTopk",
        name: "pen_topk",
        call_site: "engine: lm_head stage 1 candidates with the presence penalty",
        inputs: &[("approx", F16), ("pen", U32)],
        outputs: &[("cand", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: ek::kPenTopk,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kPenArgmax",
        name: "pen_argmax",
        call_site: "engine: presence penalty on the final logits + greedy token",
        inputs: &[("vmap", I32), ("pen", U32)],
        outputs: &[("logits", O(F16)), ("out", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("VP", N)],
        body: ek::kPenArgmax,
        launch: "grid (1024, R, 1) tg (1024,1,1)",
    },
    KernelSpec {
        source: "kPleGate",
        name: "ple_gate",
        call_site: "engine: PLE gate",
        inputs: &[("kn", F16), ("qn", F16), ("val", F16), ("sq", F32)],
        outputs: &[("gv", O(F16))],
        header: Header::Engine,
        tparams: &[("H", N), ("NS", N)],
        body: ek::kPleGate,
        launch: "grid (NS*512,1,1) tg (512,1,1)",
    },
    KernelSpec {
        source: "kPleConv",
        name: "ple_conv",
        call_site: "engine: PLE conv + residual",
        inputs: &[("st", F16), ("gvn", F16), ("gv", F16), ("cw", F16), ("h0", F16)],
        outputs: &[("hx", O(F16)), ("nst", O(F16))],
        header: Header::Engine,
        tparams: &[("HC", N)],
        body: ek::kPleConv,
        launch: "grid (HC,1,1)",
    },
    KernelSpec {
        source: "kDeq8",
        name: "deq8",
        call_site: "engine: lm4 build (MLX affine_dequantize 8-bit)",
        inputs: &[("w", U32), ("s", F16), ("b", F16)],
        outputs: &[("out", O(F16))],
        header: Header::Engine,
        tparams: &[("FMA", B)],
        body: ek::kDeq8,
        launch: "grid (N*K,1,1)",
    },
    KernelSpec {
        source: "kQuant4",
        name: "quant4",
        call_site: "engine: lm4 build (MLX affine_quantize 4-bit g128)",
        inputs: &[("w", F16)],
        outputs: &[("q", O(U32)), ("scales", O(F16)), ("biases", O(F16))],
        header: Header::Engine,
        tparams: &[],
        body: ek::kQuant4,
        launch: "grid (N*K/4,1,1) tg (1024,1,1)",
    },
];

/// Spec by body identifier (`"kExpA"`).
pub fn spec(source: &str) -> &'static KernelSpec {
    SPECS.iter().find(|s| s.source == source).unwrap_or_else(|| panic!("no kernel spec {source}"))
}

/// One instantiation: template values and which inputs are in the `constant` address space.
#[derive(Debug, Clone)]
pub struct Instance {
    pub spec: &'static KernelSpec,
    pub host_name: String,
    pub function: String,
}

impl KernelSpec {
    /// `targs` must name the template parameters in declaration order; `constant` lists inputs MLX would place in
    /// `constant` memory for this call (fewer than 8 elements).
    pub fn instance(&'static self, targs: &[(&'static str, TArg)], constant: &[&'static str]) -> Instance {
        assert_eq!(targs.len(), self.tparams.len(), "{}: template arguments", self.source);
        for ((n, a), (pn, k)) in targs.iter().zip(self.tparams) {
            assert_eq!(n, pn, "{}: template parameter order", self.source);
            let ok = matches!(
                (a, k),
                (TArg::Int(_), TKind::Int) | (TArg::Bool(_), TKind::Bool) | (TArg::Type(_), TKind::Type)
            );
            assert!(ok, "{}: template parameter {n} kind", self.source);
        }
        for c in constant {
            assert!(self.inputs.iter().any(|(n, _)| n == c), "{}: no input {c}", self.source);
        }
        let outputs: Vec<(&str, Dtype)> = self
            .outputs
            .iter()
            .map(|(n, o)| match o {
                Out::T(t) => (*n, *t),
                Out::Param(p) => match targs.iter().find(|(tn, _)| tn == p) {
                    Some((_, TArg::Type(t))) => (*n, *t),
                    _ => panic!("{}: output {n} needs typename {p}", self.source),
                },
            })
            .collect();
        let k = MlxKernel { name: self.name, inputs: self.inputs, outputs: &outputs, body: self.body, constant };
        assert!(
            !k.has_shape_params(),
            "{}: body uses _shape/_strides (binding by position would be wrong)",
            self.source
        );
        Instance { spec: self, host_name: k.host_name(targs), function: k.function(targs) }
    }
}

/// Full library source for `instances`: prelude, each needed header part once (first-use order), the functions; the
/// trellis expert kernels decode every part codec of the format table (`store::trellis_codecs`).
pub fn source(instances: &[Instance]) -> String {
    source_for(instances, crate::store::trellis_codecs())
}

/// [`source`] with the trellis expert kernels decoding the part codecs `codecs` only (an engine: its store's,
/// `store::codecs_of`; much shorter compiles).
pub fn source_for(instances: &[Instance], codecs: &[Codec]) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for i in instances {
        for p in i.spec.header.parts(codecs) {
            if !parts.iter().any(|q| std::ptr::eq(*q, p)) {
                parts.push(p);
            }
        }
    }
    let header: String = parts.iter().map(|p| format!("{p}\n")).collect();
    let funcs: Vec<String> = instances.iter().map(|i| i.function.clone()).collect();
    library_source(&header, &funcs)
}

/// Compiles `instances` into one library; pipelines in the same order.
pub fn build(gpu: &Gpu, instances: &[Instance]) -> Result<Vec<Pipeline>> {
    let lib = gpu.compile(&source(instances))?;
    instances.iter().map(|i| gpu.pipeline(&lib, &i.host_name)).collect()
}

/// [`build`] with the trellis expert kernels for the part codecs `codecs` ([`source_for`]).
pub fn build_for(gpu: &Gpu, instances: &[Instance], codecs: &[Codec]) -> Result<Vec<Pipeline>> {
    let lib = gpu.compile(&source_for(instances, codecs))?;
    instances.iter().map(|i| gpu.pipeline(&lib, &i.host_name)).collect()
}

/// Template-argument shorthands.
pub fn i(v: i64) -> TArg {
    TArg::Int(v)
}
pub fn b(v: bool) -> TArg {
    TArg::Bool(v)
}
pub fn t(d: Dtype) -> TArg {
    TArg::Type(d)
}
