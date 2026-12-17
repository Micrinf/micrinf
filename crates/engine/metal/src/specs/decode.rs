//! Signatures of the decode kernels as data: MLX kernel name, input and output names with their dtypes, header,
//! template parameters and the template arguments the engine passes. [`KernelSpec::instance`] turns one into a full
//! Metal kernel via [`crate::specs::mlx_kernel`]; [`build`] compiles a set of instances into one library.
use std::collections::HashMap;

use crate::context::KvCache;
use crate::device::choose::{a1q8_alu, a1q8_split};
use crate::device::gpu::{Gpu, Pipeline, Result};
use crate::kernels;
use crate::specs::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};
use crate::weights::codec::Codec;
use micrinf_engine_common::model::KG;

use Dtype::{F16, F32, I32, I8, U32};
use Out::T as O;

/// Dtypes that follow the activation dtype (`OutT`) are fixed to fp16 inputs: the decode activations are fp16
/// everywhere these kernels run. Outputs whose dtype MLX takes from a `typename` template argument are [`Out::Param`].
///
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
    /// the engine's own helpers (kernels/engine.metal)
    Engine,
    /// [`Header::Engine`] with the top-k selection (kernels/attention.metal `kLcHeader`)
    Select,
    /// [`Header::Engine`] after the MLX steel NAX header (kernels/nax.metal)
    EngineNax,
    /// [`Header::Lib`] after the MLX steel NAX header (kernels/nax.metal)
    LibNax,
    /// the MTP helpers (kernels/draft_mtp.metal) and the MLX steel NAX header
    MtpNax,
    /// [`Header::MtpNax`] and the A1 helpers (kernels/dense.metal kA1Lib)
    MtpNaxA1,
    /// the trellis dense tensors (weights/trellis.rs `header`): Lib, Engine, the C8 / stage-1 codec types and kC8Header
    C8,
    /// [`Header::C8`] after the MLX steel NAX header, with the A1 NAX helpers (kCanLib)
    C8Nax,
}

impl Header {
    /// The header texts, the trellis ones for the part codecs `codecs` (`store::metal_header`).
    pub fn parts(self, codecs: &[Codec]) -> Vec<&'static str> {
        match self {
            Header::None => vec![],
            Header::Lib => vec![crate::weights::store::metal_header(codecs), kernels::kLib],
            Header::Engine => vec![crate::kernels::kEngineHeader],
            Header::EngineNax => vec![crate::kernels::kNaxHeader, crate::kernels::kEngineHeader],
            Header::Select => vec![crate::kernels::kEngineHeader, crate::kernels::kLcHeader],
            Header::MtpNax => vec![crate::kernels::kMtpHeader, crate::kernels::kNaxHeader],
            Header::MtpNaxA1 => {
                vec![crate::kernels::kMtpHeader, crate::kernels::kNaxHeader, crate::kernels::kA1Lib]
            }
            Header::LibNax => {
                vec![
                    crate::kernels::kNaxHeader,
                    crate::weights::store::metal_header(codecs),
                    kernels::kLib,
                    kernels::kCanLib,
                ]
            }
            Header::C8 => {
                vec![
                    crate::weights::store::metal_header(codecs),
                    kernels::kLib,
                    crate::kernels::kEngineHeader,
                    crate::weights::trellis::header(),
                ]
            }
            Header::C8Nax => {
                vec![
                    crate::kernels::kNaxHeader,
                    crate::weights::store::metal_header(codecs),
                    kernels::kLib,
                    kernels::kCanLib,
                    crate::kernels::kEngineHeader,
                    crate::weights::trellis::header(),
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
    // ------------------------------------------------------------------ kernels/dense.metal (trellis dense tensors)
    KernelSpec {
        source: "kC8Mv",
        name: "c8_mv",
        call_site: "trellis dense Linear, decode (rotation per threadgroup; XF 1: shared expert swiglu input)",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("x", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("N0", N), ("XF", N), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::kC8Mv,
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
        body: kernels::kC8MvInject,
        launch: "as kC8Mv",
    },
    KernelSpec {
        source: "kC8HyperX",
        name: "c8_hyper_x",
        call_site: "trellis dense hyper-connection down: rms + x' of R rows (decode, verify / merged passes)",
        inputs: &[C8_W[2], ("hx", F16), ("nw", F16)],
        outputs: &[("xr", O(F16)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[],
        body: kernels::kC8HyperX,
        launch: "grid (4 * 256, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        source: "kC8HyperUp",
        name: "c8_hyper_up",
        call_site: "trellis dense hyper-connection up + mix (+ inj), decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("dn", F16), ("hx", F16), ("nw", F16), ("inv", F32), ("bi", F16)],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("H", N), ("NS", N), ("COMB", B), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::kC8HyperUp,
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
        body: kernels::kC8Rot,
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
        body: kernels::kC8MvN,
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
        body: kernels::kC8MvNInject,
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
        body: kernels::kC8Can,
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
        body: kernels::kC8HyperMix,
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
        body: kernels::kC8RowsM,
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
        body: kernels::kC8Rows,
        launch: "grid (ceil(M / (8 32 / L)) * 256, 1, 1) tg (256, 1, 1)",
    },
    // ------------------------------------------------------------------ kernels/experts.metal
    KernelSpec {
        source: "kExpA",
        name: "experts_a",
        call_site: "routed experts, decode (gate/up + swiglu)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("XDIV", N)],
        body: kernels::kExpA,
        launch:
            "grid ((512/(8*RP))*256, K, 1) tg (256,1,1), RP 4, XDIV K (decode: pair k reads input row k / XDIV = 0)",
    },
    KernelSpec {
        source: "kExpB",
        name: "experts_b",
        call_site: "routed experts, decode (down)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: kernels::kExpB,
        launch: "grid ((2048*4/(256*RB))*256, K, 1) tg (256,1,1), RB 4",
    },
    KernelSpec {
        source: "kVExpA",
        name: "v_experts_a",
        call_site: "routed experts, verify (gate/up + swiglu, one decode per distinct expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: kernels::kVExpA,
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
        body: kernels::kVExpB,
        launch: "grid ((2048*4/(256*RB))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        source: "kVExpAG",
        name: "v_experts_ag",
        call_site: "routed experts, verify pass of R rows (gate/up + swiglu, grouped by expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("R", N)],
        body: kernels::kVExpAG,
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
        body: kernels::kVHad,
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
        body: kernels::kVExpBG,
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
        body: kernels::kXGroup,
        launch: "grid (256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kXColA",
        name: "x_col_a",
        call_site: "routed experts, grouped verify pass: column tiles (gate/up + swiglu, exact)",
        inputs: &[("xh", F16), ("gp", U32), ("ctiles", U32), ("cnt", U32), ("emap", I32), ("gv", U32), ("gs", F32)],
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: kernels::kXColA,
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
        body: kernels::kXColB,
        launch: "grid ((2048*4/(256*RB))*256, tiles, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kRouterTopK",
        name: "router_topk",
        call_site: "router softmax + top-k",
        inputs: &[("logits", F16)],
        outputs: &[("idx", Out::T(I32)), ("w", Out::Param("OutT"))],
        header: Header::None,
        tparams: &[("E", N), ("K", N), ("OutT", T)],
        body: kernels::kRouterTopK,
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
        body: kernels::kDeltaStep,
        launch: "grid (NV*1024,1,1) tg (1024,1,1); prm (3 floats) is `constant`",
    },
    // ------------------------------------------------------------------ kernels/*.metal (bit-exact with the MLX
    // ops they replace, checked against MLX during development)
    KernelSpec {
        source: "kA1Q8",
        name: "a1_q8",
        call_site: "engine (A1): INT8 linears of a decode step on the neural accelerators in the canonical order",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("MB", N), ("SPLIT", N), ("ORD", N), ("W16", B)],
        body: kernels::kA1Q8,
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
        body: kernels::kA1Q8A,
        launch: "grid (128, ceil(N/(4 RS)), 1) tg (128,1,1)",
    },
    KernelSpec {
        source: "kGemvHn",
        name: "gemv_hn",
        call_site: "engine: hyper-connection rms + block inject",
        inputs: &[("w", F16), ("hx", F16), ("nw", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("RZ", B)],
        body: kernels::kGemvHn,
        launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
    },
    KernelSpec {
        source: "kGemvF16",
        name: "gemv_f16",
        call_site: "engine: fp16 Linear (MLX gemv)",
        inputs: &[("w", F16), ("x", F16), ("idx", I32), ("prm", I32)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("GATE", B), ("RZ", B)],
        body: kernels::kGemvF16,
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
        body: kernels::kDot,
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
        body: kernels::kRms,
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
        body: kernels::kAttnPrep,
        launch: "grid ((NH+NKV)*64,1,1) tg (64,1,1); KQ: KV cache format (0 fp16, 32 / 64 INT8 group size); WR: K/V row prm[5] (tiered)",
    },
    KernelSpec {
        source: "kAttnKeys",
        name: "attn_keys",
        call_site: "engine: decode attention of a query row, 8 heads at once over a part of the keys",
        inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("tok", I32), ("prm", I32), ("sc", F32), ("pt", I32)],
        outputs: &[("part", O(F32))],
        header: Header::EngineNax,
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("CAP", N), ("SPARSE", B), ("KQ", N), ("LP", N), ("SEG", N)],
        body: kernels::kAttnKeys,
        launch: "grid (SEG*256,NKV,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kAttnJoin",
        name: "attn_join",
        call_site: "engine: decode attention, the parts of kAttnKeys together + gate",
        inputs: &[("part", F32), ("qg", F16)],
        outputs: &[("og", O(F16))],
        header: Header::Engine,
        tparams: &[("D", N), ("SEG", N)],
        body: kernels::kAttnJoin,
        launch: "grid (NH*D/4,1,1) tg (D/4,1,1)",
    },
    KernelSpec {
        source: "kHadamardSin",
        name: "hadamard_sin",
        call_site: "engine: xh = H(x * sin) (MLX hadamard_n 2048)",
        inputs: &[("x", F16), ("sgn", F16)],
        outputs: &[("xh", O(F16))],
        header: Header::Engine,
        tparams: &[("RZ", B)],
        body: kernels::kHadamardSin,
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
        body: kernels::kIdxGroupKey,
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
        body: kernels::kIdxQ,
        launch: "grid (IH*32,1,1) tg (32,1,1)",
    },
    KernelSpec {
        source: "kIdxScores",
        name: "idx_scores",
        call_site: "engine: indexer scores of the query rows of a pass",
        inputs: &[("iq", F16), ("kg", F16), ("kgt", F16), ("prm", I32), ("nr", I32), ("isq", F32), ("pt", I32)],
        outputs: &[("sc", O(F32))],
        header: Header::EngineNax,
        tparams: &[("ID", N), ("KG", N), ("PS", N), ("SS", N), ("LP", N), ("TREE", B)],
        body: kernels::kIdxScores,
        launch: "grid (32*ceil(groups/32),1,1) tg (32,1,1)",
    },
    KernelSpec {
        source: "kIdxSel",
        name: "idx_sel",
        call_site: "engine: the keys of a query row (top groups of the indexer + tail)",
        inputs: &[("sc", F32), ("prm", I32), ("pt", I32)],
        outputs: &[("toks", O(I32))],
        header: Header::Select,
        tparams: &[("KG", N), ("LP", N), ("TREE", B)],
        body: kernels::kIdxSel,
        launch: "grid (1024,1,1) tg (1024,1,1)",
    },
    KernelSpec {
        source: "kIdxMask",
        name: "idx_mask",
        call_site: "kvtier: indexer scores restricted to resident pages (tiered decode, engine/tiered.rs)",
        inputs: &[("raw", F32), ("prm", I32), ("ptab", I32)],
        outputs: &[("sc", O(F32))],
        header: Header::Engine,
        tparams: &[("P", N)],
        body: kernels::kIdxMask,
        launch: "grid (groups,1,1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kPageMap",
        name: "page_map",
        call_site: "kvtier: selected tokens -> slot pool rows (paged decode)",
        inputs: &[("tok", I32), ("ptab", I32), ("prm", I32)],
        outputs: &[("phys", O(I32))],
        header: Header::Engine,
        tparams: &[("P", N), ("SR", N)],
        body: kernels::kPageMap,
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
        body: kernels::kEmbed,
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
        body: kernels::kMoeCombine,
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
        body: kernels::kSwiglu,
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
        body: kernels::kBlockTopkR,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    KernelSpec {
        source: "kPenTopk",
        name: "pen_topk",
        call_site: "engine: lm_head stage 1 candidates with the presence penalty",
        inputs: &[("approx", F16), ("pen", U32)],
        outputs: &[("cand", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: kernels::kPenTopk,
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
        body: kernels::kPenArgmax,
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
        body: kernels::kPleGate,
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
        body: kernels::kPleConv,
        launch: "grid (HC,1,1)",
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
    source_for(instances, crate::weights::store::trellis_codecs())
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

// ---------------------------------------------------------------- pipeline keys and template arguments of the decode kernels
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct PKey {
    src: &'static str,
    a: [i64; 12],
}

pub(crate) type TArgs = Vec<(&'static str, TArg)>;

pub(crate) fn pkey(src: &'static str, targs: &[(&'static str, TArg)]) -> PKey {
    let mut a = [i64::MIN; 12];
    for (j, (_, v)) in targs.iter().enumerate() {
        a[j] = match v {
            TArg::Int(x) => *x,
            TArg::Bool(x) => *x as i64,
            TArg::Type(d) => *d as i64 + 1_000_000,
        };
    }
    PKey { src, a }
}

#[derive(Default)]
pub(crate) struct Reg {
    pub(crate) insts: Vec<Instance>,
    pub(crate) index: HashMap<PKey, usize>,
}

impl Reg {
    pub(crate) fn add(&mut self, src: &'static str, targs: TArgs, constant: &[&'static str]) {
        let k = pkey(src, &targs);
        if self.index.contains_key(&k) {
            return;
        }
        self.index.insert(k, self.insts.len());
        self.insts.push(spec(src).instance(&targs, constant));
    }
}

// template argument lists (shared by registration and dispatch)
/// kA1Q8 for a K x N matrix, `w16`: fp16 weights (W16)
pub(crate) fn t_a1q8_kn(k: usize, n: usize, xm: usize, epi: usize, mb: usize, w16: bool) -> TArgs {
    let sp = a1q8_split(k, n) as i64;
    let (xm, epi, mb) = (xm as i64, epi as i64, mb as i64);
    let ord = a1q8_alu().0 as i64;
    let sp = if ord == 1 { 1 } else { sp };
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("XM", i(xm)),
        ("EPI", i(epi)),
        ("MB", i(mb)),
        ("SPLIT", i(sp)),
        ("ORD", i(ord)),
        ("W16", b(w16)),
    ]
}
pub(crate) fn t_a1q8a_kn(k: usize, n: usize, xm: usize, epi: usize, nr: usize, w16: bool) -> TArgs {
    let (xm, epi, nr) = (xm as i64, epi as i64, nr as i64);
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("XM", i(xm)), ("EPI", i(epi)), ("NR", i(nr)), ("W16", b(w16))]
}
pub(crate) fn a1q8a_grid_kn(k: usize, n: usize) -> ([usize; 3], [usize; 3]) {
    let g = k / 128;
    let rs = 32 / g.min(32);
    ([128, n.div_ceil(4 * rs), 1], [128, 1, 1])
}
pub(crate) fn a1q8_grid_kn(k: usize, n: usize, s: usize, mb: usize) -> ([usize; 3], [usize; 3]) {
    let sp = if a1q8_alu().0 { 1 } else { a1q8_split(k, n) };
    let t = if sp >= 4 { 1 } else { 4 / sp };
    ([32 * sp * t, n.div_ceil(16 * t), s.div_ceil(16 * mb)], [32 * sp * t, 1, 1])
}
/// MLX gemv_axbpy tile choice (non-transposed kernel) for y[N] = W[N, K] x
pub(crate) fn gemv_cfg(n: usize, k: usize) -> [usize; 6] {
    let (tn, mut sm, mut sn, mut bn) = (4, 1, 32, 1);
    let mut bm = if n >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n {
        bm = 1;
        bn = 8;
    }
    let tm = if n < 4 { 1 } else { 4 };
    [bm, bn, sm, sn, tm, tn]
}
pub(crate) fn t_gemv(n: usize, k: usize, gate: bool) -> TArgs {
    let c = gemv_cfg(n, k);
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("BM", i(c[0] as i64)),
        ("BN", i(c[1] as i64)),
        ("SM", i(c[2] as i64)),
        ("SN", i(c[3] as i64)),
        ("TM", i(c[4] as i64)),
        ("TN", i(c[5] as i64)),
        ("GATE", b(gate)),
        ("RZ", b(false)),
    ]
}
/// kGemvF16 over the rows of a pass in one dispatch (grid z = BM rows; per row the decode GEMV)
pub(crate) fn t_gemv_rz(n: usize, k: usize) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v.push(("RZ", b(true)));
    v
}
pub(crate) fn t_gemv_hn(n: usize, k: usize, rz: bool) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v.pop();
    v.push(("RZ", b(rz)));
    v
}
pub(crate) fn t_dot(ys: usize) -> TArgs {
    vec![("K", i(2048)), ("OUT_SIG", b(true)), ("YS", i(ys as i64))]
}
pub(crate) fn t_rms(axis: usize, xs: usize, ys: usize, wr: usize) -> TArgs {
    vec![("AXIS", i(axis as i64)), ("XS", i(xs as i64)), ("YS", i(ys as i64)), ("WR", i(wr as i64))]
}
/// routed experts: row pairs per simdgroup of kExpA and passes per threadgroup of kExpB. One each: the most
/// threadgroups (the trellis decode is ALU-bound and a decode token's 8 experts give few threadgroups otherwise:
/// RP = RB = 4 left the GPU under-occupied, -15 % expert time at 1)
pub(crate) const EXP_RP: usize = 1;
pub(crate) const EXP_RB: usize = 1;
pub(crate) fn t_exp_a() -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("XDIV", i(8))]
}
pub(crate) fn t_exp_b() -> TArgs {
    vec![("RB", i(EXP_RB as i64))]
}
/// kVExpAG / kVExpBG of a verify pass of `rows` rows (at most 8 rows per weight decode, inputs read from device memory)
pub(crate) fn t_exp_ag(rows: usize) -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("R", i(rows as i64))]
}
pub(crate) fn t_exp_bg(rows: usize) -> TArgs {
    vec![("RB", i(EXP_RB as i64)), ("R", i(rows as i64))]
}
/// grid of kExpA / kExpB (and the verify pass's kVExpA / kVExpB) for `pairs` (row, expert) pairs
pub(crate) fn exp_a_grid(pairs: usize) -> [usize; 3] {
    [(512 / (8 * EXP_RP)) * 256, pairs, 1]
}
pub(crate) fn exp_b_grid(pairs: usize) -> [usize; 3] {
    [(2048 * 4 / (256 * EXP_RB)) * 256, pairs, 1]
}
pub(crate) fn t_delta() -> TArgs {
    vec![("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))]
}
pub(crate) fn t_router() -> TArgs {
    vec![("E", i(256)), ("K", i(8)), ("OutT", t(Dtype::F16))]
}
pub(crate) fn t_attn_prep(cap: usize, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![
        ("NH", i(16)),
        ("NKV", i(2)),
        ("HD", i(256)),
        ("RD", i(64)),
        ("CAP", i(cap as i64)),
        ("ID", i(128)),
        ("IH", i(4)),
        kq,
        t_lp(),
        ("WR", b(false)),
    ]
}
/// Parts of a KV head's keys in the decode attention (kAttnKeys, one threadgroup each)
pub(crate) const ATTN_PARTS: usize = 5;
/// Bytes of the parts of one query row (kAttnKeys -> kAttnJoin)
pub(crate) const ATTN_PART_BYTES: usize = 2 * ATTN_PARTS * (16 + 8 * 256) * 4;

pub(crate) fn t_attn_keys(cap: usize, sparse: bool, kv: KvCache) -> TArgs {
    vec![
        ("NH", i(16)),
        ("NKV", i(2)),
        ("D", i(256)),
        ("CAP", i(cap as i64)),
        ("SPARSE", b(sparse)),
        ("KQ", i(kv.kq() as i64)),
        t_lp(),
        ("SEG", i(ATTN_PARTS as i64)),
    ]
}
/// kAttnJoin template arguments
pub(crate) fn t_attn_join() -> TArgs {
    vec![("D", i(256)), ("SEG", i(ATTN_PARTS as i64))]
}

/// KV page template argument (`LP` = log2 of the page size, crate::context::page_log)
pub(crate) fn t_lp() -> (&'static str, TArg) {
    ("LP", i(crate::context::page_log() as i64))
}
/// kIdxGroupKey template arguments
pub(crate) fn t_group_key() -> TArgs {
    vec![("ID", i(128)), ("RD", i(64)), t_lp()]
}
/// kIdxSel template arguments (it writes the physical rows of a query row's keys; `tree`: a row of a tree pass)
pub(crate) fn t_idx_sel(tree: bool) -> TArgs {
    vec![("KG", i(KG as i64)), t_lp(), ("TREE", b(tree))]
}
/// kIdxScores template arguments for score rows of `cap` / 4 groups and parameter rows `ps` ints apart (`tree`: rows
/// of a tree pass)
pub(crate) fn t_idx_scores(cap: usize, ps: usize, tree: bool) -> TArgs {
    let (ss, ps) = (i(cap as i64 / 4), i(ps as i64));
    vec![("ID", i(128)), ("KG", i(KG as i64)), ("PS", ps), ("SS", ss), t_lp(), ("TREE", b(tree))]
}
/// Query rows of one kIdxScores dispatch.
pub(crate) const SCORE_ROWS: usize = 8;

/// The decode kernels compiled for a KV capacity (`CAP` template argument; context/seq.rs adds them for a new one)
pub(crate) fn cap_kernels(cap: usize, kv: KvCache) -> [(&'static str, TArgs); 6] {
    [
        ("kAttnPrep", t_attn_prep(cap, kv)),
        ("kAttnKeys", t_attn_keys(cap, false, kv)),
        ("kAttnKeys", t_attn_keys(cap, true, kv)),
        ("kIdxScores", t_idx_scores(cap, 8, false)),
        ("kIdxScores", t_idx_scores(cap, 64, false)),
        ("kIdxScores", t_idx_scores(cap, 64, true)),
    ]
}
