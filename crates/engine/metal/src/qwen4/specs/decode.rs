//! Signatures of the decode kernels as data: MLX kernel name, input and output names with their dtypes, header,
//! template parameters and the template arguments the engine passes. [`KernelSpec::instance`] turns one into a full
//! Metal kernel via [`crate::specs::mlx_kernel`]; [`build`] compiles a set of instances into one library.
use std::collections::HashMap;

use crate::device::choose::{a1q8_alu, a1q8_split};
use crate::device::gpu::{Gpu, Pipeline, Result};
use crate::kernels;
use crate::qwen4::context::KvCache;
use crate::qwen4::weights::codec::Codec;
use crate::specs::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};
use micrinf_engine_common::model::{
    DK, DV, EXPERTS, H, HD, ID, IH, INTER, KG, NH, NK, NKV, NV, PER_TOKEN, PLE_CONV, RATIO, RD,
};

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
    /// kernels/trellis.metal `trellis_lib` (seg_dot)
    Lib,
    /// the engine's own helpers (kernels/engine.metal)
    Engine,
    /// [`Header::Engine`] with the top-k selection (kernels/attention.metal `attention_header`)
    Select,
    /// [`Header::Engine`] after the MLX steel NAX header (kernels/nax.metal)
    EngineNax,
    /// [`Header::Lib`] after the MLX steel NAX header (kernels/nax.metal)
    LibNax,
    /// the MTP helpers (kernels/draft_mtp.metal) and the MLX steel NAX header
    MtpNax,
    /// [`Header::MtpNax`] and the A1 helpers (kernels/dense.metal dense_int8_matvec_lib)
    MtpNaxA1,
    /// the trellis dense tensors (weights/trellis.rs `header`): Lib, Engine, the C8 / stage-1 codec types and
    /// trellis_fwht_header
    C8,
    /// [`Header::C8`] after the MLX steel NAX header, with the A1 NAX helpers (trellis_canonical_lib)
    C8Nax,
}

impl Header {
    /// The header texts, the trellis ones for the part codecs `codecs` (`store::metal_header`).
    pub fn parts(self, codecs: &[Codec]) -> Vec<&'static str> {
        match self {
            Header::None => vec![],
            Header::Lib => vec![crate::qwen4::weights::store::metal_header(codecs), kernels::trellis_lib],
            Header::Engine => vec![crate::kernels::kEngineHeader],
            Header::EngineNax => vec![crate::kernels::nax_header, crate::kernels::kEngineHeader],
            Header::Select => vec![crate::kernels::kEngineHeader, crate::kernels::attention_header],
            Header::MtpNax => vec![crate::kernels::draft_mtp_header, crate::kernels::nax_header],
            Header::MtpNaxA1 => {
                vec![
                    crate::kernels::draft_mtp_header,
                    crate::kernels::nax_header,
                    crate::kernels::dense_int8_matvec_lib,
                ]
            }
            Header::LibNax => {
                vec![
                    crate::kernels::nax_header,
                    crate::qwen4::weights::store::metal_header(codecs),
                    kernels::trellis_lib,
                    kernels::trellis_canonical_lib,
                ]
            }
            Header::C8 => {
                vec![
                    crate::qwen4::weights::store::metal_header(codecs),
                    kernels::trellis_lib,
                    crate::kernels::kEngineHeader,
                    crate::qwen4::weights::trellis::header(),
                ]
            }
            Header::C8Nax => {
                vec![
                    crate::kernels::nax_header,
                    crate::qwen4::weights::store::metal_header(codecs),
                    kernels::trellis_lib,
                    kernels::trellis_canonical_lib,
                    crate::kernels::kEngineHeader,
                    crate::qwen4::weights::trellis::header(),
                ]
            }
        }
    }
}

#[derive(Debug)]
pub struct KernelSpec {
    /// the kernel's name: its section in kernels/, the constant of its body and its name on the GPU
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
        name: "dense_trellis_matvec",
        call_site: "trellis dense Linear, decode (rotation per threadgroup; XF 1: shared expert swiglu input)",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("x", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("N0", N), ("XF", N), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::dense_trellis_matvec,
        launch: "grid (ceil(N / (8 RP 32 / L)) * 256, 1, 1) tg (256, 1, 1), L = min(K / 128, 32)",
    },
    KernelSpec {
        name: "dense_trellis_matvec_inject",
        call_site: "trellis dense out_proj / o_proj + hyper inject, decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("x", F16), ("h0", F16), ("inj", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("NS", N), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::dense_trellis_matvec_inject,
        launch: "as dense_trellis_matvec",
    },
    KernelSpec {
        name: "hyper_down_rotate",
        call_site: "trellis dense hyper-connection down: rms + x' of R rows (decode, verify / merged passes)",
        inputs: &[C8_W[2], ("hx", F16), ("nw", F16)],
        outputs: &[("xr", O(F16)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[],
        body: kernels::hyper_down_rotate,
        launch: "grid (4 * 256, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        name: "hyper_up_mix",
        call_site: "trellis dense hyper-connection up + mix (+ inj), decode",
        inputs: &[C8_W[0], C8_W[1], C8_W[2], ("dn", F16), ("hx", F16), ("nw", F16), ("inv", F32), ("bi", F16)],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("H", N), ("NS", N), ("COMB", B), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::hyper_up_mix,
        launch: "grid (ceil(H / (8 RP 32 / (L NS))) * 256, 1, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        name: "dense_trellis_rotate",
        call_site: "trellis dense input rotation of R rows (multi-row passes, lm_head, prefill)",
        inputs: &[("x", F16), ("sg_", I8), ("nw", F16)],
        outputs: &[("xr", O(F16)), ("inv_out", O(F32))],
        header: Header::C8,
        tparams: &[("K", N), ("NT", N), ("XF", N)],
        body: kernels::dense_trellis_rotate,
        launch: "grid (NT * 256, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        name: "dense_trellis_matvec_rows",
        call_site: "trellis dense Linear of R rows of x' (verify / merged passes, lm_head stage 1)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("N0", N), ("R", N), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::dense_trellis_matvec_rows,
        launch: "as dense_trellis_matvec",
    },
    KernelSpec {
        name: "dense_trellis_matvec_rows_inject",
        call_site: "trellis dense out_proj / o_proj + inject of R rows of x' (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("h0", F16), ("inj", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("N", N), ("NS", N), ("R", N), ("RP", N), ("CK", N), ("FA", N)],
        body: kernels::dense_trellis_matvec_rows_inject,
        launch: "as dense_trellis_matvec",
    },
    KernelSpec {
        name: "dense_trellis_matvec_rows_nax",
        call_site: "A1: trellis dense Linear (+ inject) of R rows of x' on the neural accelerators (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("nr", I32), ("h0", F16), ("inj", F16)],
        outputs: &[("y", O(F16))],
        header: Header::C8Nax,
        tparams: &[("K", N), ("N", N), ("N0", N), ("CK", N), ("EPI", N), ("NS", N)],
        body: kernels::dense_trellis_matvec_rows_nax,
        launch: "grid (32 NSG, ceil(N / 16), ceil(R / 16)) tg (32 NSG, 1, 1)",
    },
    KernelSpec {
        name: "hyper_mix_rows",
        call_site: "trellis dense hyper-connection mix of R rows (verify / merged passes)",
        inputs: &[("up", F16), ("hx", F16), ("nw", F16), ("inv", F32), ("bi", F16)],
        outputs: &[("mixed", O(F16)), ("inj", O(F16))],
        header: Header::C8,
        tparams: &[("H", N), ("NS", N), ("COMB", B)],
        body: kernels::hyper_mix_rows,
        launch: "grid (H, R, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        name: "head_rescore_rows",
        call_site: "trellis lm_head stage 2 of R rows (verify / merged passes)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("idx", I32)],
        outputs: &[("exact", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("M", N), ("MPR", N), ("XS", N), ("CK", N), ("FA", N)],
        body: kernels::head_rescore_rows,
        launch: "grid (ceil(M / (8 32 / L)) * 256, 1, 1) tg (256, 1, 1)",
    },
    KernelSpec {
        name: "head_rescore",
        call_site: "trellis lm_head stage 2 (rows1 rescoring rows)",
        inputs: &[C8_W[0], C8_W[1], ("xr", F16), ("idx", I32)],
        outputs: &[("logits", O(F16))],
        header: Header::C8,
        tparams: &[("K", N), ("M", N), ("CK", N), ("FA", N)],
        body: kernels::head_rescore,
        launch: "grid (ceil(M / (8 32 / L)) * 256, 1, 1) tg (256, 1, 1)",
    },
    // ------------------------------------------------------------------ kernels/experts.metal
    KernelSpec {
        name: "experts_up",
        call_site: "routed experts, decode (gate/up + swiglu)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("XDIV", N)],
        body: kernels::experts_up,
        launch:
            "grid ((512/(8*RP))*256, K, 1) tg (256,1,1), RP 4, XDIV K (decode: pair k reads input row k / XDIV = 0)",
    },
    KernelSpec {
        name: "experts_down",
        call_site: "routed experts, decode (down)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: kernels::experts_down,
        launch: "grid ((2048*4/(256*RB))*256, K, 1) tg (256,1,1), RB 4",
    },
    KernelSpec {
        name: "experts_up_verify",
        call_site: "routed experts, verify (gate/up + swiglu, one decode per distinct expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: kernels::experts_up_verify,
        launch: "grid ((512/(8*RP))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        name: "experts_down_verify",
        call_site: "routed experts, verify (down, one decode per distinct expert)",
        inputs: EXP_B_IN,
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: kernels::experts_down_verify,
        launch: "grid ((2048*4/(256*RB))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        name: "experts_up_grouped_verify",
        call_site: "routed experts, verify pass of R rows (gate/up + swiglu, grouped by expert)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("R", N)],
        body: kernels::experts_up_grouped_verify,
        launch: "grid ((512/(8*RP))*256, 8 R, 1) tg (256,1,1), R <= 16 rows, <= 8 rows per decode",
    },
    KernelSpec {
        name: "experts_down_input_verify",
        call_site: "routed experts, verify pass: down-projection inputs (signs + Hadamard)",
        inputs: &[("h", F16), ("sdn", F16)],
        outputs: &[("hs", Out::T(F16))],
        header: Header::Lib,
        tparams: &[],
        body: kernels::experts_down_input_verify,
        launch: "grid (256, pairs/8, 1) tg (256,1,1)",
    },
    KernelSpec {
        name: "experts_down_grouped_verify",
        call_site: "routed experts, verify pass of R rows (down, grouped by expert)",
        inputs: &[("hs", F16), ("idx", I32), ("emap", I32), ("dv", U32), ("ds", F32)],
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N), ("R", N)],
        body: kernels::experts_down_grouped_verify,
        launch: "grid ((2048*4/(256*RB))*256, 8 R, 1) tg (256,1,1), R <= 16 rows, <= 8 rows per decode",
    },
    KernelSpec {
        name: "experts_tiles_verify",
        call_site: "routed experts, grouped verify pass: the picks grouped into expert tiles",
        inputs: &[("idx", I32)],
        outputs: &[("gp", Out::T(U32)), ("stiles", Out::T(U32)), ("ctiles", Out::T(U32)), ("cnt", Out::T(U32))],
        header: Header::None,
        tparams: &[("R", N), ("SMIN", N), ("CAP", N)],
        body: kernels::experts_tiles_verify,
        launch: "grid (256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        name: "experts_up_tiles_verify",
        call_site: "routed experts, grouped verify pass: column tiles (gate/up + swiglu, exact)",
        inputs: &[("xh", F16), ("gp", U32), ("ctiles", U32), ("cnt", U32), ("emap", I32), ("gv", U32), ("gs", F32)],
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N)],
        body: kernels::experts_up_tiles_verify,
        launch: "grid ((512/(8*RP))*256, tiles, 1) tg (256,1,1)",
    },
    KernelSpec {
        name: "experts_down_tiles_verify",
        call_site: "routed experts, grouped verify pass: column tiles (down, exact)",
        inputs: &[("hs", F16), ("gp", U32), ("ctiles", U32), ("cnt", U32), ("emap", I32), ("dv", U32), ("ds", F32)],
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N)],
        body: kernels::experts_down_tiles_verify,
        launch: "grid ((2048*4/(256*RB))*256, tiles, 1) tg (256,1,1)",
    },
    KernelSpec {
        name: "experts_router_topk",
        call_site: "router softmax + top-k",
        inputs: &[("logits", F16)],
        outputs: &[("idx", Out::T(I32)), ("w", Out::Param("OutT"))],
        header: Header::None,
        tparams: &[("E", N), ("K", N), ("OutT", T)],
        body: kernels::experts_router_topk,
        launch: "grid (E,1,1) tg (E,1,1)",
    },
    // ------------------------------------------------------------------ kernels/deltanet.metal
    KernelSpec {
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
        body: kernels::deltanet_step,
        launch: "grid (NV*1024,1,1) tg (1024,1,1); prm (3 floats) is `constant`",
    },
    // ------------------------------------------------------------------ kernels/*.metal (bit-exact with the MLX
    // ops they replace, checked against MLX during development)
    KernelSpec {
        name: "dense_int8_matvec_rows_nax",
        call_site: "engine (A1): INT8 linears of a decode step on the neural accelerators in the canonical order",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("MB", N), ("SPLIT", N), ("ORD", N)],
        body: kernels::dense_int8_matvec_rows_nax,
        launch: "grid (128, ceil(N/64), 1) tg (128,1,1)",
    },
    KernelSpec {
        name: "dense_int8_matvec_rows",
        call_site: "engine (A1): INT8 linears of a decode step, ALU twin of dense_int8_matvec_rows_nax (group partials order)",
        inputs: &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)],
        outputs: &[("y", O(F16))],
        header: Header::MtpNaxA1,
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("NR", N)],
        body: kernels::dense_int8_matvec_rows,
        launch: "grid (128, ceil(N/(4 RS)), 1) tg (128,1,1)",
    },
    KernelSpec {
        name: "hyper_inject_matvec",
        call_site: "engine: hyper-connection rms + block inject",
        inputs: &[("w", F16), ("hx", F16), ("nw", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("RZ", B)],
        body: kernels::hyper_inject_matvec,
        launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
    },
    KernelSpec {
        name: "dense_fp16_matvec",
        call_site: "engine: fp16 Linear (MLX gemv)",
        inputs: &[("w", F16), ("x", F16), ("idx", I32), ("prm", I32)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("GATE", B), ("RZ", B)],
        body: kernels::dense_fp16_matvec,
        launch: "grid (ceil(N/(BM SM TM))*32, BN, BM) tg (32, BN, BM)",
    },
    KernelSpec {
        name: "experts_shared_gate_dot",
        call_site: "engine: shared_expert_gate (MLX dot_product)",
        inputs: &[("a", F16), ("b", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("K", N), ("OUT_SIG", B), ("YS", N)],
        body: kernels::experts_shared_gate_dot,
        launch: "grid (512,1,1) tg (512,1,1)",
    },
    KernelSpec {
        name: "hyper_rms",
        call_site: "engine: Model::rms",
        inputs: &[("x", F16), ("w", F16)],
        outputs: &[("y", O(F16))],
        header: Header::Engine,
        tparams: &[("AXIS", N), ("XS", N), ("YS", N), ("WR", N)],
        body: kernels::hyper_rms,
        launch: "grid (TG*R,1,1) tg (TG,1,1)",
    },
    KernelSpec {
        name: "attention_prep",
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
        body: kernels::attention_prep,
        launch: "grid ((NH+NKV)*64,1,1) tg (64,1,1); KQ: KV cache format (0 fp16, 32 / 64 INT8 group size); WR: K/V row prm[5] (tiered)",
    },
    KernelSpec {
        name: "attention_keys_nax",
        call_site: "engine: decode attention of a query row, 8 heads at once over a part of the keys",
        inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("tok", I32), ("prm", I32), ("sc", F32), ("pt", I32)],
        outputs: &[("part", O(F32))],
        header: Header::EngineNax,
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("CAP", N), ("SPARSE", B), ("KQ", N), ("LP", N), ("SEG", N)],
        body: kernels::attention_keys_nax,
        launch: "grid (SEG*256,NKV,1) tg (256,1,1)",
    },
    KernelSpec {
        name: "attention_join_gate",
        call_site: "engine: decode attention, the parts of attention_keys_nax together + gate",
        inputs: &[("part", F32), ("qg", F16)],
        outputs: &[("og", O(F16))],
        header: Header::Engine,
        tparams: &[("D", N), ("SEG", N)],
        body: kernels::attention_join_gate,
        launch: "grid (NH*D/4,1,1) tg (D/4,1,1)",
    },
    KernelSpec {
        name: "experts_hadamard_sin",
        call_site: "engine: xh = H(x * sin) (MLX hadamard_n 2048)",
        inputs: &[("x", F16), ("sgn", F16)],
        outputs: &[("xh", O(F16))],
        header: Header::Engine,
        tparams: &[("RZ", B)],
        body: kernels::experts_hadamard_sin,
        launch: "grid (128,1,1) tg (128,1,1)",
    },
    KernelSpec {
        name: "attention_indexer_group_key",
        call_site: "engine: indexer group key",
        inputs: &[("ik", F16), ("kw", F16), ("prm", I32), ("th", F32), ("pt", I32)],
        outputs: &[("kg", O(F16))],
        header: Header::Engine,
        tparams: &[("ID", N), ("RD", N), ("LP", N)],
        body: kernels::attention_indexer_group_key,
        launch: "grid (32,1,1) tg (32,1,1)",
    },
    KernelSpec {
        name: "attention_indexer_query",
        call_site: "engine: indexer query",
        inputs: &[("qk", F16), ("qw", F16), ("prm", I32), ("rb", F32)],
        outputs: &[("iq", O(F16))],
        header: Header::Engine,
        tparams: &[("ID", N), ("RD", N)],
        body: kernels::attention_indexer_query,
        launch: "grid (IH*32,1,1) tg (32,1,1)",
    },
    KernelSpec {
        name: "attention_indexer_scores_nax",
        call_site: "engine: indexer scores of the query rows of a pass",
        inputs: &[("iq", F16), ("kg", F16), ("kgt", F16), ("prm", I32), ("nr", I32), ("isq", F32), ("pt", I32)],
        outputs: &[("sc", O(F32))],
        header: Header::EngineNax,
        tparams: &[("ID", N), ("KG", N), ("PS", N), ("SS", N), ("LP", N), ("TREE", B)],
        body: kernels::attention_indexer_scores_nax,
        launch: "grid (32*ceil(groups/32),1,1) tg (32,1,1)",
    },
    KernelSpec {
        name: "attention_indexer_select",
        call_site: "engine: the keys of a query row (top groups of the indexer + tail)",
        inputs: &[("sc", F32), ("prm", I32), ("pt", I32)],
        outputs: &[("toks", O(I32))],
        header: Header::Select,
        tparams: &[("KG", N), ("LP", N), ("TREE", B)],
        body: kernels::attention_indexer_select,
        launch: "grid (1024,1,1) tg (1024,1,1)",
    },
    KernelSpec {
        name: "attention_indexer_resident_mask",
        call_site: "kvtier: indexer scores restricted to resident pages (tiered decode, engine/tiered.rs)",
        inputs: &[("raw", F32), ("prm", I32), ("ptab", I32)],
        outputs: &[("sc", O(F32))],
        header: Header::Engine,
        tparams: &[("P", N)],
        body: kernels::attention_indexer_resident_mask,
        launch: "grid (groups,1,1) tg (256,1,1)",
    },
    KernelSpec {
        name: "attention_page_map",
        call_site: "kvtier: selected tokens -> slot pool rows (paged decode)",
        inputs: &[("tok", I32), ("ptab", I32), ("prm", I32)],
        outputs: &[("phys", O(I32))],
        header: Header::Engine,
        tparams: &[("P", N), ("SR", N)],
        body: kernels::attention_page_map,
        launch: "grid (ceil(n/256)*256,1,1) tg (256,1,1)",
    },
    KernelSpec {
        name: "hyper_embed",
        call_site: "engine: token row -> bus",
        inputs: &[("row", F16)],
        outputs: &[("hx", O(F16))],
        header: Header::Engine,
        tparams: &[("H", N), ("NS", N)],
        body: kernels::hyper_embed,
        launch: "grid (H,1,1)",
    },
    KernelSpec {
        name: "experts_combine",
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
        body: kernels::experts_combine,
        launch: "grid (H,1,1)",
    },
    KernelSpec {
        name: "experts_swiglu_fp16",
        call_site: "engine: FP16 expert activation (gated)",
        inputs: &[("gu", F16), ("idx", I32), ("prm", I32)],
        outputs: &[("a", O(F16))],
        header: Header::Engine,
        tparams: &[("I", N)],
        body: kernels::experts_swiglu_fp16,
        launch: "grid (I,1,1)",
    },
    KernelSpec {
        name: "head_block_topk",
        call_site: "engine: lm_head stage 1 candidates (radix select)",
        inputs: &[("approx", F16)],
        outputs: &[("cand", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: kernels::head_block_topk,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    KernelSpec {
        name: "head_penalty_topk",
        call_site: "engine: lm_head stage 1 candidates with the presence penalty",
        inputs: &[("approx", F16), ("pen", U32)],
        outputs: &[("cand", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: kernels::head_penalty_topk,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    KernelSpec {
        name: "head_penalty_argmax",
        call_site: "engine: presence penalty on the final logits + greedy token",
        inputs: &[("vmap", I32), ("pen", U32)],
        outputs: &[("logits", O(F16)), ("out", O(I32))],
        header: Header::Engine,
        tparams: &[("V", N), ("VP", N)],
        body: kernels::head_penalty_argmax,
        launch: "grid (1024, R, 1) tg (1024,1,1)",
    },
    KernelSpec {
        name: "hyper_ple_gate",
        call_site: "engine: PLE gate",
        inputs: &[("kn", F16), ("qn", F16), ("val", F16), ("sq", F32)],
        outputs: &[("gv", O(F16))],
        header: Header::Engine,
        tparams: &[("H", N), ("NS", N)],
        body: kernels::hyper_ple_gate,
        launch: "grid (NS*512,1,1) tg (512,1,1)",
    },
    KernelSpec {
        name: "hyper_ple_conv",
        call_site: "engine: PLE conv + residual",
        inputs: &[("st", F16), ("gvn", F16), ("gv", F16), ("cw", F16), ("h0", F16)],
        outputs: &[("hx", O(F16)), ("nst", O(F16))],
        header: Header::Engine,
        tparams: &[("HC", N)],
        body: kernels::hyper_ple_conv,
        launch: "grid (HC,1,1)",
    },
];

/// The spec of a kernel by name.
pub fn spec(name: &str) -> &'static KernelSpec {
    SPECS.iter().find(|s| s.name == name).unwrap_or_else(|| panic!("no kernel spec {name}"))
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
        assert_eq!(targs.len(), self.tparams.len(), "{}: template arguments", self.name);
        for ((n, a), (pn, k)) in targs.iter().zip(self.tparams) {
            assert_eq!(n, pn, "{}: template parameter order", self.name);
            let ok = matches!(
                (a, k),
                (TArg::Int(_), TKind::Int) | (TArg::Bool(_), TKind::Bool) | (TArg::Type(_), TKind::Type)
            );
            assert!(ok, "{}: template parameter {n} kind", self.name);
        }
        for c in constant {
            assert!(self.inputs.iter().any(|(n, _)| n == c), "{}: no input {c}", self.name);
        }
        let outputs: Vec<(&str, Dtype)> = self
            .outputs
            .iter()
            .map(|(n, o)| match o {
                Out::T(t) => (*n, *t),
                Out::Param(p) => match targs.iter().find(|(tn, _)| tn == p) {
                    Some((_, TArg::Type(t))) => (*n, *t),
                    _ => panic!("{}: output {n} needs typename {p}", self.name),
                },
            })
            .collect();
        let k = MlxKernel { name: self.name, inputs: self.inputs, outputs: &outputs, body: self.body, constant };
        assert!(!k.has_shape_params(), "{}: body uses _shape/_strides (binding by position would be wrong)", self.name);
        Instance { spec: self, host_name: k.host_name(targs), function: k.function(targs) }
    }
}

/// Full library source for `instances`: prelude, each needed header part once (first-use order), the functions; the
/// trellis expert kernels decode every part codec of the format table (`store::trellis_codecs`).
pub fn source(instances: &[Instance]) -> String {
    source_for(instances, crate::qwen4::weights::store::trellis_codecs())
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
/// dense_int8_matvec_rows_nax for a K x N matrix of fp16 weights
pub(crate) fn t_a1q8_kn(k: usize, n: usize, xm: usize, epi: usize, mb: usize) -> TArgs {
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
    ]
}
pub(crate) fn t_a1q8a_kn(k: usize, n: usize, xm: usize, epi: usize, nr: usize) -> TArgs {
    let (xm, epi, nr) = (xm as i64, epi as i64, nr as i64);
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("XM", i(xm)), ("EPI", i(epi)), ("NR", i(nr))]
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
pub fn gemv_cfg(n: usize, k: usize) -> [usize; 6] {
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
/// dense_fp16_matvec over the rows of a pass in one dispatch (grid z = BM rows; per row the decode GEMV)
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
    vec![("K", i(H as i64)), ("OUT_SIG", b(true)), ("YS", i(ys as i64))]
}
pub(crate) fn t_rms(axis: usize, xs: usize, ys: usize, wr: usize) -> TArgs {
    vec![("AXIS", i(axis as i64)), ("XS", i(xs as i64)), ("YS", i(ys as i64)), ("WR", i(wr as i64))]
}
/// routed experts: row pairs per simdgroup of experts_up and passes per threadgroup of experts_down. One each: the most
/// threadgroups (the trellis decode is ALU-bound and a decode token's 8 experts give few threadgroups otherwise:
/// RP = RB = 4 left the GPU under-occupied, -15 % expert time at 1)
pub(crate) const EXP_RP: usize = 1;
pub(crate) const EXP_RB: usize = 1;
pub(crate) fn t_exp_a() -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("XDIV", i(PER_TOKEN as i64))]
}
pub(crate) fn t_exp_b() -> TArgs {
    vec![("RB", i(EXP_RB as i64))]
}
/// experts_up_grouped_verify / experts_down_grouped_verify of a verify pass of `rows` rows (at most 8 rows per weight
/// decode, inputs read from device memory)
pub(crate) fn t_exp_ag(rows: usize) -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("R", i(rows as i64))]
}
pub(crate) fn t_exp_bg(rows: usize) -> TArgs {
    vec![("RB", i(EXP_RB as i64)), ("R", i(rows as i64))]
}
/// grid of experts_up / experts_down (and the verify pass's experts_up_verify / experts_down_verify) for `pairs` (row,
/// expert) pairs
pub(crate) fn exp_a_grid(pairs: usize) -> [usize; 3] {
    [(INTER / (8 * EXP_RP)) * 256, pairs, 1]
}
pub(crate) fn exp_b_grid(pairs: usize) -> [usize; 3] {
    [(H * 4 / (256 * EXP_RB)) * 256, pairs, 1]
}
pub(crate) fn t_delta() -> TArgs {
    vec![("NK", i(NK as i64)), ("NV", i(NV as i64)), ("DK", i(DK as i64)), ("DV", i(DV as i64))]
}
pub(crate) fn t_router() -> TArgs {
    vec![("E", i(EXPERTS as i64)), ("K", i(PER_TOKEN as i64)), ("OutT", t(Dtype::F16))]
}
pub(crate) fn t_attn_prep(cap: usize, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![
        ("NH", i(NH as i64)),
        ("NKV", i(NKV as i64)),
        ("HD", i(HD as i64)),
        ("RD", i(RD as i64)),
        ("CAP", i(cap as i64)),
        ("ID", i(ID as i64)),
        ("IH", i(IH as i64)),
        kq,
        t_lp(),
        ("WR", b(false)),
    ]
}
/// Widths (fp16 elements) of the rows the layers' activations are made of: the DeltaNet convolution's channels (q, k and
/// v together) and the fused qkv + z projection; the attention's gate + query, key + value, the indexer's query + key
/// input, the indexer queries, the queries (and the attention output).
pub const CD: usize = 2 * NK * DK + NV * DV;
pub const QZ: usize = CD + NV * DV;
pub const QG_ROW: usize = NH * 2 * HD;
pub const KV_ROW: usize = 2 * NKV * HD;
pub const QK_ROW: usize = (IH + 1) * ID;
pub const IQ_ROW: usize = IH * ID;
pub const Q_ROW: usize = NH * HD;
/// Bytes of an indexer key (a raw key of the ring, a pooled group key).
pub const ID_BYTES: usize = ID * 2;

/// Rows of HC fp16 values of a layer's per-layer-embedding state (hyper_ple_conv): its taps lie 3 tokens apart (the n-gram size),
/// so it keeps the last (PLE_CONV - 1) * 3.
pub(crate) const PLE_STATE_ROWS: usize = (PLE_CONV - 1) * 3;

/// Parts of a KV head's keys in the decode attention (attention_keys_nax, one threadgroup each)
pub(crate) const ATTN_PARTS: usize = 5;
/// Bytes of the parts of one query row (attention_keys_nax -> attention_join_gate)
pub(crate) const ATTN_PART_BYTES: usize = NKV * ATTN_PARTS * (2 * (NH / NKV) + (NH / NKV) * HD) * 4;

pub(crate) fn t_attn_keys(cap: usize, sparse: bool, kv: KvCache) -> TArgs {
    vec![
        ("NH", i(NH as i64)),
        ("NKV", i(NKV as i64)),
        ("D", i(HD as i64)),
        ("CAP", i(cap as i64)),
        ("SPARSE", b(sparse)),
        ("KQ", i(kv.kq() as i64)),
        t_lp(),
        ("SEG", i(ATTN_PARTS as i64)),
    ]
}
/// attention_join_gate template arguments
pub(crate) fn t_attn_join() -> TArgs {
    vec![("D", i(HD as i64)), ("SEG", i(ATTN_PARTS as i64))]
}

/// KV page template argument (`LP` = log2 of the page size, crate::qwen4::context::page_log)
pub(crate) fn t_lp() -> (&'static str, TArg) {
    ("LP", i(crate::qwen4::context::page_log() as i64))
}
/// attention_indexer_group_key template arguments
pub(crate) fn t_group_key() -> TArgs {
    vec![("ID", i(ID as i64)), ("RD", i(RD as i64)), t_lp()]
}
/// attention_indexer_select template arguments (it writes the physical rows of a query row's keys; `tree`: a row of a
/// tree pass)
pub(crate) fn t_idx_sel(tree: bool) -> TArgs {
    vec![("KG", i(KG as i64)), t_lp(), ("TREE", b(tree))]
}
/// attention_indexer_scores_nax template arguments for score rows of `cap` / 4 groups and parameter rows `ps` ints
/// apart (`tree`: rows of a tree pass)
pub(crate) fn t_idx_scores(cap: usize, ps: usize, tree: bool) -> TArgs {
    let (ss, ps) = (i((cap / RATIO) as i64), i(ps as i64));
    vec![("ID", i(ID as i64)), ("KG", i(KG as i64)), ("PS", ps), ("SS", ss), t_lp(), ("TREE", b(tree))]
}
/// Query rows of one attention_indexer_scores_nax dispatch.
pub(crate) const SCORE_ROWS: usize = 8;

/// The decode kernels compiled for a KV capacity (`CAP` template argument; context/seq.rs adds them for a new one)
pub(crate) fn cap_kernels(cap: usize, kv: KvCache) -> [(&'static str, TArgs); 6] {
    [
        ("attention_prep", t_attn_prep(cap, kv)),
        ("attention_keys_nax", t_attn_keys(cap, false, kv)),
        ("attention_keys_nax", t_attn_keys(cap, true, kv)),
        ("attention_indexer_scores_nax", t_idx_scores(cap, 8, false)),
        ("attention_indexer_scores_nax", t_idx_scores(cap, 64, false)),
        ("attention_indexer_scores_nax", t_idx_scores(cap, 64, true)),
    ]
}
