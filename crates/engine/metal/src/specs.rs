//! Signatures of the decode kernels as data: MLX kernel name, input and output names with their dtypes, header,
//! template parameters. [`KernelSpec::instance`] turns one into a full Metal kernel via [`crate::mlx_kernel`];
//! [`build`] compiles a set of instances into one library.
//!
//! Dtypes that follow the activation dtype (`OutT`) are fixed to fp16 inputs: the decode activations are fp16
//! everywhere these kernels run. Outputs whose dtype MLX takes from a `typename` template argument are [`Out::Param`].
use crate::gpu::{Gpu, Pipeline, Result};
use crate::kernels::{deltanet, own as ek, trellis};
use crate::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};

use Dtype::{F16, F32, I32, U32};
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
    /// kernels/trellis.metal `kLib` (mul1_pair, seg_dot)
    Lib,
    /// the engine's own helpers (kernels/engine_header.metal)
    Engine,
}

impl Header {
    pub fn parts(self) -> &'static [&'static str] {
        match self {
            Header::None => &[],
            Header::Lib => &[trellis::kLib],
            Header::Engine => &[crate::kernels::own::HEADER],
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

const EXP_A_IN: &[(&str, Dtype)] = &[
    ("x", F16),
    ("xh", F16),
    ("idx", I32),
    ("tslot", I32),
    ("t3slot", I32),
    ("t5slot", I32),
    ("t6slot", I32),
    ("qslot", I32),
    ("gv", U32),
    ("gs", F32),
    ("gv3", U32),
    ("gs3", F32),
    ("gv5", U32),
    ("gs5", F32),
    ("gv6", U32),
    ("gs6", F32),
    ("qw", U32),
    ("qsc", F16),
    ("qb", F16),
];
const EXP_B_BANK: &[(&str, Dtype)] = &[
    ("dv", U32),
    ("ds", F32),
    ("dv3", U32),
    ("ds3", F32),
    ("dv5", U32),
    ("ds5", F32),
    ("dv6", U32),
    ("ds6", F32),
    ("qdw", U32),
    ("qds", F16),
    ("qdb", F16),
];
const EXP_B_IN: &[(&str, Dtype)] = &[
    ("h", F16),
    ("sdn", F16),
    ("idx", I32),
    ("tslot", I32),
    ("t3slot", I32),
    ("t5slot", I32),
    ("t6slot", I32),
    ("qslot", I32),
];

macro_rules! concat_inputs {
    ($a:expr, $b:expr) => {{
        const A: &[(&str, Dtype)] = $a;
        const B: &[(&str, Dtype)] = $b;
        const N: usize = A.len() + B.len();
        const C: [(&str, Dtype); N] = {
            let mut c = [("", Dtype::U8); N];
            let mut i = 0;
            while i < A.len() {
                c[i] = A[i];
                i += 1;
            }
            while i < N {
                c[i] = B[i - A.len()];
                i += 1;
            }
            c
        };
        &C
    }};
}

pub static SPECS: &[KernelSpec] = &[
    // ------------------------------------------------------------------ kernels/trellis.metal
    KernelSpec {
        source: "kExpA",
        name: "experts_a",
        call_site: "routed experts, decode (gate/up + swiglu)",
        inputs: EXP_A_IN,
        outputs: &[("h", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RP", N), ("HAS_Q8", B), ("XDIV", N)],
        body: trellis::kExpA,
        launch:
            "grid ((512/(8*RP))*256, K, 1) tg (256,1,1), RP 4, XDIV K (decode: pair k reads input row k / XDIV = 0)",
    },
    KernelSpec {
        source: "kExpB",
        name: "experts_b",
        call_site: "routed experts, decode (down)",
        inputs: concat_inputs!(EXP_B_IN, EXP_B_BANK),
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N), ("HAS_Q8", B)],
        body: trellis::kExpB,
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
        body: trellis::kVExpA,
        launch: "grid ((512/(8*RP))*256, 16, 1) tg (256,1,1), 2 rows",
    },
    KernelSpec {
        source: "kVExpB",
        name: "v_experts_b",
        call_site: "routed experts, verify (down, one decode per distinct expert)",
        inputs: concat_inputs!(EXP_B_IN, EXP_B_BANK),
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
        inputs: concat_inputs!(EXP_B_IN, EXP_B_BANK),
        outputs: &[("y", Out::T(F16))],
        header: Header::Lib,
        tparams: &[("RB", N), ("R", N)],
        body: trellis::kVExpBN,
        launch: "grid ((2048*4/(256*RB))*256, 8 R, 1) tg (256,1,1), R <= 4 rows",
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
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N)],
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
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("GATE", B)],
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
        tparams: &[("K", N), ("OUT_SIG", B)],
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
        tparams: &[],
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

/// (grid, threadgroup) of kQ8Gemv for `n` rows of `k` inputs.
pub fn q8_gemv_launch(k: usize, n: usize, rs: usize, nsg: usize) -> ([usize; 3], [usize; 3]) {
    let lpr = (k / 16).min(32);
    let rows_tg = nsg * (32 / lpr) * rs;
    ([n.div_ceil(rows_tg) * nsg * 32, 1, 1], [nsg * 32, 1, 1])
}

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

/// Full library source for `instances`: prelude, each needed header part once (first-use order), the functions.
pub fn source(instances: &[Instance]) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for i in instances {
        for p in i.spec.header.parts() {
            if !parts.iter().any(|q| std::ptr::eq(*q, *p)) {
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

/// Same with explicit compile options.
pub fn build_with(gpu: &Gpu, instances: &[Instance], o: &crate::gpu::CompileOpts) -> Result<Vec<Pipeline>> {
    let lib = gpu.compile_with(&source(instances), o)?;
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
