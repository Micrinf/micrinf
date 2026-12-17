//! Kernel specs of the MTP module (its own list, independent of `crate::specs`): the MTP layer kernels
//! (kernels/draft_mtp.metal, header kernels/draft_mtp.metal), the multi-row kernels of the base verify pass
//! (the verify forms in kernels/dense.metal, deltanet.metal and draft_mtp.metal) and the DFlash2 draft model's kernels (kernels/draft_dflash2.metal, draft/dflash2).
use std::collections::HashMap;

use crate::device::gpu::{Error, Gpu, Pipeline, Result};
use crate::kernels;
use crate::specs::mlx_kernel::{library_source, Dtype, MlxKernel, TArg};

use Dtype::{F16, F32, I32, U16, U32, U8};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TKind {
    Int,
    Bool,
    Type,
}
use TKind::{Bool as B, Int as N, Type as T};

/// Same conventions as [`crate::specs::KernelSpec`]: an MLX `fast::metal_kernel` body plus its signature (inputs then
/// outputs bound to buffer indices 0.., attributes the body names). Every body here was checked against the MLX op /
/// single-row kernel it replaces during development (bit-exact).
#[derive(Debug)]
pub struct MtpSpec {
    /// body identifier (`kMtpGemv`, `kBlockTopkR`)
    pub source: &'static str,
    /// MLX kernel name (prefix of the host names)
    pub name: &'static str,
    pub inputs: &'static [(&'static str, Dtype)],
    /// outputs (a `typename` output takes the dtype of its template argument, see [`MtpSpec::instance`])
    pub outputs: &'static [(&'static str, Dtype)],
    /// header parts, in order
    pub header: &'static [&'static str],
    pub tparams: &'static [(&'static str, TKind)],
    pub body: &'static str,
    /// grid / threadgroup, for reference
    pub launch: &'static str,
}

const QMV_IN: &[(&str, Dtype)] =
    &[("w", U32), ("s", F16), ("b", F16), ("x", F16), ("a0", F16), ("a1", F16), ("nr", I32)];

pub static SPECS: &[MtpSpec] = &[
    // ------------------------------------------------------------------ MTP layer (kernels/draft_mtp.metal)
    MtpSpec {
        source: "kMtpRms",
        name: "mtp_rms",
        inputs: &[("x", F16), ("w", F16)],
        outputs: &[("y", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("AXIS", N), ("XS", N), ("YS", N), ("WR", N)],
        body: kernels::kMtpRms,
        launch: "grid (TG R,1,1) tg (TG,1,1), TG = AXIS <= 4096 ? ceil(AXIS/128)*32 : 1024",
    },
    MtpSpec {
        source: "kA1Q8",
        name: "a1_q8",
        inputs: QMV_IN,
        outputs: &[("y", F16)],
        header: &[kernels::kMtpHeader, kernels::kNaxHeader, kernels::kA1Lib],
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("MB", N), ("SPLIT", N), ("ORD", N), ("W16", B)],
        body: kernels::kA1Q8,
        launch: "grid (128, ceil(N/64), ceil(R/16)) tg (128,1,1)",
    },
    MtpSpec {
        source: "kA1Q8A",
        name: "a1_q8a",
        inputs: QMV_IN,
        outputs: &[("y", F16)],
        header: &[kernels::kMtpHeader, kernels::kNaxHeader, kernels::kA1Lib],
        tparams: &[("K", N), ("N", N), ("XM", N), ("EPI", N), ("NR", N), ("W16", B)],
        body: kernels::kA1Q8A,
        launch: "grid (128, ceil(N/(4 RS)), 1) tg (128,1,1)",
    },
    MtpSpec {
        source: "kMtpGemv",
        name: "mtp_gemv",
        inputs: &[("w", F16), ("x", F16)],
        outputs: &[("y", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("K", N), ("N", N), ("BM", N), ("BN", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N)],
        body: kernels::kMtpGemv,
        launch: "grid (NTG*32*R, BN, BM) tg (32, BN, BM)",
    },
    MtpSpec {
        source: "kMtpDot",
        name: "mtp_dot",
        inputs: &[("a", F16), ("b", F16)],
        outputs: &[("y", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("K", N), ("OUT_SIG", B)],
        body: kernels::kMtpDot,
        launch: "grid (512 R,1,1) tg (512,1,1)",
    },
    MtpSpec {
        source: "kMtpAttnPrep",
        name: "mtp_attn_prep",
        inputs: &[("qg", F16), ("kv", F16), ("qn", F16), ("kn", F16), ("p0", I32), ("rb", Dtype::F32), ("pt", I32)],
        outputs: &[("q", F16), ("kc", F16), ("vc", F16)],
        header: &[kernels::kMtpHeader, kernels::kEngineHeader],
        tparams: &[("NH", N), ("NKV", N), ("HD", N), ("RD", N), ("CAP", N), ("KQ", N), ("LP", N)],
        body: kernels::kMtpAttnPrep,
        launch: "grid ((NH+NKV)*64, R, 1) tg (64,1,1)",
    },
    MtpSpec {
        source: "kMtpSdpa",
        name: "mtp_sdpa",
        inputs: &[("q", F16), ("kc", F16), ("vc", F16), ("qg", F16), ("n0", I32), ("sc", Dtype::F32), ("pt", I32)],
        outputs: &[("og", F16)],
        header: &[kernels::kMtpHeader, kernels::kEngineHeader],
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("CAP", N), ("KQ", N), ("LP", N)],
        body: kernels::kMtpSdpa,
        launch: "grid (NH*1024, R, 1) tg (1024,1,1)",
    },
    MtpSpec {
        source: "kMtpRouter",
        name: "mtp_router",
        inputs: &[("logits", F16)],
        outputs: &[("idx", I32), ("w", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("E", N), ("K", N)],
        body: kernels::kMtpRouter,
        launch: "grid (E R,1,1) tg (E,1,1)",
    },
    MtpSpec {
        source: "kMtpCombine",
        name: "mtp_combine",
        inputs: &[("y", F16), ("w", F16), ("sh", F16), ("sg", F16), ("inj", F16), ("h0", F16)],
        outputs: &[("hx", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("H", N), ("NS", N), ("KE", N)],
        body: kernels::kMtpCombine,
        launch: "grid (H, R, 1)",
    },
    MtpSpec {
        source: "kMtpScatter",
        name: "mtp_scatter",
        inputs: &[("y", F16), ("idx", I32)],
        outputs: &[("logits", F16)],
        header: &[kernels::kMtpHeader],
        tparams: &[("MPR", N), ("VP", N)],
        body: kernels::kMtpScatter,
        launch: "grid (M,1,1)",
    },
    MtpSpec {
        source: "kMtpArgmax",
        name: "mtp_argmax",
        inputs: &[("logits", F16), ("vmap", I32)],
        outputs: &[("out", I32)],
        header: &[kernels::kMtpHeader],
        tparams: &[("V", N), ("VP", N)],
        body: kernels::kMtpArgmax,
        launch: "grid (1024, R, 1) tg (1024,1,1)",
    },
    // ------------------------------------------------------------------ base verify pass (the verify forms in kernels/dense.metal, deltanet.metal and draft_mtp.metal)
    MtpSpec {
        source: "kVDeltaStep",
        name: "v_deltanet_steps",
        inputs: &[
            ("qkvz", F16),
            ("ba", F16),
            ("cst", F16),
            ("cw", F16),
            ("alog", F16),
            ("dtb", F16),
            ("nw", F16),
            ("st", Dtype::F32),
            ("prm", Dtype::F32),
        ],
        outputs: &[("hout", F16), ("nst0", Dtype::F32), ("nsts", Dtype::F32), ("ncst0", F16), ("ncsts", F16)],
        header: &[],
        tparams: &[("NK", N), ("NV", N), ("DK", N), ("DV", N), ("NT", N)],
        body: kernels::kVDeltaStep,
        launch: "grid (NV*1024,1,1) tg (1024,1,1): NT kDeltaStep tokens, state kept in registers",
    },
    // ------------------------------------------------------------------ tree verify pass (the tree forms in kernels/attention.metal, deltanet.metal and hyper.metal)
    MtpSpec {
        source: "kTDeltaStep",
        name: "t_deltanet_steps",
        inputs: &[
            ("qkvz", F16),
            ("ba", F16),
            ("cst", F16),
            ("cw", F16),
            ("alog", F16),
            ("dtb", F16),
            ("nw", F16),
            ("st", Dtype::F32),
            ("prm", Dtype::F32),
            ("tp", I32),
        ],
        outputs: &[("hout", F16), ("tape", Dtype::F32), ("ncsts", F16)],
        header: &[],
        tparams: &[("NK", N), ("NV", N), ("DK", N), ("DV", N), ("NT", N)],
        body: kernels::kTDeltaStep,
        launch: "grid (NV*1024,1,1) tg (1024,1,1): NT tree rows, the tape in threadgroup memory",
    },
    MtpSpec {
        source: "kTDeltaFold",
        name: "t_deltanet_fold",
        inputs: &[("tape", Dtype::F32), ("pr", I32)],
        outputs: &[("st", Dtype::F32)],
        header: &[],
        tparams: &[("NV", N), ("DK", N), ("DV", N)],
        body: kernels::kTDeltaFold,
        launch: "grid (NV*1024,1,1) tg (1024,1,1)",
    },
    MtpSpec {
        source: "kTAttnPrep",
        name: "t_attn_prep",
        inputs: &[
            ("qg", F16),
            ("kv", F16),
            ("qk", F16),
            ("qn", F16),
            ("kn", F16),
            ("prm", I32),
            ("rb", Dtype::F32),
            ("pt", I32),
        ],
        outputs: &[("q", F16), ("kc", F16), ("vc", F16), ("ik", F16)],
        header: &[kernels::kEngineHeader],
        tparams: &[("NH", N), ("NKV", N), ("HD", N), ("RD", N), ("CAP", N), ("ID", N), ("IH", N), ("KQ", N), ("LP", N)],
        body: kernels::kTAttnPrep,
        launch: "grid ((NH+NKV)*64,1,1) tg (64,1,1)",
    },
    MtpSpec {
        source: "kTIdxGroupKey",
        name: "t_idx_group_key",
        inputs: &[("ik", F16), ("kw", F16), ("prm", I32), ("th", Dtype::F32)],
        outputs: &[("kgt", F16)],
        header: &[kernels::kEngineHeader],
        tparams: &[("ID", N), ("RD", N)],
        body: kernels::kTIdxGroupKey,
        launch: "grid (32,1,1) tg (32,1,1)",
    },
    MtpSpec {
        source: "kTPleConv",
        name: "t_ple_conv",
        inputs: &[("root", F16), ("scr", F16), ("gvn", F16), ("gv", F16), ("cw", F16), ("h0", F16), ("prm", I32)],
        outputs: &[("hx", F16), ("nst", F16)],
        header: &[kernels::kEngineHeader],
        tparams: &[("HC", N)],
        body: kernels::kTPleConv,
        launch: "grid (HC,1,1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kPenTopk",
        name: "pen_topk",
        inputs: &[("approx", F16), ("pen", U32)],
        outputs: &[("cand", I32)],
        header: &[],
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: kernels::kPenTopk,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kPenArgmax",
        name: "pen_argmax",
        inputs: &[("vmap", I32), ("pen", U32)],
        outputs: &[("logits", F16), ("out", I32)],
        header: &[],
        tparams: &[("V", N), ("VP", N)],
        body: kernels::kPenArgmax,
        launch: "grid (1024, R, 1) tg (1024,1,1)",
    },
    MtpSpec {
        source: "kBlockTopkR",
        name: "block_topk_r",
        inputs: &[("approx", F16)],
        outputs: &[("cand", I32)],
        header: &[],
        tparams: &[("V", N), ("BLOCK", N), ("TOPK", N)],
        body: kernels::kBlockTopkR,
        launch: "grid (NB*256, R, 1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kVGemvM",
        name: "v_gemv_m",
        inputs: &[("w", F16), ("x", F16), ("nr", I32)],
        outputs: &[("y", F16)],
        header: &[],
        tparams: &[("K", N), ("N", N), ("BM", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("MR", N)],
        body: kernels::kVGemvM,
        launch: "grid (NTG*32, 1, BM*ceil(R/MR)) tg (32,1,BM), BN = 1 tiles only",
    },
    MtpSpec {
        source: "kMGemvM",
        name: "m_gemv_m",
        inputs: &[("w", F16), ("x", F16), ("nr", I32)],
        outputs: &[("y", F16)],
        header: &[],
        tparams: &[("K", N), ("N", N), ("BM", N), ("SM", N), ("SN", N), ("TM", N), ("TN", N), ("MR", N)],
        body: kernels::kMGemvM,
        launch: "grid (NTG*32, 1, BM*ceil(R/MR)) tg (32,1,BM), BN = 1 tiles only",
    },
    MtpSpec {
        source: "kMtpKvPrep",
        name: "mtp_kv_prep",
        inputs: &[("kv", F16), ("kn", F16), ("p0", I32), ("rb", Dtype::F32), ("pt", I32)],
        outputs: &[("kc", F16), ("vc", F16)],
        header: &[kernels::kEngineHeader],
        tparams: &[("NKV", N), ("HD", N), ("RD", N), ("CAP", N), ("KQ", N), ("LP", N)],
        body: kernels::kMtpKvPrep,
        launch: "grid (NKV*64, R, 1) tg (64,1,1)",
    },
    MtpSpec {
        source: "kVAddTile",
        name: "v_add_tile",
        inputs: &[("e", F16)],
        outputs: &[("hx", F16)],
        header: &[],
        tparams: &[("H", N), ("NS", N)],
        body: kernels::kVAddTile,
        launch: "grid (H, R*NS, 1)",
    },
    // ------------------------------------------------------------------ DFlash2 draft (kernels/draft_dflash2.metal)
    MtpSpec {
        source: "kDfLinear",
        name: "df_linear",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F32), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("K", N), ("N", N)],
        body: kernels::kDfLinear,
        launch: "grid (32, N/4, ceil(R/8)) tg (32,2,1)",
    },
    MtpSpec {
        source: "kDfLinearH",
        name: "df_linear_h",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F16), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("K", N), ("N", N)],
        body: kernels::kDfLinear,
        launch: "grid (32, N/4, ceil(R/8)) tg (32,2,1)",
    },
    MtpSpec {
        source: "kDfLinearW",
        name: "df_linear_w",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F32), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("K", N), ("N", N), ("NT", N)],
        body: kernels::kDfLinearW,
        launch: "grid (32, 2 ceil(N / (16 NT)), 1) tg (32,2,1)",
    },
    MtpSpec {
        source: "kDfLinearWH",
        name: "df_linear_wh",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F16), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("K", N), ("N", N), ("NT", N)],
        body: kernels::kDfLinearW,
        launch: "grid (32, 2 ceil(N / (16 NT)), 1) tg (32,2,1)",
    },
    MtpSpec {
        source: "kDfLinearN",
        name: "df_linear_n",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F32), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader, kernels::kNaxHeader],
        tparams: &[("K", N), ("N", N), ("OT", T)],
        body: kernels::kDfLinearN,
        launch: "grid (128, ceil(N / 64), ceil(R / 16)) tg (128,1,1)",
    },
    MtpSpec {
        source: "kDfLinearNH",
        name: "df_linear_nh",
        inputs: &[("w", U8), ("s", F32), ("b", F32), ("x", F16), ("nr", I32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader, kernels::kNaxHeader],
        tparams: &[("K", N), ("N", N), ("OT", T)],
        body: kernels::kDfLinearN,
        launch: "grid (128, ceil(N / 64), ceil(R / 16)) tg (128,1,1)",
    },
    MtpSpec {
        source: "kDfRms",
        name: "df_rms",
        inputs: &[("x", F32), ("w", U16)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("H", N), ("XS", N), ("YS", N)],
        body: kernels::kDfRms,
        launch: "grid (256 R,1,1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kDfConv",
        name: "df_conv",
        inputs: &[("x", F32), ("coef", F32), ("base", U16), ("res", F32)],
        outputs: &[("y", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("H", N), ("SIDE", N), ("RES", B)],
        body: kernels::kDfConv,
        launch: "grid (H, T, 1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kDfQkRope",
        name: "df_qk_rope",
        inputs: &[("qkv", F32), ("qn", U16), ("kn", U16), ("rope", F32)],
        outputs: &[("q", F32), ("kb", F32), ("vb", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("NH", N), ("NKV", N), ("D", N)],
        body: kernels::kDfQkRope,
        launch: "grid (D (NH + 2 NKV), T, 1) tg (D,1,1)",
    },
    MtpSpec {
        source: "kDfCtxKv",
        name: "df_ctx_kv",
        inputs: &[("kv", F32), ("kn", U16), ("rope", F32), ("slot", I32)],
        outputs: &[("kc", F16), ("vc", F16)],
        header: &[kernels::kDfHeader],
        tparams: &[("NKV", N), ("D", N)],
        body: kernels::kDfCtxKv,
        launch: "grid (D 2 NKV, R, 1) tg (D,1,1)",
    },
    MtpSpec {
        source: "kDfCtxAttn",
        name: "df_ctx_attn",
        inputs: &[("q", F32), ("kc", F16), ("vc", F16), ("tags", I32), ("prm", I32), ("nr", I32)],
        outputs: &[("part", F32)],
        header: &[kernels::kDfHeader, kernels::kNaxHeader],
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("WIN", N), ("SEG", N)],
        body: kernels::kDfCtxAttn,
        launch: "grid (128 SEG, NKV, ceil(T / 4)) tg (128,1,1)",
    },
    MtpSpec {
        source: "kDfAttn",
        name: "df_attn",
        inputs: &[("q", F32), ("kb", F32), ("vb", F32), ("part", F32)],
        outputs: &[("o", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("NH", N), ("NKV", N), ("D", N), ("SEG", N)],
        body: kernels::kDfAttn,
        launch: "grid (32 NH, T, 1) tg (32,1,1)",
    },
    MtpSpec {
        source: "kDfSwiglu",
        name: "df_swiglu",
        inputs: &[("gu", F32)],
        outputs: &[("act", F32)],
        header: &[kernels::kDfHeader],
        tparams: &[("I", N)],
        body: kernels::kDfSwiglu,
        launch: "grid (I, T, 1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kDfHalf",
        name: "df_half",
        inputs: &[("x", F32)],
        outputs: &[("y", F16)],
        header: &[kernels::kDfHeader],
        tparams: &[],
        body: kernels::kDfHalf,
        launch: "grid (N,1,1) tg (256,1,1)",
    },
    MtpSpec {
        source: "kDfCapture",
        name: "df_capture",
        inputs: &[("src", F16)],
        outputs: &[("dst", F16)],
        header: &[kernels::kDfHeader],
        tparams: &[("H", N), ("STRIDE", N)],
        body: kernels::kDfCapture,
        launch: "grid (H, R, 1) tg (256,1,1)",
    },
];

/// Spec by body identifier.
pub fn spec(source: &str) -> &'static MtpSpec {
    SPECS.iter().find(|s| s.source == source).unwrap_or_else(|| panic!("no MTP kernel spec {source}"))
}

/// One instantiation of a spec.
#[derive(Clone, Debug)]
pub struct Instance {
    pub spec: &'static MtpSpec,
    pub host_name: String,
    pub function: String,
}

impl MtpSpec {
    /// `targs` in declaration order. All inputs are `device` (the row-count / position inputs are bound at offsets
    /// of one table buffer, which `constant` buffers would not allow on macOS: 256-byte offset alignment).
    pub fn instance(&'static self, targs: &[(&'static str, TArg)]) -> Instance {
        assert_eq!(targs.len(), self.tparams.len(), "{}: template arguments", self.source);
        for ((n, a), (pn, k)) in targs.iter().zip(self.tparams) {
            assert_eq!(n, pn, "{}: template parameter order", self.source);
            let ok = matches!(
                (a, k),
                (TArg::Int(_), TKind::Int) | (TArg::Bool(_), TKind::Bool) | (TArg::Type(_), TKind::Type)
            );
            assert!(ok, "{}: template parameter {n} kind", self.source);
        }
        let k =
            MlxKernel { name: self.name, inputs: self.inputs, outputs: self.outputs, body: self.body, constant: &[] };
        assert!(!k.has_shape_params(), "{}: body uses _shape/_strides", self.source);
        Instance { spec: self, host_name: k.host_name(targs), function: k.function(targs) }
    }
}

/// Library source: prelude, each header part once (first-use order), the functions.
pub fn source(instances: &[Instance]) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for i in instances {
        for p in i.spec.header {
            if !parts.iter().any(|q| std::ptr::eq(*q, *p)) {
                parts.push(p);
            }
        }
    }
    let header: String = parts.iter().map(|p| format!("{p}\n")).collect();
    let funcs: Vec<String> = instances.iter().map(|i| i.function.clone()).collect();
    library_source(&header, &funcs)
}

/// Pipelines of a set of instances, looked up by (body, template arguments).
pub struct Kernels {
    pipes: HashMap<String, Pipeline>,
}

impl Kernels {
    /// Compiles every instance (duplicates ignored) into one library.
    pub fn build(gpu: &Gpu, instances: &[Instance]) -> Result<Kernels> {
        let mut seen = std::collections::HashSet::new();
        let uniq: Vec<Instance> = instances.iter().filter(|i| seen.insert(i.host_name.clone())).cloned().collect();
        let lib = gpu.compile(&source(&uniq))?;
        let mut pipes = HashMap::new();
        for i in &uniq {
            pipes.insert(i.host_name.clone(), gpu.pipeline(&lib, &i.host_name)?);
        }
        Ok(Kernels { pipes })
    }

    /// Compiles the instances not built yet (one more library) and adds them.
    pub fn extend(&mut self, gpu: &Gpu, instances: &[Instance]) -> Result<()> {
        let new: Vec<Instance> = instances.iter().filter(|i| !self.pipes.contains_key(&i.host_name)).cloned().collect();
        if !new.is_empty() {
            let k = Kernels::build(gpu, &new)?;
            self.pipes.extend(k.pipes);
        }
        Ok(())
    }

    /// Pipeline of `source` instantiated with `targs` (must have been built).
    pub fn get(&self, source: &str, targs: &[(&'static str, TArg)]) -> Result<&Pipeline> {
        let s = spec(source);
        let k = MlxKernel { name: s.name, inputs: s.inputs, outputs: s.outputs, body: s.body, constant: &[] };
        let h = k.host_name(targs);
        self.pipes.get(&h).ok_or_else(|| Error(format!("MTP pipeline {h} not built")))
    }

    /// Pipeline by host name ([`Instance::host_name`]).
    pub fn pipeline_by_host(&self, host: &str) -> Result<&Pipeline> {
        self.pipes.get(host).ok_or_else(|| Error(format!("MTP pipeline {host} not built")))
    }

    pub fn len(&self) -> usize {
        self.pipes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.pipes.is_empty()
    }
}

/// Template-argument shorthands.
pub fn i(v: impl TryInto<i64>) -> TArg {
    TArg::Int(v.try_into().ok().expect("template int"))
}
pub fn b(v: bool) -> TArg {
    TArg::Bool(v)
}
pub fn t(d: Dtype) -> TArg {
    TArg::Type(d)
}

/// MLX gemv_axbpy tile choice (non-transposed kernel) for y[N] = W[N, K] x: [BM, BN, SM, SN, TM, TN].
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

/// kMtpGemv template arguments for y[N] = W[N, K] x.
pub fn t_gemv(n: usize, k: usize) -> Vec<(&'static str, TArg)> {
    let c = gemv_cfg(n, k);
    vec![
        ("K", i(k)),
        ("N", i(n)),
        ("BM", i(c[0])),
        ("BN", i(c[1])),
        ("SM", i(c[2])),
        ("SN", i(c[3])),
        ("TM", i(c[4])),
        ("TN", i(c[5])),
    ]
}

/// kMtpRms threadgroup size for an axis (MLX rms_norm dispatch).
pub fn rms_tg(axis: usize) -> usize {
    if axis > 4096 {
        1024
    } else {
        axis.div_ceil(128) * 32
    }
}
