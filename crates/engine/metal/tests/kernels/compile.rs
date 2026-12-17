//! Every kernel instance compiles.
//!
//! Every decode kernel spec (crate::specs::SPECS), instantiated with the engine's template values, compiles through
//! the Rust spec + MLX-style wrapper, alone and all in one library; also reports which bodies need the MLX utils.h
//! prelude. The MTP / verify kernels are covered below, the prefill library by kernels/prefill.rs.
//!
//! Every MTP kernel instance the head registers compiles (kernels/draft_mtp.metal, kernels/verify.metal); no weights
//! needed.
use crate::common;
use micrinf_engine_metal::specs::mlx_kernel::Dtype::F16;
use micrinf_engine_metal::specs::mlx_kernel::{Dtype, PRELUDE};
use micrinf_engine_metal::specs::{self, b, i, spec, t, Instance, SPECS};
use std::time::Instant;

/// The decode instantiations of the kernels in kernels/*.metal.
fn used() -> Vec<Instance> {
    vec![
        spec("kExpA").instance(&[("RP", i(4)), ("XDIV", i(8))], &[]),
        spec("kExpB").instance(&[("RB", i(4))], &[]),
        spec("kVExpA").instance(&[("RP", i(1))], &[]),
        spec("kVExpB").instance(&[("RB", i(1))], &[]),
        spec("kRouterTopK").instance(&[("E", i(256)), ("K", i(8)), ("OutT", t(F16))], &[]),
        spec("kDeltaStep").instance(&[("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))], &["prm"]),
    ]
}

/// The engine's own decode kernels (kernels/*.metal), one instantiation each.
fn others() -> Vec<Instance> {
    vec![
        spec("kA1Q8").instance(
            &[
                ("K", i(2048)),
                ("N", i(12288)),
                ("XM", i(0)),
                ("EPI", i(1)),
                ("MB", i(2)),
                ("SPLIT", i(1)),
                ("ORD", i(1)),
                ("W16", b(false)),
            ],
            &[],
        ),
        spec("kA1Q8").instance(
            &[
                ("K", i(2048)),
                ("N", i(1024)),
                ("XM", i(0)),
                ("EPI", i(0)),
                ("MB", i(4)),
                ("SPLIT", i(1)),
                ("ORD", i(1)),
                ("W16", b(true)),
            ],
            &[],
        ),
        spec("kA1Q8A").instance(
            &[("K", i(4096)), ("N", i(2048)), ("XM", i(1)), ("EPI", i(1)), ("NR", i(2)), ("W16", b(false))],
            &[],
        ),
        spec("kA1Q8A").instance(
            &[("K", i(2048)), ("N", i(640)), ("XM", i(0)), ("EPI", i(0)), ("NR", i(1)), ("W16", b(true))],
            &[],
        ),
        spec("kGemvHn").instance(
            &[
                ("K", i(8192)),
                ("N", i(4)),
                ("BM", i(1)),
                ("BN", i(8)),
                ("SM", i(1)),
                ("SN", i(32)),
                ("TM", i(4)),
                ("TN", i(4)),
                ("RZ", b(true)),
            ],
            &[],
        ),
        spec("kGemvF16").instance(
            &[
                ("K", i(2048)),
                ("N", i(256)),
                ("BM", i(4)),
                ("BN", i(1)),
                ("SM", i(1)),
                ("SN", i(32)),
                ("TM", i(4)),
                ("TN", i(4)),
                ("GATE", b(false)),
                ("RZ", b(true)),
            ],
            &[],
        ),
        spec("kDot").instance(&[("K", i(2048)), ("OUT_SIG", b(true)), ("YS", i(8))], &[]),
        spec("kRms").instance(&[("AXIS", i(2048)), ("XS", i(2048)), ("YS", i(2048)), ("WR", i(4))], &[]),
        spec("kAttnPrep").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("HD", i(256)),
                ("RD", i(64)),
                ("CAP", i(8192)),
                ("ID", i(128)),
                ("IH", i(4)),
                ("KQ", i(0)),
                ("LP", i(4)),
                ("WR", b(false)),
            ],
            &[],
        ),
        spec("kAttnPrep").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("HD", i(256)),
                ("RD", i(64)),
                ("CAP", i(8192)),
                ("ID", i(128)),
                ("IH", i(4)),
                ("KQ", i(32)),
                ("LP", i(0)),
                ("WR", b(true)),
            ],
            &[],
        ),
        spec("kAttnKeys").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("D", i(256)),
                ("CAP", i(8192)),
                ("SPARSE", b(false)),
                ("KQ", i(0)),
                ("LP", i(4)),
                ("SEG", i(5)),
            ],
            &[],
        ),
        spec("kAttnKeys").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("D", i(256)),
                ("CAP", i(8192)),
                ("SPARSE", b(true)),
                ("KQ", i(64)),
                ("LP", i(8)),
                ("SEG", i(5)),
            ],
            &[],
        ),
        spec("kHadamardSin").instance(&[("RZ", b(true))], &[]),
        // merged passes of 3-4 rows (not built at load; kernels/experts.rs)
        spec("kVExpAG").instance(&[("RP", i(1)), ("R", i(8))], &[]),
        spec("kVHad").instance(&[], &[]),
        spec("kVExpBG").instance(&[("RB", i(1)), ("R", i(8))], &[]),
        // expert tiles of verify passes
        spec("kXGroup").instance(&[("R", i(16)), ("SMIN", i(5)), ("CAP", i(16))], &[]),
        spec("kXColA").instance(&[("RP", i(1))], &[]),
        spec("kXColB").instance(&[("RB", i(1))], &[]),
        spec("kIdxGroupKey").instance(&[("ID", i(128)), ("RD", i(64)), ("LP", i(4))], &[]),
        spec("kIdxQ").instance(&[("ID", i(128)), ("RD", i(64))], &[]),
        spec("kIdxScores").instance(
            &[("ID", i(128)), ("KG", i(512)), ("PS", i(64)), ("SS", i(2048)), ("LP", i(6)), ("TREE", b(true))],
            &[],
        ),
        spec("kAttnJoin").instance(&[("D", i(256)), ("SEG", i(5))], &[]),
        spec("kIdxSel").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(false))], &[]),
        spec("kIdxSel").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(true))], &[]),
        spec("kEmbed").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("kMoeCombine").instance(&[("H", i(2048)), ("NS", i(4)), ("KE", i(8)), ("SP", b(true))], &[]),
        spec("kSwiglu").instance(&[("I", i(512))], &[]),
        spec("kBlockTopkR").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("kPenTopk").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("kPenArgmax").instance(&[("V", i(148104)), ("VP", i(148104))], &[]),
        spec("kPleGate").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("kPleConv").instance(&[("HC", i(8192))], &[]),
        spec("kPageMap").instance(&[("P", i(64)), ("SR", i(256))], &[]),
        spec("kIdxMask").instance(&[("P", i(16))], &[]),
        // trellis dense tensors (src/c8.rs, kernels/dense.metal)
        spec("kC8Mv")
            .instance(&ia(&[("K", 2048), ("N", 12288), ("N0", 8192), ("XF", 0), ("RP", 4), ("CK", 8), ("FA", 1)]), &[]),
        spec("kC8MvInject").instance(&ia(&[("K", 4096), ("N", 2048), ("NS", 4), ("RP", 2), ("CK", 8), ("FA", 1)]), &[]),
        spec("kC8HyperX").instance(&[], &[]),
        spec("kC8HyperUp").instance(
            &[("K", i(256)), ("H", i(2048)), ("NS", i(4)), ("COMB", b(true)), ("RP", i(1)), ("CK", i(8)), ("FA", i(1))],
            &[],
        ),
        spec("kC8Rot").instance(&ia(&[("K", 8192), ("NT", 1), ("XF", 2)]), &[]),
        spec("kC8MvN").instance(
            &ia(&[("K", 2048), ("N", 148104), ("N0", 148104), ("R", 2), ("RP", 4), ("CK", 1), ("FA", 1)]),
            &[],
        ),
        spec("kC8MvNInject")
            .instance(&ia(&[("K", 4096), ("N", 2048), ("NS", 4), ("R", 3), ("RP", 2), ("CK", 8), ("FA", 1)]), &[]),
        spec("kC8HyperMix").instance(&[("H", i(2048)), ("NS", i(4)), ("COMB", b(false))], &[]),
        spec("kC8Rows").instance(&ia(&[("K", 2048), ("M", 73 * 64), ("CK", 8), ("FA", 1)]), &[]),
        spec("kC8RowsM").instance(
            &ia(&[("K", 2048), ("M", 2 * 73 * 64), ("MPR", 73 * 64), ("XS", 2048), ("CK", 8), ("FA", 1)]),
            &[],
        ),
        spec("kC8Can").instance(&ia(&[("K", 2048), ("N", 12288), ("N0", 8192), ("CK", 0), ("EPI", 0), ("NS", 4)]), &[]),
    ]
}

/// integer template arguments
fn ia(v: &[(&'static str, i64)]) -> Vec<(&'static str, micrinf_engine_metal::specs::mlx_kernel::TArg)> {
    v.iter().map(|&(n, x)| (n, i(x))).collect()
}

#[test]
fn compile_all_used_kernels() {
    let Some(gpu) = common::gpu() else { return };
    println!("device {}", gpu.name());
    let used = used();
    let all: Vec<Instance> = used.iter().cloned().chain(others()).collect();
    assert_eq!(
        SPECS.iter().filter(|s| !all.iter().any(|i| std::ptr::eq(i.spec, *s))).count(),
        0,
        "every spec instantiated"
    );

    // one library per instance (as MLX does), with and without the utils.h prelude
    let bare = "#include <metal_stdlib>\nusing namespace metal;\n";
    let mut need_prelude = Vec::new();
    for inst in &all {
        let src = specs::source(std::slice::from_ref(inst));
        let t0 = Instant::now();
        let lib = gpu.compile(&src).unwrap_or_else(|e| panic!("{} ({}): {e}", inst.spec.source, inst.host_name));
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let p = gpu.pipeline(&lib, &inst.host_name).unwrap();
        use objc2_metal::MTLComputePipelineState;
        println!(
            "  {:12} {:58} {:7.1} ms  maxTG {:4}  tgmem {:6} B",
            inst.spec.source,
            inst.host_name,
            ms,
            p.pso.maxTotalThreadsPerThreadgroup(),
            p.pso.staticThreadgroupMemoryLength()
        );
        if gpu.compile(&src.replacen(PRELUDE, bare, 1)).is_err() {
            need_prelude.push(inst.spec.source);
        }
    }
    need_prelude.dedup();
    println!("bodies that need the utils.h prelude: {need_prelude:?}");
    assert_eq!(need_prelude, ["kDeltaStep"]);

    // everything in one library: headers deduplicated, no symbol clashes
    let t0 = Instant::now();
    let p = specs::build(&gpu, &all).unwrap();
    println!("one library with all {} instances: {:.0} ms", p.len(), t0.elapsed().as_secs_f64() * 1e3);
}

#[test]
fn all_head_instances_compile() {
    use micrinf_engine_metal::specs::mtp::{self as specs, b, i, t, Kernels};
    // every instance the head registers (V = 148104, CAP 4096), without weights
    let Some(gpu) = common::gpu() else { return };
    let mut insts = Vec::new();
    for s in specs::SPECS {
        let targs: Vec<(&'static str, micrinf_engine_metal::specs::mlx_kernel::TArg)> = s
            .tparams
            .iter()
            .map(|(n, kd)| {
                let v = match (*n, kd) {
                    (_, specs::TKind::Bool) => b(true),
                    (_, specs::TKind::Type) => t(Dtype::F16),
                    ("K", _) => i(2048),
                    ("N", _) => i(2048),
                    ("BITS", _) => i(8),
                    ("MR", _) => i(8),
                    ("KE", _) => i(8),
                    ("H", _) => i(2048),
                    ("NS", _) => i(4),
                    ("E", _) => i(256),
                    ("V" | "VP", _) => i(148104),
                    ("BLOCK", _) => i(2048),
                    ("TOPK", _) => i(64),
                    ("MPR", _) => i(4672),
                    ("M", _) => i(4672),
                    ("CAP", _) => i(4096),
                    ("NH", _) => i(16),
                    ("NKV", _) => i(2),
                    // (the DFlash2 draft has heads of 128)
                    ("D", _) if s.source.starts_with("kDf") => i(128),
                    ("HD" | "D", _) => i(256),
                    ("RD", _) => i(64),
                    ("AXIS" | "XS" | "YS", _) => i(8192),
                    ("WR", _) => i(1),
                    ("BM", _) => i(4),
                    ("BN", _) => i(1),
                    ("SM", _) => i(1),
                    ("SN", _) => i(32),
                    ("TM" | "TN", _) => i(4),
                    ("RP" | "RB", _) => i(4),
                    ("XDIV", _) => i(8),
                    ("NK", _) => i(16),
                    ("NV", _) => i(32),
                    ("DK" | "DV", _) => i(128),
                    ("NT", _) => i(3),
                    ("SPLIT", _) => i(8),
                    ("NP", _) => i(24),
                    ("KQ", _) => i(32),
                    // merged-pass multi-row kernels: output rows per simdgroup
                    ("RS", _) => i(4),
                    // A1 kernels: row blocks per threadgroup, rows of the ALU twins
                    ("MB" | "NR", _) => i(2),
                    // tree-row indexer kernels, draft attention window
                    ("ID", _) => i(128),
                    ("KG", _) => i(64),
                    ("LP", _) => i(4),
                    ("WIN", _) => i(2048),
                    ("SEG", _) => i(16),
                    _ => i(0),
                };
                (*n, v)
            })
            .collect();
        insts.push(s.instance(&targs));
    }
    let k = Kernels::build(&gpu, &insts).unwrap();
    println!("{} MTP spec instances compile", k.len());
}
