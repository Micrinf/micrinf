//! Every decode kernel spec (crate::specs::SPECS), instantiated with the engine's template values, compiles through
//! the Rust spec + MLX-style wrapper, alone and all in one library; also reports which bodies need the MLX utils.h
//! prelude. The MTP / verify kernels are covered by tests/mtp_kernels.rs, the prefill library by tests/prefill_module.rs.
//! Run:  cargo test --release --test kernel_specs -- --nocapture
mod common;

use std::time::Instant;

use micrinf_engine_metal::{
    mlx_kernel::{Dtype::F16, PRELUDE},
    specs::{self, b, i, spec, t, Instance, SPECS},
};

/// The decode instantiations of the kernels in kernels/*.metal (D4+: no INT8 experts, so the INT8 bank inputs of the
/// fused expert kernels are 1-element dummies in `constant`).
fn used() -> Vec<Instance> {
    let q8a = &["qw", "qsc", "qb"][..];
    let q8b = &["qdw", "qds", "qdb"][..];
    vec![
        spec("kExpA").instance(&[("RP", i(4)), ("HAS_Q8", b(false)), ("XDIV", i(8))], q8a),
        spec("kExpB").instance(&[("RB", i(4)), ("HAS_Q8", b(false))], q8b),
        spec("kVExpA").instance(&[("RP", i(1))], q8a),
        spec("kVExpB").instance(&[("RB", i(1))], q8b),
        spec("kRouterTopK").instance(&[("E", i(256)), ("K", i(8)), ("OutT", t(F16))], &[]),
        spec("kDeltaStep").instance(&[("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))], &["prm"]),
    ]
}

/// The engine's own decode kernels (kernels/*.metal), one instantiation each.
fn others() -> Vec<Instance> {
    vec![
        spec("kQmv").instance(&[("K", i(2048)), ("N", i(12288)), ("BITS", i(8))], &[]),
        spec("kQmvInject").instance(&[("K", i(4096)), ("N", i(2048)), ("NS", i(4))], &[]),
        spec("kQmvHyperUp").instance(&[("K", i(256)), ("H", i(2048)), ("NS", i(4)), ("COMB", b(true))], &[]),
        spec("kQmvHyperDown").instance(&[("K", i(8192)), ("N", i(256)), ("SPLIT", i(8))], &[]),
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
            ],
            &[],
        ),
        spec("kQmvSwiglu").instance(&[("K", i(512)), ("N", i(2048))], &[]),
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
            ],
            &[],
        ),
        spec("kDot").instance(&[("K", i(2048)), ("OUT_SIG", b(true))], &[]),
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
        spec("kSdpa").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("D", i(256)),
                ("CAP", i(8192)),
                ("SPARSE", b(false)),
                ("KQ", i(0)),
                ("LP", i(4)),
            ],
            &[],
        ),
        spec("kSdpa").instance(
            &[
                ("NH", i(16)),
                ("NKV", i(2)),
                ("D", i(256)),
                ("CAP", i(8192)),
                ("SPARSE", b(true)),
                ("KQ", i(64)),
                ("LP", i(8)),
            ],
            &[],
        ),
        spec("kHadamardSin").instance(&[], &[]),
        // merged passes of 3-4 rows (not built at load; tests/trellis_experts.rs)
        spec("kVExpAN").instance(&[("RP", i(1)), ("R", i(4))], &["qw", "qsc", "qb"]),
        spec("kVExpBN").instance(&[("RB", i(1)), ("R", i(4))], &["qdw", "qds", "qdb"]),
        spec("kIdxGroupKey").instance(&[("ID", i(128)), ("RD", i(64)), ("LP", i(4))], &[]),
        spec("kIdxQ").instance(&[("ID", i(128)), ("RD", i(64))], &[]),
        spec("kIdxScore").instance(&[("ID", i(128)), ("IH", i(4)), ("LP", i(6))], &[]),
        spec("kIdxTopk").instance(&[("KG", i(512)), ("LP", i(4))], &[]),
        spec("kEmbed").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("kMoeCombine").instance(&[("H", i(2048)), ("NS", i(4)), ("KE", i(8)), ("SP", b(true))], &[]),
        spec("kSwiglu").instance(&[("I", i(512))], &[]),
        spec("kBlockTopkR").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("kQ8RowsScatter").instance(&[("K", i(2048)), ("M", i(73 * 64))], &[]),
        spec("kArgmax").instance(&[("V", i(148104))], &[]),
        spec("kPenTopk").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("kPenArgmax").instance(&[("V", i(148104)), ("VP", i(148104))], &[]),
        spec("kPleGate").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("kPleConv").instance(&[("HC", i(8192))], &[]),
        spec("kDeq8").instance(&[("FMA", b(false))], &[]),
        spec("kQuant4").instance(&[], &[]),
        spec("kPageMap").instance(&[("P", i(64)), ("SR", i(256))], &[]),
        spec("kIdxScoreRes").instance(&[("ID", i(128)), ("IH", i(4)), ("P", i(16))], &[]),
    ]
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
