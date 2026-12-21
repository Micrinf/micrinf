//! Every kernel instance compiles.
//!
//! Every decode kernel spec (crate::qwen4::specs::SPECS), instantiated with the engine's template values, compiles through
//! the Rust spec + MLX-style wrapper, alone and all in one library; also reports which bodies need the MLX utils.h
//! prelude. The MTP / verify kernels are covered below, the prefill library by kernels/prefill.rs.
//!
//! Every MTP kernel instance the head registers compiles (kernels/draft_mtp.metal, kernels/verify.metal); no weights
//! needed.
use crate::common;
use micrinf_engine_metal::qwen4::specs::{self, b, i, spec, t, Instance, SPECS};
use micrinf_engine_metal::specs::mlx_kernel::Dtype::F16;
use micrinf_engine_metal::specs::mlx_kernel::{Dtype, PRELUDE};

/// The decode instantiations of the kernels in kernels/*.metal.
fn used() -> Vec<Instance> {
    vec![
        spec("experts_up").instance(&[("RP", i(4)), ("XDIV", i(8))], &[]),
        spec("experts_down").instance(&[("RB", i(4))], &[]),
        spec("experts_up_verify").instance(&[("RP", i(1))], &[]),
        spec("experts_down_verify").instance(&[("RB", i(1))], &[]),
        spec("experts_router_topk").instance(&[("E", i(256)), ("K", i(8)), ("OutT", t(F16))], &[]),
        spec("deltanet_step").instance(&[("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))], &["prm"]),
    ]
}

/// The engine's own decode kernels (kernels/*.metal), one instantiation each.
fn others() -> Vec<Instance> {
    vec![
        spec("dense_int8_matvec_rows_nax").instance(
            &[
                ("K", i(2048)),
                ("N", i(12288)),
                ("XM", i(0)),
                ("EPI", i(1)),
                ("MB", i(2)),
                ("SPLIT", i(1)),
                ("ORD", i(1)),
            ],
            &[],
        ),
        spec("dense_int8_matvec_rows_nax").instance(
            &[
                ("K", i(2048)),
                ("N", i(1024)),
                ("XM", i(0)),
                ("EPI", i(0)),
                ("MB", i(4)),
                ("SPLIT", i(1)),
                ("ORD", i(1)),
            ],
            &[],
        ),
        spec("dense_int8_matvec_rows")
            .instance(&[("K", i(4096)), ("N", i(2048)), ("XM", i(1)), ("EPI", i(1)), ("NR", i(2))], &[]),
        spec("dense_int8_matvec_rows")
            .instance(&[("K", i(2048)), ("N", i(640)), ("XM", i(0)), ("EPI", i(0)), ("NR", i(1))], &[]),
        spec("hyper_inject_matvec").instance(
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
        spec("dense_fp16_matvec").instance(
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
        spec("experts_shared_gate_dot").instance(&[("K", i(2048)), ("OUT_SIG", b(true)), ("YS", i(8))], &[]),
        spec("hyper_rms").instance(&[("AXIS", i(2048)), ("XS", i(2048)), ("YS", i(2048)), ("WR", i(4))], &[]),
        spec("attention_prep").instance(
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
        spec("attention_prep").instance(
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
        spec("attention_keys_nax").instance(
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
        spec("attention_keys_nax").instance(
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
        spec("experts_hadamard_sin").instance(&[("RZ", b(true))], &[]),
        // merged passes of 3-4 rows (not built at load; kernels/experts.rs)
        spec("experts_up_grouped_verify").instance(&[("RP", i(1)), ("R", i(8))], &[]),
        spec("experts_down_input_verify").instance(&[], &[]),
        spec("experts_down_grouped_verify").instance(&[("RB", i(1)), ("R", i(8))], &[]),
        // expert tiles of verify passes
        spec("experts_tiles_verify").instance(&[("R", i(16)), ("SMIN", i(5)), ("CAP", i(16))], &[]),
        spec("experts_up_tiles_verify").instance(&[("RP", i(1))], &[]),
        spec("experts_down_tiles_verify").instance(&[("RB", i(1))], &[]),
        spec("attention_indexer_group_key").instance(&[("ID", i(128)), ("RD", i(64)), ("LP", i(4))], &[]),
        spec("attention_indexer_query").instance(&[("ID", i(128)), ("RD", i(64))], &[]),
        spec("attention_indexer_scores_nax").instance(
            &[("ID", i(128)), ("KG", i(512)), ("PS", i(64)), ("SS", i(2048)), ("LP", i(6)), ("TREE", b(true))],
            &[],
        ),
        spec("attention_join_gate").instance(&[("D", i(256)), ("SEG", i(5))], &[]),
        spec("attention_indexer_select").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(false))], &[]),
        spec("attention_indexer_select").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(true))], &[]),
        spec("hyper_embed").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("experts_combine").instance(&[("H", i(2048)), ("NS", i(4)), ("KE", i(8)), ("SP", b(true))], &[]),
        spec("experts_swiglu_fp16").instance(&[("I", i(512))], &[]),
        spec("head_block_topk").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("head_penalty_topk").instance(&[("V", i(148104)), ("BLOCK", i(2048)), ("TOPK", i(64))], &[]),
        spec("head_penalty_argmax").instance(&[("V", i(148104)), ("VP", i(148104))], &[]),
        spec("hyper_ple_gate").instance(&[("H", i(2048)), ("NS", i(4))], &[]),
        spec("hyper_ple_conv").instance(&[("HC", i(8192))], &[]),
        spec("attention_page_map").instance(&[("P", i(64)), ("SR", i(256))], &[]),
        spec("attention_indexer_resident_mask").instance(&[("P", i(16))], &[]),
        // trellis dense tensors (src/c8.rs, kernels/dense.metal)
        spec("dense_trellis_matvec")
            .instance(&ia(&[("K", 2048), ("N", 12288), ("N0", 8192), ("XF", 0), ("RP", 4), ("CK", 8), ("FA", 1)]), &[]),
        spec("dense_trellis_matvec_inject")
            .instance(&ia(&[("K", 4096), ("N", 2048), ("NS", 4), ("RP", 2), ("CK", 8), ("FA", 1)]), &[]),
        spec("hyper_down_rotate").instance(&[], &[]),
        spec("hyper_up_mix").instance(
            &[("K", i(256)), ("H", i(2048)), ("NS", i(4)), ("COMB", b(true)), ("RP", i(1)), ("CK", i(8)), ("FA", i(1))],
            &[],
        ),
        spec("dense_trellis_rotate").instance(&ia(&[("K", 8192), ("NT", 1), ("XF", 2)]), &[]),
        spec("dense_trellis_matvec_rows").instance(
            &ia(&[("K", 2048), ("N", 148104), ("N0", 148104), ("R", 2), ("RP", 4), ("CK", 1), ("FA", 1)]),
            &[],
        ),
        spec("dense_trellis_matvec_rows_inject")
            .instance(&ia(&[("K", 4096), ("N", 2048), ("NS", 4), ("R", 3), ("RP", 2), ("CK", 8), ("FA", 1)]), &[]),
        spec("hyper_mix_rows").instance(&[("H", i(2048)), ("NS", i(4)), ("COMB", b(false))], &[]),
        spec("head_rescore").instance(&ia(&[("K", 2048), ("M", 73 * 64), ("CK", 8), ("FA", 1)]), &[]),
        spec("head_rescore_rows").instance(
            &ia(&[("K", 2048), ("M", 2 * 73 * 64), ("MPR", 73 * 64), ("XS", 2048), ("CK", 8), ("FA", 1)]),
            &[],
        ),
        spec("dense_trellis_matvec_rows_nax")
            .instance(&ia(&[("K", 2048), ("N", 12288), ("N0", 8192), ("CK", 0), ("EPI", 0), ("NS", 4)]), &[]),
    ]
}

/// integer template arguments
fn ia(v: &[(&'static str, i64)]) -> Vec<(&'static str, micrinf_engine_metal::specs::mlx_kernel::TArg)> {
    v.iter().map(|&(n, x)| (n, i(x))).collect()
}

#[test]
fn compile_all_used_kernels() {
    let Some(gpu) = common::gpu() else { return };
    let used = used();
    let all: Vec<Instance> = used.iter().cloned().chain(others()).collect();
    assert_eq!(
        SPECS.iter().filter(|s| !all.iter().any(|i| std::ptr::eq(i.spec, *s))).count(),
        0,
        "every spec instantiated"
    );

    // one library per instance (as MLX does) without the utils.h prelude: only the bodies that need it fail; with the
    // prelude every instance is compiled by the one library below
    let bare = "#include <metal_stdlib>\nusing namespace metal;\n";
    let mut need_prelude = Vec::new();
    for inst in &all {
        let src = specs::source(std::slice::from_ref(inst));
        if gpu.compile(&src.replacen(PRELUDE, bare, 1)).is_err() {
            need_prelude.push(inst.spec.name);
        }
    }
    need_prelude.dedup();
    println!("bodies that need the utils.h prelude: {need_prelude:?}");
    assert_eq!(need_prelude, ["deltanet_step"]);

    // everything in one library: headers deduplicated, no symbol clashes; a failure names the instances that do not
    // compile alone (with the prelude)
    if let Err(e) = specs::build(&gpu, &all) {
        let bad: Vec<_> = all
            .iter()
            .filter_map(|i| {
                gpu.compile(&specs::source(std::slice::from_ref(i))).err().map(|e| format!("{}: {e}", i.host_name))
            })
            .collect();
        panic!("one library of all instances: {e}; alone: {bad:?}");
    }
}

#[test]
fn all_head_instances_compile() {
    use micrinf_engine_metal::qwen4::specs::mtp::{self as specs, b, i, t, Kernels};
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
                    ("D", _) if s.name.starts_with("draft_dflash2_") => i(128),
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
