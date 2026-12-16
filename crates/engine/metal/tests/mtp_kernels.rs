//! Every MTP kernel instance the head registers compiles (kernels/mtp_*.metal, kernels/verify.metal,
//! kernels/lmhead.metal kQ8Rows with MPR); no weights needed.
mod common;

use micrinf_engine_metal::{
    mlx_kernel::Dtype,
    mtp::specs::{self, b, i, t, Kernels},
};

#[test]
fn all_head_instances_compile() {
    // every instance the head registers (V = 148104, CAP 4096), without weights
    let Some(gpu) = common::gpu() else { return };
    let mut insts = Vec::new();
    for s in specs::SPECS {
        let targs: Vec<(&'static str, micrinf_engine_metal::mlx_kernel::TArg)> = s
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
