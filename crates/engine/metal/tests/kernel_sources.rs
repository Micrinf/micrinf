//! The Metal source handed to the compiler for every kernel, one file per kernel instance (decode, MTP and prefill
//! specs), for `tools/check.sh --kernels-equal`: with `MICRINF_KERNEL_SOURCES=<dir>` the files are written there, so
//! two revisions can be compared (a change that only moves code leaves every file as it was). Needs no GPU and no
//! model. Run:  MICRINF_KERNEL_SOURCES=/tmp/k cargo test --release -p micrinf-engine-metal --test kernel_sources
use std::collections::BTreeMap;

use micrinf_engine_metal::{
    mlx_kernel::{Dtype, TArg},
    mtp, prefill, specs,
};
use prefill::kernels as K;

/// Template values: any will do, the text of a kernel does not depend on them except through its name.
fn targ(kind: specs::TKind) -> TArg {
    match kind {
        specs::TKind::Int => specs::i(64),
        specs::TKind::Bool => specs::b(true),
        specs::TKind::Type => specs::t(Dtype::F16),
    }
}

fn kernel_sources() -> BTreeMap<String, String> {
    let mut all = BTreeMap::new();
    let mut add = |group: &str, host: String, src: String| {
        assert!(!src.is_empty());
        assert!(all.insert(format!("{group}-{host}.metal"), src).is_none(), "{group}: two kernels named {host}");
    };
    for s in specs::SPECS {
        let targs: Vec<_> = s.tparams.iter().map(|&(n, k)| (n, targ(k))).collect();
        let inst = s.instance(&targs, &[]);
        add("decode", inst.host_name.clone(), specs::source(&[inst]));
    }
    for s in mtp::specs::SPECS {
        let targs: Vec<_> = s
            .tparams
            .iter()
            .map(|&(n, k)| {
                (
                    n,
                    match k {
                        mtp::specs::TKind::Int => mtp::specs::i(64),
                        mtp::specs::TKind::Bool => mtp::specs::b(true),
                        mtp::specs::TKind::Type => mtp::specs::t(Dtype::F16),
                    },
                )
            })
            .collect();
        let inst = s.instance(&targs);
        add("mtp", inst.host_name.clone(), mtp::specs::source(&[inst]));
    }
    let pf: Vec<&'static K::PfSpec> = vec![
        &*prefill::int8::PF_GROUPED_INT8,
        &prefill::int8::PF_ROWS_INT8,
        &K::PF_C8_DEQ,
        &K::PF_C8_ROT,
        &K::PF_C8_NAX,
        &K::PF_F16_GEMM,
        &K::PF_GDN_PREP,
        &K::PF_GDN_CHUNK,
        &K::PF_GDN_PRE,
        &K::PF_GDN_SCAN,
        &K::PF_GDN_OUT,
        &K::PF_ATTN_PREP,
        &K::PF_ATTN,
        &K::PF_KV_COPY,
        &K::PF_ATTN_TILE,
        &K::PF_KEY_COPY,
        &K::PF_SCORES,
        &K::PF_LIMITS,
        &K::PF_BLOCK_GROUPS,
        &K::PF_QUERY_ROWS,
        &K::PF_ATTN_GROUPS,
        &K::PF_IDX_Q,
        &K::PF_IDX_GROUP_KEYS,
        &K::PF_HYPER_ACT,
        &K::PF_HYPER_MIX,
        &K::PF_PLE_GATE,
        &K::PF_PLE_CONV,
        &K::PF_ROUTER,
        &K::PF_MOE_TILES,
        &K::PF_MOE_HAD,
        &K::PF_MOE_ACT,
        &K::PF_SWIGLU,
        &K::PF_MOE_COMBINE,
        &K::PF_INJECT_RMS,
        &K::PF_MOE_COMBINE_RMS,
        &K::PF_ROW_COPY,
        &K::PF_MM,
        &K::PF_MM_DOWN,
        &K::PF_MM_MIX,
        &K::PF_THIN_GEMM,
        &K::PF_RMS,
        &K::PF_GEMV,
        &K::PF_GROUPED_NAX2,
        &K::PF_COL_A,
        &K::PF_COL_B,
        &K::PF_LC_SCORE_NAX,
        &K::PF_LC_SELECT_LIST,
        &K::PF_LC_GATHER_ATTN,
    ];
    for s in pf {
        let inst = s.instance(&vec![64; s.tparams.len()]);
        add("prefill", inst.host_name.clone(), K::source(&[inst]));
    }
    all
}

/// Every prefill spec is in the list above (a new `pub static PF_...` must be added to it).
fn count_pf_specs(dir: &std::path::Path) -> usize {
    let mut n = 0;
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            n += count_pf_specs(&p);
        } else if p.extension().is_some_and(|x| x == "rs") {
            n += std::fs::read_to_string(&p).unwrap().matches("pub static PF_").count();
        }
    }
    n
}

#[test]
fn kernel_sources_are_written() {
    let all = kernel_sources();
    let pf = all.keys().filter(|k| k.starts_with("prefill-")).count();
    let specs_in_source = count_pf_specs(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src"));
    assert!(pf >= specs_in_source, "{pf} prefill kernels for {specs_in_source} prefill specs");
    println!(
        "{} kernel sources ({} decode, {} mtp, {pf} prefill)",
        all.len(),
        specs::SPECS.len(),
        mtp::specs::SPECS.len()
    );
    if let Some(dir) = std::env::var_os("MICRINF_KERNEL_SOURCES") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).unwrap();
        for (name, src) in &all {
            std::fs::write(dir.join(name), src).unwrap();
        }
    }
}
