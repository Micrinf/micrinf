//! `kLcPfSelect` (LIST: per-row top-512 groups of the long-context prefill, ascending) against a CPU top-k on random
//! non-negative scores, from short contexts up to 1M tokens (262,144 groups; the old threadgroup bitmask stopped at
//! 32,768), with ties. Needs neither the model nor reference files.
//! Run:  cargo test --release --test longctx_select -- --nocapture
mod common;

use micrinf_engine_metal::{
    gpu::Arg,
    prefill::kernels::{self as pk, PF_LC_SELECT_LIST},
};

const KG: usize = 512;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

/// The selection's order: larger score first, ties lower group index first (lc_key: the f32 bits of the scores,
/// which are >= 0: sums of relu terms).
fn cpu_select(row: &[f32], nv: usize) -> Vec<i32> {
    if nv <= KG {
        return (0..nv as i32).collect();
    }
    let mut ix: Vec<usize> = (0..nv).collect();
    ix.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then(a.cmp(&b)));
    let mut sel: Vec<i32> = ix[..KG].iter().map(|&g| g as i32).collect();
    sel.sort();
    sel
}

#[test]
fn select_list_matches_cpu_up_to_1m() {
    let Some(gpu) = common::gpu() else { return };
    let targs = [KG as i64, 16, 32768, 1];
    let p = pk::build(&gpu, &[PF_LC_SELECT_LIST.instance(&targs)]).unwrap().remove(0);
    let mut r = Rng(0x1234_5678_9abc_def1);
    // (groups, query offset, rows, distinct score levels: few levels = many ties)
    for (ng, rows, levels) in [
        (300usize, 2usize, 0u64),
        (4096, 4, 0),
        (32768, 3, 0),
        (40000, 3, 7),
        (131072, 2, 0),
        (262144, 2, 0),
        (262144, 2, 13),
    ] {
        let off = ng * 4 - rows; // the last row sees all ng groups
        let stride = ng;
        let sc: Vec<f32> = (0..rows * stride)
            .map(|_| {
                let u = r.u();
                if levels > 0 {
                    (u % levels) as f32 * 0.25
                } else {
                    ((u >> 40) as f32 / (1u64 << 24) as f32) * 8.0
                }
            })
            .collect();
        let mut lp = vec![0i32; 16];
        lp[1] = ng as i32;
        lp[9] = off as i32;
        lp[10] = 1;
        lp[12] = stride as i32;
        let scb = gpu.buffer_from(&sc).unwrap();
        let lpb = gpu.buffer_from(&lp).unwrap();
        let words = gpu.buffer(16).unwrap();
        let rsel = gpu.buffer_from(&vec![-7i32; rows * KG]).unwrap();
        gpu.run(|e| {
            e.dispatch(
                &p,
                &[Arg::from(&scb), Arg::from(&lpb), Arg::from(&words), Arg::from(&rsel)],
                [rows * 1024, 1, 1],
                [1024, 1, 1],
            )
        })
        .unwrap();
        let got = rsel.to_vec::<i32>();
        for s in 0..rows {
            let nv = ng.min((off + s + 1) / 4);
            let want = cpu_select(&sc[s * stride..s * stride + nv], nv);
            assert_eq!(&got[s * KG..s * KG + want.len()], &want[..], "ng {ng} row {s} (nv {nv}, levels {levels})");
        }
        println!("ng {ng:>6} ({:>7} tokens), {rows} rows, ties {}: selection matches", ng * 4, levels > 0);
    }
}
