//! `kLcPfSelect` (LIST: per-row top-512 groups of the long-context prefill, ascending) against a CPU top-k on random
//! non-negative scores, from short contexts up to 1M tokens (262,144 groups; the old threadgroup bitmask stopped at
//! 32,768), with ties. Needs neither the model nor reference files.
//! Run:  cargo test --release --test longctx_select -- --nocapture
mod common;

use micrinf_engine_metal::{
    gpu::Arg,
    prefill::kernels::{self as pk, PF_BLOCK_GROUPS, PF_LC_SELECT_LIST, PF_LIMITS},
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

/// The large chunks' form (kPfLimits, kPfBlockGroups): blocks of 4 tokens with the groups of each, its unfinished group
/// included.
#[test]
fn block_groups_match_cpu() {
    let Some(gpu) = common::gpu() else { return };
    let stride = 4 * KG + 8;
    let p = pk::build(&gpu, &[PF_LIMITS.instance(&[KG as i64]), PF_BLOCK_GROUPS.instance(&[stride as i64])]).unwrap();
    let mut r = Rng(0x0dd0_5678_9abc_def1);
    for (off, rows, levels) in
        [(2030usize, 41usize, 0u64), (9000, 30, 0), (20001, 9, 5), (150000, 6, 0), (262140, 5, 3)]
    {
        let (ng, wide) = ((off + rows) / 4, (off + rows).div_ceil(4));
        let sc: Vec<f32> = (0..rows.next_multiple_of(4) * wide)
            .map(|_| if levels > 0 { (r.u() % levels) as f32 * 0.25 } else { (r.u() >> 40) as f32 * 1e-6 })
            .collect();
        let mut lp = vec![0i32; 16];
        (lp[1], lp[8], lp[9], lp[12]) = (ng as i32, rows as i32, off as i32, wide as i32);
        let (scb, lpb) = (gpu.buffer_from(&sc).unwrap(), gpu.buffer_from(&lp).unwrap());
        let blocks = rows.div_ceil(4);
        let [lim, un, cnt] = [rows * 8, blocks * stride * 4, blocks * 4].map(|n| gpu.buffer(n).unwrap());
        gpu.run(|e| {
            e.dispatch(&p[0], &[&scb, &lpb, &lim].map(Arg::from), [rows * 1024, 1, 1], [1024, 1, 1])?;
            e.dispatch(&p[1], &[&scb, &lim, &lpb, &un, &cnt].map(Arg::from), [blocks * 1024, 1, 1], [1024, 1, 1])
        })
        .unwrap();
        let (un, cnt) = (un.to_vec::<u32>(), cnt.to_vec::<i32>());
        for b in 0..blocks {
            let mut want = std::collections::BTreeMap::<u32, u32>::new();
            for (j, s) in (4 * b..(4 * b + 4).min(rows)).enumerate() {
                let nv = (off + s + 1) / 4;
                let mut own = cpu_select(&sc[s * wide..], nv);
                if (off + s + 1) % 4 != 0 {
                    own.push(nv as i32);
                }
                own.iter().for_each(|&g| *want.entry(g as u32).or_default() |= 1 << (28 + j));
            }
            let mut want: Vec<u32> = want.iter().map(|(g, m)| g | m).collect();
            want.resize(want.len().next_multiple_of(8), 0);
            assert_eq!(cnt[b] as usize, want.len(), "block {b} at {off}");
            assert_eq!(un[b * stride..][..want.len()], want, "block {b} at {off}");
        }
    }
}
