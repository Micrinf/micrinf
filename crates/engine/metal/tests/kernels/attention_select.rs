//! Selecting the groups of the sparse attention.
//!
//! The decode selection of the sparse attention (attention_indexer_select) against a sort on the CPU: the top 512
//! groups in ascending order and the tail, for smooth scores, many equal scores and scores of groups that may not be
//! taken (-inf), through a page table and along a path of a tree pass. The scores themselves
//! (attention_indexer_scores_nax): against the CPU, a row alone and among others, and the groups of a tree row's own
//! path.
//!
//! `attention_select_per_query_prefill` (LIST: per-row top-512 groups of the long-context prefill, ascending) against a
//! CPU top-k on random non-negative scores, from short contexts up to 1M tokens (262,144 groups; the old threadgroup
//! bitmask stopped at 32,768), with ties. Needs neither the model nor reference files.
use crate::common;
use crate::common::XorShift;
use micrinf_engine_metal::device::gpu::{Arg, Buffer};
use micrinf_engine_metal::qwen4::specs::prefill::{
    self as pk, ATTENTION_BLOCK_GROUPS_PREFILL, ATTENTION_SELECT_LIMITS_PREFILL, ATTENTION_SELECT_PER_QUERY_PREFILL,
};
use micrinf_engine_metal::qwen4::specs::{self, b, i, spec};
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

const KG: usize = 512;

#[test]
fn selection_matches_sort() {
    let Some(gpu) = common::gpu() else { return };
    let insts = [false, true]
        .map(|t| spec("attention_indexer_select").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(t))], &[]));
    let p = specs::build(&gpu, &insts).unwrap();
    let mut x = XorShift(0x9e37_79b9_7f4a_7c15);
    let mut u = move |n: usize| (x.u() >> 8) as usize % n;
    for (ng, kind) in [(513usize, 0), (620, 1), (5000, 0), (5000, 1), (5000, 2), (5000, 3), (16384, 1)] {
        let score: Vec<f32> = (0..ng)
            .map(|_| match kind {
                0 => u(1 << 20) as f32 * 1e-5,
                1 => u(9) as f32,
                2 => 0.0,
                _ if u(4) > 0 => f32::NEG_INFINITY,
                _ => u(40) as f32 * 0.01,
            })
            .collect();
        let t = ng * 4 + 3;
        // pages of 16 rows in reversed order
        let pages = t.div_ceil(16) + 1;
        let pt: Vec<i32> = (0..pages as i32).rev().collect();
        let row = |q: usize| pt[q >> 4] * 16 + (q & 15) as i32;
        // the tree: the last 6 positions are the path's slots pos0 + [0, 2, 3, 5, 8, 9]
        let (pos0, path) = (t - 6, [0, 2, 3, 5, 8, 9]);
        let mut prm = vec![0i32; 64];
        (prm[3], prm[4], prm[8], prm[9]) = (ng as i32, t as i32, pos0 as i32, (pos0 / 4) as i32);
        prm[24..30].copy_from_slice(&path);
        let mut top: Vec<usize> = (0..ng).collect();
        top.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
        top.truncate(KG);
        top.sort();
        let keys: Vec<usize> = top.iter().flat_map(|g| g * 4..g * 4 + 4).chain(ng * 4..t).collect();
        let (sb, pb, tb) =
            (gpu.buffer_from(&score).unwrap(), gpu.buffer_from(&prm).unwrap(), gpu.buffer_from(&pt).unwrap());
        for (k, p) in p.iter().enumerate() {
            let out = gpu.buffer((KG * 4 + 4) * 4).unwrap();
            gpu.run(|e| e.dispatch(p, &[&sb, &pb, &tb, &out].map(Arg::from), [1024, 1, 1], [1024, 1, 1])).unwrap();
            let slot = |q: usize| if k == 1 && q >= pos0 { pos0 + path[q - pos0] as usize } else { q };
            let want: Vec<i32> = keys.iter().map(|&q| row(slot(q))).collect();
            assert_eq!(out.to_vec::<i32>()[..keys.len()], want, "{ng} groups, scores {kind}, tree {k}");
        }
    }
    // a tree row without a selection: every position
    let prm = [0, 0, 0, 100, 403, 0, 0, 0, 403, 100];
    let (pb, tb) = (gpu.buffer_from(&prm).unwrap(), gpu.buffer_from(&(0..64).collect::<Vec<i32>>()).unwrap());
    let out = gpu.buffer((KG * 4 + 4) * 4).unwrap();
    gpu.run(|e| e.dispatch(&p[1], &[&tb, &pb, &tb, &out].map(Arg::from), [1024, 1, 1], [1024, 1, 1])).unwrap();
    assert_eq!(out.to_vec::<i32>()[..403], (0..403).collect::<Vec<i32>>());
}

#[test]
fn scores_do_not_depend_on_the_other_rows() {
    let Some(gpu) = common::gpu() else { return };
    let mut x = XorShift(0x1234_5678_9abc_def1);
    let mut half =
        |n: usize| -> Vec<u16> { (0..n).map(|_| f32_to_f16(((x.u() >> 20) % 2001) as f32 * 1e-3 - 1.0)).collect() };
    // 8 rows over 1000 groups of which the last 3 lie on the rows' paths: row r's own keys at slots 3 r ..
    let (groups, gc, ps) = (1000usize, 997usize, 64usize);
    let (iq, mut kg, kgt) = (half(8 * 512), half(1024 * 128), half(24 * 128));
    let mut prm = vec![0i32; 8 * ps];
    for (r, p) in prm.chunks_mut(ps).enumerate() {
        (p[3], p[9]) = ((groups - r % 3) as i32, gc as i32);
        (0..3).for_each(|j| p[16 + j] = (3 * r + j) as i32);
    }
    // (pages of 16 tokens, 4 groups)
    let pt = gpu.buffer_from(&(0..256).collect::<Vec<i32>>()).unwrap();
    let isq = gpu.buffer_from(&[128f32.sqrt()]).unwrap();
    let [iqb, kgb, kgtb] = [&iq, &kg, &kgt].map(|v| gpu.buffer_from(v).unwrap());
    let prmb = gpu.buffer_from(&prm).unwrap();
    let run = |k: &common::scores::Scores, rows: usize, iq: Arg, kg: &Buffer, prm: Arg| {
        let sc = gpu.buffer(8 * 1024 * 4).unwrap();
        let keys = [kg, &kgtb, &pt].map(Arg::from);
        gpu.run(|e| k.run(e, rows, iq, keys, prm, Arg::from(&isq), Arg::from(&sc))).unwrap();
        sc.to_vec::<f32>()
    };
    let tree = common::scores::Scores::new(&gpu, 1024, ps, 4, true);
    let plain = common::scores::Scores::new(&gpu, 1024, ps, 4, false);
    let all = run(&tree, 8, Arg::from(&iqb), &kgb, Arg::from(&prmb));
    for r in 0..8 {
        // the row alone, as a decode step sees it: its path's keys in their places
        kg[gc * 128..groups * 128].copy_from_slice(&kgt[3 * r * 128..3 * (r + 1) * 128]);
        let own = gpu.buffer_from(&kg).unwrap();
        let one = gpu.buffer_from(&[&iq[r * 512..(r + 1) * 512], &vec![0; 7 * 512][..]].concat()).unwrap();
        let alone = run(&plain, 1, Arg::from(&one), &own, Arg { buf: &prmb, offset: r * ps * 4 });
        let ng = prm[r * ps + 3] as usize;
        for g in 0..ng {
            let want: f64 = (0..4)
                .map(|h| {
                    let d = (0..128)
                        .map(|i| f16_to_f32(iq[(r * 4 + h) * 128 + i]) as f64 * f16_to_f32(kg[g * 128 + i]) as f64);
                    d.sum::<f64>().max(0.0)
                })
                .sum::<f64>()
                / 128f64.sqrt();
            let got = all[r * 1024 + g];
            assert_eq!(got.to_bits(), alone[g].to_bits(), "row {r} group {g}: {got} among others, {} alone", alone[g]);
            assert!((got as f64 - want).abs() < 2e-3 * (1.0 + want), "row {r} group {g}: {got}, CPU {want}");
        }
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
    let p = pk::build(&gpu, &[ATTENTION_SELECT_PER_QUERY_PREFILL.instance(&targs)]).unwrap().remove(0);
    let mut r = XorShift(0x1234_5678_9abc_def1);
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

/// The large chunks' form (attention_select_limits_prefill, attention_block_groups_prefill): blocks of 4 tokens with
/// the groups of each, its unfinished group included.
#[test]
fn block_groups_match_cpu() {
    let Some(gpu) = common::gpu() else { return };
    let stride = 4 * KG + 8;
    let p = pk::build(
        &gpu,
        &[
            ATTENTION_SELECT_LIMITS_PREFILL.instance(&[KG as i64]),
            ATTENTION_BLOCK_GROUPS_PREFILL.instance(&[stride as i64]),
        ],
    )
    .unwrap();
    let mut r = XorShift(0x0dd0_5678_9abc_def1);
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
