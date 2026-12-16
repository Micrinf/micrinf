//! The decode selection of the sparse attention (kIdxSel) against a sort on the CPU: the top 512 groups in ascending
//! order and the tail, for smooth scores, many equal scores and scores of groups that may not be taken (-inf), through
//! a page table and along a path of a tree pass. The scores themselves (kIdxScores): against the CPU, a row alone and among
//! others, and the groups of a tree row's own path.
mod common;
#[path = "common/scores.rs"]
mod scores;

use micrinf_engine_metal::{
    gpu::{Arg, Buffer},
    npy::{f16_to_f32, f32_to_f16},
    specs::{self, b, i, spec},
};

const KG: usize = 512;

#[test]
fn selection_matches_sort() {
    let Some(gpu) = common::gpu() else { return };
    let insts = [false, true].map(|t| spec("kIdxSel").instance(&[("KG", i(512)), ("LP", i(4)), ("TREE", b(t))], &[]));
    let p = specs::build(&gpu, &insts).unwrap();
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut u = move |n: usize| {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 8) as usize % n
    };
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
    let mut s = 0x1234_5678_9abc_def1u64;
    let mut half = |n: usize| -> Vec<u16> {
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                f32_to_f16(((s >> 20) % 2001) as f32 * 1e-3 - 1.0)
            })
            .collect()
    };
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
    let run = |k: &scores::Scores, rows: usize, iq: Arg, kg: &Buffer, prm: Arg| {
        let sc = gpu.buffer(8 * 1024 * 4).unwrap();
        let keys = [kg, &kgtb, &pt].map(Arg::from);
        gpu.run(|e| k.run(e, rows, iq, keys, prm, Arg::from(&isq), Arg::from(&sc))).unwrap();
        sc.to_vec::<f32>()
    };
    let tree = scores::Scores::new(&gpu, 1024, ps, 4, true);
    let plain = scores::Scores::new(&gpu, 1024, ps, 4, false);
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
