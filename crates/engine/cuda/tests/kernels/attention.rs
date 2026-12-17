// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! RoPE and KV write, the attention kernels (dense, sparse, int8 KV) and the indexer (group keys, scores, top-k, the key
//! ring) against a CPU reference.
use super::*;

// ------------------------------------------------------------------------------------------------- attention
fn rope(x: &mut [f32], pos: usize, theta: f32) {
    for d in 0..32 {
        let inv = 1.0 / (theta as f64).powf(2.0 * d as f64 / 64.0);
        let a = pos as f64 * inv;
        let (s, cs) = a.sin_cos();
        let (x1, x2) = (x[d] as f64, x[d + 32] as f64);
        x[d] = (x1 * cs - x2 * s) as f32;
        x[d + 32] = (x2 * cs + x1 * s) as f32;
    }
}

fn attention_case(c: &Cuda, q8: bool, t: usize, sparse: bool) {
    let mut r = Rng(8 + t as u64);
    let cap = 8192usize;
    let theta = 1e7f32;
    let row = if q8 { 256 + 16 } else { 512 };
    let kc = DevBuf::zeroed(2 * cap * row).unwrap();
    let vc = DevBuf::zeroed(2 * cap * row).unwrap();
    let ik = DevBuf::zeroed(cap * 256).unwrap();
    let qn = hv(&r.vec(256, 0.3));
    let kn = hv(&r.vec(256, 0.3));
    let (qnd, knd) = (dev16(&qn), dev16(&kn));
    let prm = DevBuf::zeroed(32).unwrap();
    let (qd, kvd, qkd) = (DevBuf::zeroed(16384).unwrap(), DevBuf::zeroed(2048).unwrap(), DevBuf::zeroed(1280).unwrap());
    let q = DevBuf::zeroed(16 * 256 * 2).unwrap();
    let mut keys = vec![vec![0f32; 512]; t];
    let mut vals = vec![vec![0f32; 512]; t];
    let mut last_qg = vec![];
    for pos in 0..t {
        let qg = hv(&r.vec(8192, 1.0));
        let kv = hv(&r.vec(1024, 1.0));
        let qk = hv(&r.vec(640, 1.0));
        qd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qg))).unwrap();
        kvd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&kv))).unwrap();
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, 0, 0, 0, 0, 0, 0, 0])).unwrap();
        let p = AttnPrepP {
            qg: qd.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qnd.ptr,
            kn: knd.ptr,
            prm: prm.ptr,
            q: q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(c, if q8 { "attn_prep_q8" } else { "attn_prep_f16" }, [18, 1, 1], [64, 1, 1], 0, &p);
        for j in 0..2 {
            let mut k = rmsw(&kv[j * 256..(j + 1) * 256], &kn);
            rope(&mut k, pos, theta);
            keys[pos][j * 256..(j + 1) * 256].copy_from_slice(&k);
            vals[pos][j * 256..(j + 1) * 256].copy_from_slice(&kv[512 + j * 256..512 + (j + 1) * 256]);
        }
        last_qg = qg;
    }
    let pos = t - 1;
    // query check
    let qgot = get16(&q, 4096);
    let mut qref = vec![0f32; 4096];
    for hh in 0..16 {
        let mut x = rmsw(&last_qg[hh * 512..hh * 512 + 256], &qn);
        rope(&mut x, pos, theta);
        qref[hh * 256..(hh + 1) * 256].copy_from_slice(&x);
    }
    check(&format!("attn_prep q (t {t})"), &qgot, &qref, 5e-3);
    // selection: dense = all, sparse = a pseudo-random subset of positions
    let sel: Vec<usize> = if sparse { (0..t).filter(|i| i % 3 != 1).collect() } else { (0..t).collect() };
    let toks = DevBuf::from_slice(&sel.iter().map(|&x| x as i32).collect::<Vec<_>>()).unwrap();
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, sel.len() as i32, 0, 0, 0, 0, 0, 0])).unwrap();
    let part = DevBuf::zeroed(16 * SDPA_SPLITS * 258 * 4).unwrap();
    let og = DevBuf::zeroed(8192).unwrap();
    let p = SdpaP {
        q: q.ptr,
        kc: kc.ptr,
        vc: vc.ptr,
        toks: toks.ptr,
        prm: prm.ptr,
        part: part.ptr,
        scale: 1.0 / 16.0,
        cap: cap as i32,
        tab: 0,
    };
    let name = match (q8, sparse) {
        (false, false) => "sdpa_part_f16",
        (false, true) => "sdpa_part_f16_sparse",
        (true, false) => "sdpa_part_q8",
        (true, true) => "sdpa_part_q8_sparse",
    };
    run(c, name, [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &p);
    run(c, "sdpa_combine", [16, 1, 1], [256, 1, 1], 0, &SdpaCombP { part: part.ptr, qg: qd.ptr, og: og.ptr });
    let mut oref = vec![0f32; 4096];
    for hh in 0..16 {
        let j = hh / 8;
        let qv = &qref[hh * 256..(hh + 1) * 256];
        let sc: Vec<f64> = sel
            .iter()
            .map(|&i| {
                qv.iter().zip(&keys[i][j * 256..(j + 1) * 256]).map(|(a, b)| (*a * *b) as f64).sum::<f64>() / 16.0
            })
            .collect();
        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..256 {
            let o: f64 = sel.iter().zip(&e).map(|(&i, w)| w * vals[i][j * 256 + d] as f64).sum::<f64>() / z;
            oref[hh * 256 + d] = o as f32 * sig(last_qg[hh * 512 + 256 + d]);
        }
    }
    let tol = if q8 { 3e-2 } else { 5e-3 };
    check(&format!("{name} (t {t})"), &get16(&og, 4096), &oref, tol);
}

#[test]
fn attention_prep_sdpa() {
    let Some(c) = cuda() else { return };
    for q8 in [false, true] {
        for t in [1, 7, 300] {
            attention_case(&c, q8, t, false);
        }
        attention_case(&c, q8, 300, true);
    }
}

// ------------------------------------------------------------------------------------------------- QSA indexer
#[test]
fn indexer_kernels() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(12);
    let theta = 1e7f32;
    // query: 4 heads of 128 from qk, rms(q_layernorm) + rope at pos
    let qk = hv(&r.vec(640, 1.0));
    let qw = hv(&r.vec(128, 0.3));
    let pos = 5000usize;
    let (qkd, qwd, iq) = (dev16(&qk), dev16(&qw), DevBuf::zeroed(1024).unwrap());
    let prm = DevBuf::from_slice(&[pos as i32, 0, 0, 0, 0, 0, 0, 0]).unwrap();
    run(
        &c,
        "idx_q",
        [4, 1, 1],
        [32, 1, 1],
        0,
        &IdxQP { qk: qkd.ptr, w: qwd.ptr, prm: prm.ptr, iq: iq.ptr, rb: theta.log2(), eps: 1e-6 },
    );
    let mut want = vec![0f32; 512];
    for hh in 0..4 {
        let mut x = rmsw(&qk[hh * 128..(hh + 1) * 128], &qw);
        rope(&mut x, pos, theta);
        want[hh * 128..(hh + 1) * 128].copy_from_slice(&x);
    }
    check("idx_q", &get16(&iq, 512), &want, 5e-3);
    // group key of group g: mean of 4 keys, rms(k_layernorm), rope at 4 g
    let ng = 3000usize;
    let ikv = hv(&r.vec(4 * ng * 128, 1.0));
    let kw = hv(&r.vec(128, 0.3));
    let (ikd, kwd, kg) = (dev16(&ikv), dev16(&kw), DevBuf::zeroed(ng * 256).unwrap());
    let g = 1234usize;
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[0i32, 0, g as i32, 0, 0, 0, 0, 0])).unwrap();
    run(
        &c,
        "idx_group_key",
        [1, 1, 1],
        [32, 1, 1],
        0,
        &IdxGroupP { ik: ikd.ptr, w: kwd.ptr, prm: prm.ptr, kg: kg.ptr, theta, eps: 1e-6, tab: 0 },
    );
    let mean: Vec<f32> = (0..128).map(|d| (0..4).map(|rr| ikv[(g * 4 + rr) * 128 + d]).sum::<f32>() / 4.0).collect();
    let mut kref = rmsw(&mean, &kw);
    rope(&mut kref, 4 * g, theta);
    let kgot = get16(&kg, ng * 128);
    check("idx_group_key", &kgot[g * 128..(g + 1) * 128], &kref, 5e-3);
    // scores of ng groups (random keys) and the top 512
    let kgs = hv(&r.vec(ng * 128, 1.0));
    let kgd = dev16(&kgs);
    let t_ = ng * 4 + 3;
    prm.write(0, micrinf_engine_cuda::util::as_bytes(&[0i32, 0, 0, ng as i32, t_ as i32, 0, 0, 0])).unwrap();
    let sc = DevBuf::zeroed(ng * 4).unwrap();
    run(
        &c,
        "idx_score",
        [ng.div_ceil(8) as u32, 1, 1],
        [256, 1, 1],
        0,
        &IdxScoreP { iq: iq.ptr, kg: kgd.ptr, prm: prm.ptr, sc: sc.ptr, isq: (128f32).sqrt(), tab: 0 },
    );
    let iqv = get16(&iq, 512);
    let sref: Vec<f32> = (0..ng)
        .map(|gg| {
            (0..4).map(|hh| (0..128).map(|d| iqv[hh * 128 + d] * kgs[gg * 128 + d]).sum::<f32>().max(0.0)).sum::<f32>()
                / (128f32).sqrt()
        })
        .collect();
    let sgot = getf(&sc, ng);
    check("idx_score", &sgot, &sref, 1e-4);
    let toks = DevBuf::zeroed((512 * 4 + 4) * 4).unwrap();
    run(&c, "idx_topk", [1, 1, 1], [1024, 1, 1], 0, &IdxTopkP { sc: sc.ptr, prm: prm.ptr, toks: toks.ptr });
    let mut ord: Vec<usize> = (0..ng).collect();
    ord.sort_by(|&a, &b| sgot[b].total_cmp(&sgot[a]).then(a.cmp(&b)));
    let tk: Vec<i32> = toks.to_vec().unwrap();
    for i in 0..512 {
        for rr in 0..4 {
            assert_eq!(tk[i * 4 + rr] as usize, ord[i] * 4 + rr, "idx_topk rank {i}");
        }
    }
    for i in 0..3 {
        assert_eq!(tk[2048 + i] as usize, ng * 4 + i, "idx_topk tail");
    }
    eprintln!("idx_topk: top 512 groups and tail match");
}

// ------------------------------------------------------------------------------------------------- indexer key ring
/// The raw indexer keys live in a ring of `kv::IK_RING` rows (row = position mod IK_RING): the decode writer
/// (attn_prep) and the prefill writer (pf_attn_prep, a chunk across the wrap) put each key at its ring row and nowhere
/// else (guard rows after the ring stay untouched), and the group key readers (idx_group_key, pf_group_key) pool the
/// right 4 keys after the wrap: the same group keys as a capacity-sized buffer (the reference, from every position).
#[test]
fn indexer_key_ring() {
    use micrinf_engine_cuda::kv::IK_RING;
    let Some(c) = cuda() else { return };
    let mut r = Rng(77);
    let theta = 1e7f32;
    let guard = 64usize; // rows after the ring that no kernel may touch
    let ring = DevBuf::from_slice(&vec![0x7bffu16; (IK_RING + guard) * 128]).unwrap();
    let cap = 4 * IK_RING; // K / V rows (not checked here)
    let kc = DevBuf::zeroed(2 * cap * 272).unwrap();
    let vc = DevBuf::zeroed(2 * cap * 272).unwrap();
    let qn = dev16(&hv(&r.vec(256, 0.3)));
    let kn = dev16(&hv(&r.vec(256, 0.3)));
    let kw = hv(&r.vec(128, 0.3));
    let kwd = dev16(&kw);
    let kg = DevBuf::zeroed(cap / 4 * 256).unwrap();
    let prm = DevBuf::zeroed(32).unwrap();
    // every position's raw indexer key (the reference keeps all of them)
    let mut keys: Vec<Vec<f32>> = Vec::new();
    let group_ref = |keys: &[Vec<f32>], g: usize| -> Vec<f32> {
        let mean: Vec<f32> = (0..128).map(|d| (0..4).map(|rr| keys[g * 4 + rr][d]).sum::<f32>() / 4.0).collect();
        let mut k = rmsw(&mean, &kw);
        rope(&mut k, 4 * g, theta);
        k
    };
    let check_group = |what: &str, keys: &[Vec<f32>], g: usize| {
        let got = get16(&kg, cap / 4 * 128);
        check(&format!("{what} group {g}"), &got[g * 128..(g + 1) * 128], &group_ref(keys, g), 5e-3);
    };
    let ring_row = |pos: usize| -> Vec<f32> {
        let v: Vec<u16> = ring.to_vec().unwrap();
        let row = pos % IK_RING;
        v[row * 128..(row + 1) * 128].iter().map(|&x| f16_to_f32(x)).collect()
    };
    // 1. prefill chunks, every completed group pooled from the ring: 0..4096, 4096..8192, 8192..8200 (a chunk that
    //    starts at the wrap), then chunks that start mid-group and one across the wrap (16390..16396)
    let s_max = 4096usize;
    let qg = DevBuf::zeroed(s_max * 8192 * 2).unwrap();
    let kvd = DevBuf::zeroed(s_max * 1024 * 2).unwrap();
    let qkd = DevBuf::zeroed(s_max * 640 * 2).unwrap();
    let qp = DevBuf::zeroed(s_max * 4096 * 2).unwrap();
    let mut p0 = 0usize;
    for s in [4096usize, 4096, 8, 4094, 4096, 6, 4096, 2050] {
        let qk = hv(&r.vec(s * 640, 1.0));
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        for i in 0..s {
            keys.push(qk[i * 640 + 512..i * 640 + 640].to_vec());
        }
        let a = AttnPrepP {
            qg: qg.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: 0,
            q: qp.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ring.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(&c, "pf_attn_prep_q8", [18, s as u32, 1], [64, 1, 1], 0, &PfAttnPrepP { a, p0: p0 as i32, pt: 0 });
        let (g0, g1) = (p0.div_ceil(4), (p0 + s) / 4);
        if g1 > g0 {
            let a = IdxGroupP { ik: ring.ptr, w: kwd.ptr, prm: 0, kg: kg.ptr, theta, eps: 1e-6, tab: 0 };
            run(&c, "pf_group_key", [(g1 - g0) as u32, 1, 1], [32, 1, 1], 0, &PfGroupP { a, g0: g0 as i32, pt: 0 });
            let got = get16(&kg, cap / 4 * 128);
            for g in g0..g1 {
                let e = err(&got[g * 128..(g + 1) * 128], &group_ref(&keys, g));
                assert!(e < 5e-3, "pf_group_key group {g} (chunk at {p0}): error {e}");
            }
        }
        p0 += s;
        // the chunk's last key is at its ring row
        check(&format!("pf_attn_prep ring row of {}", p0 - 1), &ring_row(p0 - 1), &keys[p0 - 1], 1e-3);
    }
    assert!(p0 > IK_RING + 4096, "the prefill wrapped the ring ({p0} positions)");
    // 2. decode steps on: attn_prep writes pos & (IK_RING - 1), idx_group_key pools a group whose 4 rows were all
    //    written after the wrap
    let qg1 = hv(&r.vec(8192, 1.0));
    let kv1 = hv(&r.vec(1024, 1.0));
    qg.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qg1))).unwrap();
    kvd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&kv1))).unwrap();
    for _ in 0..10 {
        let pos = keys.len();
        let qk = hv(&r.vec(640, 1.0));
        qkd.write(0, micrinf_engine_cuda::util::as_bytes(&h(&qk))).unwrap();
        keys.push(qk[512..640].to_vec());
        let g = if (pos + 1).is_multiple_of(4) { (pos / 4) as i32 } else { -1 };
        prm.write(0, micrinf_engine_cuda::util::as_bytes(&[pos as i32, 0, g, 0, 0, 0, 0, 0])).unwrap();
        let a = AttnPrepP {
            qg: qg.ptr,
            kv: kvd.ptr,
            qk: qkd.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: prm.ptr,
            q: qp.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ring.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: cap as i32,
            tab: 0,
        };
        run(&c, "attn_prep_q8", [18, 1, 1], [64, 1, 1], 0, &a);
        let p = IdxGroupP { ik: ring.ptr, w: kwd.ptr, prm: prm.ptr, kg: kg.ptr, theta, eps: 1e-6, tab: 0 };
        run(&c, "idx_group_key", [1, 1, 1], [32, 1, 1], 0, &p);
        check("attn_prep ring row", &ring_row(pos), &keys[pos], 1e-3);
        if g >= 0 {
            check_group("idx_group_key", &keys, g as usize);
        }
    }
    // nothing past the ring was written
    let v: Vec<u16> = ring.to_vec().unwrap();
    assert!(v[IK_RING * 128..].iter().all(|&x| x == 0x7bff), "a kernel wrote past the indexer key ring");
    eprintln!(
        "indexer key ring: {} positions ({} wraps), writers and group keys match",
        keys.len(),
        keys.len() / IK_RING
    );
}
