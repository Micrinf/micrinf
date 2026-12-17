// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The dense kernels: INT8 and FP16 GEMVs (plain, direct, inject, swiglu, hup; 1 .. 16 input rows), the hyper-connection
//! kernels and the PLE kernels, on random data against a CPU reference.
use super::*;

// ------------------------------------------------------------------------------------------------- GEMVs
#[test]
fn qmv8_plain_variants() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(1);
    for (name, rows, n, k) in [
        ("qmv8_plain_l32_s1", 32, 12288, 2048),
        ("qmv8_plain_l32_s2", 16, 2048, 4096),
        ("qmv8_plain_l32_s4", 8, 1024, 2048),
        ("qmv8_plain_l32_s8", 4, 256, 8192),
        ("qmv8_direct_l32_s1", 32, 12288, 2048),
        ("qmv8_direct_l32_s8", 4, 256, 8192),
    ] {
        let w = q8(&mut r, n, k, 0.05);
        let x = hv(&r.vec(k, 1.0));
        let d = q8dev(&w);
        let (xd, y) = (dev16(&x), DevBuf::zeroed(n * 2).unwrap());
        let p = QmvP {
            w: d.q.ptr,
            s: d.s.ptr,
            b: d.b.ptr,
            x: xd.ptr,
            y: y.ptr,
            k: k as i32,
            n: n as i32,
            eps: 1e-6,
            ..Default::default()
        };
        let smem = if name.contains("direct") { 0 } else { ((k + k / 16) * 4) as u32 };
        run(&c, name, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
        check(name, &get16(&y, n), &matvec(&w.w, &x, n, k), 2e-3);
    }
}

#[test]
fn qmv8_inject_swiglu() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(2);
    // inject: hx[s N + r] += fp16(fp16(y) * inj[s])
    let (n, k) = (2048, 4096);
    let w = q8(&mut r, n, k, 0.05);
    let d = q8dev(&w);
    let x = hv(&r.vec(k, 1.0));
    let hx0 = hv(&r.vec(4 * n, 10.0));
    let inj = hv(&[0.5, 1.5, 1.0, 0.25]);
    let (xd, hx, ij) = (dev16(&x), dev16(&hx0), dev16(&inj));
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: xd.ptr,
        inj: ij.ptr,
        y: hx.ptr,
        k: k as i32,
        n: n as i32,
        ..Default::default()
    };
    run(&c, "qmv8_inject_l32_s2", [(n / 16) as u32, 1, 1], [256, 1, 1], ((k + k / 16) * 4) as u32, &p);
    // the direct-x variant on top (the update applied twice)
    run(&c, "qmv8_injectd_l32_s2", [(n / 16) as u32, 1, 1], [256, 1, 1], 0, &p);
    let y: Vec<f32> = matvec(&w.w, &x, n, k).iter().map(|v| 2.0 * v).collect();
    let want: Vec<f32> = (0..4 * n).map(|i| hx0[i] + y[i % n] * inj[i / n]).collect();
    let got = get16(&hx, 4 * n);
    let upd: Vec<f32> = got.iter().zip(&hx0).map(|(a, b)| a - b).collect();
    let wupd: Vec<f32> = want.iter().zip(&hx0).map(|(a, b)| a - b).collect();
    check("qmv8_inject (update)", &upd, &wupd, 2e-2);
    // swiglu: x = silu(g) * u
    let (n, k) = (2048, 512);
    let w = q8(&mut r, n, k, 0.05);
    let d = q8dev(&w);
    let gu = hv(&r.vec(2 * k, 2.0));
    let (gd, y) = (dev16(&gu), DevBuf::zeroed(n * 2).unwrap());
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: gd.ptr,
        y: y.ptr,
        k: k as i32,
        n: n as i32,
        ..Default::default()
    };
    run(&c, "qmv8_swiglu_l32_s1", [(n / 32) as u32, 1, 1], [256, 1, 1], ((k + k / 16) * 4) as u32, &p);
    let xin: Vec<f32> = (0..k).map(|i| silu(gu[i]) * gu[k + i]).collect();
    check("qmv8_swiglu", &get16(&y, n), &matvec(&w.w, &xin, n, k), 5e-3);
}

/// hyper-connection reference: (mixed, inj, dn, bi) for bus hx, norm weight nw, down / up, block inject bw
fn hyper_ref(
    hx: &[f32],
    nw: &[f32],
    down: &Q8,
    up: &Q8,
    bw: Option<&[f32]>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let hh = 2048;
    let mut hn = vec![0f32; 4 * hh];
    for s in 0..4 {
        let ss: f64 = hx[s * hh..(s + 1) * hh].iter().map(|&v| (v as f64) * (v as f64)).sum();
        let inv = 1.0 / ((ss / hh as f64) + 1e-6).sqrt();
        for i in 0..hh {
            hn[s * hh + i] = (hx[s * hh + i] as f64 * inv * (1.0 + nw[s * hh + i] as f64)) as f32;
        }
    }
    let dn = matvec(&down.w, &hn, 256, 8192);
    let t: Vec<f32> = dn.iter().map(|&v| silu(v / 4.0)).collect();
    let upv = matvec(&up.w, &t, 8192, 256);
    let mixed: Vec<f32> =
        (0..hh).map(|cc| (0..4).map(|s| sig(upv[s * hh + cc]) * hn[s * hh + cc]).sum::<f32>() / 4.0).collect();
    let (bi, inj) = match bw {
        Some(bw) => {
            let bi = matvec(bw, &hn, 4, 8192);
            let inj = bi.iter().map(|&b| 2.0 * sig(b / 4.0)).collect();
            (bi, inj)
        }
        None => (vec![], vec![]),
    };
    (mixed, inj, dn, bi)
}

#[test]
fn qmv8_hyper() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(3);
    let down = q8(&mut r, 256, 8192, 0.02);
    let up = q8(&mut r, 8192, 256, 0.05);
    let hx = hv(&r.vec(8192, 3.0));
    let nw = hv(&r.vec(8192, 0.1));
    let bw = hv(&r.vec(4 * 8192, 0.01));
    let (dd, ud) = (q8dev(&down), q8dev(&up));
    let (hxd, nwd, bwd) = (dev16(&hx), dev16(&nw), dev16(&bw));
    let (hn, bip, dn, mixed, inj) = (
        DevBuf::zeroed(16384).unwrap(),
        DevBuf::zeroed(64).unwrap(),
        DevBuf::zeroed(512).unwrap(),
        DevBuf::zeroed(4096).unwrap(),
        DevBuf::zeroed(16).unwrap(),
    );
    run(
        &c,
        "hyper_norm",
        [4, 1, 1],
        [256, 1, 1],
        0,
        &HnP { hx: hxd.ptr, nw: nwd.ptr, bw: bwd.ptr, hn: hn.ptr, bip: bip.ptr, eps: 1e-6 },
    );
    let p = QmvP {
        w: dd.q.ptr,
        s: dd.s.ptr,
        b: dd.b.ptr,
        x: hn.ptr,
        y: dn.ptr,
        k: 8192,
        n: 256,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_plain_l32_s8", [256 / 4, 1, 1], [256, 1, 1], ((8192 + 512) * 4) as u32, &p);
    let p = QmvP {
        w: ud.q.ptr,
        s: ud.s.ptr,
        b: ud.b.ptr,
        x: dn.ptr,
        hx: hn.ptr,
        bi: bip.ptr,
        y: mixed.ptr,
        y2: inj.ptr,
        k: 256,
        n: 8192,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_hup_l16_s1", [8192 / 64, 1, 1], [256, 1, 1], ((256 + 16) * 4) as u32, &p);
    let bp = getf(&bip, 16);
    let bi_got: Vec<f32> = (0..4).map(|r| bp[r * 4..r * 4 + 4].iter().sum()).collect();
    let (m_ref, inj_ref, dn_ref, bi_ref) = hyper_ref(&hx, &nw, &down, &up, Some(&bw));
    check("hyper dn", &get16(&dn, 256), &dn_ref, 5e-3);
    check("hyper bi", &bi_got, &bi_ref, 5e-3);
    check("hyper inj", &get16(&inj, 4), &inj_ref, 2e-3);
    check("hyper mixed", &get16(&mixed, 2048), &m_ref, 1e-2);
}

#[test]
fn gemv16_variants() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(4);
    for (name, rows, n, k) in [
        ("gemv16_s8", 4, 640, 2048),
        ("gemv16_s8", 4, 1, 2048),
        ("gemv16_s2", 16, 2048, 512),
        ("gemv16_s8", 4, 8192, 2048),
    ] {
        let w = hv(&r.vec(n * k, 0.02));
        let x = hv(&r.vec(k, 1.0));
        let (wd, xd, y) = (dev16(&w), dev16(&x), DevBuf::zeroed(n * 2 + 2).unwrap());
        let p = GemvP { w: wd.ptr, x: xd.ptr, y: y.ptr, k: k as i32, n: n as i32, sig: n as i32, xrs: 0, yrs: 0 };
        run(&c, name, [n.div_ceil(rows) as u32, 1, 1], [256, 1, 1], (k * 2) as u32, &p);
        check(&format!("{name} {n}x{k}"), &get16(&y, n), &matvec(&w, &x, n, k), 3e-3);
    }
}

/// The FP16-weight twins of the INT8 GEMVs (`_h`, trellis-coded tensors decoded at load) and the FP16 rescoring rows
/// against an f32 reference.
#[test]
fn f16_weight_gemvs() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(17);
    let (n, k) = (1024usize, 2048usize);
    let w = hv(&r.vec(n * k, 0.05));
    let wd = dev16(&w);
    for (name, rows, staged, xk) in
        [("qmv8_direct_l32_s1_h", 32usize, false, k), ("qmv8_swiglu_l32_s1_h", 32, true, 2 * k)]
    {
        for rr in [1usize, 4] {
            let xs = hv(&r.vec(rr * xk, 1.0));
            let xd = dev16(&xs);
            let y = DevBuf::zeroed(rr * n * 2).unwrap();
            let p = QmvP {
                w: wd.ptr,
                x: xd.ptr,
                y: y.ptr,
                k: k as i32,
                n: n as i32,
                eps: 1e-6,
                xrs: xk as i32,
                yrs: n as i32,
                ..Default::default()
            };
            let smem = if staged { (rr * (k + k / 16) * 4) as u32 } else { 0 };
            let nm: &'static str = if rr == 1 {
                name
            } else {
                Box::leak(format!("{}_r{rr}_h", name.trim_end_matches("_h")).into_boxed_str())
            };
            run(&c, nm, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
            let got = get16(&y, rr * n);
            for q in 0..rr {
                // the input the kernel sees: x (direct), silu(g) * u (swiglu, fp16 roundings as the kernel's staging)
                let xin: Vec<f32> = if staged {
                    (0..k)
                        .map(|i| {
                            let (g, u) = (xs[q * xk + i], xs[q * xk + k + i]);
                            let sg = r16(1.0 / (1.0 + (-g).exp()));
                            r16(r16(g * sg) * u)
                        })
                        .collect()
                } else {
                    xs[q * xk..q * xk + k].to_vec()
                };
                let want: Vec<f32> = (0..n).map(|o| (0..k).map(|i| w[o * k + i] * xin[i]).sum()).collect();
                check(nm, &got[q * n..(q + 1) * n], &want, 3e-3);
            }
        }
    }
    // rescoring rows: logits[idx[i]] = w[idx[i]] . x
    let idx: Vec<i32> = (0..40).map(|i| ((i * 37) % n) as i32).collect();
    let x = hv(&r.vec(k, 1.0));
    let (xd, id, lg) = (dev16(&x), DevBuf::from_slice(&idx).unwrap(), DevBuf::zeroed(n * 2).unwrap());
    let p = Q8RowsP { x: xd.ptr, w: wd.ptr, s: 0, b: 0, idx: id.ptr, logits: lg.ptr, m: idx.len() as i32 };
    run(&c, "h_rows_scatter", [(idx.len() as u32).div_ceil(8), 1, 1], [256, 1, 1], 0, &p);
    let got = get16(&lg, n);
    let g: Vec<f32> = idx.iter().map(|&i| got[i as usize]).collect();
    let want: Vec<f32> = idx.iter().map(|&i| (0..k).map(|j| w[i as usize * k + j] * x[j]).sum()).collect();
    check("h_rows_scatter", &g, &want, 3e-3);
}

// ------------------------------------------------------------------------------------------------- multi-row passes
/// The R-row GEMV variants (speculative verify) must give every row exactly the one-row result.
#[test]
fn multi_row_bit_exact() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(11);
    let bits = |b: &DevBuf, n: usize| -> Vec<u16> { b.to_vec::<u16>().unwrap()[..n].to_vec() };
    // INT8 GEMVs (direct, swiglu, hup)
    for (name, rows, n, k, staged) in [
        ("qmv8_direct_l32_s1", 32, 4096, 2048, false),
        ("qmv8_direct_l32_s2", 16, 2048, 4096, false),
        ("qmv8_direct_l32_s8", 4, 256, 8192, false),
        ("qmv8_swiglu_l32_s1", 32, 2048, 512, true),
    ] {
        let w = q8(&mut r, n, k, 0.05);
        let d = q8dev(&w);
        let xk = if name.contains("swiglu") { 2 * k } else { k };
        for rr in [2usize, 3, 4] {
            let xs: Vec<f32> = hv(&r.vec(rr * xk, 1.0));
            let xd = dev16(&xs);
            let y = DevBuf::zeroed(rr * n * 2).unwrap();
            let p = QmvP {
                w: d.q.ptr,
                s: d.s.ptr,
                b: d.b.ptr,
                x: xd.ptr,
                y: y.ptr,
                k: k as i32,
                n: n as i32,
                eps: 1e-6,
                xrs: xk as i32,
                yrs: n as i32,
                ..Default::default()
            };
            let smem = if staged { (rr * (k + k / 16) * 4) as u32 } else { 0 };
            let nm: &'static str = Box::leak(format!("{name}_r{rr}").into_boxed_str());
            run(&c, nm, [(n / rows) as u32, 1, 1], [256, 1, 1], smem, &p);
            let got = bits(&y, rr * n);
            for q in 0..rr {
                let x1 = dev16(&xs[q * xk..(q + 1) * xk]);
                let y1 = DevBuf::zeroed(n * 2).unwrap();
                let p = QmvP { x: x1.ptr, y: y1.ptr, ..p };
                run(&c, name, [(n / rows) as u32, 1, 1], [256, 1, 1], smem / rr as u32, &p);
                assert_eq!(&got[q * n..(q + 1) * n], &bits(&y1, n)[..], "{nm} row {q}");
            }
        }
    }
    // fp16 GEMV
    let (n, k) = (1024, 2048);
    let wv = hv(&r.vec(n * k, 0.05));
    let wd = dev16(&wv);
    for rr in [2usize, 4] {
        let xs = hv(&r.vec(rr * k, 1.0));
        let xd = dev16(&xs);
        let y = DevBuf::zeroed(rr * n * 2).unwrap();
        let p = GemvP {
            w: wd.ptr,
            x: xd.ptr,
            y: y.ptr,
            k: k as i32,
            n: n as i32,
            sig: n as i32,
            xrs: k as i32,
            yrs: n as i32,
        };
        let nm: &'static str = Box::leak(format!("gemv16_s8_r{rr}").into_boxed_str());
        run(&c, nm, [(n / 4) as u32, 1, 1], [256, 1, 1], (rr * k * 2) as u32, &p);
        let got = bits(&y, rr * n);
        for q in 0..rr {
            let x1 = dev16(&xs[q * k..(q + 1) * k]);
            let y1 = DevBuf::zeroed(n * 2).unwrap();
            run(
                &c,
                "gemv16_s8",
                [(n / 4) as u32, 1, 1],
                [256, 1, 1],
                (k * 2) as u32,
                &GemvP { x: x1.ptr, y: y1.ptr, ..p },
            );
            assert_eq!(&got[q * n..(q + 1) * n], &bits(&y1, n)[..], "{nm} row {q}");
        }
    }
}

// ------------------------------------------------------------------------------------------------- PLE, rms
#[test]
fn ple_kernels() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(10);
    let x = hv(&r.vec(8192, 3.0));
    let w = hv(&r.vec(8192, 0.2));
    let (xd, wd, y) = (dev16(&x), dev16(&w), DevBuf::zeroed(16384).unwrap());
    run(
        &c,
        "rms_rows",
        [4, 1, 1],
        [256, 1, 1],
        0,
        &RmsP { x: xd.ptr, w: wd.ptr, y: y.ptr, axis: 2048, wmod: 4, eps: 1e-6 },
    );
    let want: Vec<f32> =
        (0..4).flat_map(|s| rmsw(&x[s * 2048..(s + 1) * 2048], &w[s * 2048..(s + 1) * 2048])).collect();
    check("rms_rows", &get16(&y, 8192), &want, 3e-3);
    let kn = hv(&r.vec(8192, 1.0));
    let qn = hv(&r.vec(8192, 1.0));
    let val = hv(&r.vec(2048, 1.0));
    let (knd, qnd, vd, gv) = (dev16(&kn), dev16(&qn), dev16(&val), DevBuf::zeroed(16384).unwrap());
    run(
        &c,
        "ple_gate",
        [4, 1, 1],
        [512, 1, 1],
        0,
        &PleGateP { kn: knd.ptr, qn: qnd.ptr, val: vd.ptr, gv: gv.ptr, sq: (2048f32).sqrt() },
    );
    let mut want = vec![0f32; 8192];
    for s in 0..4 {
        let g: f32 = (0..2048).map(|i| kn[s * 2048 + i] * qn[s * 2048 + i]).sum::<f32>() / (2048f32).sqrt();
        let g = g.abs().max(1e-6).sqrt() * g.signum();
        for i in 0..2048 {
            want[s * 2048 + i] = sig(g) * val[i];
        }
    }
    check("ple_gate", &get16(&gv, 8192), &want, 3e-3);
    let st = hv(&r.vec(9 * 8192, 1.0));
    let gvn = hv(&r.vec(8192, 1.0));
    let cw = hv(&r.vec(8192 * 4, 0.5));
    let hx0 = hv(&r.vec(8192, 2.0));
    let (sd, gnd, cwd, hx, nst) =
        (dev16(&st), dev16(&gvn), dev16(&cw), dev16(&hx0), DevBuf::zeroed(9 * 8192 * 2).unwrap());
    let gvv = get16(&gv, 8192);
    run(
        &c,
        "ple_conv",
        [32, 1, 1],
        [256, 1, 1],
        0,
        &PleConvP { st: sd.ptr, gvn: gnd.ptr, gv: gv.ptr, cw: cwd.ptr, hx: hx.ptr, tab: 0, nst: nst.ptr },
    );
    let want: Vec<f32> = (0..8192)
        .map(|ch| {
            let a = cw[ch * 4] * st[ch]
                + cw[ch * 4 + 1] * st[3 * 8192 + ch]
                + cw[ch * 4 + 2] * st[6 * 8192 + ch]
                + cw[ch * 4 + 3] * gvn[ch];
            gvv[ch] + silu(a)
        })
        .collect();
    let got = get16(&hx, 8192);
    check("ple_conv (update)", &(0..8192).map(|i| got[i] - hx0[i]).collect::<Vec<_>>(), &want, 1e-2);
    let ns = get16(&nst, 9 * 8192);
    assert!(
        (0..8 * 8192).all(|i| ns[i] == st[i + 8192]) && (0..8192).all(|i| ns[8 * 8192 + i] == gvn[i]),
        "ple_conv state shift"
    );
}
