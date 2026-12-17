// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The DeltaNet step and its output projection against a CPU reference.
use super::*;

// ------------------------------------------------------------------------------------------------- DeltaNet
#[test]
fn deltanet_step_and_out() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(7);
    const CD: usize = 8192;
    let qkvz = hv(&r.vec(12288, 1.0));
    let ba = hv(&r.vec(64, 1.0));
    let cst = hv(&r.vec(3 * CD, 1.0));
    let cw = hv(&r.vec(CD * 4, 0.5));
    let alog = hv(&(0..32).map(|_| r.f() * 2.0 - 1.0).collect::<Vec<_>>());
    let dtb = hv(&r.vec(32, 1.0));
    let st0: Vec<f32> = r.vec(32 * 128 * 128, 0.1);
    let (qd, bd, cd, cwd, ad, dd) = (dev16(&qkvz), dev16(&ba), dev16(&cst), dev16(&cw), dev16(&alog), dev16(&dtb));
    let std = DevBuf::from_slice(&st0).unwrap();
    let o = DevBuf::zeroed(4096 * 4).unwrap();
    let ncst = DevBuf::zeroed(3 * CD * 2).unwrap();
    let p = DeltaP {
        qkvz: qd.ptr,
        ba: bd.ptr,
        cst: cd.ptr,
        cw: cwd.ptr,
        alog: ad.ptr,
        dtb: dd.ptr,
        st: std.ptr,
        o: o.ptr,
        ncst: ncst.ptr,
        eps: 1e-6,
        tab: 0,
    };
    run(&c, "delta_step", [128, 1, 1], [256, 1, 1], 0, &p);
    // reference
    let conv = |ch: usize| -> f32 {
        let a = cw[ch * 4] * cst[ch]
            + cw[ch * 4 + 1] * cst[CD + ch]
            + cw[ch * 4 + 2] * cst[2 * CD + ch]
            + cw[ch * 4 + 3] * qkvz[ch];
        silu(a)
    };
    let l2 = |v: Vec<f32>| -> Vec<f32> {
        let n = (v.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        v.iter().map(|x| x / n).collect()
    };
    let mut o_ref = vec![0f32; 4096];
    let mut st_ref = st0.clone();
    for hh in 0..32 {
        let hk = hh / 2;
        let q: Vec<f32> =
            l2((0..128).map(|j| conv(hk * 128 + j)).collect()).iter().map(|x| x / (128f32).sqrt()).collect();
        let k = l2((0..128).map(|j| conv(2048 + hk * 128 + j)).collect());
        let v: Vec<f32> = (0..128).map(|j| conv(4096 + hh * 128 + j)).collect();
        let beta = sig(ba[hh]);
        let xa = ba[32 + hh] + dtb[hh];
        let sp = xa.max(0.0) + (-xa.abs()).exp().ln_1p();
        let g = (-(alog[hh].exp()) * sp).exp();
        for rr in 0..128 {
            let s = &mut st_ref[(hh * 128 + rr) * 128..(hh * 128 + rr + 1) * 128];
            s.iter_mut().for_each(|x| *x *= g);
            let kv: f32 = s.iter().zip(&k).map(|(a, b)| a * b).sum();
            let delta = (v[rr] - kv) * beta;
            s.iter_mut().zip(&k).for_each(|(a, b)| *a += b * delta);
            o_ref[hh * 128 + rr] = s.iter().zip(&q).map(|(a, b)| a * b).sum();
        }
    }
    check("delta_step o", &getf(&o, 4096), &o_ref, 1e-2);
    check("delta_step state", &getf(&std, 32 * 128 * 128), &st_ref, 1e-2);
    let ncst_got = get16(&ncst, 3 * CD);
    let mut ncst_ref = vec![0f32; 3 * CD];
    for ch in 0..CD {
        ncst_ref[ch] = cst[CD + ch];
        ncst_ref[CD + ch] = cst[2 * CD + ch];
        ncst_ref[2 * CD + ch] = qkvz[ch];
    }
    check("delta_step conv state", &ncst_got, &ncst_ref, 0.0);
    // out_proj with RMSNormGated + inject
    let w = q8(&mut r, 2048, 4096, 0.05);
    let d = q8dev(&w);
    let nw = hv(&r.vec(128, 1.0));
    let hx0 = hv(&r.vec(8192, 5.0));
    let inj = hv(&[1.0, 0.5, 1.5, 0.75]);
    let (nwd, hx, ij) = (dev16(&nw), dev16(&hx0), dev16(&inj));
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        xf: o.ptr,
        x: qd.ptr,
        zoff: 8192,
        nw: nwd.ptr,
        inj: ij.ptr,
        y: hx.ptr,
        k: 4096,
        n: 2048,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_dout_l32_s2", [128, 1, 1], [256, 1, 1], ((4096 + 256) * 4) as u32, &p);
    let og = getf(&o, 4096);
    let mut xin = vec![0f32; 4096];
    for hh in 0..32 {
        let ss: f32 = og[hh * 128..(hh + 1) * 128].iter().map(|x| x * x).sum::<f32>() / 128.0;
        let rinv = 1.0 / (ss + 1e-6).sqrt();
        for j in 0..128 {
            xin[hh * 128 + j] = og[hh * 128 + j] * rinv * nw[j] * sig(qkvz[8192 + hh * 128 + j]);
        }
    }
    let y = matvec(&w.w, &xin, 2048, 4096);
    let got = get16(&hx, 8192);
    let upd: Vec<f32> = (0..8192).map(|i| got[i] - hx0[i]).collect();
    let want: Vec<f32> = (0..8192).map(|i| y[i % 2048] * inj[i / 2048]).collect();
    check("qmv8_dout (update)", &upd, &want, 2e-2);
    // gated_norm + qmv8_pre: bit-identical with qmv8_dout
    let hx2 = dev16(&hx0);
    let gx = DevBuf::zeroed(4096 * 2).unwrap();
    let gxs = DevBuf::zeroed(256 * 4).unwrap();
    let g = GnP {
        xf: o.ptr,
        z: qd.ptr,
        nw: nwd.ptr,
        x: gx.ptr,
        xsum: gxs.ptr,
        k: 4096,
        xrs: 4096,
        zrs: 12288,
        zoff: 8192,
        eps: 1e-6,
    };
    run(&c, "gated_norm", [32, 1, 1], [32, 1, 1], 0, &g);
    let p = QmvP {
        w: d.q.ptr,
        s: d.s.ptr,
        b: d.b.ptr,
        x: gx.ptr,
        xf: gxs.ptr,
        inj: ij.ptr,
        y: hx2.ptr,
        k: 4096,
        n: 2048,
        eps: 1e-6,
        ..Default::default()
    };
    run(&c, "qmv8_pre_l32_s2", [128, 1, 1], [256, 1, 1], 0, &p);
    let a: Vec<u16> = hx.to_vec().unwrap();
    let b: Vec<u16> = hx2.to_vec().unwrap();
    assert_eq!(a, b, "gated_norm + qmv8_pre differs from qmv8_dout");
}
