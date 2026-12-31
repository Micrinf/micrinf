// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Trellis-coded dense tensors run directly on the GPU (kernels/dense_tr.cuh) against the reference decoder
//! (the format's reference implementation; its vectors raw in `dense_tr_vectors/` of MICRINF_TEST_DATA, skipped without
//! them or without a CUDA device): every segment size 384 / 512 / 640 / 768 / 896 / 1024 bits, 256 / 2048 / 4096 columns, rows4
//! and rows1, 1 .. 8 input rows.
//! Run: MICRINF_TEST_DATA=<folder> cargo test --release -p micrinf-engine-cuda --test kernels dense_tr:: -- --test-threads 1
use crate::{common::cuda, f32s, r16, u32s};
use micrinf_engine_cuda::cuda::{launch, Cuda, DevBuf};
use micrinf_engine_cuda::params::*;
use micrinf_engine_cuda::util::{f16_to_f32, f32_to_f16};

fn dir() -> Option<std::path::PathBuf> {
    crate::common::data("dense_tr_vectors")
}
fn raw(d: &std::path::Path, tag: &str, k: &str) -> Vec<u8> {
    std::fs::read(d.join(format!("{tag}_{k}.raw"))).unwrap_or_else(|e| panic!("{tag}_{k}: {e}"))
}
fn run<T: Copy>(c: &Cuda, name: &'static str, grid: [u32; 3], smem: u32, p: &T) {
    launch(c.func(name).unwrap(), grid, [256, 1, 1], smem, &c.stream, p).unwrap();
    c.stream.sync().unwrap();
}
const ROWS: usize = 16;
const RATES: [usize; 6] = [384, 512, 640, 768, 896, 1024];
const COLS: [usize; 3] = [256, 2048, 4096];

struct T {
    w4: DevBuf,
    w1: DevBuf,
    sc: DevBuf,
    sg: DevBuf,
    w: Vec<f32>,
    x: Vec<f32>,
    y: Vec<f32>,
}
fn load(d: &std::path::Path, n: usize, k: usize) -> T {
    let tag = format!("n{n}_k{k}");
    T {
        w4: DevBuf::from_slice(&u32s(raw(d, &tag, "w4"))).unwrap(),
        w1: DevBuf::from_slice(&u32s(raw(d, &tag, "w1"))).unwrap(),
        sc: DevBuf::from_slice(&f32s(raw(d, &tag, "sc"))).unwrap(),
        sg: DevBuf::from_slice(&raw(d, &tag, "sg").into_iter().map(|b| b as i8).collect::<Vec<i8>>()).unwrap(),
        w: f32s(raw(d, &tag, "W")),
        x: f32s(raw(d, &tag, "x")),
        y: f32s(raw(d, &tag, "y")),
    }
}

#[test]
fn decode_to_fp16_matches_reference() {
    let (Some(d), Some(c)) = (dir(), cuda()) else { return };
    for n in RATES {
        for k in COLS {
            let t = load(&d, n, k);
            for rows1 in [0, 1] {
                let out = DevBuf::new(ROWS * k * 2).unwrap();
                let p = TrDecP {
                    w: if rows1 == 1 { t.w1.ptr } else { t.w4.ptr },
                    sc: t.sc.ptr,
                    sg: t.sg.ptr,
                    out: out.ptr,
                    k: k as i32,
                    n: ROWS as i32,
                    tn: n as i32,
                    rows1,
                };
                run(&c, "tr_dec_f16", [ROWS as u32, 1, 1], (4 * (k + 256)) as u32, &p);
                let got: Vec<u16> = out.to_vec().unwrap();
                let mut bad = 0;
                for (i, (&g, &w)) in got.iter().zip(&t.w).enumerate() {
                    let wg = f32_to_f16(w) as i32;
                    if (g as i32 - wg).abs() > 1 {
                        bad += 1;
                        if bad < 4 {
                            eprintln!("n{n} k{k} rows1 {rows1} [{i}]: {} vs {w}", f16_to_f32(g));
                        }
                    }
                }
                assert_eq!(bad, 0, "n{n} k{k} rows1 {rows1}: {bad} values off by more than one fp16 ulp");
            }
            eprintln!("decode n{n} k{k}: ok");
        }
    }
}

fn qmvt(c: &Cuda, t: &T, n: usize, k: usize, rows_in: usize, lg: usize, mode: i32, cap: usize) -> Vec<f32> {
    let xh: Vec<u16> =
        (0..rows_in).flat_map(|q| t.x[(q % 4) * k..(q % 4 + 1) * k].iter().map(|&v| f32_to_f16(v))).collect();
    let x = DevBuf::from_slice(&xh).unwrap();
    let y = DevBuf::zeroed(rows_in * ROWS * 2).unwrap();
    let p = QmvP {
        w: t.w4.ptr,
        s: t.sc.ptr,
        b: t.sg.ptr,
        x: x.ptr,
        y: y.ptr,
        k: k as i32,
        n: ROWS as i32,
        xrs: k as i32,
        yrs: ROWS as i32,
        tn: n as i32,
        tmode: mode,
        tlg: lg as i32,
        ..Default::default()
    };
    let name = match rows_in {
        1 => "qmvt_r1",
        2 => "qmvt_r2",
        3 => "qmvt_r3",
        4 => "qmvt_r4",
        _ => "qmvt_r8",
    };
    let smem = (4 * (k + 256) + 4 * rows_in * (k / 2 + k / 32)) as u32;
    let groups = ROWS / 4;
    run(c, name, [groups.div_ceil(256 / lg).min(cap) as u32, 1, 1], smem, &p);
    let v: Vec<u16> = y.to_vec().unwrap();
    v.iter().map(|&h| f16_to_f32(h)).collect()
}

#[test]
fn gemv_matches_reference() {
    let (Some(d), Some(c)) = (dir(), cuda()) else { return };
    let mut worst = 0f32;
    for n in RATES {
        for k in COLS {
            let t = load(&d, n, k);
            // the lanes per group the engine picks for this K: up to K / 16 tasks
            let tasks = k / 16;
            let mut lgs: Vec<usize> =
                [16, 32, 64, 128, 256].into_iter().filter(|&l| l <= tasks.max(16) && (l >= 32 || tasks < 32)).collect();
            lgs.dedup();
            for &lg in &lgs {
                for (rows_in, cap) in [(1usize, 99usize), (2, 99), (3, 99), (4, 99), (8, 99), (1, 1), (4, 2)] {
                    let got = qmvt(&c, &t, n, k, rows_in, lg, 0, cap);
                    for q in 0..rows_in {
                        let want = &t.y[(q % 4) * ROWS..(q % 4 + 1) * ROWS];
                        let m = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
                        let e = (0..ROWS).fold(0f32, |e, r| e.max((got[q * ROWS + r] - want[r]).abs())) / m;
                        worst = worst.max(e);
                        assert!(e < 4e-3, "n{n} k{k} lg{lg} rows {rows_in} q{q}: max rel err {e}");
                    }
                }
            }
            eprintln!("gemv n{n} k{k}: lanes {lgs:?} ok");
        }
    }
    eprintln!("worst relative error (to the row maximum) {worst:.2e}");
}

#[test]
fn lm_head_stages_match_reference() {
    let (Some(d), Some(c)) = (dir(), cuda()) else { return };
    // stage 1: s1 tensor (rows4, 512 bits, or 384 bits, K = 2048)
    for s1n in [512usize, 384] {
        let t = load(&d, s1n, 2048);
        for q in [1usize, 2, 3, 4, 8] {
            let xh: Vec<u16> =
                (0..q).flat_map(|i| t.x[(i % 4) * 2048..(i % 4 + 1) * 2048].iter().map(|&v| f32_to_f16(v))).collect();
            let x = DevBuf::from_slice(&xh).unwrap();
            let xr = DevBuf::new(q * 2048 * 4).unwrap();
            run(&c, "tr_rot_rows", [q as u32, 1, 1], 0, &TrRotP { x: x.ptr, sg: t.sg.ptr, out: xr.ptr, xrs: 2048 });
            let y = DevBuf::zeroed(q * ROWS * 2).unwrap();
            let p = Lm1tP {
                w: t.w4.ptr,
                sc: t.sc.ptr,
                xr: xr.ptr,
                y: y.ptr,
                n: ROWS as i32,
                ldy: ROWS as i32,
                tn: s1n as i32,
            };
            let name = ["", "lm1t_r1", "lm1t_r2", "lm1t_r3", "lm1t_r4", "", "", "", "lm1t_r8"][q];
            run(&c, name, [1, 1, 1], 0, &p);
            let got: Vec<u16> = y.to_vec().unwrap();
            for i in 0..q {
                let want = &t.y[(i % 4) * ROWS..(i % 4 + 1) * ROWS];
                let m = want.iter().fold(0f32, |m, v| m.max(v.abs()));
                for r in 0..ROWS {
                    let e = (f16_to_f32(got[i * ROWS + r]) - want[r]).abs() / m;
                    assert!(e < 4e-3, "lm1t rows {q} row {i} r {r}: {} vs {}", f16_to_f32(got[i * ROWS + r]), want[r]);
                }
            }
        }
    }
    // stage 2: rows1 words, 384 .. 1024 bits; candidates 3, 0, 15, 7 of the 16 rows
    for n in [768usize, 896, 1024, 640, 512, 384] {
        let t = load(&d, n, 2048);
        let x = DevBuf::from_slice(&t.x[..2048].iter().map(|&v| f32_to_f16(v)).collect::<Vec<u16>>()).unwrap();
        let xr = DevBuf::new(2048 * 4).unwrap();
        run(&c, "tr_rot_rows", [1, 1, 1], 0, &TrRotP { x: x.ptr, sg: t.sg.ptr, out: xr.ptr, xrs: 2048 });
        let idx = DevBuf::from_slice(&[3i32, 0, 15, 7]).unwrap();
        let lg = DevBuf::zeroed(ROWS * 2).unwrap();
        let p = Lm2tP { xr: xr.ptr, w: t.w1.ptr, sc: t.sc.ptr, idx: idx.ptr, logits: lg.ptr, m: 4, tn: n as i32 };
        run(&c, "lm2t_scatter", [1, 1, 1], 0, &p);
        let got: Vec<u16> = lg.to_vec().unwrap();
        let want = &t.y[..ROWS];
        let m = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        for r in [3usize, 0, 15, 7] {
            let e = (f16_to_f32(got[r]) - want[r]).abs() / m;
            assert!(e < 1e-3, "lm2t n{n} row {r}: {} vs {} (x rounded: {})", f16_to_f32(got[r]), want[r], r16(want[r]));
        }
        eprintln!("lm2t n{n}: ok");
    }
}

/// qmvt_mma (the batched passes' matrix-unit form, dense_tr_mma.cuh) on random rows4 codes: against qmvt (the same
/// rotated rows; FP16 outputs within 2e-3 of max |y|), and every row of an R-row launch equal to the 64-row launch's
/// (the arithmetic per row does not depend on R). No reference files: random words are valid codes. Tolerance: two
/// FP16 ulps of the largest output (the two kernels sum in different orders, each output rounded to FP16 once).
#[test]
fn mma_matches_qmvt() {
    let Some(c) = cuda() else { return };
    let mut r = crate::common::Rng(41);
    // (256, 8192, 512): the largest K (the 64-row rotated scratch at K = HC); (1024, 1024, 896): K = 1024, 896 bits
    for (n, k, nb) in [
        (512usize, 2048usize, 640usize),
        (2048, 512, 768),
        (2048, 4096, 1024),
        (256, 256, 384),
        (256, 8192, 512),
        (1024, 1024, 896),
    ] {
        let words: Vec<u32> = (0..n * k / 128 * nb / 32).map(|_| r.u() as u32).collect();
        let sc: Vec<f32> = (0..n).map(|_| 0.02 * (0.5 + r.f()) / (k as f32).sqrt()).collect();
        let sg: Vec<i8> = (0..k).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
        let xh: Vec<u16> = (0..64 * k).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect();
        let (w, s, g, x) = (
            DevBuf::from_slice(&words).unwrap(),
            DevBuf::from_slice(&sc).unwrap(),
            DevBuf::from_slice(&sg).unwrap(),
            DevBuf::from_slice(&xh).unwrap(),
        );
        let qs = k / 2 + k / 32;
        let xr = DevBuf::zeroed(64 * qs * 4).unwrap();
        let y = DevBuf::zeroed(64 * n * 2).unwrap();
        let base = QmvP {
            w: w.ptr,
            s: s.ptr,
            b: g.ptr,
            x: x.ptr,
            y: y.ptr,
            k: k as i32,
            n: n as i32,
            eps: 1e-6,
            xrs: k as i32,
            yrs: n as i32,
            tn: nb as i32,
            xr: xr.ptr,
            ..Default::default()
        };
        run(&c, "tr_prerot_pairs", [64, 1, 1], (4 * (k + 256)) as u32, &base);
        let go = |name: &'static str| {
            launch(c.func(name).unwrap(), [(n / 32) as u32, 1, 1], [128, 1, 1], 0, &c.stream, &base).unwrap();
            c.stream.sync().unwrap();
            let v: Vec<u16> = y.to_vec().unwrap();
            v
        };
        let all = go("qmvt_mma_r64");
        for (rows, name) in [
            (1, "qmvt_mma_r1"),
            (2, "qmvt_mma_r2"),
            (3, "qmvt_mma_r3"),
            (4, "qmvt_mma_r4"),
            (8, "qmvt_mma_r8"),
            (16, "qmvt_mma_r16"),
            (32, "qmvt_mma_r32"),
        ] {
            y.zero().unwrap();
            let got = go(name);
            assert_eq!(&got[..rows * n], &all[..rows * n], "n{n} k{k} nb{nb}: {name} differs from the 64-row launch");
        }
        // qmvt: 8 rows at a time, 4 where 8 rotated rows do not fit the shared memory (K = 8192), as qmv_tr chunks
        // (lanes per group as qmv_tr picks for this shape are not needed for the sums' values)
        let rr = if 4 * 8 * qs <= 80 * 1024 { 8 } else { 4 };
        let mut worst = 0f32;
        for o in [0usize, rr, 64 - rr] {
            let mut p = base;
            p.xr = xr.ptr + (o * qs * 4) as u64;
            p.y = y.ptr + (o * n * 2) as u64;
            p.tlg = 32.min((k / 16).max(8)) as i32;
            y.zero().unwrap();
            let smem = (4 * rr * qs) as u32;
            let name = if rr == 8 { "qmvt_r8" } else { "qmvt_r4" };
            run(&c, name, [(n / 4).div_ceil(256 / p.tlg as usize) as u32, 1, 1], smem, &p);
            let v: Vec<u16> = y.to_vec().unwrap();
            for q in 0..rr {
                let want: Vec<f32> = (0..n).map(|i| f16_to_f32(v[(o + q) * n + i])).collect();
                let got: Vec<f32> = (0..n).map(|i| f16_to_f32(all[(o + q) * n + i])).collect();
                let m = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-12);
                let e = want.iter().zip(&got).fold(0f32, |e, (a, b)| e.max((a - b).abs())) / m;
                worst = worst.max(e);
            }
        }
        eprintln!("qmvt_mma n{n} k{k} nb{nb}: max rel err against qmvt {worst:.2e}, rows equal across R");
        assert!(worst < 2e-3, "n{n} k{k} nb{nb}: qmvt_mma against qmvt {worst}");
    }
}

/// qmvt_mma in the inject and pre modes over 100 rows in the chunks of Engine::qmv_mma (64 + 32 + 4; x, the bus y, inj
/// and hx offset per chunk, ers non-zero) against qmvt in 4-row chunks: the bus updates y[r][s N + i] +=
/// fp16(fp16(W x)_i inj[r][s]) agree within 4e-3 of the largest update, and every row of every chunk is updated.
#[test]
fn mma_inject_chunks_match_qmvt() {
    let Some(c) = cuda() else { return };
    let mut r = crate::common::Rng(43);
    let (n, k, nb, rows) = (512usize, 2048usize, 640usize, 100usize);
    let words: Vec<u32> = (0..n * k / 128 * nb / 32).map(|_| r.u() as u32).collect();
    let sc: Vec<f32> = (0..n).map(|_| 0.02 * (0.5 + r.f()) / (k as f32).sqrt()).collect();
    let sg: Vec<i8> = (0..k).map(|_| if r.u() & 1 == 0 { 1 } else { -1 }).collect();
    let xh: Vec<u16> = (0..rows * k).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect();
    let injh: Vec<u16> = (0..rows * 4).map(|_| f32_to_f16(0.25 + r.f())).collect();
    let bus0: Vec<u16> = (0..rows * 4 * n).map(|_| f32_to_f16(r.f() * 2.0 - 1.0)).collect();
    let (w, s, g, x, inj) = (
        DevBuf::from_slice(&words).unwrap(),
        DevBuf::from_slice(&sc).unwrap(),
        DevBuf::from_slice(&sg).unwrap(),
        DevBuf::from_slice(&xh).unwrap(),
        DevBuf::from_slice(&injh).unwrap(),
    );
    let qs = k / 2 + k / 32;
    let xr = DevBuf::zeroed(64 * qs * 4).unwrap();
    // hx: not read by inject / pre; present with a non-zero row stride, as an engine pass may hand it over
    let ers = k;
    let hx = DevBuf::zeroed(rows * ers * 2).unwrap();
    let tlg = 32.min((k / 16).max(8)) as i32;
    for (mode, name) in [(1i32, "inject"), (9, "pre")] {
        let chunk = |o: usize, bus: &DevBuf| QmvP {
            w: w.ptr,
            s: s.ptr,
            b: g.ptr,
            x: x.ptr + (o * k * 2) as u64,
            y: bus.ptr + (o * 4 * n * 2) as u64,
            inj: inj.ptr + (o * 4 * 2) as u64,
            hx: hx.ptr + (o * ers * 2) as u64,
            k: k as i32,
            n: n as i32,
            eps: 1e-6,
            xrs: k as i32,
            yrs: (4 * n) as i32,
            ers: ers as i32,
            tn: nb as i32,
            tmode: mode,
            tlg,
            xr: xr.ptr,
            ..Default::default()
        };
        let mma = DevBuf::from_slice(&bus0).unwrap();
        let mut o = 0;
        for (cr, kname) in [(64usize, "qmvt_mma_r64"), (32, "qmvt_mma_r32"), (4, "qmvt_mma_r4")] {
            let p = chunk(o, &mma);
            run(&c, "tr_prerot_pairs", [cr as u32, 1, 1], (4 * (k + 256)) as u32, &p);
            launch(c.func(kname).unwrap(), [(n / 32) as u32, 1, 1], [128, 1, 1], 0, &c.stream, &p).unwrap();
            c.stream.sync().unwrap();
            o += cr;
        }
        assert_eq!(o, rows);
        let refb = DevBuf::from_slice(&bus0).unwrap();
        for o in (0..rows).step_by(4) {
            let p = chunk(o, &refb);
            run(&c, "tr_prerot_pairs", [4, 1, 1], (4 * (k + 256)) as u32, &p);
            run(&c, "qmvt_r4", [(n / 4).div_ceil(256 / tlg as usize) as u32, 1, 1], (4 * 4 * qs) as u32, &p);
        }
        let (got, want): (Vec<u16>, Vec<u16>) = (mma.to_vec().unwrap(), refb.to_vec().unwrap());
        let mut worst = 0f32;
        for q in 0..rows {
            let du = |v: &[u16], i: usize| f16_to_f32(v[q * 4 * n + i]) - f16_to_f32(bus0[q * 4 * n + i]);
            let m = (0..4 * n).fold(0f32, |m, i| m.max(du(&want, i).abs())).max(1e-12);
            let e = (0..4 * n).fold(0f32, |e, i| e.max((du(&got, i) - du(&want, i)).abs())) / m;
            let moved = (0..4 * n).filter(|&i| du(&got, i) != 0.0).count();
            assert!(moved > 2 * n, "{name}: row {q} not updated by its chunk ({moved} of {} values changed)", 4 * n);
            worst = worst.max(e);
        }
        let hv: Vec<u16> = hx.to_vec().unwrap();
        assert!(hv.iter().all(|&v| v == 0), "{name}: hx written");
        eprintln!("qmvt_mma {name} n{n} k{k} nb{nb}, {rows} rows in chunks 64 + 32 + 4: max rel err of the update {worst:.2e}");
        assert!(worst < 4e-3, "{name}: qmvt_mma chunks against qmvt {worst}");
    }
}
