// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Trellis-coded dense tensors run directly on the GPU (kernels/dense_tr.cuh) against the reference decoder
//! (the format's reference implementation; its vectors raw in MICRINF_TEST_TR_DIR, skipped without them or without a
//! CUDA device): every segment size 512 / 640 / 768 / 896 / 1024 bits, 256 / 2048 / 4096 columns, rows4
//! and rows1, 1 .. 8 input rows.
//! Run: MICRINF_TEST_TR_DIR=<vector dir> cargo test --release -p micrinf-engine-cuda --test dense_tr -- --test-threads 1
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::cuda::{launch, Cuda, DevBuf};
use micrinf_engine_cuda::params::*;
use micrinf_engine_cuda::util::{f16_to_f32, f32_to_f16};

fn dir() -> Option<std::path::PathBuf> {
    let d = std::env::var("MICRINF_TEST_TR_DIR").ok().map(Into::into);
    if d.is_none() {
        eprintln!("MICRINF_TEST_TR_DIR not set: skipped");
    }
    d
}
fn raw(d: &std::path::Path, tag: &str, k: &str) -> Vec<u8> {
    std::fs::read(d.join(format!("{tag}_{k}.raw"))).unwrap_or_else(|e| panic!("{tag}_{k}: {e}"))
}
fn f32s(b: Vec<u8>) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn u32s(b: Vec<u8>) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn r16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}
fn cuda() -> Option<Cuda> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(Cuda::new().unwrap())
}
fn run<T: Copy>(c: &Cuda, name: &'static str, grid: [u32; 3], smem: u32, p: &T) {
    launch(c.func(name).unwrap(), grid, [256, 1, 1], smem, &c.stream, p).unwrap();
    c.stream.sync().unwrap();
}
const ROWS: usize = 16;
const RATES: [usize; 5] = [512, 640, 768, 896, 1024];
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
    // stage 1: s1 tensor (rows4, 512 bits, K = 2048)
    let t = load(&d, 512, 2048);
    let sg: Vec<i8> = t.sg.to_vec().unwrap();
    for q in [1usize, 2, 3, 4, 8] {
        let xh: Vec<u16> =
            (0..q).flat_map(|i| t.x[(i % 4) * 2048..(i % 4 + 1) * 2048].iter().map(|&v| f32_to_f16(v))).collect();
        let x = DevBuf::from_slice(&xh).unwrap();
        let xr = DevBuf::new(q * 2048 * 4).unwrap();
        run(&c, "tr_rot_rows", [q as u32, 1, 1], 0, &TrRotP { x: x.ptr, sg: t.sg.ptr, out: xr.ptr, xrs: 2048 });
        let y = DevBuf::zeroed(q * ROWS * 2).unwrap();
        let p = Lm1tP { w: t.w4.ptr, sc: t.sc.ptr, xr: xr.ptr, y: y.ptr, n: ROWS as i32, ldy: ROWS as i32 };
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
        let _ = &sg;
    }
    // stage 2: rows1 words, 768 / 1024 bits; candidates 3, 0, 15, 7 of the 16 rows
    for n in [768usize, 896, 1024, 640, 512] {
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
