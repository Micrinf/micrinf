//! A1 INT8 linears: kA1Q8 (neural accelerators, MB blocks of 16 rows, group-partials order ORD 1) at every row count
//! and its ALU twin kA1Q8A at 1 / 2 rows give every (row, output) the same bits; plain inputs also against a CPU
//! emulation of the canonical order (seg_canon's order per 128-group, group partials added in order from 0).
//! Run:  cargo test --release -p micrinf-engine-metal --test a1_dense -- --test-threads=1
mod common;

use micrinf_engine_metal::{
    gpu::{Arg, Buffer, Gpu},
    npy::{f16_to_f32, f32_to_f16},
    specs::{self, i, spec},
};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    }
}

/// CPU canonical order: y[m][n] for weights q (u8 [N][K]), s / b (fp16 [N][K / 128]), x (fp16 [R][K]); with `wh`
/// (fp16 [N][K]) the weights are wh's values instead
fn cpu(q: &[u8], s: &[u16], b: &[u16], wh: Option<&[u16]>, x: &[u16], k: usize, m: usize, row: usize) -> u16 {
    let g = k / 128;
    let mut total = 0.0f32;
    for gi in 0..g {
        let sc = f16_to_f32(s[row * g + gi]);
        let bi = f16_to_f32(b[row * g + gi]);
        let w = |e: usize| match wh {
            Some(h) => f16_to_f32(h[row * k + 128 * gi + e]),
            None => f16_to_f32(f32_to_f16((q[row * k + 128 * gi + e] as f32).mul_add(sc, bi))),
        };
        let xv = |e: usize| f16_to_f32(x[m * k + 128 * gi + e]);
        let mut acc = 0.0f32;
        for t in 0..4 {
            for h in 0..2 {
                for jj in 0..2 {
                    for qq in 0..2 {
                        let c = 2 * h + qq;
                        let e0 = 32 * jj + 8 * t + 2 * c;
                        let e1 = 32 * (jj + 2) + 8 * t + 2 * c;
                        let pa = w(e0 + 1).mul_add(xv(e0 + 1), w(e0) * xv(e0));
                        let pb = w(e1 + 1).mul_add(xv(e1 + 1), w(e1) * xv(e1));
                        acc += pa + pb;
                    }
                }
            }
        }
        total += acc;
    }
    f32_to_f16(total)
}

fn same(a: u16, b: u16) -> bool {
    a == b || (a | b) & 0x7FFF == 0
}

fn check(gpu: &Gpu, k: usize, n: usize, xm: i64, epi: i64, w16: bool) {
    let mut r = Rng(k as u64 * 31 + n as u64 + xm as u64 * 7 + epi as u64 + w16 as u64);
    let rmax = 40usize;
    let g = k / 128;
    let q: Vec<u8> = (0..n * k).map(|_| (r.next() & 255) as u8).collect();
    let s: Vec<u16> = (0..n * g).map(|_| f32_to_f16(0.002 + 0.01 * r.f().abs())).collect();
    let b: Vec<u16> = (0..n * g).map(|_| f32_to_f16(-0.3 * r.f().abs())).collect();
    let xs = if xm == 1 { 2 * k } else { k };
    let x: Vec<u16> = (0..rmax * xs).map(|_| f32_to_f16(r.f() * 2.0)).collect();
    let a0: Vec<u16> = (0..rmax * 4 * n).map(|_| f32_to_f16(r.f())).collect();
    let a1: Vec<u16> = (0..rmax * 4).map(|_| f32_to_f16(r.f())).collect();
    let wh: Vec<u16> = (0..n * k).map(|_| f32_to_f16(r.f() * 0.2)).collect();
    let (wb, sb, bb, xb) = (
        if w16 { gpu.buffer_from(&wh).unwrap() } else { gpu.buffer_from(&q).unwrap() },
        gpu.buffer_from(&s).unwrap(),
        gpu.buffer_from(&b).unwrap(),
        gpu.buffer_from(&x).unwrap(),
    );
    let a1b = gpu.buffer_from(&a1).unwrap();
    let ysz = if epi == 1 { 4 * n } else { n };
    let t = |mb: i64| {
        vec![
            ("K", i(k as i64)),
            ("N", i(n as i64)),
            ("XM", i(xm)),
            ("EPI", i(epi)),
            ("MB", i(mb)),
            ("SPLIT", i(1)),
            ("ORD", i(1)),
            ("W16", specs::b(w16)),
        ]
    };
    let ta = |nr: i64| {
        vec![
            ("K", i(k as i64)),
            ("N", i(n as i64)),
            ("XM", i(xm)),
            ("EPI", i(epi)),
            ("NR", i(nr)),
            ("W16", specs::b(w16)),
        ]
    };
    let insts = vec![
        spec("kA1Q8").instance(&t(1), &[]),
        spec("kA1Q8").instance(&t(2), &[]),
        spec("kA1Q8").instance(&t(4), &[]),
        spec("kA1Q8A").instance(&ta(1), &[]),
        spec("kA1Q8A").instance(&ta(2), &[]),
    ];
    let ps = specs::build(gpu, &insts).unwrap();
    // y rows of a run over R rows (EPI 1: y = a0 updated in place)
    let run = |p: usize, rows: usize| -> Vec<u16> {
        let y: Buffer = if epi == 1 { gpu.buffer_from(&a0).unwrap() } else { gpu.buffer(rmax * ysz * 2).unwrap() };
        let a0b = gpu.buffer_from(&a0).unwrap();
        let nrb = gpu.buffer_from(&[rows as i32]).unwrap();
        let a0arg = if epi == 1 { Arg::from(&y) } else { Arg::from(&a0b) };
        let args = [
            Arg::from(&wb),
            Arg::from(&sb),
            Arg::from(&bb),
            Arg::from(&xb),
            a0arg,
            Arg::from(&a1b),
            Arg::from(&nrb),
            Arg::from(&y),
        ];
        let (grid, tg) = if p >= 3 {
            let rs = 32 / g.min(32);
            ([128, n.div_ceil(4 * rs), 1], [128, 1, 1])
        } else {
            let mb = [1, 2, 4][p];
            ([128, n.div_ceil(64), rows.div_ceil(16 * mb)], [128, 1, 1])
        };
        gpu.run(|enc| enc.dispatch(&ps[p], &args, grid, tg)).unwrap();
        y.to_vec::<u16>()[..rows * ysz].to_vec()
    };
    let refy = run(0, rmax);
    let name = format!("K {k} N {n} XM {xm} EPI {epi} W16 {w16}");
    if xm == 0 && epi == 0 {
        for m in [0usize, 7, 17, rmax - 1] {
            for row in (0..n).step_by(37) {
                let c = cpu(&q, &s, &b, w16.then_some(&wh[..]), &x, k, m, row);
                assert!(
                    same(c, refy[m * n + row]),
                    "{name}: CPU row {m} out {row}: {c:#x} vs {:#x}",
                    refy[m * n + row]
                );
            }
        }
    }
    for (p, rows) in [(0usize, 1usize), (0, 3), (0, 16), (1, 17), (1, 32), (2, 33), (2, rmax), (3, 1), (4, 2)] {
        let y = run(p, rows);
        for (e, (&a, &b)) in y.iter().zip(&refy).enumerate() {
            assert!(same(a, b), "{name}: kernel {p} R {rows}: row {} out {}: {a:#x} vs {b:#x}", e / ysz, e % ysz);
        }
    }
    eprintln!("{name}: ok");
}

#[test]
fn a1_dense_rows_identical() {
    let Some(gpu) = common::gpu() else { return };
    check(&gpu, 2048, 1024, 0, 0, false);
    check(&gpu, 512, 2048, 1, 0, false);
    check(&gpu, 4096, 512, 0, 1, false);
    check(&gpu, 8192, 256, 0, 0, false);
}

/// the fp16 linears (W16): kA1Q8 at every row count == kA1Q8A at 1 / 2 rows == the CPU order
#[test]
fn a1_dense_f16_rows_identical() {
    let Some(gpu) = common::gpu() else { return };
    check(&gpu, 2048, 1024, 0, 0, true);
    check(&gpu, 2048, 64, 0, 0, true);
    check(&gpu, 2048, 640, 0, 0, true);
    check(&gpu, 8192, 256, 0, 0, true);
}

/// kDfLm4N (ORD 1, MB 1 / 2 / 4) at every row count and kDfLm4A (1 row): the same bits per (row, head row)
#[test]
fn a1_lm4_rows_identical() {
    let Some(gpu) = common::gpu() else { return };
    let (k, n, rmax) = (2048usize, 1000usize, 40usize);
    let mut r = Rng(77);
    let g = k / 128;
    let w: Vec<u32> = (0..n * k / 8).map(|_| r.next() as u32).collect();
    let s: Vec<u16> = (0..n * g).map(|_| f32_to_f16(0.002 + 0.01 * r.f().abs())).collect();
    let b: Vec<u16> = (0..n * g).map(|_| f32_to_f16(-0.05 * r.f().abs())).collect();
    let x: Vec<u16> = (0..rmax * k).map(|_| f32_to_f16(r.f() * 2.0)).collect();
    let (wb, sb, bb, xb) = (
        gpu.buffer_from(&w).unwrap(),
        gpu.buffer_from(&s).unwrap(),
        gpu.buffer_from(&b).unwrap(),
        gpu.buffer_from(&x).unwrap(),
    );
    let t = |mb: i64| vec![("K", i(k as i64)), ("N", i(n as i64)), ("MB", i(mb)), ("ORD", i(1))];
    let insts = vec![
        spec("kDfLm4N").instance(&t(1), &[]),
        spec("kDfLm4N").instance(&t(2), &[]),
        spec("kDfLm4N").instance(&t(4), &[]),
        spec("kDfLm4A").instance(&[("K", i(k as i64)), ("N", i(n as i64))], &[]),
    ];
    let ps = specs::build(&gpu, &insts).unwrap();
    let run = |p: usize, rows: usize| -> Vec<u16> {
        let y = gpu.buffer(rmax * n * 2).unwrap();
        let nrb = gpu.buffer_from(&[rows as i32]).unwrap();
        let args = [Arg::from(&wb), Arg::from(&sb), Arg::from(&bb), Arg::from(&xb), Arg::from(&nrb), Arg::from(&y)];
        let grid =
            if p == 3 { [128, n.div_ceil(8), 1] } else { [128, n.div_ceil(64), rows.div_ceil(16 * [1, 2, 4][p])] };
        gpu.run(|enc| enc.dispatch(&ps[p], &args, grid, [128, 1, 1])).unwrap();
        y.to_vec::<u16>()[..rows * n].to_vec()
    };
    let refy = run(0, rmax);
    for (p, rows) in [(0usize, 1usize), (0, 5), (1, 20), (2, 40), (3, 1)] {
        let y = run(p, rows);
        for (e, (&a, &b)) in y.iter().zip(&refy).enumerate() {
            assert!(same(a, b), "lm4: kernel {p} R {rows}: row {} out {}: {a:#x} vs {b:#x}", e / n, e % n);
        }
    }
}

/// hyper-connection down projection of one bus row (hn formed on the fly): kA1HDown (HNF, ORD 1) and its ALU twin
/// kA1HDownA give the same act and 1/rms bits
#[test]
fn a1_hdown_alu_identical() {
    let Some(gpu) = common::gpu() else { return };
    let (k, n, sp) = (8192usize, 256usize, 8i64);
    let mut r = Rng(5);
    let g = k / 128;
    let q: Vec<u8> = (0..n * k).map(|_| (r.next() & 255) as u8).collect();
    let s: Vec<u16> = (0..n * g).map(|_| f32_to_f16(0.0005 + 0.002 * r.f().abs())).collect();
    let b: Vec<u16> = (0..n * g).map(|_| f32_to_f16(-0.1 * r.f().abs())).collect();
    let hx: Vec<u16> = (0..k).map(|_| f32_to_f16(r.f() * 3.0)).collect();
    let nw: Vec<u16> = (0..k).map(|_| f32_to_f16(r.f() * 0.5)).collect();
    let bufs = [gpu.buffer_from(&q).unwrap(), gpu.buffer_from(&s).unwrap(), gpu.buffer_from(&b).unwrap()];
    let (hb, nwb, one) =
        (gpu.buffer_from(&hx).unwrap(), gpu.buffer_from(&nw).unwrap(), gpu.buffer_from(&[1i32]).unwrap());
    let nax = [
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("SPLIT", i(sp)),
        ("HNF", specs::b(true)),
        ("MB", i(1)),
        ("ORD", i(1)),
    ];
    let insts = vec![
        spec("kA1HDown").instance(&nax, &[]),
        spec("kA1HDownA").instance(&[("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(sp))], &[]),
    ];
    let ps = specs::build(&gpu, &insts).unwrap();
    let run = |p: usize| -> (Vec<u16>, Vec<f32>) {
        let (act, inv) = (gpu.buffer(n * 2).unwrap(), gpu.buffer(16).unwrap());
        let args = [
            Arg::from(&bufs[0]),
            Arg::from(&bufs[1]),
            Arg::from(&bufs[2]),
            Arg::from(&hb),
            Arg::from(&nwb),
            Arg::from(&one),
            Arg::from(&act),
            Arg::from(&inv),
        ];
        let grid = if p == 0 { [256, n / 16, 1] } else { [256, n / 8, 1] };
        gpu.run(|enc| enc.dispatch(&ps[p], &args, grid, [256, 1, 1])).unwrap();
        (act.to_vec::<u16>(), inv.to_vec::<f32>())
    };
    let (a0, i0) = run(0);
    let (a1, i1) = run(1);
    assert_eq!(i0.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), i1.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
    for (e, (&x, &y)) in a0.iter().zip(&a1).enumerate() {
        assert!(same(x, y), "hdown: out {e}: {x:#x} vs {y:#x}");
    }
}
