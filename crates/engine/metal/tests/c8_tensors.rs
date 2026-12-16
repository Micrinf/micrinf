//! Trellis dense tensor kernels (kernels/c8.metal) on random tensors of the model's shapes against the CPU reference
//! (src/c8.rs; bit-exact with the reference encoder's vectors, tests/fmt2_vectors.rs):
//! * kC8Rot: x' = H (signs * x) bit for bit with c8::rotate (fp16 x', every row and tensor);
//! * kC8MvN: one-hot x' read every weight of chosen columns back bit for bit (C8 and the stage-1 codec); R = 2..16 rows
//!   bit-identical per row with R = 1; random x' within rounding of an f64 reference;
//! * the fused decode kernels (kC8Mv plain / swiglu with two tensors, kC8MvInject, kC8HyperX + kC8MvN, kC8HyperUp) are
//!   bit-identical with kC8Rot + kC8MvN (+ the epilogue's fp16 ops on the CPU; kC8HyperUp's mix within fp16 rounding);
//! * kC8Rows (rows1) bit-identical with kC8MvN on the same rows (rows4);
//! * prefill: kC8Deq bit-exact with c8::embed_row; kPfC8Rot bit-exact with c8::rotate (row count from prm); kC8Nax
//!   (NAX GEMM on x', fused pairs, row counts not a multiple of the tile) within fp16 output rounding of an f64
//!   reference.
//!
//! Run:  cargo test --release -p micrinf-engine-metal --test c8_tensors -- --nocapture
mod common;

use micrinf_engine_metal::{
    c8::{self, Layout, TTensor, Tag},
    codec::{Codebook, Codec, Inst3Consts, RATE_BITS},
    gpu::{Arg, Buffer, Gpu, Pipeline},
    npy::{f16_to_f32, f32_to_f16},
    specs::{self, b, i, spec, Instance},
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
        (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }
    fn h(&mut self, n: usize, amp: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_f16((self.f() * 2.0 - 1.0) * amp)).collect()
    }
}

/// A random trellis tensor (rows4): words, scales, signs (+ its rows1 words).
#[derive(Clone)]
struct Tensor {
    t: TTensor,
    words: Vec<u32>,
    scales: Vec<f32>,
    signs: Vec<i8>,
}

/// The codec of a C5 tensor of `bits` bits per weight (3 .. 6).
fn c5_codec(bits: usize) -> Codec {
    Codec::tail(RATE_BITS.iter().position(|&n| n == 128 * bits).unwrap(), Codebook::Inst3(Inst3Consts::C5))
}

impl Tensor {
    fn new(r: &mut Rng, rows: usize, cols: usize, tag: Tag) -> Tensor {
        Tensor::with_codec(r, rows, cols, tag, tag.codec())
    }
    fn with_codec(r: &mut Rng, rows: usize, cols: usize, tag: Tag, codec: Codec) -> Tensor {
        let t = TTensor { base: "t".into(), tag, rows, cols, layout: Layout::Rows4, codec };
        let words = (0..t.word_bytes() / 4).map(|_| r.next() as u32).collect();
        let scales = (0..rows).map(|_| (0.5 + r.f()) * 1e-3).collect();
        let signs = (0..cols).map(|_| if r.next() & 1 == 0 { 1 } else { -1 }).collect();
        Tensor { t, words, scales, signs }
    }
    /// The same tensor's words in the rows1 order.
    fn rows1(&self) -> Vec<u32> {
        let t1 = TTensor { layout: Layout::Rows1, ..self.t.clone() };
        let mut w = vec![0u32; self.words.len()];
        for r in 0..self.t.rows {
            for g in 0..self.t.segs() {
                for k in 0..self.t.codec.nw {
                    w[t1.word_index(r, g, k)] = self.words[self.t.word_index(r, g, k)];
                }
            }
        }
        w
    }
}

/// Two tensors of the same input concatenated as the engine places them (rows4 blocks, scales and signs back to
/// back).
fn concat(a: &Tensor, b: &Tensor) -> Tensor {
    let t = TTensor { rows: a.t.rows + b.t.rows, ..a.t.clone() };
    Tensor {
        t,
        words: [&a.words[..], &b.words].concat(),
        scales: [&a.scales[..], &b.scales].concat(),
        signs: [&a.signs[..], &b.signs].concat(),
    }
}

struct Bufs {
    w: Buffer,
    sc: Buffer,
    sg: Buffer,
}
fn bufs(gpu: &Gpu, t: &Tensor) -> Bufs {
    Bufs {
        w: gpu.buffer_from(&t.words).unwrap(),
        sc: gpu.buffer_from(&t.scales).unwrap(),
        sg: gpu.buffer_from(&t.signs).unwrap(),
    }
}

fn build(gpu: &Gpu, insts: Vec<Instance>) -> Vec<Pipeline> {
    specs::build_for(gpu, &insts, &[Tag::C8.codec()]).unwrap()
}

fn run(gpu: &Gpu, p: &Pipeline, args: &[Arg], grid: [usize; 3]) {
    gpu.run(|enc| enc.dispatch(p, args, grid, [256, 1, 1])).unwrap();
}

const RP: usize = 4;
thread_local! {
    /// the accumulation variant under test (template FA: 0 fp16 blocks of 8, 1 f32, 2 canonical)
    static FA: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}
fn fa() -> usize {
    FA.with(|f| f.get())
}
/// runs `f` for every accumulation variant (2: the A1 canonical order)
fn both(f: impl Fn()) {
    for v in [0, 1, 2] {
        FA.with(|c| c.set(v));
        eprintln!("-- FA {v}");
        f();
    }
}
/// rows per threadgroup of the GEMVs (8 RP simdgroup passes of 32 / L rows)
fn rt(k: usize) -> usize {
    8 * RP * (32 / (k / 128).min(32))
}

fn rot_inst(k: usize, nt: usize, xf: usize) -> Instance {
    spec("kC8Rot").instance(&[("K", i(k as i64)), ("NT", i(nt as i64)), ("XF", i(xf as i64))], &[])
}
fn mvn_inst(k: usize, n: usize, n0: usize, r: usize, ck: usize) -> Instance {
    let t =
        [("K", k), ("N", n), ("N0", n0), ("R", r), ("RP", RP), ("CK", ck), ("FA", fa())].map(|(a, v)| (a, i(v as i64)));
    spec("kC8MvN").instance(&t, &[])
}

/// kC8Rot of `rows` rows of x (layout per XF) for the NT sign vectors of `t` -> x' [rows][NT][K] (fp16 bits)
#[allow(clippy::too_many_arguments)]
fn rotate(
    gpu: &Gpu,
    p: &Pipeline,
    b: &Bufs,
    x: &Buffer,
    nw: &Buffer,
    k: usize,
    nt: usize,
    rows: usize,
) -> (Vec<u16>, Vec<f32>) {
    let xr = gpu.buffer(rows * nt * k * 2).unwrap();
    let inv = gpu.buffer(rows * 16).unwrap();
    let args = [Arg::from(x), Arg::from(&b.sg), Arg::from(nw), Arg::from(&xr), Arg::from(&inv)];
    gpu.run(|enc| enc.dispatch(p, &args, [nt * 256, rows, 1], [256, 1, 1])).unwrap();
    (xr.to_vec::<u16>(), inv.to_vec::<f32>())
}

/// kC8MvN of x' rows -> y [R][N]
fn mvn(gpu: &Gpu, p: &Pipeline, b: &Bufs, xr: &[u16], k: usize, n: usize, r: usize) -> Vec<u16> {
    let xb = gpu.buffer_from(xr).unwrap();
    let y = gpu.buffer(r * n * 2).unwrap();
    run(gpu, p, &[Arg::from(&b.w), Arg::from(&b.sc), Arg::from(&xb), Arg::from(&y)], [n.div_ceil(rt(k)) * 256, 1, 1]);
    y.to_vec::<u16>()
}

#[test]
fn c8_rotation_and_gemv() {
    let Some(gpu) = common::gpu() else { return };
    both(|| rotation_and_gemv(&gpu));
}
fn rotation_and_gemv(gpu: &Gpu) {
    let mut r = Rng(8);
    for (k, n, n0, tag) in [
        (2048, 12288, 8192, Tag::C8),
        (4096, 2048, 2048, Tag::C8),
        (8192, 256, 256, Tag::C8),
        (256, 8192, 8192, Tag::C8),
        (512, 2048, 2048, Tag::C8),
        (2048, 1024, 512, Tag::C8),
        (2048, 1024, 1024, Tag::S1),
    ] {
        let name = format!("{tag:?} {n} x {k} (split {n0})");
        let parts: Vec<Tensor> = if n0 < n {
            vec![Tensor::new(&mut r, n0, k, tag), Tensor::new(&mut r, n - n0, k, tag)]
        } else {
            vec![Tensor::new(&mut r, n, k, tag)]
        };
        let t = if parts.len() == 2 { concat(&parts[0], &parts[1]) } else { parts[0].clone() };
        let nt = parts.len();
        let ck = (tag == Tag::S1) as usize;
        let bb = bufs(gpu, &t);
        let ps = build(
            gpu,
            std::iter::once(rot_inst(k, nt, 0)).chain(MVN_R.iter().map(|&rr| mvn_inst(k, n, n0, rr, ck))).collect(),
        );

        // rotation: 3 rows, bit for bit with c8::rotate
        let rows = 3;
        let x = r.h(rows * k, 2.0);
        let xb = gpu.buffer_from(&x).unwrap();
        let (xr, _) = rotate(gpu, &ps[0], &bb, &xb, &xb, k, nt, rows);
        for row in 0..rows {
            for (p, part) in parts.iter().enumerate() {
                let want: Vec<u16> =
                    c8::rotate(&x[row * k..(row + 1) * k], &part.signs).iter().map(|&v| f32_to_f16(v)).collect();
                assert_eq!(xr[(row * nt + p) * k..][..k], want[..], "{name}: x' row {row} tensor {p}");
            }
        }

        // one-hot x': every weight of the chosen columns, bit for bit (value * 1024 * scale)
        let cols = [0, 1, 127, 128, 255, k / 2 + 77, k - 1];
        for &c in &cols {
            let mut oh = vec![0u16; nt * k];
            for p in 0..nt {
                oh[p * k + c] = f32_to_f16(1024.0);
            }
            let y = mvn(gpu, &ps[1], &bb, &oh, k, n, 1);
            let mut bad = 0;
            for row in 0..n {
                let v = t.t.row_values(&t.words, row)[c];
                let want = f32_to_f16(f16_to_f32(v) * 1024.0 * t.scales[row]);
                bad += (y[row] != want) as usize;
            }
            assert_eq!(bad, 0, "{name}: one-hot column {c}");
        }

        // R rows: each row bit-identical with R = 1; R = 1 within rounding of f64
        let y1: Vec<Vec<u16>> = (0..rows).map(|m| mvn(gpu, &ps[1], &bb, &xr_row(&xr, m, nt, k), k, n, 1)).collect();
        for (j, &rr) in MVN_R.iter().enumerate().skip(1) {
            let xs: Vec<u16> = (0..rr).flat_map(|m| xr_row(&xr, m % rows, nt, k)).collect();
            let y = mvn(gpu, &ps[1 + j], &bb, &xs, k, n, rr);
            for m in 0..rr {
                assert_eq!(y[m * n..(m + 1) * n], y1[m % rows][..], "{name}: R = {rr} row {m}");
            }
        }
        let (mut err, mut norm) = (0f64, 0f64);
        for row in (0..n).step_by(7) {
            let v = t.t.row_values(&t.words, row);
            let p = if row < n0 { 0 } else { 1 };
            let want: f64 = t.scales[row] as f64
                * v.iter()
                    .zip(&xr[p * k..(p + 1) * k])
                    .map(|(&a, &b)| f16_to_f32(a) as f64 * f16_to_f32(b) as f64)
                    .sum::<f64>();
            err += (f16_to_f32(y1[0][row]) as f64 - want).powi(2);
            norm += want * want;
        }
        assert!(err <= 1e-6 * norm, "{name}: relative error {}", (err / norm).sqrt());
        eprintln!("{name}: rotation, one-hot weights, R = {MVN_R:?} ok (rel. err {:.1e})", (err / norm).sqrt());
    }
}

/// row counts of the kC8MvN checks (each row bit-identical with R = 1)
const MVN_R: [usize; 8] = [1, 2, 3, 4, 5, 8, 12, 16];

fn xr_row(xr: &[u16], row: usize, nt: usize, k: usize) -> Vec<u16> {
    xr[row * nt * k..(row + 1) * nt * k].to_vec()
}

#[test]
fn c8_fused_decode_kernels() {
    let Some(gpu) = common::gpu() else { return };
    both(|| fused_decode_kernels(&gpu));
}
fn fused_decode_kernels(gpu: &Gpu) {
    let mut r = Rng(88);
    let (h, ns) = (2048usize, 4usize);
    // plain with two tensors (qkv + z; shared gate + up), swiglu (shared down), plain one tensor
    for (k, n, n0, xf) in [(2048, 12288, 8192, 0), (2048, 1024, 512, 0), (512, 2048, 2048, 1), (2048, 8192, 8192, 0)] {
        let name = format!("kC8Mv {n} x {k} XF {xf}");
        let t = if n0 < n {
            concat(&Tensor::new(&mut r, n0, k, Tag::C8), &Tensor::new(&mut r, n - n0, k, Tag::C8))
        } else {
            Tensor::new(&mut r, n, k, Tag::C8)
        };
        let nt = 1 + (n0 < n) as usize;
        let bb = bufs(gpu, &t);
        let tp = [("K", k), ("N", n), ("N0", n0), ("XF", xf), ("RP", RP), ("CK", 8), ("FA", fa())]
            .map(|(a, v)| (a, i(v as i64)));
        let ps = build(gpu, vec![spec("kC8Mv").instance(&tp, &[]), rot_inst(k, nt, xf), mvn_inst(k, n, n0, 1, 0)]);
        let x = r.h(if xf == 1 { 2 * k } else { k }, 3.0);
        let xb = gpu.buffer_from(&x).unwrap();
        let y = gpu.buffer(n * 2).unwrap();
        run(
            gpu,
            &ps[0],
            &[Arg::from(&bb.w), Arg::from(&bb.sc), Arg::from(&bb.sg), Arg::from(&xb), Arg::from(&y)],
            [n.div_ceil(rt(k)) * 256, 1, 1],
        );
        let (xr, _) = rotate(gpu, &ps[1], &bb, &xb, &xb, k, nt, 1);
        assert_eq!(y.to_vec::<u16>(), mvn(gpu, &ps[2], &bb, &xr, k, n, 1), "{name}: fused != rotation + kC8MvN");
        eprintln!("{name}: fused = rotation + kC8MvN");
    }

    // inject: out_proj [2048, 4096]
    let (k, n) = (4096, 2048);
    let t = Tensor::new(&mut r, n, k, Tag::C8);
    let bb = bufs(gpu, &t);
    let tp = [("K", k), ("N", n), ("NS", ns), ("RP", RP), ("CK", 8), ("FA", fa())].map(|(a, v)| (a, i(v as i64)));
    let ps = build(gpu, vec![spec("kC8MvInject").instance(&tp, &[]), rot_inst(k, 1, 0), mvn_inst(k, n, n, 1, 0)]);
    let (x, h0, inj) = (r.h(k, 2.0), r.h(ns * n, 4.0), r.h(ns, 1.0));
    let [xb, h0b, ib] = [&x, &h0, &inj].map(|v| gpu.buffer_from(v).unwrap());
    let hx = gpu.buffer(ns * n * 2).unwrap();
    let args = [&bb.w, &bb.sc, &bb.sg, &xb, &h0b, &ib, &hx].map(Arg::from);
    run(gpu, &ps[0], &args, [n.div_ceil(rt(k)) * 256, 1, 1]);
    let (xr, _) = rotate(gpu, &ps[1], &bb, &xb, &xb, k, 1, 1);
    let y = mvn(gpu, &ps[2], &bb, &xr, k, n, 1);
    let hv = hx.to_vec::<u16>();
    for s in 0..ns {
        for row in 0..n {
            // fp16 product, then fp16 sum (both exact in f32 before one rounding)
            let p = f32_to_f16(f16_to_f32(y[row]) * f16_to_f32(inj[s]));
            let want = f32_to_f16(f16_to_f32(h0[s * n + row]) + f16_to_f32(p));
            assert_eq!(hv[s * n + row], want, "kC8MvInject stream {s} row {row}");
        }
    }
    eprintln!("kC8MvInject: = rotation + kC8MvN + inject");

    // hyper down [256, 8192] with the rms of the streams, then hyper up [8192, 256] + mix
    let (kd, nd) = (ns * h, 256);
    let td = Tensor::new(&mut r, nd, kd, Tag::C8);
    let tu = Tensor::new(&mut r, ns * h, nd, Tag::C8);
    let (bd, bu) = (bufs(gpu, &td), bufs(gpu, &tu));
    let tpu = vec![
        ("K", i(nd as i64)),
        ("H", i(h as i64)),
        ("NS", i(ns as i64)),
        ("COMB", b(true)),
        ("RP", i(RP as i64)),
        ("CK", i(8)),
        ("FA", i(fa() as i64)),
    ];
    let ps = build(
        gpu,
        vec![
            spec("kC8HyperX").instance(&[], &[]),
            rot_inst(kd, 1, 2),
            mvn_inst(kd, nd, nd, 1, 0),
            spec("kC8HyperUp").instance(&tpu, &[]),
            rot_inst(nd, 1, 3),
            mvn_inst(nd, ns * h, ns * h, 1, 0),
        ],
    );
    let (hxv, nwv, biv) = (r.h(ns * h, 3.0), r.h(ns * h, 0.5), r.h(ns, 2.0));
    let [hxb, nwb, bib] = [&hxv, &nwv, &biv].map(|v| gpu.buffer_from(v).unwrap());
    let (dn, inv) = (gpu.buffer(nd * 2).unwrap(), gpu.buffer(16).unwrap());
    // kC8HyperX: the rotation with the spans across the streams first: the same 1/rms, x' up to the last fp16 step
    let xb = gpu.buffer(kd * 2).unwrap();
    gpu.run(|e| e.dispatch(&ps[0], &[&bd.sg, &hxb, &nwb, &xb, &inv].map(Arg::from), [4 * 256, 1, 1], [256, 1, 1]))
        .unwrap();
    let (xr, inv2) = rotate(gpu, &ps[1], &bd, &hxb, &nwb, kd, 1, 1);
    assert_eq!(inv.to_vec::<f32>(), inv2[..4], "kC8HyperX 1/rms");
    let x2 = xb.to_vec::<u16>();
    // (a value near 0 is the difference of large sums: their f32 rounding may be more than its own fp16 step)
    let max = xr.iter().map(|&v| f16_to_f32(v).abs()).fold(0., f32::max);
    for (&a, &b) in x2.iter().zip(&xr) {
        let (fa, fb) = (f16_to_f32(a), f16_to_f32(b));
        assert!((a as i32 - b as i32).abs() <= 1 || (fa - fb).abs() < 2e-6 * max, "kC8HyperX {fa} != rotation {fb}");
    }
    let dnv = mvn(gpu, &ps[2], &bd, &x2, kd, nd, 1);
    gpu.copy(&[(Arg::from(&gpu.buffer_from(&dnv).unwrap()), Arg::from(&dn), nd * 2)]).unwrap();
    // rows of one dispatch: each as alone
    let rows = 3;
    let many = gpu.buffer_from(&[&hxv[..], &r.h(kd, 3.0), &hxv].concat()).unwrap();
    let (xn, invn) = (gpu.buffer(rows * kd * 2).unwrap(), gpu.buffer(rows * 16).unwrap());
    gpu.run(|e| e.dispatch(&ps[0], &[&bd.sg, &many, &nwb, &xn, &invn].map(Arg::from), [4 * 256, rows, 1], [256, 1, 1]))
        .unwrap();
    let xn = xn.to_vec::<u16>();
    assert!(xn[..kd] == x2[..] && xn[2 * kd..] == x2[..], "kC8HyperX: a row depends on the others");
    eprintln!("kC8HyperX: = rotation (rms) within a step, row by row");
    let (mixed, injb) = (gpu.buffer(h * 2).unwrap(), gpu.buffer(ns * 2).unwrap());
    let ct = 8 * RP * (32 / (nd / 128) / ns);
    let args = [&bu.w, &bu.sc, &bu.sg, &dn, &hxb, &nwb, &inv, &bib, &mixed, &injb].map(Arg::from);
    run(gpu, &ps[3], &args, [h.div_ceil(ct) * 256, 1, 1]);
    let (xr, _) = rotate(gpu, &ps[4], &bu, &dn, &dn, nd, 1, 1);
    let up = mvn(gpu, &ps[5], &bu, &xr, nd, ns * h, 1);
    let (mv, invv) = (mixed.to_vec::<u16>(), inv.to_vec::<f32>());
    let sig = |x: f32| 1.0 / (1.0 + (-x).exp());
    let mut worst = 0f32;
    for c in 0..h {
        let mut a = 0f32;
        for s in 0..ns {
            let row = s * h + c;
            let hn = f16_to_f32(f32_to_f16(f16_to_f32(hxv[row]) * invv[s] * (1.0 + f16_to_f32(nwv[row]))));
            a += sig(f16_to_f32(up[row])) * hn;
        }
        let want = a / ns as f32;
        worst = worst.max((f16_to_f32(mv[c]) - want).abs() / want.abs().max(0.05));
    }
    assert!(worst < 2e-2, "kC8HyperUp mix: worst relative error {worst}");
    let iv = injb.to_vec::<u16>();
    for s in 0..ns {
        let want = 2.0 * sig(f16_to_f32(biv[s]) / ns as f32);
        assert!((f16_to_f32(iv[s]) - want).abs() < 2e-3, "inj[{s}]");
    }
    eprintln!("kC8HyperUp: mix within fp16 rounding (worst {worst:.1e})");
}

#[test]
fn c8_rescoring_rows() {
    let Some(gpu) = common::gpu() else { return };
    both(|| rescoring_rows(&gpu));
}
fn rescoring_rows(gpu: &Gpu) {
    let mut r = Rng(5);
    let (k, n, m) = (2048, 4096, 300);
    let t = Tensor::new(&mut r, n, k, Tag::C8);
    let b4 = bufs(gpu, &t);
    let w1 = gpu.buffer_from(&t.rows1()).unwrap();
    let ps = build(
        gpu,
        vec![
            rot_inst(k, 1, 0),
            mvn_inst(k, n, n, 1, 0),
            spec("kC8Rows")
                .instance(&[("K", i(k as i64)), ("M", i(m as i64)), ("CK", i(8)), ("FA", i(fa() as i64))], &[]),
        ],
    );
    let x = r.h(k, 2.0);
    let xb = gpu.buffer_from(&x).unwrap();
    let (xr, _) = rotate(gpu, &ps[0], &b4, &xb, &xb, k, 1, 1);
    let y = mvn(gpu, &ps[1], &b4, &xr, k, n, 1);
    let idx: Vec<i32> = (0..m).map(|j| ((j * 2654435761) % n) as i32).collect();
    let (xrb, ib) = (gpu.buffer_from(&xr).unwrap(), gpu.buffer_from(&idx).unwrap());
    let logits = gpu.buffer_from(&vec![0u16; n]).unwrap();
    let rps = 32 / (k / 128).min(32);
    run(
        gpu,
        &ps[2],
        &[Arg::from(&w1), Arg::from(&b4.sc), Arg::from(&xrb), Arg::from(&ib), Arg::from(&logits)],
        [m.div_ceil(8 * rps) * 256, 1, 1],
    );
    let lv = logits.to_vec::<u16>();
    for &row in &idx {
        assert_eq!(lv[row as usize], y[row as usize], "rows1 row {row}");
    }
    eprintln!("kC8Rows: {m} rows1 rows = kC8MvN");
}

/// kC8Deq (prefill): the fp16 original-domain weights of a two-tensor pair, every row bit for bit with the CPU
/// reference (c8::embed_row: signs * H (value * scale) in f32, one fp16 rounding).
#[test]
fn c8_dequant_rows() {
    use micrinf_engine_metal::prefill::kernels::{build as pf_build, PF_C8_DEQ};
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(17);
    for (k, n0, n1) in [(2048, 512, 512), (256, 64, 0), (8192, 32, 0), (4096, 64, 0)] {
        let a = Tensor::new(&mut r, n0, k, Tag::C8);
        let t = if n1 > 0 { concat(&a, &Tensor::new(&mut r, n1, k, Tag::C8)) } else { a };
        let n = n0 + n1;
        let bb = bufs(&gpu, &t);
        let p = pf_build(&gpu, &[PF_C8_DEQ.instance(&[k as i64, n as i64, n0 as i64, 8])]).unwrap();
        let out = gpu.buffer(n * k * 2).unwrap();
        run(&gpu, &p[0], &[Arg::from(&bb.w), Arg::from(&bb.sc), Arg::from(&bb.sg), Arg::from(&out)], [n * 256, 1, 1]);
        let got = out.to_vec::<u16>();
        for row in 0..n {
            let sg = if row < n0 { &t.signs[..k] } else { &t.signs[k..] };
            let mut want = vec![0u16; k];
            c8::embed_row(&t.t.row_values(&t.words, row), t.scales[row], sg, &mut want);
            assert_eq!(got[row * k..(row + 1) * k], want[..], "{n} x {k}: row {row}");
        }
        eprintln!("kC8Deq {n} x {k}: bit-exact");
    }
}

/// kPfC8Rot bit-exact with c8::rotate (in kC8Nax's column order); kC8Nax (tile configurations below, or
/// C8_NAX_VARIANTS="BM-BN-NSG,...") within half an fp16 ulp (+ 1e-4 |y|max) of an f64 reference on x', also with one
/// x' for both tensors of a pair (shared signs).
#[test]
fn c8_prefill_nax() {
    use micrinf_engine_metal::prefill::kernels::{build as pf_build, PF_C8_NAX, PF_C8_ROT};
    let Some(gpu) = common::gpu() else { return };
    let variants: Vec<Vec<usize>> = std::env::var("C8_NAX_VARIANTS")
        .unwrap_or("64-64-4,128-64-8,64-64-2".into())
        .split(',')
        .map(|v| v.split('-').map(|x| x.parse().unwrap()).collect())
        .collect();
    let mut r = Rng(23);
    // (K, first tensor's rows, second tensor's rows (0: one tensor), chunk rows, pair with shared signs)
    for (k, n0, n1, s, shared) in [
        (2048, 512, 512, 100, false),
        (2048, 512, 256, 100, true),
        (2048, 256, 0, 64, false),
        (8192, 256, 0, 37, false),
        (4096, 2048, 0, 130, false),
        (512, 2048, 0, 70, false),
        (2048, 1024, 0, 300, false),
    ] {
        let a = Tensor::new(&mut r, n0, k, Tag::C8);
        let mut t = if n1 > 0 { concat(&a, &Tensor::new(&mut r, n1, k, Tag::C8)) } else { a };
        if shared {
            let (x0, x1) = t.signs.split_at_mut(k);
            x1.copy_from_slice(x0);
        }
        let (n, nt) = (n0 + n1, 1 + (n1 > 0 && !shared) as usize);
        let bb = bufs(&gpu, &t);
        let xh = r.h(s * k, 1.0);
        let x = gpu.buffer_from(&xh).unwrap();
        let prm = gpu.buffer_from(&[s as i32]).unwrap();
        let parts: Vec<usize> = [n0, n1].into_iter().filter(|&p| p > 0).collect();
        let vals: Vec<Vec<u16>> = (0..n).map(|row| t.t.row_values(&t.words, row)).collect();
        let xr = gpu.buffer(s * nt * k * 2).unwrap();
        let prot = pf_build(&gpu, &[PF_C8_ROT.instance(&[k as i64, nt as i64])]).unwrap();
        gpu.run(|enc| {
            let a = [Arg::from(&x), Arg::from(&bb.sg), Arg::from(&prm), Arg::from(&xr)];
            enc.dispatch(&prot[0], &a, [nt * 256, s, 1], [256, 1, 1])
        })
        .unwrap();
        // x' back in the natural column order: kC8Nax's 64-column blocks of SB segments x QB quads
        let sb = (k / 128).min(16);
        let (qb, nqq) = (16 / sb, 32 / (16 / sb));
        let xq = xr.to_vec::<u16>();
        let mut xg = vec![0u16; xq.len()];
        for (i, &v) in xq.iter().enumerate() {
            let (q, base) = (i % k, i - i % k);
            let (blk, j) = (q / 64, q % 64);
            let c = ((blk / nqq) * sb + j / (4 * qb)) * 128 + (blk % nqq) * 4 * qb + j % (4 * qb);
            xg[base + c] = v;
        }
        for row in 0..s {
            for j in 0..nt {
                let want = c8::rotate(&xh[row * k..(row + 1) * k], &t.signs[j * k..(j + 1) * k]);
                let got = &xg[(row * nt + j) * k..(row * nt + j + 1) * k];
                assert!(got.iter().zip(&want).all(|(&g, &w)| g == f32_to_f16(w)), "kPfC8Rot {n} x {k}: row {row}");
            }
        }
        // f64 reference of every output on the GPU's x'
        let mut want = vec![0f64; s * n];
        for row in 0..s {
            for (o, v) in vals.iter().enumerate() {
                let j = (o >= n0 && nt == 2) as usize;
                let xp = &xg[(row * nt + j) * k..(row * nt + j + 1) * k];
                let acc: f64 = v.iter().zip(xp).map(|(&a, &b)| f16_to_f32(a) as f64 * f16_to_f32(b) as f64).sum();
                want[row * n + o] = acc * t.scales[o] as f64;
            }
        }
        for c in &variants {
            let (bm, bn, nsg) = (c[0], c[1], c[2]);
            if !k.is_multiple_of(512) || parts.iter().any(|p| !p.is_multiple_of(bn)) {
                continue;
            }
            let targs = |rows: usize| [k, rows, n, nt * k, bm, bn, nsg].map(|v| v as i64);
            let mut insts = vec![PF_C8_NAX.instance(&targs(n0))];
            if n1 > 0 && n1 != n0 {
                insts.push(PF_C8_NAX.instance(&targs(n1)));
            }
            let ps = pf_build(&gpu, &insts).unwrap();
            let pn = |p: usize| if p == n0 { &ps[0] } else { &ps[1] };
            let y = gpu.buffer(s * n * 2).unwrap();
            gpu.run(|enc| {
                let mut r0 = 0;
                for (j, &p) in parts.iter().enumerate() {
                    let args = [
                        Arg { buf: &xr, offset: (j % nt) * k * 2 },
                        Arg { buf: &bb.w, offset: r0 * k },
                        Arg { buf: &bb.sc, offset: r0 * 4 },
                        Arg::from(&prm),
                        Arg { buf: &y, offset: r0 * 2 },
                    ];
                    enc.dispatch(pn(p), &args, [(p / bn) * 32 * nsg, s.div_ceil(bm), 1], [32 * nsg, 1, 1])?;
                    r0 += p;
                }
                Ok(())
            })
            .unwrap();
            let yg = y.to_vec::<u16>();
            let (mut worst, mut ymax) = (0f64, 0f64);
            for (i, &w) in want.iter().enumerate() {
                let got = f16_to_f32(yg[i]) as f64;
                ymax = ymax.max(w.abs());
                worst = worst.max((got - w).abs() - w.abs() * 2f64.powi(-11));
            }
            eprintln!(
                "kC8Nax {c:?} {n} x {k}, {s} rows: max |err| beyond half an fp16 ulp {worst:.2e} (|y| <= {ymax:.3})"
            );
            assert!(worst <= ymax * 1e-4, "kC8Nax {c:?} {n} x {k}: error {worst} vs |y| {ymax}");
        }
    }
}

/// A1: kC8Can (the neural accelerators, R rows of x' per pass) gives every row bit for bit what the ALU kernels give
/// with FA 2 (kC8MvN / kC8MvNInject one row at a time): all dense shapes, a fused pair, the stage-1 codec with N % 16 !=
/// 0, row counts 1 .. 40 (partial 16-row blocks).
#[test]
fn c8_canonical_nax_rows() {
    let Some(gpu) = common::gpu() else { return };
    FA.with(|c| c.set(2));
    let mut r = Rng(21);
    let can = |k: usize, n: usize, n0: usize, ck: usize, epi: usize| {
        let t = [("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", epi), ("NS", 4)].map(|(a, v)| (a, i(v as i64)));
        spec("kC8Can").instance(&t, &[])
    };
    for (k, n, n0, tag) in [
        (2048, 12288, 8192, Tag::C8),
        (4096, 2048, 2048, Tag::C8),
        (8192, 256, 256, Tag::C8),
        (256, 8192, 8192, Tag::C8),
        (512, 2048, 2048, Tag::C8),
        (2048, 1000, 1000, Tag::S1),
    ] {
        let name = format!("{tag:?} {n} x {k} (split {n0})");
        let t = if n0 < n {
            concat(&Tensor::new(&mut r, n0, k, tag), &Tensor::new(&mut r, n - n0, k, tag))
        } else {
            Tensor::new(&mut r, n, k, tag)
        };
        let nt = 1 + (n0 < n) as usize;
        let ck = (tag == Tag::S1) as usize;
        let bb = bufs(&gpu, &t);
        let ps = build(&gpu, vec![mvn_inst(k, n, n0, 1, ck), can(k, n, n0, ck, 0)]);
        let rows = 40;
        // x' rows as kC8Rot writes them: fp16 values of a rotated input's magnitude
        let xr = r.h(rows * nt * k, 8.0);
        let want: Vec<Vec<u16>> = (0..rows).map(|m| mvn(&gpu, &ps[0], &bb, &xr_row(&xr, m, nt, k), k, n, 1)).collect();
        let nsg = (k / 128).min(32).min(8);
        for rr in [1usize, 2, 3, 5, 16, 17, 40] {
            let xb = gpu.buffer_from(&xr[..rr * nt * k]).unwrap();
            let nr = gpu.buffer_from(&[rr as i32]).unwrap();
            let y = gpu.buffer(rr * n * 2).unwrap();
            let args = [&bb.w, &bb.sc, &xb, &nr, &nr, &nr, &y].map(Arg::from);
            gpu.run(|enc| enc.dispatch(&ps[1], &args, [32 * nsg, n.div_ceil(16), rr.div_ceil(16)], [32 * nsg, 1, 1]))
                .unwrap();
            let yv = y.to_vec::<u16>();
            for m in 0..rr {
                assert_eq!(yv[m * n..(m + 1) * n], want[m][..], "{name}: kC8Can R = {rr} row {m} != kC8MvN");
            }
        }
        eprintln!("{name}: kC8Can = kC8MvN (FA 2) for R = 1 .. 40");
    }
    // inject (out_proj / o_proj): kC8Can EPI 1 = kC8MvNInject (FA 2) per row
    let (k, n, ns) = (4096, 2048, 4);
    let t = Tensor::new(&mut r, n, k, Tag::C8);
    let bb = bufs(&gpu, &t);
    let tp =
        [("K", k), ("N", n), ("NS", ns), ("R", 1), ("RP", RP), ("CK", 8), ("FA", 2)].map(|(a, v)| (a, i(v as i64)));
    let ps = build(&gpu, vec![spec("kC8MvNInject").instance(&tp, &[]), can(k, n, n, 0, 1)]);
    let rows = 17;
    let (xr, h0, inj) = (r.h(rows * k, 8.0), r.h(rows * ns * n, 4.0), r.h(rows * ns, 1.0));
    let [xb, h0b, ib] = [&xr, &h0, &inj].map(|v| gpu.buffer_from(v).unwrap());
    let mut want = Vec::new();
    for m in 0..rows {
        let x1 = gpu.buffer_from(&xr[m * k..(m + 1) * k]).unwrap();
        let h1 = gpu.buffer_from(&h0[m * ns * n..(m + 1) * ns * n]).unwrap();
        let i1 = gpu.buffer_from(&inj[m * ns..(m + 1) * ns]).unwrap();
        let hx = gpu.buffer(ns * n * 2).unwrap();
        let args = [&bb.w, &bb.sc, &x1, &h1, &i1, &hx].map(Arg::from);
        run(&gpu, &ps[0], &args, [n.div_ceil(rt(k)) * 256, 1, 1]);
        want.extend(hx.to_vec::<u16>());
    }
    let nr = gpu.buffer_from(&[rows as i32]).unwrap();
    let hx = gpu.buffer(rows * ns * n * 2).unwrap();
    let args = [&bb.w, &bb.sc, &xb, &nr, &h0b, &ib, &hx].map(Arg::from);
    gpu.run(|enc| enc.dispatch(&ps[1], &args, [256, n / 16, rows.div_ceil(16)], [256, 1, 1])).unwrap();
    assert_eq!(hx.to_vec::<u16>(), want, "kC8Can EPI 1 != kC8MvNInject");
    eprintln!("kC8Can inject = kC8MvNInject (FA 2), {rows} rows");
}

/// The 3-bit dense tensors (hyper-connection down projections, the stage-1 heads: 384 bits per segment) and a fused pair
/// of two rates (the shared expert's gate_proj at 4 bits and up_proj at 5: CK = the first's bits | the second's << 4):
/// every kernel that splits a pair (kC8MvN, kC8Mv, kC8Can, kC8Deq) gives each tensor's rows what the single-tensor
/// kernel gives, bit for bit; the single tensors against the CPU reference's weights.
#[test]
fn c8_three_bit_and_mixed_rate_pairs() {
    use micrinf_engine_metal::prefill::kernels::{build as pf_build, PF_C8_DEQ};
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(31);
    let can = |k: usize, n: usize, n0: usize, ck: usize| {
        let t = [("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", 0), ("NS", 4)].map(|(a, v)| (a, i(v as i64)));
        spec("kC8Can").instance(&t, &[])
    };
    let k = 2048;
    // single 3-bit tensors (hyper down 256 x 8192, a head with N % 16 != 0) in the dense kernels, one-hot weights
    for (kk, n, tag) in [(8192, 256, Tag::C5), (2048, 1000, Tag::S1)] {
        let t = Tensor::with_codec(&mut r, n, kk, tag, c5_codec(3));
        let bb = bufs(&gpu, &t);
        FA.with(|c| c.set(2));
        let ps = build(&gpu, vec![mvn_inst(kk, n, n, 1, 3), can(kk, n, n, 3)]);
        for c in [0, 127, 128, kk / 2 + 77, kk - 1] {
            let mut oh = vec![0u16; kk];
            oh[c] = f32_to_f16(1024.0);
            let y = mvn(&gpu, &ps[0], &bb, &oh, kk, n, 1);
            let nsg = (kk / 128).min(32).min(8);
            let xb = gpu.buffer_from(&oh).unwrap();
            let nr = gpu.buffer_from(&[1i32]).unwrap();
            let yc = gpu.buffer(n * 2).unwrap();
            let args = [&bb.w, &bb.sc, &xb, &nr, &nr, &nr, &yc].map(Arg::from);
            gpu.run(|enc| enc.dispatch(&ps[1], &args, [32 * nsg, n.div_ceil(16), 1], [32 * nsg, 1, 1])).unwrap();
            assert_eq!(yc.to_vec::<u16>(), y, "{tag:?} 3 bits {n} x {kk}: kC8Can != kC8MvN, column {c}");
            for row in 0..n {
                let want = f32_to_f16(f16_to_f32(t.t.row_values(&t.words, row)[c]) * 1024.0 * t.scales[row]);
                assert_eq!(y[row], want, "{tag:?} 3 bits {n} x {kk}: one-hot column {c} row {row}");
            }
        }
        eprintln!("{tag:?} 3 bits {n} x {kk}: one-hot weights ok (kC8MvN, kC8Can)");
    }
    // the pairs: (first bits, second bits)
    let (n0, n1) = (512, 512);
    let n = n0 + n1;
    for (b1, b2) in [(4, 5), (3, 4), (5, 3), (4, 6)] {
        let name = format!("pair {b1} + {b2} bits {n} x {k}");
        let (a, c) = (
            Tensor::with_codec(&mut r, n0, k, Tag::C5, c5_codec(b1)),
            Tensor::with_codec(&mut r, n1, k, Tag::C5, c5_codec(b2)),
        );
        let t = Tensor {
            t: TTensor { rows: n, ..a.t.clone() },
            words: [&a.words[..], &c.words].concat(),
            scales: [&a.scales[..], &c.scales].concat(),
            signs: [&a.signs[..], &c.signs].concat(),
        };
        let ck = b1 | b2 << 4;
        let (bm, ba, bc) = (bufs(&gpu, &t), bufs(&gpu, &a), bufs(&gpu, &c));
        for fa_v in [0, 1, 2] {
            FA.with(|f| f.set(fa_v));
            let tp = [("K", k), ("N", n), ("N0", n0), ("XF", 0), ("RP", RP), ("CK", ck), ("FA", fa())]
                .map(|(a, v)| (a, i(v as i64)));
            let rows = [1usize, 3, 16];
            let mut insts = vec![spec("kC8Mv").instance(&tp, &[]), rot_inst(k, 2, 0)];
            for &rr in &rows {
                insts.extend([mvn_inst(k, n, n0, rr, ck), mvn_inst(k, n0, n0, rr, b1), mvn_inst(k, n1, n1, rr, b2)]);
            }
            let ps = build(&gpu, insts);
            for (j, &rr) in rows.iter().enumerate() {
                let xr = r.h(rr * 2 * k, 8.0);
                let y = mvn(&gpu, &ps[2 + 3 * j], &bm, &xr, k, n, rr);
                let part =
                    |p: usize| -> Vec<u16> { (0..rr).flat_map(|m| xr[(m * 2 + p) * k..][..k].to_vec()).collect() };
                let ya = mvn(&gpu, &ps[3 + 3 * j], &ba, &part(0), k, n0, rr);
                let yc = mvn(&gpu, &ps[4 + 3 * j], &bc, &part(1), k, n1, rr);
                for m in 0..rr {
                    assert_eq!(
                        y[m * n..m * n + n0],
                        ya[m * n0..(m + 1) * n0],
                        "{name} FA {fa_v} R {rr} row {m}: first"
                    );
                    assert_eq!(
                        y[m * n + n0..(m + 1) * n],
                        yc[m * n1..(m + 1) * n1],
                        "{name} FA {fa_v} R {rr} row {m}: second"
                    );
                }
            }
            // kC8Mv = rotation + kC8MvN
            let x = r.h(k, 3.0);
            let xb = gpu.buffer_from(&x).unwrap();
            let yv = gpu.buffer(n * 2).unwrap();
            run(
                &gpu,
                &ps[0],
                &[Arg::from(&bm.w), Arg::from(&bm.sc), Arg::from(&bm.sg), Arg::from(&xb), Arg::from(&yv)],
                [n.div_ceil(rt(k)) * 256, 1, 1],
            );
            let (xr, _) = rotate(&gpu, &ps[1], &bm, &xb, &xb, k, 2, 1);
            assert_eq!(
                yv.to_vec::<u16>(),
                mvn(&gpu, &ps[2], &bm, &xr, k, n, 1),
                "{name} FA {fa_v}: kC8Mv != rotation + kC8MvN"
            );
        }
        // the one-hot weights of the pair against the CPU reference (each part's own codec)
        FA.with(|f| f.set(0));
        let ps = build(&gpu, vec![mvn_inst(k, n, n0, 1, ck)]);
        for col in [0, 127, 1000, k - 1] {
            let mut oh = vec![0u16; 2 * k];
            oh[col] = f32_to_f16(1024.0);
            oh[k + col] = f32_to_f16(1024.0);
            let y = mvn(&gpu, &ps[0], &bm, &oh, k, n, 1);
            for row in 0..n {
                let (tt, rr) = if row < n0 { (&a, row) } else { (&c, row - n0) };
                let want = f32_to_f16(f16_to_f32(tt.t.row_values(&tt.words, rr)[col]) * 1024.0 * tt.scales[rr]);
                assert_eq!(y[row], want, "{name}: one-hot column {col} row {row}");
            }
        }
        // kC8Can (the matrix units, FA 2) = kC8MvN on the same pair
        FA.with(|f| f.set(2));
        let ps = build(&gpu, vec![mvn_inst(k, n, n0, 1, ck), can(k, n, n0, ck)]);
        let rows = 19;
        let xr = r.h(rows * 2 * k, 8.0);
        let nsg = (k / 128).min(32).min(8);
        let xb = gpu.buffer_from(&xr).unwrap();
        let nr = gpu.buffer_from(&[rows as i32]).unwrap();
        let y = gpu.buffer(rows * n * 2).unwrap();
        let args = [&bm.w, &bm.sc, &xb, &nr, &nr, &nr, &y].map(Arg::from);
        gpu.run(|enc| enc.dispatch(&ps[1], &args, [32 * nsg, n.div_ceil(16), rows.div_ceil(16)], [32 * nsg, 1, 1]))
            .unwrap();
        let yv = y.to_vec::<u16>();
        for m in 0..rows {
            let want = mvn(&gpu, &ps[0], &bm, &xr_row(&xr, m, 2, k), k, n, 1);
            assert_eq!(yv[m * n..(m + 1) * n], want[..], "{name}: kC8Can row {m} != kC8MvN");
        }
        // kC8Deq: the fp16 original-domain rows, each part with its own codec
        let p = pf_build(&gpu, &[PF_C8_DEQ.instance(&[k as i64, n as i64, n0 as i64, ck as i64])]).unwrap();
        let out = gpu.buffer(n * k * 2).unwrap();
        run(&gpu, &p[0], &[Arg::from(&bm.w), Arg::from(&bm.sc), Arg::from(&bm.sg), Arg::from(&out)], [n * 256, 1, 1]);
        let got = out.to_vec::<u16>();
        for row in 0..n {
            let (tt, rr) = if row < n0 { (&a, row) } else { (&c, row - n0) };
            let mut want = vec![0u16; k];
            c8::embed_row(&tt.t.row_values(&tt.words, rr), tt.scales[rr], &tt.signs, &mut want);
            assert_eq!(got[row * k..(row + 1) * k], want[..], "{name}: kC8Deq row {row}");
        }
        eprintln!("{name}: kC8MvN, kC8Mv, kC8Can, kC8Deq = the single tensors");
    }
}
