//! Dense projections: the trellis tensors, then the fp16 linears.
//!
//! Trellis dense tensor kernels (kernels/dense.metal) on random tensors of the model's shapes against the CPU reference
//! (src/c8.rs; bit-exact with the reference encoder's vectors, formats/reference_vectors.rs):
//! * dense_trellis_rotate: x' = H (signs * x) bit for bit with trellis::rotate (fp16 x', every row and tensor);
//! * dense_trellis_matvec_rows: one-hot x' read every weight of chosen columns back bit for bit (C8 and the stage-1
//!   codec); R = 2..16 rows bit-identical per row with R = 1; random x' within rounding of an f64 reference;
//! * the fused decode kernels (dense_trellis_matvec plain / swiglu with two tensors, dense_trellis_matvec_inject,
//!   hyper_down_rotate + dense_trellis_matvec_rows, hyper_up_mix) are bit-identical with dense_trellis_rotate +
//!   dense_trellis_matvec_rows (+ the epilogue's fp16 ops on the CPU; hyper_up_mix's mix within fp16 rounding);
//! * head_rescore (rows1) bit-identical with dense_trellis_matvec_rows on the same rows (rows4);
//! * prefill: dense_trellis_decode_prefill bit-exact with trellis::embed_row; dense_trellis_rotate_prefill bit-exact with trellis::rotate (row count from prm); dense_trellis_matmul_prefill_nax
//!   (NAX GEMM on x', fused pairs, row counts not a multiple of the tile) within fp16 output rounding of an f64
//!   reference.
//!
//! A1 INT8 linears: dense_int8_matvec_rows_nax (neural accelerators, MB blocks of 16 rows, group-partials order ORD 1)
//! at every row count and its ALU twin dense_int8_matvec_rows at 1 / 2 rows give every (row, output) the same bits;
//! plain inputs also against a CPU emulation of the canonical order (seg_canon's order per 128-group, group partials
//! added in order from 0).
use crate::common;
use crate::common::Rng;
use crate::{run, same};
use micrinf_engine_metal::device::gpu::{Arg, Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::{self, b, i, spec, Instance};
use micrinf_engine_metal::qwen4::weights::codec::{Codebook, Codec, Inst3Consts, RATE_BITS};
use micrinf_engine_metal::qwen4::weights::trellis::{self, Layout, TTensor, Tag};
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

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
        let signs = crate::signs(r, cols);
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
    spec("dense_trellis_rotate").instance(&[("K", i(k as i64)), ("NT", i(nt as i64)), ("XF", i(xf as i64))], &[])
}

fn mvn_inst(k: usize, n: usize, n0: usize, r: usize, ck: usize) -> Instance {
    let t =
        [("K", k), ("N", n), ("N0", n0), ("R", r), ("RP", RP), ("CK", ck), ("FA", fa())].map(|(a, v)| (a, i(v as i64)));
    spec("dense_trellis_matvec_rows").instance(&t, &[])
}

/// dense_trellis_rotate of `rows` rows of x (layout per XF) for the NT sign vectors of `t` -> x' [rows][NT][K] (fp16
/// bits)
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

/// dense_trellis_matvec_rows of x' rows -> y [R][N]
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

        // rotation: 3 rows, bit for bit with trellis::rotate
        let rows = 3;
        let x = r.h(rows * k, 2.0);
        let xb = gpu.buffer_from(&x).unwrap();
        let (xr, _) = rotate(gpu, &ps[0], &bb, &xb, &xb, k, nt, rows);
        for row in 0..rows {
            for (p, part) in parts.iter().enumerate() {
                let want: Vec<u16> =
                    trellis::rotate(&x[row * k..(row + 1) * k], &part.signs).iter().map(|&v| f32_to_f16(v)).collect();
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

/// row counts of the dense_trellis_matvec_rows checks (each row bit-identical with R = 1)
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
        let name = format!("dense_trellis_matvec {n} x {k} XF {xf}");
        let t = if n0 < n {
            concat(&Tensor::new(&mut r, n0, k, Tag::C8), &Tensor::new(&mut r, n - n0, k, Tag::C8))
        } else {
            Tensor::new(&mut r, n, k, Tag::C8)
        };
        let nt = 1 + (n0 < n) as usize;
        let bb = bufs(gpu, &t);
        let tp = [("K", k), ("N", n), ("N0", n0), ("XF", xf), ("RP", RP), ("CK", 8), ("FA", fa())]
            .map(|(a, v)| (a, i(v as i64)));
        let ps = build(
            gpu,
            vec![spec("dense_trellis_matvec").instance(&tp, &[]), rot_inst(k, nt, xf), mvn_inst(k, n, n0, 1, 0)],
        );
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
        assert_eq!(
            y.to_vec::<u16>(),
            mvn(gpu, &ps[2], &bb, &xr, k, n, 1),
            "{name}: fused != rotation + dense_trellis_matvec_rows"
        );
        eprintln!("{name}: fused = rotation + dense_trellis_matvec_rows");
    }

    // inject: out_proj [2048, 4096]
    let (k, n) = (4096, 2048);
    let t = Tensor::new(&mut r, n, k, Tag::C8);
    let bb = bufs(gpu, &t);
    let tp = [("K", k), ("N", n), ("NS", ns), ("RP", RP), ("CK", 8), ("FA", fa())].map(|(a, v)| (a, i(v as i64)));
    let ps = build(
        gpu,
        vec![spec("dense_trellis_matvec_inject").instance(&tp, &[]), rot_inst(k, 1, 0), mvn_inst(k, n, n, 1, 0)],
    );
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
            assert_eq!(hv[s * n + row], want, "dense_trellis_matvec_inject stream {s} row {row}");
        }
    }
    eprintln!("dense_trellis_matvec_inject: = rotation + dense_trellis_matvec_rows + inject");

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
            spec("hyper_down_rotate").instance(&[], &[]),
            rot_inst(kd, 1, 2),
            mvn_inst(kd, nd, nd, 1, 0),
            spec("hyper_up_mix").instance(&tpu, &[]),
            rot_inst(nd, 1, 3),
            mvn_inst(nd, ns * h, ns * h, 1, 0),
        ],
    );
    let (hxv, nwv, biv) = (r.h(ns * h, 3.0), r.h(ns * h, 0.5), r.h(ns, 2.0));
    let [hxb, nwb, bib] = [&hxv, &nwv, &biv].map(|v| gpu.buffer_from(v).unwrap());
    let (dn, inv) = (gpu.buffer(nd * 2).unwrap(), gpu.buffer(16).unwrap());
    // hyper_down_rotate: the rotation with the spans across the streams first: the same 1/rms, x' up to the last fp16
    // step
    let xb = gpu.buffer(kd * 2).unwrap();
    gpu.run(|e| e.dispatch(&ps[0], &[&bd.sg, &hxb, &nwb, &xb, &inv].map(Arg::from), [4 * 256, 1, 1], [256, 1, 1]))
        .unwrap();
    let (xr, inv2) = rotate(gpu, &ps[1], &bd, &hxb, &nwb, kd, 1, 1);
    assert_eq!(inv.to_vec::<f32>(), inv2[..4], "hyper_down_rotate 1/rms");
    let x2 = xb.to_vec::<u16>();
    // (a value near 0 is the difference of large sums: their f32 rounding may be more than its own fp16 step)
    let max = xr.iter().map(|&v| f16_to_f32(v).abs()).fold(0., f32::max);
    for (&a, &b) in x2.iter().zip(&xr) {
        let (fa, fb) = (f16_to_f32(a), f16_to_f32(b));
        assert!(
            (a as i32 - b as i32).abs() <= 1 || (fa - fb).abs() < 2e-6 * max,
            "hyper_down_rotate {fa} != rotation {fb}"
        );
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
    assert!(xn[..kd] == x2[..] && xn[2 * kd..] == x2[..], "hyper_down_rotate: a row depends on the others");
    eprintln!("hyper_down_rotate: = rotation (rms) within a step, row by row");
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
    assert!(worst < 2e-2, "hyper_up_mix mix: worst relative error {worst}");
    let iv = injb.to_vec::<u16>();
    for s in 0..ns {
        let want = 2.0 * sig(f16_to_f32(biv[s]) / ns as f32);
        assert!((f16_to_f32(iv[s]) - want).abs() < 2e-3, "inj[{s}]");
    }
    eprintln!("hyper_up_mix: mix within fp16 rounding (worst {worst:.1e})");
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
            spec("head_rescore")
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
    eprintln!("head_rescore: {m} rows1 rows = dense_trellis_matvec_rows");
}

/// dense_trellis_decode_prefill (prefill): the fp16 original-domain weights of a two-tensor pair, every row bit for bit
/// with the CPU reference (trellis::embed_row: signs * H (value * scale) in f32, one fp16 rounding).
#[test]
fn c8_dequant_rows() {
    use micrinf_engine_metal::qwen4::specs::prefill::{build as pf_build, DENSE_TRELLIS_DECODE_PREFILL};
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(17);
    for (k, n0, n1) in [(2048, 512, 512), (256, 64, 0), (8192, 32, 0), (4096, 64, 0)] {
        let a = Tensor::new(&mut r, n0, k, Tag::C8);
        let t = if n1 > 0 { concat(&a, &Tensor::new(&mut r, n1, k, Tag::C8)) } else { a };
        let n = n0 + n1;
        let bb = bufs(&gpu, &t);
        let p = pf_build(&gpu, &[DENSE_TRELLIS_DECODE_PREFILL.instance(&[k as i64, n as i64, n0 as i64, 8])]).unwrap();
        let out = gpu.buffer(n * k * 2).unwrap();
        run(&gpu, &p[0], &[Arg::from(&bb.w), Arg::from(&bb.sc), Arg::from(&bb.sg), Arg::from(&out)], [n * 256, 1, 1]);
        let got = out.to_vec::<u16>();
        for row in 0..n {
            let sg = if row < n0 { &t.signs[..k] } else { &t.signs[k..] };
            let mut want = vec![0u16; k];
            trellis::embed_row(&t.t.row_values(&t.words, row), t.scales[row], sg, &mut want);
            assert_eq!(got[row * k..(row + 1) * k], want[..], "{n} x {k}: row {row}");
        }
        eprintln!("dense_trellis_decode_prefill {n} x {k}: bit-exact");
    }
}

/// dense_trellis_rotate_prefill bit-exact with trellis::rotate (in dense_trellis_matmul_prefill_nax's column order); dense_trellis_matmul_prefill_nax (tile configurations `NAX_VARIANTS`) within half an fp16 ulp (+ 1e-4 |y|max) of an f64 reference on x', also with one
/// x' for both tensors of a pair (shared signs), in every codec of the dense tensors (3 .. 8 bits, pairs of two rates).
/// The tile configurations BM-BN-NSG of dense_trellis_matmul_prefill_nax that are tested.
const NAX_VARIANTS: &str = "64-64-4,128-64-8,64-64-2";

#[test]
fn c8_prefill_nax() {
    use micrinf_engine_metal::qwen4::specs::prefill::{
        build as pf_build, DENSE_TRELLIS_MATMUL_PREFILL_NAX, DENSE_TRELLIS_ROTATE_PREFILL,
    };
    let Some(gpu) = common::gpu() else { return };
    // tile configurations BM-BN-NSG
    let variants: Vec<Vec<usize>> =
        NAX_VARIANTS.split(',').map(|v| v.split('-').map(|x| x.parse().unwrap()).collect()).collect();
    let mut r = Rng(23);
    // the codec of CK `bits` (the prefill library's DenseCodec)
    let codec = |bits: usize| match bits {
        8 => (Tag::C8, Tag::C8.codec()),
        4 => (Tag::S1, Tag::S1.codec()),
        7 => (Tag::C8, Codec::tail(8, Codebook::Inst3(Inst3Consts::C8))),
        b => (Tag::C5, c5_codec(b)),
    };
    // (K, first tensor's rows, second tensor's rows (0: one tensor), chunk rows, pair with shared signs, bits of the
    // first and the second tensor)
    for (k, n0, n1, s, shared, b0, b1) in [
        (2048, 512, 512, 100, false, 8, 8),
        (2048, 512, 256, 100, true, 8, 8),
        (2048, 256, 0, 64, false, 8, 8),
        (8192, 256, 0, 37, false, 8, 8),
        (4096, 2048, 0, 130, false, 8, 8),
        (512, 2048, 0, 70, false, 8, 8),
        (2048, 1024, 0, 300, false, 8, 8),
        (2048, 512, 0, 100, false, 3, 3),
        (4096, 2048, 0, 130, false, 4, 4),
        (2048, 256, 0, 64, false, 5, 5),
        (8192, 256, 0, 37, false, 6, 6),
        (2048, 1024, 0, 300, false, 7, 7),
        (512, 2048, 0, 70, false, 3, 3),
        (2048, 512, 512, 100, false, 4, 5),
        (2048, 512, 256, 100, true, 5, 3),
        (2048, 512, 512, 130, false, 4, 6),
        // K = 512 at every whole-bit codec (7 bits: the trellis_quad_w branch), K = 1024 at 7 bits
        (512, 2048, 0, 70, false, 4, 4),
        (512, 2048, 0, 70, false, 5, 5),
        (512, 2048, 0, 70, false, 6, 6),
        (512, 2048, 0, 70, false, 7, 7),
        (1024, 2048, 0, 70, false, 7, 7),
        // one and two rows, and NATIVE_ROWS (the most rows the native route reads)
        (2048, 512, 0, 1, false, 8, 8),
        (2048, 512, 0, 2, false, 6, 6),
        (2048, 512, 512, 512, false, 7, 5),
    ] {
        let (ta, ca) = codec(b0);
        let a = Tensor::with_codec(&mut r, n0, k, ta, ca);
        let c = (n1 > 0).then(|| {
            let (tc, cc) = codec(b1);
            Tensor::with_codec(&mut r, n1, k, tc, cc)
        });
        // values of every row from its own tensor
        let mut vals: Vec<Vec<u16>> = (0..n0).map(|row| a.t.row_values(&a.words, row)).collect();
        if let Some(c) = &c {
            vals.extend((0..n1).map(|row| c.t.row_values(&c.words, row)));
        }
        let mut t = match &c {
            Some(c) => concat(&a, c),
            None => a,
        };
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
        let xr = gpu.buffer(s * nt * k * 2).unwrap();
        let prot = pf_build(&gpu, &[DENSE_TRELLIS_ROTATE_PREFILL.instance(&[k as i64, nt as i64])]).unwrap();
        gpu.run(|enc| {
            let a = [Arg::from(&x), Arg::from(&bb.sg), Arg::from(&prm), Arg::from(&xr)];
            enc.dispatch(&prot[0], &a, [nt * 256, s, 1], [256, 1, 1])
        })
        .unwrap();
        // x' back in the natural column order: dense_trellis_matmul_prefill_nax's 64-column blocks of SB segments x QB
        // quads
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
                let want = trellis::rotate(&xh[row * k..(row + 1) * k], &t.signs[j * k..(j + 1) * k]);
                let got = &xg[(row * nt + j) * k..(row * nt + j + 1) * k];
                assert!(
                    got.iter().zip(&want).all(|(&g, &w)| g == f32_to_f16(w)),
                    "dense_trellis_rotate_prefill {n} x {k}: row {row}"
                );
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
            let targs = |rows: usize, bits: usize| [k, rows, n, nt * k, bm, bn, nsg, bits].map(|v| v as i64);
            let mut insts = vec![DENSE_TRELLIS_MATMUL_PREFILL_NAX.instance(&targs(n0, b0))];
            let second = n1 > 0 && (n1, b1) != (n0, b0);
            if second {
                insts.push(DENSE_TRELLIS_MATMUL_PREFILL_NAX.instance(&targs(n1, b1)));
            }
            let ps = pf_build(&gpu, &insts).unwrap();
            let y = gpu.buffer(s * n * 2).unwrap();
            gpu.run(|enc| {
                let mut r0 = 0;
                for (j, &p) in parts.iter().enumerate() {
                    let args = [
                        Arg { buf: &xr, offset: (j % nt) * k * 2 },
                        Arg { buf: &bb.w, offset: r0 * k * b0 / 8 },
                        Arg { buf: &bb.sc, offset: r0 * 4 },
                        Arg::from(&prm),
                        Arg { buf: &y, offset: r0 * 2 },
                    ];
                    enc.dispatch(
                        &ps[j * second as usize],
                        &args,
                        [(p / bn) * 32 * nsg, s.div_ceil(bm), 1],
                        [32 * nsg, 1, 1],
                    )?;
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
            let what = format!("dense_trellis_matmul_prefill_nax {c:?} {n} x {k} ({b0} + {b1} bits)");
            eprintln!("{what}, {s} rows: max |err| beyond half an fp16 ulp {worst:.2e} (|y| <= {ymax:.3})");
            assert!(worst <= ymax * 1e-4, "{what}: error {worst} vs |y| {ymax}");
        }
    }
}

/// A1: dense_trellis_matvec_rows_nax (the neural accelerators, R rows of x' per pass) gives every row bit for bit what
/// the ALU kernels give with FA 2 (dense_trellis_matvec_rows / dense_trellis_matvec_rows_inject one row at a time): all
/// dense shapes, a fused pair, the stage-1 codec with N % 16 != 0, row counts 1 .. 40 (partial 16-row blocks).
#[test]
fn c8_canonical_nax_rows() {
    let Some(gpu) = common::gpu() else { return };
    FA.with(|c| c.set(2));
    let mut r = Rng(21);
    let can = |k: usize, n: usize, n0: usize, ck: usize, epi: usize| {
        let t = [("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", epi), ("NS", 4)].map(|(a, v)| (a, i(v as i64)));
        spec("dense_trellis_matvec_rows_nax").instance(&t, &[])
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
        // x' rows as dense_trellis_rotate writes them: fp16 values of a rotated input's magnitude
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
                assert_eq!(
                    yv[m * n..(m + 1) * n],
                    want[m][..],
                    "{name}: dense_trellis_matvec_rows_nax R = {rr} row {m} != dense_trellis_matvec_rows"
                );
            }
        }
        eprintln!("{name}: dense_trellis_matvec_rows_nax = dense_trellis_matvec_rows (FA 2) for R = 1 .. 40");
    }
    // inject (out_proj / o_proj): dense_trellis_matvec_rows_nax EPI 1 = dense_trellis_matvec_rows_inject (FA 2) per row
    let (k, n, ns) = (4096, 2048, 4);
    let t = Tensor::new(&mut r, n, k, Tag::C8);
    let bb = bufs(&gpu, &t);
    let tp =
        [("K", k), ("N", n), ("NS", ns), ("R", 1), ("RP", RP), ("CK", 8), ("FA", 2)].map(|(a, v)| (a, i(v as i64)));
    let ps = build(&gpu, vec![spec("dense_trellis_matvec_rows_inject").instance(&tp, &[]), can(k, n, n, 0, 1)]);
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
    assert_eq!(hx.to_vec::<u16>(), want, "dense_trellis_matvec_rows_nax EPI 1 != dense_trellis_matvec_rows_inject");
    eprintln!("dense_trellis_matvec_rows_nax inject = dense_trellis_matvec_rows_inject (FA 2), {rows} rows");
}

/// The 3-bit dense tensors (hyper-connection down projections, the stage-1 heads: 384 bits per segment), the 7-bit ones
/// (a few projections of the 2.5-bit model) and a fused pair
/// of two rates (the shared expert's gate_proj at 4 bits and up_proj at 5: CK = the first's bits | the second's << 4):
/// every kernel that splits a pair (dense_trellis_matvec_rows, dense_trellis_matvec, dense_trellis_matvec_rows_nax,
/// dense_trellis_decode_prefill) gives each tensor's rows what the single-tensor kernel gives, bit for bit; the single
/// tensors against the CPU reference's weights.
#[test]
fn c8_three_bit_and_mixed_rate_pairs() {
    use micrinf_engine_metal::qwen4::specs::prefill::{build as pf_build, DENSE_TRELLIS_DECODE_PREFILL};
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(31);
    let can = |k: usize, n: usize, n0: usize, ck: usize| {
        let t = [("K", k), ("N", n), ("N0", n0), ("CK", ck), ("EPI", 0), ("NS", 4)].map(|(a, v)| (a, i(v as i64)));
        spec("dense_trellis_matvec_rows_nax").instance(&t, &[])
    };
    let k = 2048;
    // single 3-bit tensors (hyper down 256 x 8192, a head with N % 16 != 0) and a 7-bit one in the dense kernels,
    // one-hot weights
    let c8_7 = Codec::tail(8, Codebook::Inst3(Inst3Consts::C8));
    assert_eq!(c8_7.nb, 7 * 128);
    for (kk, n, tag, bits, codec) in
        [(8192, 256, Tag::C5, 3, c5_codec(3)), (2048, 1000, Tag::S1, 3, c5_codec(3)), (2048, 1024, Tag::C8, 7, c8_7)]
    {
        let t = Tensor::with_codec(&mut r, n, kk, tag, codec);
        let bb = bufs(&gpu, &t);
        FA.with(|c| c.set(2));
        let ps = build(&gpu, vec![mvn_inst(kk, n, n, 1, bits), can(kk, n, n, bits)]);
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
            assert_eq!(yc.to_vec::<u16>(), y, "{tag:?} {bits} bits {n} x {kk}: dense_trellis_matvec_rows_nax != dense_trellis_matvec_rows, column {c}");
            for row in 0..n {
                let want = f32_to_f16(f16_to_f32(t.t.row_values(&t.words, row)[c]) * 1024.0 * t.scales[row]);
                assert_eq!(y[row], want, "{tag:?} {bits} bits {n} x {kk}: one-hot column {c} row {row}");
            }
        }
        eprintln!("{tag:?} {bits} bits {n} x {kk}: one-hot weights ok (dense_trellis_matvec_rows, dense_trellis_matvec_rows_nax)");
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
            let mut insts = vec![spec("dense_trellis_matvec").instance(&tp, &[]), rot_inst(k, 2, 0)];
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
            // dense_trellis_matvec = rotation + dense_trellis_matvec_rows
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
                "{name} FA {fa_v}: dense_trellis_matvec != rotation + dense_trellis_matvec_rows"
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
        // dense_trellis_matvec_rows_nax (the matrix units, FA 2) = dense_trellis_matvec_rows on the same pair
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
            assert_eq!(
                yv[m * n..(m + 1) * n],
                want[..],
                "{name}: dense_trellis_matvec_rows_nax row {m} != dense_trellis_matvec_rows"
            );
        }
        // dense_trellis_decode_prefill: the fp16 original-domain rows, each part with its own codec
        let p = pf_build(&gpu, &[DENSE_TRELLIS_DECODE_PREFILL.instance(&[k as i64, n as i64, n0 as i64, ck as i64])])
            .unwrap();
        let out = gpu.buffer(n * k * 2).unwrap();
        run(&gpu, &p[0], &[Arg::from(&bm.w), Arg::from(&bm.sc), Arg::from(&bm.sg), Arg::from(&out)], [n * 256, 1, 1]);
        let got = out.to_vec::<u16>();
        for row in 0..n {
            let (tt, rr) = if row < n0 { (&a, row) } else { (&c, row - n0) };
            let mut want = vec![0u16; k];
            trellis::embed_row(&tt.t.row_values(&tt.words, rr), tt.scales[rr], &tt.signs, &mut want);
            assert_eq!(got[row * k..(row + 1) * k], want[..], "{name}: dense_trellis_decode_prefill row {row}");
        }
        eprintln!("{name}: dense_trellis_matvec_rows, dense_trellis_matvec, dense_trellis_matvec_rows_nax, dense_trellis_decode_prefill = the single tensors");
    }
}

/// CPU canonical order: y[m][n] for weights wh (fp16 [N][K]) and x (fp16 [R][K])
fn cpu(wh: &[u16], x: &[u16], k: usize, m: usize, row: usize) -> u16 {
    let g = k / 128;
    let mut total = 0.0f32;
    for gi in 0..g {
        let w = |e: usize| f16_to_f32(wh[row * k + 128 * gi + e]);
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

fn check(gpu: &Gpu, k: usize, n: usize, xm: i64, epi: i64) {
    let mut r = Rng(k as u64 * 31 + n as u64 + xm as u64 * 7 + epi as u64);
    let rmax = 40usize;
    let g = k / 128;
    let xs = if xm == 1 { 2 * k } else { k };
    let x: Vec<u16> = (0..rmax * xs).map(|_| f32_to_f16(r.sym() * 2.0)).collect();
    let a0: Vec<u16> = (0..rmax * 4 * n).map(|_| f32_to_f16(r.sym())).collect();
    let a1: Vec<u16> = (0..rmax * 4).map(|_| f32_to_f16(r.sym())).collect();
    let wh: Vec<u16> = (0..n * k).map(|_| f32_to_f16(r.sym() * 0.2)).collect();
    let (wb, xb) = (gpu.buffer_from(&wh).unwrap(), gpu.buffer_from(&x).unwrap());
    // (the kernels take the scales and biases of INT8 weights, which they do not read)
    let none = gpu.buffer(16).unwrap();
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
        ]
    };
    let ta = |nr: i64| vec![("K", i(k as i64)), ("N", i(n as i64)), ("XM", i(xm)), ("EPI", i(epi)), ("NR", i(nr))];
    let insts = vec![
        spec("dense_int8_matvec_rows_nax").instance(&t(1), &[]),
        spec("dense_int8_matvec_rows_nax").instance(&t(2), &[]),
        spec("dense_int8_matvec_rows_nax").instance(&t(4), &[]),
        spec("dense_int8_matvec_rows").instance(&ta(1), &[]),
        spec("dense_int8_matvec_rows").instance(&ta(2), &[]),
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
            Arg::from(&none),
            Arg::from(&none),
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
    let name = format!("K {k} N {n} XM {xm} EPI {epi}");
    if xm == 0 && epi == 0 {
        for m in [0usize, 7, 17, rmax - 1] {
            for row in (0..n).step_by(37) {
                let c = cpu(&wh, &x, k, m, row);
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

/// The fp16 linears: dense_int8_matvec_rows_nax at every row count == dense_int8_matvec_rows at 1 / 2 rows == the CPU
/// order
#[test]
fn a1_dense_f16_rows_identical() {
    let Some(gpu) = common::gpu() else { return };
    check(&gpu, 2048, 1024, 0, 0);
    check(&gpu, 2048, 64, 0, 0);
    check(&gpu, 2048, 640, 0, 0);
    check(&gpu, 8192, 256, 0, 0);
    check(&gpu, 512, 2048, 1, 0);
    check(&gpu, 4096, 512, 0, 1);
}
