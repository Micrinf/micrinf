//! The OCR language model's kernels (kernels/ocr.metal) against CPU references in f64.
use crate::a;
use crate::common::{self, Rng};
use micrinf_engine_metal::device::gpu::{Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::prefill::{build, PfInstance};
use micrinf_engine_metal::specs::ocr::*;
use micrinf_engine_metal::weights::npy::f16_to_f32;

fn one(gpu: &Gpu, inst: PfInstance) -> Pipeline {
    build(gpu, &[inst]).unwrap().pop().unwrap()
}
fn halves(g: &Gpu, v: &[u16]) -> Buffer {
    g.buffer_from(v).unwrap()
}
fn rd(b: &Buffer) -> Vec<f32> {
    b.to_vec::<u16>().into_iter().map(f16_to_f32).collect()
}
fn rand_h(r: &mut Rng, n: usize, amp: f32) -> (Vec<u16>, Vec<f32>) {
    let h = r.h(n, amp);
    let f = h.iter().map(|&x| f16_to_f32(x)).collect();
    (h, f)
}
fn worst(got: &[f32], want: &[f64], tol_abs: f64, tol_rel: f64, what: &str) {
    let mut w = 0.0f64;
    for (i, (&g, &r)) in got.iter().zip(want).enumerate() {
        assert!(g.is_finite(), "{what}: non-finite at {i}");
        w = w.max((g as f64 - r).abs() / (tol_abs + tol_rel * r.abs()));
    }
    println!("{what}: worst error / tolerance = {w:.3}");
    assert!(w <= 1.0, "{what}: error {w:.3} x the tolerance");
}

#[test]
fn rms_norm_matches() {
    let Some(gpu) = common::gpu() else { return };
    let p = one(&gpu, OCR_RMS_NORM.instance(&[]));
    let mut r = Rng(11);
    let (n, first, rows, total) = (5usize, 3usize, 64usize, 10usize);
    let h: Vec<f32> = (0..total * 1024).map(|_| r.sym() * 8.0).collect();
    let (gh, gf) = rand_h(&mut r, 1024, 2.0);
    let x = gpu.buffer_from(&vec![0x7e00u16; rows * 1024]).unwrap();
    let (hb, gb) = (gpu.buffer_from(&h).unwrap(), halves(&gpu, &gh));
    let prm = gpu.buffer_from(&[n as i32, first as i32]).unwrap();
    gpu.run(|e| e.dispatch(&p, &[a(&hb), a(&gb), a(&prm), a(&x)], [128, rows, 1], [128, 1, 1])).unwrap();
    let got = rd(&x);
    let mut want = vec![0.0f64; rows * 1024];
    for t in 0..n {
        let row: Vec<f64> = h[(first + t) * 1024..][..1024].iter().map(|&v| v as f64).collect();
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f64>() / 1024.0 + 1e-5).sqrt();
        for c in 0..1024 {
            want[t * 1024 + c] = row[c] * inv * gf[c] as f64;
        }
    }
    worst(&got, &want, 2e-3, 2e-3, "rms_norm");
    assert!(got[n * 1024..].iter().all(|&v| v == 0.0), "rows >= n are zero");
}

#[test]
fn swiglu_residual_and_argmax_match() {
    let Some(gpu) = common::gpu() else { return };
    let mut r = Rng(12);
    // swiglu
    let p = one(&gpu, OCR_SWIGLU.instance(&[]));
    let (n, rows) = (7usize, 9usize);
    let (gu_h, gu) = rand_h(&mut r, rows * 6144, 4.0);
    let x = gpu.buffer_from(&vec![0x7e00u16; rows * 3072]).unwrap();
    let (gb, prm) = (halves(&gpu, &gu_h), gpu.buffer_from(&[n as i32]).unwrap());
    gpu.run(|e| e.dispatch(&p, &[a(&gb), a(&prm), a(&x)], [3072, rows, 1], [128, 1, 1])).unwrap();
    let want: Vec<f64> = (0..rows * 3072)
        .map(|i| {
            let (t, c) = (i / 3072, i % 3072);
            if t >= n {
                return 0.0;
            }
            let g = gu[t * 6144 + c] as f64;
            g / (1.0 + (-g).exp()) * gu[t * 6144 + 3072 + c] as f64
        })
        .collect();
    worst(&rd(&x), &want, 2e-3, 2e-3, "swiglu");
    // residual add
    let p = one(&gpu, OCR_RESIDUAL_ADD.instance(&[]));
    let (yh, yf) = rand_h(&mut r, rows * 1024, 3.0);
    let h0: Vec<f32> = (0..rows * 1024).map(|_| r.sym() * 100.0).collect();
    let hb = gpu.buffer_from(&h0).unwrap();
    let yb = halves(&gpu, &yh);
    gpu.run(|e| e.dispatch(&p, &[a(&yb), a(&prm), a(&hb)], [1024, rows, 1], [128, 1, 1])).unwrap();
    let got = hb.to_vec::<f32>();
    for i in 0..rows * 1024 {
        let want = if i / 1024 < n { h0[i] + yf[i] } else { h0[i] };
        assert_eq!(got[i], want, "residual {i}");
    }
    // argmax: ties go to the lowest index
    let p = one(&gpu, OCR_HEAD_ARGMAX.instance(&[]));
    let rows = 3usize;
    let (lh, lf) = rand_h(&mut r, rows * 103_424, 5.0);
    let mut lh = lh;
    let mut lf = lf;
    let top = 12.0f32;
    let topbits = micrinf_engine_metal::weights::npy::f32_to_f16(top);
    for (row, idxs) in [(1usize, [77_000usize, 90_000]), (2, [5, 103_423])] {
        for i in idxs {
            lh[row * 103_424 + i] = topbits;
            lf[row * 103_424 + i] = top;
        }
    }
    let lb = halves(&gpu, &lh);
    let tok = gpu.buffer_from(&vec![0u32; rows * 2]).unwrap();
    let prm = gpu.buffer_from(&[rows as i32]).unwrap();
    gpu.run(|e| e.dispatch(&p, &[a(&lb), a(&prm), a(&tok)], [1024, rows, 1], [1024, 1, 1])).unwrap();
    let t = tok.to_vec::<u32>();
    for row in 0..rows {
        let s = &lf[row * 103_424..][..103_424];
        let best = s.iter().cloned().fold(f32::MIN, f32::max);
        let want = s.iter().position(|&v| v == best).unwrap();
        assert_eq!(t[2 * row] as usize, want, "argmax row {row}");
        assert_eq!(f32::from_bits(t[2 * row + 1]), best);
    }
}

/// Prefill and decode attention against f64 on random q, k and v in a cache of two slots.
#[test]
fn attention_matches() {
    let Some(gpu) = common::gpu() else { return };
    let pp = one(&gpu, OCR_ATTENTION_PREFILL.instance(&[]));
    let pd = one(&gpu, OCR_ATTENTION_DECODE.instance(&[8]));
    let pm = one(&gpu, OCR_ATTENTION_MERGE.instance(&[8]));
    let mut r = Rng(13);
    let (maxlen, slots, slot, pos0, n) = (256usize, 2usize, 1usize, 100usize, 37usize);
    let np = n.next_multiple_of(64);
    let (kh, kf) = rand_h(&mut r, slots * 2 * maxlen * 128, 2.0);
    let (vh, vf) = rand_h(&mut r, slots * 2 * maxlen * 128, 1.0);
    let (qh, qf) = rand_h(&mut r, np * 2048, 2.0);
    // the cache in pages of 128 positions, handed out in a scrambled order
    let width = maxlen / 128;
    let table: Vec<i32> = vec![3, 0, 2, 1];
    let paged = |logical: &[u16]| -> Vec<u16> {
        let mut out = vec![0u16; logical.len()];
        for s in 0..slots {
            for p in 0..width {
                for h in 0..2 {
                    let from = ((s * 2 + h) * maxlen + p * 128) * 128;
                    let to = ((table[s * width + p] as usize * 2 + h) * 128) * 128;
                    out[to..to + 128 * 128].copy_from_slice(&logical[from..from + 128 * 128]);
                }
            }
        }
        out
    };
    let (kb, vb, qb) = (halves(&gpu, &paged(&kh)), halves(&gpu, &paged(&vh)), halves(&gpu, &qh));
    let tb = gpu.buffer_from(&table).unwrap();
    let prm = gpu.buffer_from(&[n as i32, width as i32]).unwrap();
    let reference = |row: usize, head: usize, last: usize, slot: usize| -> Vec<f64> {
        let base = (slot * 2 + head / 8) * maxlen * 128;
        let q: Vec<f64> = (0..128).map(|c| qf[row * 2048 + head * 128 + c] as f64).collect();
        let s: Vec<f64> = (0..=last)
            .map(|k| (0..128).map(|c| q[c] * kf[base + k * 128 + c] as f64).sum::<f64>() / 128f64.sqrt())
            .collect();
        let m = s.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = s.iter().map(|v| (v - m).exp()).collect();
        let sum: f64 = e.iter().sum();
        (0..128).map(|c| (0..=last).map(|k| e[k] * vf[base + k * 128 + c] as f64).sum::<f64>() / sum).collect()
    };
    // prefill: rows pos0.. of slot
    let info: Vec<i32> = (0..np).flat_map(|i| [slot as i32, (pos0 + i) as i32]).collect();
    let ib = gpu.buffer_from(&info).unwrap();
    let out = gpu.buffer_from(&vec![0x7e00u16; np * 2048]).unwrap();
    gpu.run(|e| {
        e.dispatch(
            &pp,
            &[a(&qb), a(&kb), a(&vb), a(&ib), a(&tb), a(&prm), a(&out)],
            [n.div_ceil(32) * 128, 16, 1],
            [128, 1, 1],
        )
    })
    .unwrap();
    let got = rd(&out);
    let mut want = vec![0.0f64; n * 2048];
    for row in 0..n {
        for head in 0..16 {
            want[row * 2048 + head * 128..][..128].copy_from_slice(&reference(row, head, pos0 + row, slot));
        }
    }
    worst(&got[..n * 2048], &want, 2e-3, 2e-2, "attention_prefill");
    // decode: every row its own (slot, position)
    let rows = 6usize;
    let info: Vec<i32> = (0..np).flat_map(|i| [(i % 2) as i32, (3 + 11 * i) as i32 % 250]).collect();
    let ib = gpu.buffer_from(&info).unwrap();
    let prm = gpu.buffer_from(&[rows as i32, width as i32]).unwrap();
    let out = gpu.buffer_from(&vec![0x7e00u16; np * 2048]).unwrap();
    let (po, pml) = (gpu.buffer(np * 16 * 8 * 128 * 4).unwrap(), gpu.buffer(np * 16 * 8 * 2 * 4).unwrap());
    let prm_m = gpu.buffer_from(&[rows as i32]).unwrap();
    gpu.run(|e| {
        e.dispatch(
            &pd,
            &[a(&qb), a(&kb), a(&vb), a(&ib), a(&tb), a(&prm), a(&po), a(&pml)],
            [128, 16, np * 8],
            [128, 1, 1],
        )?;
        e.dispatch(&pm, &[a(&po), a(&pml), a(&prm_m), a(&out)], [128, 16, np], [128, 1, 1])
    })
    .unwrap();
    let got = rd(&out);
    let mut want = vec![0.0f64; rows * 2048];
    for row in 0..rows {
        for head in 0..16 {
            want[row * 2048 + head * 128..][..128].copy_from_slice(&reference(
                row,
                head,
                info[2 * row + 1] as usize,
                info[2 * row] as usize,
            ));
        }
    }
    worst(&got[..rows * 2048], &want, 2e-3, 2e-2, "attention_decode");
}

/// The 8-bit few-rows product reads the weights as `ocr_dequant_int8` writes them, so its result equals the FP16 product of
/// that matrix bit for bit; the quantizer's values stay within half a step of the original.
#[test]
fn int8_product_equals_the_product_of_the_dequantized_matrix() {
    let Some(gpu) = common::gpu() else { return };
    let (k, n) = (1024usize, 256usize);
    let mut rng = Rng(7);
    let w: Vec<f32> = (0..n * k).map(|_| rng.sym() * 0.1).collect();
    let [q, sc, bi] = micrinf_engine_metal::ocr::quantize_int8(&w, n, k);
    let (qb, sb, bb) = (gpu.buffer_from(&q).unwrap(), gpu.buffer_from(&sc).unwrap(), gpu.buffer_from(&bi).unwrap());
    // the quantizer: every value within half a step (plus the rounding of scale and bias to F16)
    for r in 0..n {
        for g in 0..k / 128 {
            let o = (r * (k / 128) + g) * 2;
            let s = f16_to_f32(u16::from_le_bytes([sc[o], sc[o + 1]]));
            let b = f16_to_f32(u16::from_le_bytes([bi[o], bi[o + 1]]));
            for i in 0..128 {
                let x = w[r * k + g * 128 + i];
                let d = q[r * k + g * 128 + i] as f32 * s + b;
                assert!((d - x).abs() <= s * 0.51 + 1e-4, "row {r} group {g}: {x} -> {d} (step {s})");
            }
        }
    }
    let deq = one(&gpu, OCR_DEQUANT_INT8.instance(&[k as i64, n as i64]));
    let wh = gpu.buffer(n * k * 2).unwrap();
    gpu.run(|enc| enc.dispatch(&deq, &[a(&qb), a(&sb), a(&bb), a(&wh)], [k / 8, n, 1], [128, 1, 1])).unwrap();
    for rows in [1usize, 2, 4, 16] {
        let (xh, _) = rand_h(&mut rng, rows * k, 1.0);
        let x = halves(&gpu, &xh);
        let y8 = gpu.buffer(rows * n * 2).unwrap();
        let yh = gpu.buffer(rows * n * 2).unwrap();
        let p8 = one(&gpu, OCR_MATMUL_ROWS_INT8.instance(&[k as i64, n as i64, rows as i64]));
        let ph = one(&gpu, OCR_MATMUL_ROWS.instance(&[k as i64, n as i64, rows as i64]));
        gpu.run(|enc| {
            enc.dispatch(&p8, &[a(&x), a(&qb), a(&sb), a(&bb), a(&y8)], [n / 16 * 128, 1, 1], [128, 1, 1])?;
            enc.dispatch(&ph, &[a(&x), a(&wh), a(&yh)], [n / 16 * 128, 1, 1], [128, 1, 1])
        })
        .unwrap();
        assert_eq!(rd(&y8), rd(&yh), "{rows} rows");
    }
}

/// The 8-bit prefill product dequantizes in the weight-tile load: it equals, bit for bit, the engine's staged FP16
/// product of the dequantized matrix (same tile structure), and stays within float-summation noise of the dense NAX
/// product that the FP16 model uses (a different order of the K sums).
#[test]
fn int8_prefill_product_equals_the_staged_product_of_the_dequantized_matrix() {
    use micrinf_engine_metal::qwen4::specs::prefill::{DENSE_MATMUL_PREFILL_NAX, DENSE_MATMUL_STAGED_PREFILL_NAX};
    let Some(gpu) = common::gpu() else { return };
    let (k, n) = (1024usize, 256usize);
    let mut rng = Rng(11);
    let w: Vec<f32> = (0..n * k).map(|_| rng.sym() * 0.1).collect();
    let [q, sc, bi] = micrinf_engine_metal::ocr::quantize_int8(&w, n, k);
    let (qb, sb, bb) = (gpu.buffer_from(&q).unwrap(), gpu.buffer_from(&sc).unwrap(), gpu.buffer_from(&bi).unwrap());
    let deq = one(&gpu, OCR_DEQUANT_INT8.instance(&[k as i64, n as i64]));
    let wh = gpu.buffer(n * k * 2).unwrap();
    gpu.run(|enc| enc.dispatch(&deq, &[a(&qb), a(&sb), a(&bb), a(&wh)], [k / 8, n, 1], [128, 1, 1])).unwrap();
    for (m, bm, wm) in [
        (1usize, 64usize, 4usize),
        (17, 64, 4),
        (64, 64, 4),
        (200, 64, 4),
        (5, 32, 2),
        (8, 32, 2),
        (16, 32, 2),
        (32, 32, 2),
    ] {
        let mp = m.next_multiple_of(64);
        let (xh, _) = rand_h(&mut rng, mp * k, 1.0);
        let x = halves(&gpu, &xh);
        let prm = gpu.buffer_from(&[m as i32]).unwrap();
        let (y8, ys, yd) =
            (gpu.buffer(mp * n * 2).unwrap(), gpu.buffer(mp * n * 2).unwrap(), gpu.buffer(mp * n * 2).unwrap());
        let p8 = one(&gpu, OCR_MATMUL_INT8_PREFILL_NAX.instance(&[k as i64, n as i64, bm as i64, wm as i64]));
        let ps = one(&gpu, DENSE_MATMUL_STAGED_PREFILL_NAX.instance(&[k as i64, n as i64, bm as i64, wm as i64]));
        let pd = one(&gpu, DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]));
        gpu.run(|enc| {
            enc.dispatch(
                &p8,
                &[a(&x), a(&qb), a(&sb), a(&bb), a(&prm), a(&y8)],
                [n / 64 * wm * 32, m.div_ceil(bm), 1],
                [wm * 32, 1, 1],
            )?;
            enc.dispatch(
                &ps,
                &[a(&x), a(&wh), a(&prm), a(&ys)],
                [n / 64 * wm * 32, m.div_ceil(bm), 1],
                [wm * 32, 1, 1],
            )?;
            enc.dispatch(&pd, &[a(&x), a(&wh), a(&yd)], [n, mp / 64, 1], [128, 1, 1])
        })
        .unwrap();
        let (g8, gs, gd) = (rd(&y8), rd(&ys), rd(&yd));
        assert_eq!(g8[..m * n], gs[..m * n], "{m} rows: not the staged product");
        let worst =
            g8[..m * n].iter().zip(&gd[..m * n]).map(|(x, y)| (x - y).abs() / (y.abs() + 0.5)).fold(0f32, f32::max);
        println!("{m} rows, tile {bm}: worst relative difference to the dense NAX product {worst:.2e}");
        assert!(worst < 2e-3, "{m} rows: {worst}");
    }
}
