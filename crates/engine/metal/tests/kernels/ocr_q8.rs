//! The language model's int8 x int8 products (`--lm-int8x8`): the rotation and row quantizer, the matrix-unit product and
//! the few-rows product against CPU references in f64.
use crate::a;
use crate::common::{self, Rng};
use micrinf_engine_metal::device::gpu::{Gpu, Pipeline};
use micrinf_engine_metal::ocr::q8::{quantize_rotated, sign};
use micrinf_engine_metal::qwen4::specs::prefill::{build, PfInstance};
use micrinf_engine_metal::specs::ocr::*;
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

fn one(gpu: &Gpu, inst: PfInstance) -> Pipeline {
    build(gpu, &[inst]).unwrap().pop().unwrap()
}

/// The rotation in f64, written out: signs, then the Hadamard transform of each block of 128, scaled by 1/sqrt(128).
fn rotate_f64(row: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; row.len()];
    for (b, blk) in row.chunks(128).enumerate() {
        for i in 0..128usize {
            let mut s = 0.0;
            for j in 0..128usize {
                let h = if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 };
                s += h * blk[j] * sign(b * 128 + j) as f64;
            }
            out[b * 128 + i] = s / 128f64.sqrt();
        }
    }
    out
}

fn rel_rms(got: &[f64], want: &[f64]) -> f64 {
    let num: f64 = got.iter().zip(want).map(|(g, w)| (g - w).powi(2)).sum();
    (num / want.iter().map(|w| w * w).sum::<f64>()).sqrt()
}

#[test]
fn rotate_quant_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut rng = Rng(21);
    for k in [1024usize, 2048, 3072] {
        let p = one(&gpu, OCR_LM_ROTATE_QUANT.instance(&[k as i64]));
        let rows = 6;
        let mut x: Vec<u16> = Vec::new();
        for r in 0..rows {
            // row 4 is all zeros, row 1 has a few huge values, row 2 a single one, the rest are mild
            let v = rng.h(k, if r == 1 { 3.0 } else { 1.0 });
            x.extend(v.iter().enumerate().map(|(i, &h)| match (r, i) {
                (4, _) => 0,
                (1, 5) | (1, 700) => f32_to_f16(900.0),
                (2, 9) => f32_to_f16(-2500.0),
                _ => h,
            }));
        }
        let (xb, xq) = (gpu.buffer_from(&x).unwrap(), gpu.buffer(rows * k).unwrap());
        let (xr, sx) = (gpu.buffer(rows * k * 2).unwrap(), gpu.buffer(rows * 4).unwrap());
        gpu.run(|e| e.dispatch(&p, &[a(&xb), a(&xq), a(&xr), a(&sx)], [128, rows, 1], [128, 1, 1])).unwrap();
        let (gq, gr, gs) = (xq.to_vec::<i8>(), xr.to_vec::<u16>(), sx.to_vec::<f32>());
        for r in 0..rows {
            let row: Vec<f64> = x[r * k..][..k].iter().map(|&h| f16_to_f32(h) as f64).collect();
            let want = rotate_f64(&row);
            let top = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let rot: Vec<f64> = gr[r * k..][..k].iter().map(|&h| f16_to_f32(h) as f64).collect();
            assert!(
                top == 0.0 && rot.iter().all(|&v| v == 0.0) || rel_rms(&rot, &want) < 1e-3,
                "K {k} row {r}: rotated half row"
            );
            assert!(
                (gs[r] as f64 - top / 127.0).abs() <= 1e-6 * top.max(1.0),
                "K {k} row {r}: scale {} vs {}",
                gs[r],
                top / 127.0
            );
            for i in 0..k {
                let q = gq[r * k + i] as f64;
                let d = if top > 0.0 { (want[i] / (top / 127.0) - q).abs() } else { q.abs() };
                assert!(d <= 0.51, "K {k} row {r} col {i}: {q} for {}", want[i] / (top / 127.0));
            }
            // an orthogonal rotation keeps the length
            let (n0, n1): (f64, f64) = (row.iter().map(|v| v * v).sum(), want.iter().map(|v| v * v).sum());
            assert!((n0 - n1).abs() <= 1e-9 * n0.max(1.0), "K {k} row {r}: length");
        }
        // the large values of rows 1 and 2 are spread: the largest rotated value is far below the largest input
        let top = |r: usize| gs[r] as f64 * 127.0;
        assert!(top(1) < 900.0 * 0.5 && top(2) < 2500.0 * 0.5, "{} {}", top(1), top(2));
        assert_eq!(gs[4], 0.0);
    }
}

#[test]
fn matrix_unit_product_matches() {
    let Some(gpu) = common::gpu() else { return };
    let mut rng = Rng(22);
    for (k, n) in [(1024usize, 256usize), (2048, 128), (3072, 384)] {
        let w: Vec<f32> = (0..n * k).map(|_| rng.sym() * 0.1).collect();
        let [wq, ws] = quantize_rotated(&w, n, k);
        let (wb, sb) = (gpu.buffer_from(&wq).unwrap(), gpu.buffer_from(&ws).unwrap());
        let sw: Vec<f32> = ws.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        for tm in [32usize, 64] {
            let p = one(&gpu, OCR_LM_MATMUL_Q8_PREFILL_NAX.instance(&[k as i64, n as i64, tm as i64]));
            // the rows are rounded up to the tile: ragged counts have zero scales in the last rows
            for m in [1usize, 5, 31, 32, 33, 64, 100] {
                let mp = m.next_multiple_of(64);
                let x: Vec<i8> = (0..mp * k).map(|_| ((rng.next() >> 20) % 255) as i64 as i8 - 127).collect();
                let sx: Vec<f32> = (0..mp).map(|r| if r < m { 0.01 + rng.f() * 0.1 } else { 0.0 }).collect();
                let (xb, sxb) = (gpu.buffer_from(&x).unwrap(), gpu.buffer_from(&sx).unwrap());
                let y = gpu.buffer(mp * n * 2).unwrap();
                gpu.run(|e| {
                    e.dispatch(
                        &p,
                        &[a(&xb), a(&wb), a(&sxb), a(&sb), a(&y)],
                        [n / 128 * 128, mp.div_ceil(tm), 1],
                        [128, 1, 1],
                    )
                })
                .unwrap();
                let got: Vec<f32> = y.to_vec::<u16>().into_iter().map(f16_to_f32).collect();
                let mut worst = 0f64;
                for r in 0..m {
                    for c in 0..n {
                        let sum: i64 = (0..k).map(|i| x[r * k + i] as i64 * wq[c * k + i] as i8 as i64).sum();
                        let want = sum as f64 * sx[r] as f64 * sw[c] as f64;
                        worst = worst.max((got[r * n + c] as f64 - want).abs() / (1e-3 + 1.5e-3 * want.abs()));
                    }
                }
                assert!(worst <= 1.0, "K {k} N {n} tile {tm} rows {m}: error {worst:.3} x the tolerance");
                assert!(got[m * n..].iter().all(|&v| v == 0.0), "K {k} N {n} tile {tm} rows {m}: rows past m are zero");
            }
        }
    }
}

/// The few-rows kernel, and the whole chain (rotate, quantize, multiply) against the unrotated float product: the error is
/// the quantization's, about 1 % of the product's size, also for inputs with huge values.
#[test]
fn few_rows_and_whole_chain_match() {
    let Some(gpu) = common::gpu() else { return };
    let mut rng = Rng(23);
    let (k, n) = (1024usize, 256usize);
    let w: Vec<f32> = (0..n * k).map(|_| rng.sym() * 0.1).collect();
    let [wq, ws] = quantize_rotated(&w, n, k);
    let (wb, sb) = (gpu.buffer_from(&wq).unwrap(), gpu.buffer_from(&ws).unwrap());
    let sw: Vec<f32> = ws.chunks(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    let rot = one(&gpu, OCR_LM_ROTATE_QUANT.instance(&[k as i64]));
    // the quantized weights are the rotated weights within half a step
    let mut wrot = w.clone();
    for row in wrot.chunks_mut(k) {
        micrinf_engine_metal::ocr::q8::rotate_row(row);
    }
    for c in 0..n {
        for i in 0..k {
            let d = wq[c * k + i] as i8 as f32 * sw[c];
            assert!((d - wrot[c * k + i]).abs() <= sw[c] * 0.51 + 1e-6, "weight {c},{i}");
        }
    }
    for rows in [1usize, 2, 3, 4] {
        let mut xh = rng.h(rows * k, 1.0);
        xh[7] = f32_to_f16(300.0);
        if rows > 1 {
            xh[k + 11] = f32_to_f16(-500.0);
        }
        let (xb, xq) = (gpu.buffer_from(&xh).unwrap(), gpu.buffer(4 * k).unwrap());
        let (xr, sx) = (gpu.buffer(4 * k * 2).unwrap(), gpu.buffer(16).unwrap());
        let size = [1usize, 2, 4].into_iter().find(|&s| s >= rows).unwrap();
        let p = one(&gpu, OCR_LM_MATMUL_ROWS_Q8.instance(&[k as i64, n as i64, size as i64]));
        let y = gpu.buffer(size * n * 2).unwrap();
        gpu.run(|e| {
            e.dispatch(&rot, &[a(&xb), a(&xq), a(&xr), a(&sx)], [128, rows, 1], [128, 1, 1])?;
            e.dispatch(&p, &[a(&xr), a(&wb), a(&sb), a(&y)], [n / 16 * 128, 1, 1], [128, 1, 1])
        })
        .unwrap();
        let got: Vec<f64> = y.to_vec::<u16>().into_iter().map(|h| f16_to_f32(h) as f64).collect();
        let (mut exact, mut kernel_ref) = (Vec::new(), Vec::new());
        for r in 0..rows {
            let x: Vec<f64> = xh[r * k..][..k].iter().map(|&h| f16_to_f32(h) as f64).collect();
            let xrot = rotate_f64(&x);
            for c in 0..n {
                exact.push((0..k).map(|i| x[i] * w[c * k + i] as f64).sum::<f64>());
                kernel_ref.push((0..k).map(|i| xrot[i] * wq[c * k + i] as i8 as f64).sum::<f64>() * sw[c] as f64);
            }
        }
        let g = &got[..rows * n];
        let e1 = rel_rms(g, &kernel_ref);
        let e2 = rel_rms(g, &exact);
        println!("{rows} rows: kernel vs its f64 reference {e1:.2e}, vs the unrotated float product {e2:.3e}");
        assert!(e1 < 1e-3, "{rows} rows: kernel {e1}");
        assert!(e2 < 0.03, "{rows} rows: quantization error {e2}");
    }
}

/// Time of the products of a 1,280-row prefill: FP16 matrix units, int8 x int8, and the rotation (printed, not asserted;
/// rough on a shared GPU).
#[test]
fn product_times() {
    use micrinf_engine_metal::qwen4::specs::prefill::DENSE_MATMUL_PREFILL_NAX;
    let Some(gpu) = common::gpu() else { return };
    let m = 1280usize;
    for (name, k, n) in
        [("qkv", 1024usize, 2560usize), ("o", 2048, 1024), ("gate+up", 1024, 6144), ("down", 3072, 1024)]
    {
        let xh = gpu.buffer(m * k * 2).unwrap();
        let (wh, yh) = (gpu.buffer(n * k * 2).unwrap(), gpu.buffer(m * n * 2).unwrap());
        let (xq, wq) = (gpu.buffer(m * k).unwrap(), gpu.buffer(n * k).unwrap());
        let (xr, sx, sw) = (gpu.buffer(m * k * 2).unwrap(), gpu.buffer(m * 4).unwrap(), gpu.buffer(n * 4).unwrap());
        let pf = one(&gpu, DENSE_MATMUL_PREFILL_NAX.instance(&[k as i64, n as i64]));
        let p8 = one(&gpu, OCR_LM_MATMUL_Q8_PREFILL_NAX.instance(&[k as i64, n as i64, 64]));
        let rot = one(&gpu, OCR_LM_ROTATE_QUANT.instance(&[k as i64]));
        let time = |f: &dyn Fn(
            &micrinf_engine_metal::device::gpu::Encoder,
        ) -> micrinf_engine_metal::device::gpu::Result<()>| {
            let mut v: Vec<f64> = (0..12).map(|_| gpu.run(|e| f(e)).unwrap().seconds * 1e3).collect();
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[3]
        };
        let t16 = time(&|e| e.dispatch(&pf, &[a(&xh), a(&wh), a(&yh)], [n, m / 64, 1], [128, 1, 1]));
        let t8 = time(&|e| {
            e.dispatch(&p8, &[a(&xq), a(&wq), a(&sx), a(&sw), a(&yh)], [n / 128 * 128, m / 64, 1], [128, 1, 1])
        });
        let tr = time(&|e| e.dispatch(&rot, &[a(&xh), a(&xq), a(&xr), a(&sx)], [128, m, 1], [128, 1, 1]));
        println!(
            "{name:8} {m} x {k} x {n}: fp16 {t16:.3} ms, int8 x int8 {t8:.3} ms, rotation+quantization {tr:.3} ms"
        );
    }
}
