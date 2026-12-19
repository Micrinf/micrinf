//! The OCR tower's attention with INT8 scores (vision_qk_quantize, vision_attention_q8k_nax) and with INT8 scores and
//! weights times values (vision_values_scale, vision_values_quantize, vision_attention_pv8_nax) against
//! the CPU: first on the bytes the kernel itself made (what the products and the softmax do), then against the
//! unquantized attention (what the INT8 costs).
use crate::common::{self, attn_q8::*, Rng};
use micrinf_engine_metal::{
    device::gpu::Gpu,
    weights::npy::{f16_to_f32, f32_to_f16},
};

/// Per head a constant offset on k (as real keys have) and random channels.
fn heads(
    gpu: &Gpu,
    r: &mut Rng,
    n: usize,
    amp: f32,
    offset: f32,
) -> (Vec<u16>, micrinf_engine_metal::device::gpu::Buffer) {
    let np = n.next_multiple_of(64);
    let mut v = vec![0u16; (16 * np + 64) * LD];
    for hd in 0..16 {
        let off: Vec<f32> = (0..72).map(|_| r.sym() * offset).collect();
        for t in 0..n {
            for d in 0..72 {
                v[(hd * np + t) * LD + d] = f32_to_f16(r.sym() * amp + off[d]);
            }
        }
    }
    let b = gpu.buffer_from(&v).unwrap();
    (v, b)
}

fn case(gpu: &Gpu, forms: &Forms, n: usize, hs: &[usize], rows: &[usize]) {
    let np = n.next_multiple_of(64);
    let mut r = Rng(31 + n as u64);
    let (qh, qb) = heads(gpu, &mut r, n, 2.0, 0.0);
    let (kh, kb) = heads(gpu, &mut r, n, 2.0, 3.0);
    let (vh, vb) = heads(gpu, &mut r, n, 1.0, 0.0);
    let (out, got8) = forms.run_q8(gpu, &qb, &kb, &vb, n);
    let want8 = quantize_cpu(&qh, &kh, n, np, false);
    // the bytes: the same except where a rounding tips
    let (mut diff, mut total) = (0usize, 0usize);
    for hd in 0..16 {
        for t in 0..np {
            for d in 0..LD {
                let i = (hd * np + t) * LD + d;
                for (g, w) in [(&got8.q8, &want8.q8), (&got8.k8, &want8.k8)] {
                    total += 1;
                    assert!((g[i] as i32 - w[i] as i32).abs() <= 1, "n={n}: byte {i} is {} not {}", g[i], w[i]);
                    diff += (g[i] != w[i]) as usize;
                }
            }
            for (g, w) in [(&got8.qs, &want8.qs), (&got8.ks, &want8.ks)] {
                let i = hd * np + t;
                assert!((g[i] - w[i]).abs() <= 1e-4 * w[i].abs() + 1e-9, "n={n}: scale {i} is {} not {}", g[i], w[i]);
            }
        }
    }
    assert!(diff * 5000 <= total, "n={n}: {diff} of {total} bytes differ from the CPU's");
    let got: Vec<f32> = out.to_vec::<u16>().into_iter().map(f16_to_f32).collect();
    assert!(got.iter().all(|x| x.is_finite()), "n={n}: NaN or inf in the output (padded rows included)");
    let f = |b: &[u16], hd: usize, t: usize, d: usize| f16_to_f32(b[(hd * np + t) * LD + d]) as f64;
    let scale = 1.0 / 72f64.sqrt();
    let (mut gs, mut ws_same, mut ws_exact) = (Vec::new(), Vec::new(), Vec::new());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for &hd in hs {
        for &t in rows.iter().filter(|&&t| t < n) {
            // (a) the same bytes and scales as the kernel's, summed exactly
            let s8 = |j: usize| {
                let (qi, ki) = ((hd * np + t) * LD, (hd * np + j) * LD);
                let dot: i64 = (0..72).map(|d| got8.q8[qi + d] as i64 * got8.k8[ki + d] as i64).sum();
                dot as f64 * got8.qs[hd * np + t] as f64 * got8.ks[hd * np + j] as f64 * scale
            };
            ws_same.extend(attend(n, s8, |j, d| f(&vh, hd, j, d)));
            // (b) no quantization
            let s16 = |j: usize| (0..72).map(|d| f(&qh, hd, t, d) * f(&kh, hd, j, d)).sum::<f64>() * scale;
            let w = attend(n, s16, |j, d| f(&vh, hd, j, d));
            for d in 0..72 {
                gs.push(got[t * 1152 + hd * 72 + d]);
                num += (got[t * 1152 + hd * 72 + d] as f64 - w[d]).powi(2);
                den += w[d] * w[d];
            }
            ws_exact.extend(w);
        }
    }
    let rel = (num / den).sqrt();
    println!("attention q8 n={n}: {diff} of {total} bytes differ from the CPU's, relative RMS error against unquantized {rel:.5}");
    worst(&gs, &ws_same, 2e-3, 5e-3, &format!("attention q8 n={n} (same bytes)"));
    assert!(rel < 0.02, "n={n}: relative RMS error {rel} against the unquantized attention");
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
fn attention_q8_matches() {
    let Some(gpu) = common::gpu() else { return };
    let forms = Forms::new(&gpu);
    let all: Vec<usize> = (0..16).collect();
    case(&gpu, &forms, 4, &all, &(0..4).collect::<Vec<_>>());
    case(&gpu, &forms, 13, &all, &(0..13).collect::<Vec<_>>());
    case(&gpu, &forms, 100, &all, &(0..100).collect::<Vec<_>>());
    case(&gpu, &forms, 1000, &[0, 7, 15], &[0, 1, 31, 32, 500, 997, 999]);
    case(&gpu, &forms, 6144, &[0, 9], &[0, 5, 31, 32, 3000, 6000, 6143]);
}

/// Time of vision_attention_pad80_nax and of the INT8 form (its quantizing kernels and its attention apart), at the OCR
/// tower's patch counts, alternating, best of 7 per round, 3 rounds (printed; rough while the GPU is shared).
#[test]
fn attention_q8_time() {
    let Some(gpu) = common::gpu() else { return };
    let forms = Forms::new(&gpu);
    for n in [1288usize, 5040] {
        let mut r = Rng(9);
        let (_, qb) = heads(&gpu, &mut r, n, 1.0, 0.0);
        let (_, kb) = heads(&gpu, &mut r, n, 1.0, 1.0);
        let (_, vb) = heads(&gpu, &mut r, n, 1.0, 0.0);
        for round in 0..3 {
            let mut best = [f64::MAX; 3];
            for _ in 0..7 {
                best[0] = best[0].min(forms.time_pad80(&gpu, &qb, &kb, &vb, n));
                best[1] = best[1].min(forms.time_q8(&gpu, &qb, &kb, &vb, n, true));
                best[2] = best[2].min(forms.time_q8(&gpu, &qb, &kb, &vb, n, false));
            }
            println!(
                "attention n {n:5} round {round}: pad80 {:6.2} ms; q8: quantize {:5.2} + attention {:6.2} = {:6.2} ms (one layer)",
                best[0],
                best[1],
                best[2],
                best[1] + best[2]
            );
        }
    }
}

fn case_pv8(gpu: &Gpu, forms: &Forms, n: usize, hs: &[usize], rows: &[usize]) {
    let np = n.next_multiple_of(64);
    let mut r = Rng(77 + n as u64);
    let (qh, qb) = heads(gpu, &mut r, n, 2.0, 0.0);
    let (kh, kb) = heads(gpu, &mut r, n, 2.0, 3.0);
    let (vh, vb) = heads(gpu, &mut r, n, 1.0, 0.5);
    let (out, got8, gotv) = forms.run_pv8(gpu, &qb, &kb, &vb, n);
    let got: Vec<f32> = out.to_vec::<u16>().into_iter().map(f16_to_f32).collect();
    assert!(got.iter().all(|x| x.is_finite()), "n={n}: NaN or inf in the output (padded rows included)");
    // the value bytes: scale = largest |v| of the channel / 127, bytes the rounded quotient
    for hd in 0..16 {
        for d in 0..LD {
            let top = (0..n).map(|j| f16_to_f32(vh[(hd * np + j) * LD + d.min(71)]).abs()).fold(0.0f32, f32::max);
            if d < 72 {
                let want = top / 127.0;
                let g = gotv.vs[hd * 72 + d];
                assert!((g - want).abs() <= 1e-6 * want, "n={n}: value scale {hd}/{d} is {g} not {want}");
            }
            for t in 0..np {
                let i = (hd * np + t) * LD + d;
                let w = if d < 72 && t < n {
                    (f16_to_f32(vh[i]) / gotv.vs[hd * 72 + d]).round_ties_even() as i32
                } else {
                    0
                };
                assert!((gotv.v8[i] as i32 - w).abs() <= 1, "n={n}: value byte {i} is {} not {w}", gotv.v8[i]);
            }
        }
    }
    let f = |b: &[u16], hd: usize, t: usize, d: usize| f16_to_f32(b[(hd * np + t) * LD + d]) as f64;
    let scale = 1.0 / 72f64.sqrt();
    let (mut gs, mut ws_same) = (Vec::new(), Vec::new());
    let (mut num, mut den) = (0.0f64, 0.0f64);
    for &hd in hs {
        for &t in rows.iter().filter(|&&t| t < n) {
            let s8 = |j: usize| {
                let (qi, ki) = ((hd * np + t) * LD, (hd * np + j) * LD);
                let dot: i64 = (0..72).map(|d| got8.q8[qi + d] as i64 * got8.k8[ki + d] as i64).sum();
                dot as f64 * got8.qs[hd * np + t] as f64 * got8.ks[hd * np + j] as f64 * scale
            };
            ws_same.extend(attend_pv8(n, s8, |j, d| gotv.v8[(hd * np + j) * LD + d], &gotv.vs[hd * 72..][..72]));
            let s16 = |j: usize| (0..72).map(|d| f(&qh, hd, t, d) * f(&kh, hd, j, d)).sum::<f64>() * scale;
            let w = attend(n, s16, |j, d| f(&vh, hd, j, d));
            for d in 0..72 {
                gs.push(got[t * 1152 + hd * 72 + d]);
                num += (got[t * 1152 + hd * 72 + d] as f64 - w[d]).powi(2);
                den += w[d] * w[d];
            }
        }
    }
    let rel = (num / den).sqrt();
    println!("attention pv8 n={n}: relative RMS error against unquantized {rel:.5}");
    // the same bytes: the kernel's exp2 and the rounding of the weights at .5 differ from the CPU's in a few weights
    worst(&gs, &ws_same, 4e-3, 1e-2, &format!("attention pv8 n={n} (same bytes)"));
    assert!(rel < 0.03, "n={n}: relative RMS error {rel} against the unquantized attention");
}

#[test]
fn attention_pv8_matches() {
    let Some(gpu) = common::gpu() else { return };
    let forms = Forms::new(&gpu);
    let all: Vec<usize> = (0..16).collect();
    case_pv8(&gpu, &forms, 4, &all, &(0..4).collect::<Vec<_>>());
    case_pv8(&gpu, &forms, 13, &all, &(0..13).collect::<Vec<_>>());
    case_pv8(&gpu, &forms, 100, &all, &(0..100).collect::<Vec<_>>());
    case_pv8(&gpu, &forms, 1000, &[0, 7, 15], &[0, 1, 31, 32, 500, 997, 999]);
    case_pv8(&gpu, &forms, 6144, &[0, 9], &[0, 5, 31, 32, 3000, 6000, 6143]);
}

/// Time of vision_attention_pad80_nax, of the INT8 scores (q8) and of the INT8 scores and weights times values (pv8:
/// its quantizing kernels and its attention apart), at the OCR tower's patch counts, alternating, best of 7 per round,
/// 3 rounds (printed; rough while the GPU is shared).
#[test]
fn attention_pv8_time() {
    let Some(gpu) = common::gpu() else { return };
    let forms = Forms::new(&gpu);
    for n in [1288usize, 5040] {
        let mut r = Rng(9);
        let (_, qb) = heads(&gpu, &mut r, n, 1.0, 0.0);
        let (_, kb) = heads(&gpu, &mut r, n, 1.0, 1.0);
        let (_, vb) = heads(&gpu, &mut r, n, 1.0, 0.0);
        for round in 0..3 {
            let mut best = [f64::MAX; 5];
            for _ in 0..7 {
                best[0] = best[0].min(forms.time_pad80(&gpu, &qb, &kb, &vb, n));
                best[1] = best[1].min(forms.time_q8(&gpu, &qb, &kb, &vb, n, true));
                best[2] = best[2].min(forms.time_q8(&gpu, &qb, &kb, &vb, n, false));
                best[3] = best[3].min(forms.time_pv8(&gpu, &qb, &kb, &vb, n, true));
                best[4] = best[4].min(forms.time_pv8(&gpu, &qb, &kb, &vb, n, false));
            }
            println!(
                "attention n {n:5} round {round}: pad80 {:6.2} ms; q8: quantize {:5.2} + attention {:6.2}; pv8: quantize {:5.2} + attention {:6.2} = {:6.2} ms (one layer)",
                best[0], best[1], best[2], best[3], best[4], best[3] + best[4]
            );
        }
    }
}
