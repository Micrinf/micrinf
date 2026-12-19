//! What INT8 scores cost in the recognizer tower's attention, on the q, k and v of every block of real images: the
//! error of the scores and of the attention's output (against f64) for the fp16 kernel, the INT8 kernel and the INT8
//! quantization with and without the mean of k taken off. `MICRINF_OCR_DIR` and `MICRINF_OCR_GOLDEN` as for the tower
//! test; `MICRINF_Q8_IMAGES=english,page` picks the images. Prints, asserts the bounds the kernel is meant to keep.
use micrinf_engine_metal::{ocr::VisionTower, weights::npy::f16_to_f32};

use crate::common::{
    self,
    attn_q8::{attend, quantize_cpu, Forms, Quantized, LD},
};
use crate::npy;
use crate::tower::{dirs, grid_of, to_groups};

const HEADS: [usize; 4] = [0, 5, 10, 15];

/// rows of a layer to look at: spread over the image
fn sample_rows(n: usize) -> Vec<usize> {
    (0..40).map(|i| (i * n / 40 + (i * 37) % (n / 40).max(1)).min(n - 1)).collect()
}

struct Err {
    num: f64,
    den: f64,
    worst: f64,
}
impl Err {
    fn new() -> Err {
        Err { num: 0.0, den: 0.0, worst: 0.0 }
    }
    fn add(&mut self, got: &[f64], want: &[f64]) {
        let top = want.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        for (g, w) in got.iter().zip(want) {
            self.num += (g - w).powi(2);
            self.den += w * w;
            self.worst = self.worst.max((g - w).abs() / top.max(1e-9));
        }
    }
    fn rel(&self) -> f64 {
        (self.num / self.den).sqrt()
    }
}

#[test]
fn attention_q8_error_by_layer() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let names = std::env::var("MICRINF_Q8_IMAGES").unwrap_or_else(|_| "english,page".into());
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let forms = Forms::new(&gpu);
    let scale = 1.0 / 72f64.sqrt();
    for name in names.split(',') {
        let d = golden.join(name);
        let grid = grid_of(&d);
        let n = grid.patches();
        let np = n.next_multiple_of(64);
        let px = to_groups(&npy::read(&d.join("pixel_values.npy")).f32s(), grid);
        tower.set_keep_heads(true);
        tower.run_grid(grid, &px).unwrap();
        tower.set_keep_heads(false);
        let layers = tower.take_heads();
        let rows = sample_rows(n);
        println!(
            "== {name}: {n} patches, {} layers; relative RMS error of the output (max / largest value), scores in nats",
            layers.len()
        );
        println!("layer | pad80 kernel | q8 kernel | q8 CPU smoothed | q8 CPU plain | scores rms smoothed / plain (nats; max smoothed) | k mean / k std");
        let mut all = [(0.0f64, 0.0f64); 4];
        let mut worst_kernel = 0.0f64;
        for (li, [q, k, v]) in layers.iter().enumerate() {
            let (qh, kh, vh): (Vec<u16>, Vec<u16>, Vec<u16>) = (q.to_vec(), k.to_vec(), v.to_vec());
            let o16 = forms.run_pad80(&gpu, q, k, v, n).to_vec::<u16>();
            let (o8b, _) = forms.run_q8(&gpu, q, k, v, n);
            let o8 = o8b.to_vec::<u16>();
            let sm: Quantized = quantize_cpu(&qh, &kh, n, np, true);
            let pl: Quantized = quantize_cpu(&qh, &kh, n, np, false);
            let f = |b: &[u16], hd: usize, t: usize, dd: usize| f16_to_f32(b[(hd * np + t) * LD + dd]) as f64;
            let (mut e16, mut e8, mut esm, mut epl) = (Err::new(), Err::new(), Err::new(), Err::new());
            let (mut ds_sm, mut ds_pl, mut ds_cnt, mut ds_max) = (0.0f64, 0.0f64, 0usize, 0.0f64);
            let (mut kmean2, mut kvar) = (0.0f64, 0.0f64);
            for &hd in &HEADS {
                // mean of k per channel (f64) for the shift the smoothing leaves out of the scores
                let mean: Vec<f64> =
                    (0..72).map(|dd| (0..n).map(|j| f(&kh, hd, j, dd)).sum::<f64>() / n as f64).collect();
                for dd in 0..72 {
                    kmean2 += mean[dd] * mean[dd];
                    kvar += (0..n).map(|j| (f(&kh, hd, j, dd) - mean[dd]).powi(2)).sum::<f64>() / n as f64;
                }
                for &t in &rows {
                    let s16 = |j: usize| (0..72).map(|dd| f(&qh, hd, t, dd) * f(&kh, hd, j, dd)).sum::<f64>() * scale;
                    let int = |x: &Quantized, j: usize| {
                        let (qi, ki) = ((hd * np + t) * LD, (hd * np + j) * LD);
                        let dot: i64 = (0..72).map(|dd| x.q8[qi + dd] as i64 * x.k8[ki + dd] as i64).sum();
                        dot as f64 * x.qs[hd * np + t] as f64 * x.ks[hd * np + j] as f64 * scale
                    };
                    let shift: f64 = (0..72).map(|dd| f(&qh, hd, t, dd) * mean[dd]).sum::<f64>() * scale;
                    let want = attend(n, s16, |j, dd| f(&vh, hd, j, dd));
                    let a_sm = attend(n, |j| int(&sm, j), |j, dd| f(&vh, hd, j, dd));
                    let a_pl = attend(n, |j| int(&pl, j), |j, dd| f(&vh, hd, j, dd));
                    let from =
                        |b: &[u16]| (0..72).map(|dd| f16_to_f32(b[t * 1152 + hd * 72 + dd]) as f64).collect::<Vec<_>>();
                    e16.add(&from(&o16), &want);
                    e8.add(&from(&o8), &want);
                    esm.add(&a_sm, &want);
                    epl.add(&a_pl, &want);
                    // scores: the error in nats (the shift the smoothing takes off added back)
                    for j in (0..n).step_by(7) {
                        let s = s16(j);
                        let (x, y) = (int(&sm, j) + shift - s, int(&pl, j) - s);
                        ds_sm += x * x;
                        ds_pl += y * y;
                        ds_max = ds_max.max(x.abs());
                        ds_cnt += 1;
                    }
                }
            }
            for (i, e) in [&e16, &e8, &esm, &epl].iter().enumerate() {
                all[i].0 = all[i].0.max(e.rel());
                all[i].1 += e.rel();
            }
            worst_kernel = worst_kernel.max(e8.rel());
            println!(
                "{li:2} | {:.5} ({:.4}) | {:.5} ({:.4}) | {:.5} ({:.4}) | {:.5} ({:.4}) | {:.4} / {:.4}  max {:.3} | {:.2} / {:.2}",
                e16.rel(), e16.worst, e8.rel(), e8.worst, esm.rel(), esm.worst, epl.rel(), epl.worst,
                (ds_sm / ds_cnt as f64).sqrt(), (ds_pl / ds_cnt as f64).sqrt(), ds_max,
                (kmean2 / (4.0 * 72.0)).sqrt(), (kvar / (4.0 * 72.0)).sqrt()
            );
        }
        let l = layers.len() as f64;
        println!(
            "{name}: relative RMS of the output over the layers, mean (max): pad80 {:.5} ({:.5}), q8 kernel {:.5} ({:.5}), CPU smoothed {:.5} ({:.5}), CPU plain {:.5} ({:.5})",
            all[0].1 / l, all[0].0, all[1].1 / l, all[1].0, all[2].1 / l, all[2].0, all[3].1 / l, all[3].0
        );
        assert!(worst_kernel < 0.05, "{name}: the INT8 kernel's error {worst_kernel}");
    }
}
