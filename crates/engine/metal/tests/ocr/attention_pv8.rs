//! What INT8 weights times INT8 values (P·V) cost in the recognizer tower's attention, on the q, k and v of every block
//! of real images, on the CPU in f64 with the kernel's steps (blocks of 96 keys, running maximum, the weights of a block
//! in [0, 1] rounded to 8 bits, the values as 8 bits with a scale per channel of the image or per channel of a block,
//! int32 sums per block scaled into a float accumulator). Prints the relative RMS error of the output against the exact
//! attention for each form, per layer and over the layers. `MICRINF_OCR_DIR` and `MICRINF_OCR_GOLDEN` as for the tower
//! test; `MICRINF_PV8_IMAGES=english,page` picks the images.
use micrinf_engine_metal::{ocr::VisionTower, weights::npy::f16_to_f32};

use crate::common;
use crate::common::attn_q8::LD;
use crate::npy;
use crate::tower::{dirs, grid_of, to_groups};

const HEADS: [usize; 4] = [0, 5, 10, 15];

fn sample_rows(n: usize) -> Vec<usize> {
    (0..40).map(|i| (i * n / 40 + (i * 37) % (n / 40).max(1)).min(n - 1)).collect()
}

/// (name, weight levels, value form): value form 0 = scale per channel of the image, 1 = per channel of each block
/// of 96 keys; the sum of the weights from the rounded weights (true) or the exact ones.
const FORMS: [(&str, f64, u8, bool); 12] = [
    ("local P127 V-image", -127.0, 0, false),
    ("local P127 V-image sumq", -127.0, 0, true),
    ("local P255 V-image", -255.0, 0, false),
    ("local P255 V-image sumq", -255.0, 0, true),
    ("P127 V-centered", 127.0, 2, false),
    ("P255 V-centered", 255.0, 2, false),
    ("P127 V-image", 127.0, 0, false),
    ("P127 V-image sumq", 127.0, 0, true),
    ("P127 V-block", 127.0, 1, false),
    ("P127 V-block sumq", 127.0, 1, true),
    ("P255 V-block sumq", 255.0, 1, true),
    ("P127 V-block, P half", 0.0, 1, false),
];

#[test]
fn attention_pv8_error_by_layer() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let names = std::env::var("MICRINF_PV8_IMAGES").unwrap_or_else(|_| "english,page".into());
    let tower = VisionTower::open(&gpu, &model).unwrap();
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
        println!("== {name}: {n} patches, {} layers; relative RMS error of the output", layers.len());
        let mut tot = vec![(0.0f64, 0.0f64); FORMS.len()];
        for (li, [q, k, v]) in layers.iter().enumerate() {
            let (qh, kh, vh): (Vec<u16>, Vec<u16>, Vec<u16>) = (q.to_vec(), k.to_vec(), v.to_vec());
            let f = |b: &[u16], hd: usize, t: usize, dd: usize| f16_to_f32(b[(hd * np + t) * LD + dd]) as f64;
            let mut num = vec![0.0f64; FORMS.len()];
            let mut den = 0.0f64;
            let (mut vmax_rms, mut vtok) = (0.0f64, 0.0f64);
            for &hd in &HEADS {
                // value scales: per channel over the image, per channel over each block of 96 keys
                let nb = n.div_ceil(96);
                let mut s_img = [0.0f64; 72];
                let mean: Vec<f64> =
                    (0..72).map(|dd| (0..n).map(|j| f(&vh, hd, j, dd)).sum::<f64>() / n as f64).collect();
                let mut s_cen = [0.0f64; 72];
                let mut s_blk = vec![[0.0f64; 72]; nb];
                for dd in 0..72 {
                    let mut ss = 0.0;
                    for j in 0..n {
                        let a = f(&vh, hd, j, dd).abs();
                        s_img[dd] = s_img[dd].max(a);
                        s_cen[dd] = s_cen[dd].max((f(&vh, hd, j, dd) - mean[dd]).abs());
                        s_blk[j / 96][dd] = s_blk[j / 96][dd].max(a);
                        ss += a * a;
                    }
                    vmax_rms += s_img[dd] / (ss / n as f64).sqrt().max(1e-9);
                    s_img[dd] /= 127.0;
                    s_cen[dd] /= 127.0;
                    for b in s_blk.iter_mut() {
                        b[dd] /= 127.0;
                    }
                }
                vtok += 72.0;
                for &t in &rows {
                    let s: Vec<f64> = (0..n)
                        .map(|j| (0..72).map(|dd| f(&qh, hd, t, dd) * f(&kh, hd, j, dd)).sum::<f64>() * scale)
                        .collect();
                    let mx = s.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = s.iter().map(|x| (x - mx).exp()).sum();
                    let want: Vec<f64> = (0..72)
                        .map(|dd| (0..n).map(|j| (s[j] - mx).exp() * f(&vh, hd, j, dd)).sum::<f64>() / z)
                        .collect();
                    for (fi, &(_, levels, vform, sumq)) in FORMS.iter().enumerate() {
                        let mut m = f64::MIN;
                        let mut sum = 0.0f64;
                        let mut acc = [0.0f64; 72];
                        for b in 0..n.div_ceil(96) {
                            let (j0, j1) = (b * 96, ((b + 1) * 96).min(n));
                            let loc = levels < 0.0;
                            let lv = levels.abs();
                            let bmx = s[j0..j1].iter().cloned().fold(f64::MIN, f64::max);
                            let bm = bmx.max(m);
                            let al = if m == f64::MIN { 0.0 } else { (m - bm).exp() };
                            sum *= al;
                            for a in acc.iter_mut() {
                                *a *= al;
                            }
                            m = bm;
                            // weights relative to the block's own maximum (local) or the running one
                            let (ref_max, back) = if loc { (bmx, (bmx - bm).exp()) } else { (bm, 1.0) };
                            let mut pq = Vec::with_capacity(j1 - j0);
                            for j in j0..j1 {
                                let e = (s[j] - ref_max).exp();
                                let p = if lv == 0.0 { half_round(e) } else { (e * lv).round_ties_even() / lv };
                                sum += (if sumq { p } else { e }) * back;
                                pq.push(p);
                            }
                            for dd in 0..72 {
                                let sc = match vform {
                                    0 => s_img[dd],
                                    1 => s_blk[b][dd],
                                    _ => s_cen[dd],
                                };
                                let mu = if vform == 2 { mean[dd] } else { 0.0 };
                                let mut a = 0.0;
                                for (i, j) in (j0..j1).enumerate() {
                                    let qv =
                                        if sc > 0.0 { ((f(&vh, hd, j, dd) - mu) / sc).round_ties_even() } else { 0.0 };
                                    a += pq[i] * qv;
                                }
                                acc[dd] += (a * sc + mu * pq.iter().sum::<f64>()) * back;
                            }
                        }
                        for dd in 0..72 {
                            num[fi] += (acc[dd] / sum - want[dd]).powi(2);
                        }
                    }
                    den += want.iter().map(|x| x * x).sum::<f64>();
                }
            }
            let _ = vtok;
            print!("{li:2} |");
            for (fi, x) in num.iter().enumerate() {
                let r = (x / den).sqrt();
                tot[fi].0 = tot[fi].0.max(r);
                tot[fi].1 += r;
                print!(" {r:.5}");
            }
            println!(" | v max/rms per channel {:.1}", vmax_rms / (4.0 * 72.0));
        }
        let l = layers.len() as f64;
        for (fi, f) in FORMS.iter().enumerate() {
            println!("{name}: {:22} mean {:.5} max {:.5}", f.0, tot[fi].1 / l, tot[fi].0);
        }
    }
}

/// x in [0, 1] rounded to the nearest fp16.
fn half_round(x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    let e = x.log2().floor().max(-14.0);
    let step = (e - 10.0).exp2();
    (x / step).round_ties_even() * step
}
