//! The language model with int8 x int8 products (`Lm::open_mode(.., Int8x8)`) against FP16 and the affine int8 model on
//! real prompts: what the products' inputs look like with and without the rotation, the error of each product on the same
//! input, the logits, and the speed. The prompts are dumps of `micrinf ocr --dump-prefill DIR`:
//! `MICRINF_OCR_DIR=<model folder> MICRINF_OCR_DUMP=<DIR>` (optionally `MICRINF_OCR_DUMP_FILES=0,3` to pick files).
use std::path::PathBuf;

use micrinf_engine_common::ocr::{LM_H, LM_VOCAB};
use micrinf_engine_metal::ocr::{q8::rotate_row, DecodeRow, Lm, LmWeights};

use crate::common;

struct Prompt {
    name: String,
    embeds: Vec<f32>,
    pos: Vec<[i32; 3]>,
}

fn dirs() -> Option<(PathBuf, PathBuf)> {
    let (Some(m), Some(d)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var_os("MICRINF_OCR_DUMP")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_OCR_DUMP not set");
        return None;
    };
    Some((m.into(), d.into()))
}

fn prompts(dump: &std::path::Path) -> Vec<Prompt> {
    let pick: Option<Vec<String>> =
        std::env::var("MICRINF_OCR_DUMP_FILES").ok().map(|v| v.split(',').map(|s| s.to_string()).collect());
    let mut files: Vec<_> = std::fs::read_dir(dump)
        .unwrap()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "bin"))
        .collect();
    files.sort();
    files
        .into_iter()
        .filter(|p| {
            pick.as_ref().is_none_or(|v| v.iter().any(|s| p.file_stem().unwrap().to_string_lossy() == s.as_str()))
        })
        .map(|p| {
            let b = std::fs::read(&p).unwrap();
            let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
            let embeds = (0..n * LM_H).map(|i| f(4 + 4 * i)).collect();
            let at = 4 + 4 * n * LM_H;
            let pos = (0..n)
                .map(|r| {
                    let g = |c: usize| i32::from_le_bytes(b[at + 12 * r + 4 * c..][..4].try_into().unwrap());
                    [g(0), g(1), g(2)]
                })
                .collect();
            Prompt { name: p.file_stem().unwrap().to_string_lossy().into_owned(), embeds, pos }
        })
        .collect()
}

fn rel_rms(got: &[f32], want: &[f32]) -> f64 {
    let num: f64 = got.iter().zip(want).map(|(g, w)| ((g - w) as f64).powi(2)).sum();
    (num / want.iter().map(|w| (*w as f64).powi(2)).sum::<f64>()).sqrt()
}

/// KL(softmax(p) || softmax(q)) of two rows of logits.
fn kl(p: &[f32], q: &[f32]) -> f64 {
    let lse = |v: &[f32]| {
        let m = v.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
        m + v.iter().map(|&x| (x as f64 - m).exp()).sum::<f64>().ln()
    };
    let (lp, lq) = (lse(p), lse(q));
    p.iter().zip(q).map(|(&a, &b)| (a as f64 - lp).exp() * ((a as f64 - lp) - (b as f64 - lq))).sum()
}

const KINDS: [&str; 5] = ["qkv", "o", "gate+up", "down", "head"];

#[test]
fn products_logits_and_input_ranges_on_real_prompts() {
    let Some((model, dump)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    micrinf_engine_metal::ocr::set_weight_cache(Some(model.join(".micrinf-fp16")));
    let ps = prompts(&dump);
    let open = |mode| Lm::open_mode(&gpu, &model, 1, 2560, 1536, 20, mode).unwrap();
    let mut f16 = open(LmWeights::Fp16);
    let mut i8a = open(LmWeights::Int8);
    let mut q8 = open(LmWeights::Int8x8);
    f16.set_capture(true).unwrap();
    for p in &ps {
        let n = p.pos.len();
        let t = f16.prefill(0, &p.embeds, &p.pos).unwrap().0;
        let (ta, tb) = (i8a.prefill(0, &p.embeds, &p.pos).unwrap().0, q8.prefill(0, &p.embeds, &p.pos).unwrap().0);
        let (l0, l1, l2) = (f16.last_logits(), i8a.last_logits(), q8.last_logits());
        println!(
            "prompt {} ({n} rows): logits rel RMS vs FP16: int8 affine {:.4}, int8x8 {:.4}; KL: affine {:.5}, int8x8 {:.5}; first token fp16 {t} affine {ta} int8x8 {tb}",
            p.name,
            rel_rms(&l1, &l0),
            rel_rms(&l2, &l0),
            kl(&l0, &l1),
            kl(&l0, &l2)
        );
        assert_eq!(l0.len(), LM_VOCAB);
        // the inputs of the products as FP16 makes them: max / RMS of a row, as is and rotated
        for kind in 0..4 {
            let (mut sum_a, mut sum_b, mut worst_a, mut worst_b, mut cnt) = (0f64, 0f64, 0f64, 0f64, 0usize);
            let (mut err2, mut ref2, mut worst_layer) = (0f64, 0f64, (0f64, 0usize));
            for layer in 0..18 {
                let x = f16.captured(layer, kind, n);
                let k = x.len() / n;
                for r in 0..n {
                    let row = &x[r * k..][..k];
                    let rms = (row.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / k as f64).sqrt();
                    let mut rot = row.to_vec();
                    rotate_row(&mut rot);
                    let top = |v: &[f32]| v.iter().fold(0f64, |m, a| m.max(a.abs() as f64));
                    let (a, b) = (top(row) / rms, top(&rot) / rms);
                    sum_a += a;
                    sum_b += b;
                    worst_a = worst_a.max(a);
                    worst_b = worst_b.max(b);
                    cnt += 1;
                }
                let y0 = f16.check_product(layer, kind, &x).unwrap();
                let y1 = q8.check_product(layer, kind, &x).unwrap();
                let e = rel_rms(&y1, &y0);
                err2 += y1.iter().zip(&y0).map(|(a, b)| ((a - b) as f64).powi(2)).sum::<f64>();
                ref2 += y0.iter().map(|b| (*b as f64).powi(2)).sum::<f64>();
                if e > worst_layer.0 {
                    worst_layer = (e, layer);
                }
            }
            println!(
                "  {:8} input max/RMS per row: mean {:6.1} -> {:5.1} rotated, worst row {:7.1} -> {:5.1}; product error vs FP16 (same input): rel RMS {:.4} over layers, worst layer {} {:.4}",
                KINDS[kind],
                sum_a / cnt as f64,
                sum_b / cnt as f64,
                worst_a,
                worst_b,
                (err2 / ref2).sqrt(),
                worst_layer.1,
                worst_layer.0
            );
        }
        // the head on the last row
        let x = f16.captured(0, 4, 1);
        let (y0, y1) = (f16.check_product(0, 4, &x).unwrap(), q8.check_product(0, 4, &x).unwrap());
        println!("  head     product error vs FP16: rel RMS {:.4}", rel_rms(&y1, &y0));
    }
}

/// Prefill and decode-step time of the three weights, alternating within one run: a prompt of 330 and one of 1,300 rows
/// (the first prompt's rows, repeated), and a decode step of 1, 2, 4, 8 and 16 rows at two cache lengths.
#[test]
fn speed_of_the_three_weights() {
    let Some((model, dump)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    micrinf_engine_metal::ocr::set_weight_cache(Some(model.join(".micrinf-fp16")));
    let ps = prompts(&dump);
    let open = |mode, seqs| Lm::open_mode(&gpu, &model, seqs, 2560, 1536, 14 * seqs, mode).unwrap();
    let modes = [("fp16", LmWeights::Fp16), ("int8", LmWeights::Int8), ("int8x8", LmWeights::Int8x8)];
    let mut lms: Vec<Lm> = modes.iter().map(|m| open(m.1, 16)).collect();
    let base = ps.iter().max_by_key(|p| p.pos.len()).unwrap();
    let m = base.pos.len();
    for rows in [330usize, 1300] {
        let embeds: Vec<f32> = (0..rows * LM_H).map(|i| base.embeds[i % (m * LM_H)]).collect();
        let pos: Vec<[i32; 3]> = (0..rows).map(|i| base.pos[i % m]).collect();
        let mut ms = vec![Vec::new(); 3];
        for _round in 0..8 {
            for (i, lm) in lms.iter_mut().enumerate() {
                for _ in 0..3 {
                    lm.prefill(0, &embeds, &pos).unwrap();
                    ms[i].push(lm.last_gpu_ms());
                }
            }
        }
        for (i, (name, _)) in modes.iter().enumerate() {
            let v = &mut ms[i];
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            println!(
                "prefill {rows:4} rows {name:7}: best {:7.1} ms, median {:7.1} ms (gpu time of 24 runs)",
                v[0],
                v[v.len() / 2]
            );
        }
    }
    for ctx in [400usize, 1600] {
        for n in [1usize, 2, 4, 8, 16] {
            let mut ms = vec![Vec::new(); 3];
            for _round in 0..3 {
                for (i, lm) in lms.iter_mut().enumerate() {
                    for s in 0..8 {
                        let rows: Vec<DecodeRow> = (0..n)
                            .map(|q| DecodeRow {
                                seq: q,
                                token: 1000 + q as u32,
                                cache_pos: ctx + s,
                                rope_pos: (ctx + s) as i32,
                            })
                            .collect();
                        lm.decode(&rows).unwrap();
                        if s >= 2 {
                            ms[i].push(lm.last_gpu_ms());
                        }
                    }
                }
            }
            let med = |v: &mut Vec<f64>| {
                v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                (v[0], v[v.len() / 2])
            };
            let r: Vec<_> = ms.iter_mut().map(med).collect();
            println!(
                "decode ctx {ctx:4} rows {n:2}: fp16 {:5.2}/{:5.2}  int8 {:5.2}/{:5.2}  int8x8 {:5.2}/{:5.2} ms (best/median gpu)",
                r[0].0, r[0].1, r[1].0, r[1].1, r[2].0, r[2].1
            );
        }
    }
}
