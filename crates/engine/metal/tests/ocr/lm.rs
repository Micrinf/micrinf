//! The recognizer's language model against the original: logits of the prompt and the greedy text.
use std::path::PathBuf;

use micrinf_engine_common::{
    ocr::{positions, EOS_ID, IMAGE_PAD_ID, LM_H},
    vision::{Grid, Patches},
};
use micrinf_engine_metal::{
    ocr::{DecodeRow, Lm, VisionTower},
    weights::npy::f16_to_f32,
};

use crate::common;
use crate::npy;

fn dirs() -> Option<(PathBuf, PathBuf)> {
    let (Some(m), Some(g)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var_os("MICRINF_OCR_GOLDEN")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_OCR_GOLDEN not set");
        return None;
    };
    Some((m.into(), g.into()))
}

/// One golden image as the language model's input: embeddings, positions, the prompt length and the original's text.
struct Case {
    embeds: Vec<f32>,
    pos: micrinf_engine_common::vision::PromptPositions,
    n: usize,
    want_gen: Vec<u32>,
    want_logits: Vec<f32>,
}

fn case(tower: &VisionTower, lm: &Lm, d: &std::path::Path) -> Case {
    let meta = std::fs::read_to_string(d.join("meta.json")).unwrap();
    let nums: Vec<usize> = meta
        .split("\"grid_thw\"")
        .nth(1)
        .unwrap()
        .split("]]")
        .next()
        .unwrap()
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|x| x.parse().ok())
        .collect();
    let grid = Grid { h: nums[1], w: nums[2] };
    // the image rows of the original model's own patches (the tower is tested on its own)
    let px = npy::read(&d.join("pixel_values.npy")).f32s();
    let rows = tower.run_grid(grid, &crate::tower::to_groups(&px, grid)).unwrap();
    let img: Vec<u16> = rows.buf.to_vec::<u16>();
    let ids: Vec<u32> = npy::read(&d.join("input_ids.npy")).i64s().iter().map(|&v| v as u32).collect();
    let first_pad = ids.iter().position(|&t| t == IMAGE_PAD_ID).unwrap();
    let pads = ids.iter().filter(|&&t| t == IMAGE_PAD_ID).count();
    assert_eq!(pads, rows.rows);
    let mut embeds = Vec::with_capacity(ids.len() * LM_H);
    let mut k = 0;
    for &t in &ids {
        if t == IMAGE_PAD_ID {
            embeds.extend(img[k * LM_H..][..LM_H].iter().map(|&h| f16_to_f32(h)));
            k += 1;
        } else {
            embeds.extend(lm.embedding(t));
        }
    }
    Case {
        embeds,
        pos: positions(first_pad, grid.h / 2, grid.w / 2, ids.len() - first_pad - pads),
        n: ids.len(),
        want_gen: npy::read(&d.join("gen_ids.npy")).i64s().iter().map(|&v| v as u32).collect(),
        want_logits: npy::read(&d.join("logits_last.npy")).f32s(),
    }
}

#[test]
fn prompt_logits_and_greedy_text_match_the_original() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let mut lm = Lm::open(&gpu, &model, 2, 2560, 1536, 2 * 20).unwrap();
    let only = std::env::var("MICRINF_OCR_ONLY").ok();
    for name in ["formula", "english", "korean", "table", "page"] {
        if only.as_deref().is_some_and(|o| o != name) {
            continue;
        }
        let d = golden.join(name);
        if !d.is_dir() {
            eprintln!("skipped: {} not found", d.display());
            continue;
        }
        let c = case(&tower, &lm, &d);
        let t0 = std::time::Instant::now();
        let (tok, _) = lm.prefill(0, &c.embeds, &c.pos.pos).unwrap();
        let prefill_ms = t0.elapsed().as_secs_f64() * 1e3;
        let got = lm.last_logits();
        let (mut num, mut den, mut max_abs) = (0f64, 0f64, 0f32);
        for (g, w) in got.iter().zip(&c.want_logits) {
            num += ((g - w) as f64).powi(2);
            den += (*w as f64).powi(2);
            max_abs = max_abs.max((g - w).abs());
        }
        println!(
            "{name}: prompt {} rows, prefill {prefill_ms:.0} ms (rough), logits rel RMS {:.5}, max abs {max_abs:.3}, first token {tok} (want {})",
            c.n,
            (num / den).sqrt(),
            c.want_gen[0]
        );
        let mut out = vec![tok];
        let t1 = std::time::Instant::now();
        let mut last = tok;
        while last != EOS_ID && out.len() < c.want_gen.len() + 8 {
            let cache_pos = c.n + out.len() - 1;
            let r = DecodeRow { seq: 0, token: last, cache_pos, rope_pos: cache_pos as i32 + c.pos.rope_delta };
            last = lm.decode(&[r]).unwrap()[0].0;
            out.push(last);
        }
        let dec_s = t1.elapsed().as_secs_f64();
        let same = out.iter().zip(&c.want_gen).take_while(|(a, b)| a == b).count();
        println!(
            "{name}: decoded {} tokens ({:.1} tok/s, rough), identical to the original for the first {same} of {}",
            out.len(),
            (out.len() - 1) as f64 / dec_s,
            c.want_gen.len()
        );
        assert!((num / den).sqrt() < 0.05, "{name}: logits differ");
        assert_eq!(out, c.want_gen, "{name}: text differs from the original");
    }
}

/// The 8-bit language model against the original: logits of the prompt, and the original's text fed token by token (the
/// original's own tokens as inputs): every step where the 8-bit model's next token is not the original's is printed with
/// its margin (the 8-bit logit of the token it took minus that of the original's token).
#[test]
fn int8_logits_and_teacher_forced_text() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let mut lm = Lm::open_with(&gpu, &model, 2, 2560, 1536, 2 * 20, true).unwrap();
    let mut worst = 0f64;
    for name in ["formula", "english", "korean", "table", "page"] {
        let d = golden.join(name);
        if !d.is_dir() {
            eprintln!("skipped: {} not found", d.display());
            continue;
        }
        let c = case(&tower, &lm, &d);
        let (tok, _) = lm.prefill(0, &c.embeds, &c.pos.pos).unwrap();
        let got = lm.last_logits();
        let (mut num, mut den) = (0f64, 0f64);
        for (g, w) in got.iter().zip(&c.want_logits) {
            num += ((g - w) as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        let rms = (num / den).sqrt();
        worst = worst.max(rms);
        let mut diffs = Vec::new();
        if tok != c.want_gen[0] {
            diffs.push((0, tok, c.want_gen[0], got[tok as usize] - got[c.want_gen[0] as usize]));
        }
        for i in 1..c.want_gen.len() {
            let cache_pos = c.n + i - 1;
            let r = DecodeRow {
                seq: 0,
                token: c.want_gen[i - 1],
                cache_pos,
                rope_pos: cache_pos as i32 + c.pos.rope_delta,
            };
            let t = lm.decode(&[r]).unwrap()[0].0;
            if t != c.want_gen[i] {
                let l = lm.last_logits();
                diffs.push((i, t, c.want_gen[i], l[t as usize] - l[c.want_gen[i] as usize]));
            }
        }
        println!(
            "{name}: {} tokens, prompt logits rel RMS {rms:.5}, {} steps with another token than the original: {diffs:?} (step, taken, original's, margin)",
            c.want_gen.len(),
            diffs.len()
        );
    }
    assert!(worst < 0.05, "logits differ: rel RMS {worst}");
}

/// Two sequences of different lengths decoded as the two rows of one step give each its own text.
#[test]
fn batched_decode_keeps_the_sequences_apart() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let mut lm = Lm::open(&gpu, &model, 3, 2560, 1536, 3 * 20).unwrap();
    let names = ["formula", "table", "english"];
    let cases: Vec<Case> = names.iter().map(|n| case(&tower, &lm, &golden.join(n))).collect();
    let mut outs: Vec<Vec<u32>> = Vec::new();
    for (i, c) in cases.iter().enumerate() {
        outs.push(vec![lm.prefill(i, &c.embeds, &c.pos.pos).unwrap().0]);
    }
    let t = std::time::Instant::now();
    let mut steps = 0;
    loop {
        let rows: Vec<(usize, DecodeRow)> = cases
            .iter()
            .enumerate()
            .filter(|(i, c)| *outs[*i].last().unwrap() != EOS_ID && outs[*i].len() < c.want_gen.len() + 8)
            .map(|(i, c)| {
                let cache_pos = c.n + outs[i].len() - 1;
                (
                    i,
                    DecodeRow {
                        seq: i,
                        token: *outs[i].last().unwrap(),
                        cache_pos,
                        rope_pos: cache_pos as i32 + c.pos.rope_delta,
                    },
                )
            })
            .collect();
        if rows.is_empty() {
            break;
        }
        let got = lm.decode(&rows.iter().map(|r| r.1).collect::<Vec<_>>()).unwrap();
        for ((i, _), (tok, _)) in rows.iter().zip(got) {
            outs[*i].push(tok);
        }
        steps += 1;
    }
    println!("batched: {steps} steps of up to 3 rows in {:.0} ms (rough)", t.elapsed().as_secs_f64() * 1e3);
    for (i, c) in cases.iter().enumerate() {
        assert_eq!(outs[i], c.want_gen, "{}: text differs from the original", names[i]);
    }
}

/// Time of a decode step against the number of rows (printed, not asserted: for planning batches; rough on a shared
/// GPU). The cache is not filled, only the positions are set: the arithmetic of a step does not depend on the data.
#[test]
fn decode_step_time_by_rows() {
    let Some(model) = std::env::var_os("MICRINF_OCR_DIR") else { return };
    let Some(gpu) = common::gpu() else { return };
    // `MICRINF_OCR_MODE`: fp16 (default), int8-rows (8-bit, `ocr_matmul_rows_int8` up to 16 rows) or int8 (8-bit, the NAX
    // product from 5 rows)
    let mode = std::env::var("MICRINF_OCR_MODE").unwrap_or_else(|_| "fp16".into());
    let int8 = mode != "fp16";
    let mut lm = Lm::open_with(&gpu, std::path::Path::new(&model), 32, 2048, 64, 32 * 16, int8).unwrap();
    lm.set_int8_wide(mode == "int8");
    for ctx in [400usize, 1600] {
        for n in [1usize, 2, 4, 8, 16, 24, 32] {
            let step = |lm: &mut Lm, i: usize| {
                let rows: Vec<DecodeRow> = (0..n)
                    .map(|s| DecodeRow {
                        seq: s,
                        token: 1000 + s as u32,
                        cache_pos: ctx + i,
                        rope_pos: (ctx + i) as i32,
                    })
                    .collect();
                lm.decode(&rows).unwrap();
            };
            for i in 0..5 {
                step(&mut lm, i);
            }
            let t = std::time::Instant::now();
            let mut gpu_ms = 0.0;
            for i in 0..40 {
                step(&mut lm, i);
                gpu_ms += lm.last_gpu_ms();
            }
            let ms = t.elapsed().as_secs_f64() * 1e3 / 40.0;
            println!(
                "decode {} ctx {ctx} rows {n:2}: {ms:6.2} ms/step (gpu {:5.2}), {:6.1} tok/s over rows",
                mode,
                gpu_ms / 40.0,
                n as f64 * 1e3 / ms
            );
        }
    }
}

#[test]
fn proposals_continue_the_text_after_its_last_repeat() {
    use micrinf_engine_metal::ocr::propose;
    // the end "5 6 7" occurred before, followed by 8 9
    assert_eq!(propose(&[1, 5, 6, 7, 8, 9, 2, 5, 6, 7], 4), [8, 9, 2, 5]);
    // the most recent earlier occurrence wins
    assert_eq!(propose(&[5, 6, 7, 1, 5, 6, 7, 2, 5, 6, 7], 1), [2]);
    // only the last two tokens repeat
    assert_eq!(propose(&[9, 6, 7, 3, 4, 6, 7], 2), [3, 4]);
    // nothing repeats, nothing asked, too short
    assert!(propose(&[1, 2, 3, 4, 5], 4).is_empty());
    assert!(propose(&[1, 5, 6, 7, 5, 6, 7], 0).is_empty());
    assert!(propose(&[1, 2], 4).is_empty());
}

/// The golden images as recognizer inputs: patches, prompt ids and the original's text (without the end token).
fn golden_jobs(golden: &std::path::Path, names: &[&str]) -> (Vec<Patches>, Vec<Vec<u32>>, Vec<Vec<u32>>) {
    let (mut patches, mut ids, mut want) = (Vec::new(), Vec::new(), Vec::new());
    for n in names {
        let d = golden.join(n);
        let meta = std::fs::read_to_string(d.join("meta.json")).unwrap();
        let nums: Vec<usize> = meta
            .split("\"grid_thw\"")
            .nth(1)
            .unwrap()
            .split("]]")
            .next()
            .unwrap()
            .split(|c: char| !c.is_ascii_digit())
            .filter_map(|x| x.parse().ok())
            .collect();
        let grid = Grid { h: nums[1], w: nums[2] };
        let px = npy::read(&d.join("pixel_values.npy")).f32s();
        patches.push(Patches { grid, temporal: 1, data: crate::tower::to_groups(&px, grid) });
        ids.push(npy::read(&d.join("input_ids.npy")).i64s().iter().map(|&v| v as u32).collect::<Vec<u32>>());
        let g: Vec<u32> = npy::read(&d.join("gen_ids.npy")).i64s().iter().map(|&v| v as u32).collect();
        want.push(g[..g.len() - 1].to_vec());
    }
    (patches, ids, want)
}

/// Speculative decoding changes the speed and nothing else: the recognizer's answers with drafts are the answers of
/// plain decoding, and these are the original model's greedy texts.
#[test]
fn drafts_do_not_change_the_answers() {
    use micrinf_engine_metal::ocr::{Job, Recognizer};
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let mut rec = Recognizer::open(&gpu, &model, 3, 400, 64).unwrap();
    let names = ["table", "english", "korean"];
    let (patches, ids, want) = golden_jobs(&golden, &names);
    let jobs: Vec<Job> = patches.iter().zip(&ids).map(|(p, i)| Job { patches: p, prompt: i.clone() }).collect();
    rec.set_draft(0);
    let (plain, _) = rec.recognize(&jobs).unwrap();
    rec.set_draft(3);
    let (spec, st) = rec.recognize(&jobs).unwrap();
    for (i, n) in names.iter().enumerate() {
        assert_eq!(plain[i].tokens, want[i], "{n}: plain decoding differs from the original");
        assert_eq!(spec[i].tokens, plain[i].tokens, "{n}: drafts changed the text");
    }
    println!("drafts: {} of {} proposed tokens confirmed in {} steps", st.accepted, st.drafted, st.steps);
}

/// Sequences share a small pool of cache pages: jobs wait for pages, pages are reused after a job ends, a sequence that
/// finds none waits, all that wait make the youngest start over, and in every case the answers are the original's.
/// Only a job that alone needs more than the pool ends early, and the stats say so.
#[test]
fn a_small_page_pool_never_changes_an_answer() {
    use micrinf_engine_metal::ocr::{Job, Recognizer};
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let names = ["table", "english", "korean", "table", "english", "korean"];
    let (patches, ids, want) = golden_jobs(&golden, &names);
    let jobs: Vec<Job> = patches.iter().zip(&ids).map(|(p, i)| Job { patches: p, prompt: i.clone() }).collect();
    // 3 slots, 9 pages (1,152 positions): at most two of these sequences at a time
    let mut rec = Recognizer::open(&gpu, &model, 3, 400, 9).unwrap();
    let (got, st) = rec.recognize(&jobs).unwrap();
    for (i, n) in names.iter().enumerate() {
        assert!(!got[i].cut, "{n} {i}: cut");
        assert_eq!(got[i].tokens, want[i], "{n} {i}: differs from the original");
    }
    assert_eq!(st.pool_cuts, 0);
    // two english texts of 335 + 69 positions need 4 pages each; the pool has 7, so one waits for the other's page
    let two: Vec<Job> = [1, 1].iter().map(|&i| Job { patches: &patches[i], prompt: ids[i].clone() }).collect();
    let mut rec = Recognizer::open(&gpu, &model, 2, 400, 7).unwrap();
    rec.set_draft(0);
    let (got, st) = rec.recognize(&two).unwrap();
    assert!(st.waits > 0 && st.restarts == 0 && st.pool_cuts == 0, "{st:?}");
    assert!(got.iter().all(|a| !a.cut && a.tokens == want[1]));
    // two page texts (1,273 + 255 positions, 11 and 12 pages): with 22 pages both grow into the last page at the same
    // time and none is free, so the younger starts over after the older is done
    let (pp, pi, pw) = golden_jobs(&golden, &["page", "page"]);
    let pages: Vec<Job> = pp.iter().zip(&pi).map(|(p, i)| Job { patches: p, prompt: i.clone() }).collect();
    let mut rec = Recognizer::open(&gpu, &model, 2, 400, 22).unwrap();
    rec.set_draft(0);
    let (got, st) = rec.recognize(&pages).unwrap();
    assert!(st.restarts >= 1 && st.pool_cuts == 0, "{st:?}");
    assert!(got.iter().all(|a| !a.cut && a.tokens == pw[0]));
    // one page text alone in 11 pages: it needs 12, nothing can help, it ends early and says so
    let mut rec = Recognizer::open(&gpu, &model, 1, 400, 11).unwrap();
    rec.set_draft(0);
    let (got, st) = rec.recognize(&pages[..1]).unwrap();
    assert_eq!(st.pool_cuts, 1);
    assert!(got[0].cut && got[0].tokens.len() < pw[0].len() && pw[0].starts_with(&got[0].tokens));
    // the same with another job behind it: the next one starts after the cut
    let (got, st) = rec.recognize(&pages).unwrap();
    assert_eq!(st.pool_cuts, 2);
    assert!(got.iter().all(|a| a.cut && pw[0].starts_with(&a.tokens)));
}

/// Prefill time of the golden prompts: FP16, 8-bit through an FP16 copy of each matrix, and 8-bit dequantizing inside the
/// product. Prints the best and the median of 7 runs (rough: the GPU may be shared).
#[test]
fn prefill_time_by_weights() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let lm16 = Lm::open(&gpu, &model, 1, 2560, 1536, 20).unwrap();
    let cases: Vec<_> =
        ["english", "table", "page"].iter().map(|n| (*n, case(&tower, &lm16, &golden.join(n)))).collect();
    drop(lm16);
    for (mode, int8, direct) in [("fp16", false, true), ("int8 copy", true, false), ("int8 direct", true, true)] {
        let mut lm = Lm::open_with(&gpu, &model, 1, 2560, 1536, 20, int8).unwrap();
        lm.set_int8_direct(direct);
        for (name, c) in &cases {
            let mut ms: Vec<f64> = (0..7)
                .map(|_| {
                    let t = std::time::Instant::now();
                    lm.prefill(0, &c.embeds, &c.pos.pos).unwrap();
                    t.elapsed().as_secs_f64() * 1e3
                })
                .collect();
            ms.sort_by(|a, b| a.total_cmp(b));
            println!("prefill {mode:12} {name:8} {:4} rows: best {:6.1} ms, median {:6.1} ms", c.n, ms[0], ms[3]);
        }
    }
}

/// 8-bit decode steps of 8 rows (the NAX tile of 5 to 16 rows): eight slots with the same prompt, fed the original's
/// tokens, each row takes the original's next token (as the 1-row steps do in `int8_logits_and_teacher_forced_text`).
#[test]
fn int8_wide_steps_keep_the_text() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    let mut lm = Lm::open_with(&gpu, &model, 8, 2560, 1536, 8 * 8, true).unwrap();
    let c = case(&tower, &lm, &golden.join("english"));
    for seq in 0..8 {
        lm.prefill(seq, &c.embeds, &c.pos.pos).unwrap();
    }
    for i in 1..c.want_gen.len() {
        let cache_pos = c.n + i - 1;
        let rows: Vec<DecodeRow> = (0..8)
            .map(|seq| DecodeRow {
                seq,
                token: c.want_gen[i - 1],
                cache_pos,
                rope_pos: cache_pos as i32 + c.pos.rope_delta,
            })
            .collect();
        let got = lm.decode(&rows).unwrap();
        for (r, g) in got.iter().enumerate() {
            assert_eq!(g.0, c.want_gen[i], "row {r}, step {i}");
        }
    }
}
