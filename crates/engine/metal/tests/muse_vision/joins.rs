//! What the join must hold beyond the 12 questions: a prompt cut inside a picture's run, the picture rows kept by digest, and a
//! cancel inside a picture. `MICRINF_MUSE_MODEL=<model folder>`; the backend checks also need the variables of `questions.rs`.
use std::{
    path::PathBuf,
    sync::{atomic::Ordering, Arc},
};

use micrinf_engine_common::vision::{
    muse_image::{prepare_image, MAX_TOKENS},
    Grid, ImageSource,
};
use micrinf_engine_metal::{
    backend::{EndReason, From, GenEvent, MetalBackend},
    muse::{codes::f16_bits, model::Want, Inject, Model},
    qwen4::run::{DraftOpts, EngineOpts},
};

use crate::tower::read_ppm;

/// A prompt whose picture run is cut by a pass boundary: one pass over everything, and two passes with the cut inside the run
/// (the second continues at row 12 of the picture), give the same logits for the last token, bit for bit.
#[test]
fn a_prefix_cut_inside_a_picture_continues_at_its_row() {
    let Some(dir) = std::env::var_os("MICRINF_MUSE_MODEL").map(PathBuf::from) else {
        eprintln!("skipped: MICRINF_MUSE_MODEL not set");
        return;
    };
    let mut model = Model::load(&dir).unwrap();
    let h = 6656;
    let ids: Vec<u32> = (0..60u32).map(|i| 3000 + (i * 7919) % 20000).collect();
    let (at, count) = (10usize, 24usize);
    let rows = model.gpu.buffer(count * h * 2).unwrap();
    let mut seed = 1u64;
    // SAFETY: a fresh buffer: no other view, never submitted to the GPU
    for v in unsafe { rows.as_mut_slice::<u16>() } {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *v = f16_bits(((seed >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * 4.0);
    }
    let run = |model: &mut Model, parts: &[(usize, usize, Vec<Inject>)]| -> Vec<f32> {
        let mut kv = model.new_kv(ids.len() + 16).unwrap();
        for (i, (from, to, images)) in parts.iter().enumerate() {
            model.set_images(images.clone());
            let want = if i + 1 == parts.len() { Want::Rows(1) } else { Want::Nothing };
            model.forward(&mut kv, &ids[*from..*to], want, None).unwrap();
        }
        model.logits_vec(0)
    };
    let inject = |at, src, count| Inject { rows: rows.clone(), at, src, count };
    let whole = run(&mut model, &[(0, 60, vec![inject(at, 0, count)])]);
    // cut at token 22: 12 rows of the picture before it, 12 after
    let cut = run(&mut model, &[(0, 22, vec![inject(at, 0, 12)]), (22, 60, vec![inject(0, 12, 12)])]);
    let differ = whole.iter().zip(&cut).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    assert_eq!(differ, 0, "{differ} logits differ when the prompt is cut inside the picture");
    // and the picture matters
    let without = run(&mut model, &[(0, 60, vec![])]);
    assert!(whole.iter().zip(&without).any(|(a, b)| a.to_bits() != b.to_bits()), "the rows changed nothing");
}

fn greedy() -> micrinf_engine_metal::backend::Sampling {
    micrinf_engine_metal::backend::Sampling {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        presence_penalty: 0.0,
        script_penalty: 0.0,
        foreign: Default::default(),
        ban: Default::default(),
        repeat: Default::default(),
        seed: None,
    }
}

/// A picture asked about again (same digest) is not computed again and gives the same answer; a cancel inside a picture ends the
/// request as cancelled, and the next request for the same picture works and answers as the first.
#[test]
fn the_rows_are_kept_and_a_cancel_inside_a_picture_gives_way() {
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(model), Some(prompts), Some(pics)) =
        (get("MICRINF_MUSE_MODEL"), get("MICRINF_MUSE_VISION_PROMPTS"), get("MICRINF_MUSE_VISION_PICS"))
    else {
        eprintln!("skipped: MICRINF_MUSE_MODEL / _VISION_PROMPTS / _VISION_PICS not set");
        return;
    };
    let all: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&prompts).unwrap()).unwrap();
    let item = &all["flower"];
    let ids: Vec<u32> = item["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let grid = Grid { h: item["grid"][0].as_u64().unwrap() as usize, w: item["grid"][1].as_u64().unwrap() as usize };
    let file = pics.join("flower.ppm");
    let source = |digest: u8| {
        let file = file.clone();
        Arc::new(ImageSource::new([digest; 32], grid, move || {
            let (h, w, rgb) = read_ppm(&file);
            Ok(prepare_image(&rgb, h, w, MAX_TOKENS)?.into_source_patches())
        }))
    };
    let mut o = EngineOpts::new(&model);
    o.capacity = 2048;
    o.cache_dir = None;
    o.dflash = Some(DraftOpts { dir: model.join("dflash2"), drafts: 0, tree: 0 });
    let mut b = MetalBackend::spawn(o).unwrap();
    b.set_end_tokens(vec![200001, 200008]);
    let cancel = b.cancel_handle();
    let tokens = grid.h * grid.w / 4;
    // (tokens, how many progress events were about the picture itself, end reason)
    let ask = |b: &mut MetalBackend, digest: u8, cancel_inside: bool| {
        b.set_images(vec![(source(digest), 0)]);
        b.release().unwrap();
        let (mut toks, mut seen) = (Vec::new(), 0);
        let end = b
            .generate(From::Live, &ids, 24, &greedy(), None, &mut |ev| match ev {
                GenEvent::Token(t) => toks.push(t),
                GenEvent::Progress(_, total) if total == tokens => {
                    seen += 1;
                    if cancel_inside {
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                _ => {}
            })
            .unwrap();
        (toks, seen, end.reason)
    };
    let (first, seen1, r1) = ask(&mut b, 1, false);
    assert!(
        seen1 > 0 && !first.is_empty() && r1 != EndReason::Cancelled,
        "the first request: {seen1} steps, {} tokens",
        first.len()
    );
    let (second, seen2, _) = ask(&mut b, 1, false);
    assert_eq!(seen2, 0, "the picture was computed again");
    assert_eq!(second, first, "the kept rows gave another answer");
    let (cut, seen3, r3) = ask(&mut b, 2, true);
    assert!(
        seen3 > 0 && r3 == EndReason::Cancelled && cut.is_empty(),
        "cancel inside: {seen3} steps, {r3:?}, {} tokens",
        cut.len()
    );
    let (again, seen4, r4) = ask(&mut b, 2, false);
    assert!(seen4 > 0, "the cancelled picture's rows were kept");
    assert!(r4 != EndReason::Cancelled && again == first, "the request after a cancel answers differently");
}
