//! The 12 questions of the reference run through the whole engine (`MetalBackend`): the prompt's ids (tools/muse/vision_prompts.py),
//! the pictures as `ImageSource`s, the image part opened for them and given back, the answers as token ids.
//!
//! * `MICRINF_MUSE_MODEL=<model folder>` (with `dflash2/`), `MICRINF_MUSE_VISION_DIR=<folder with vision-codes.safetensors>`
//! * `MICRINF_MUSE_VISION_JPEGS=<folder of the reference's pictures>` (the jpg ones are decoded here), `MICRINF_MUSE_VISION_PROMPTS=<ids json>`, `MICRINF_MUSE_VISION_PICS=<folder of ppm>`, `MICRINF_MUSE_VISION_OUT=<answers json>`
use std::{path::PathBuf, sync::Arc};

use micrinf_engine_common::vision::{
    muse_image::{prepare_image, MAX_TOKENS},
    Grid, ImageSource,
};
use micrinf_engine_metal::{
    backend::{From, GenEvent, MetalBackend, Sampling},
    qwen4::run::{DraftOpts, EngineOpts},
};

use crate::tower::read_ppm;

const END: [u32; 2] = [200001, 200008];

fn greedy() -> Sampling {
    Sampling {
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

#[test]
fn the_twelve_questions() {
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(model), Some(prompts), Some(pics), Some(out)) = (
        get("MICRINF_MUSE_MODEL"),
        get("MICRINF_MUSE_VISION_PROMPTS"),
        get("MICRINF_MUSE_VISION_PICS"),
        get("MICRINF_MUSE_VISION_OUT"),
    ) else {
        eprintln!("skipped: MICRINF_MUSE_MODEL / _VISION_PROMPTS / _VISION_PICS / _VISION_OUT not set");
        return;
    };
    let text = std::fs::read_to_string(&prompts).unwrap();
    let all: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut o = EngineOpts::new(&model);
    o.capacity = 4096;
    o.cache_dir = None;
    o.dflash = Some(DraftOpts { dir: model.join("dflash2"), drafts: 0, tree: 0 });
    let mut b = MetalBackend::spawn(o).unwrap();
    b.set_end_tokens(END.to_vec());
    // (MICRINF_MUSE_VISION_NEW: tokens to generate, 300 as in the reference run)
    let new: u32 = std::env::var("MICRINF_MUSE_VISION_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(300);
    let mut answers = serde_json::Map::new();
    let names: Vec<String> = all.as_object().unwrap().keys().cloned().collect();
    for name in names {
        let item = &all[&name];
        let ids: Vec<u32> = item["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let (gh, gw) = (item["grid"][0].as_u64().unwrap() as usize, item["grid"][1].as_u64().unwrap() as usize);
        // the pictures that are jpeg files are read from the reference folder (`MICRINF_MUSE_VISION_JPEGS`) as the server decodes
        // them, the others as PPM
        let jpeg = get("MICRINF_MUSE_VISION_JPEGS").map(|d| d.join(format!("{name}.jpg"))).filter(|f| f.is_file());
        let file = pics.join(format!("{}.ppm", item["file"].as_str().unwrap_or(&name)));
        let limit = item["limit"].as_u64().map(|l| l as usize).unwrap_or(MAX_TOKENS);
        let src = ImageSource::new(
            {
                let mut d = [0u8; 32];
                d[..name.len().min(32)].copy_from_slice(&name.as_bytes()[..name.len().min(32)]);
                d
            },
            Grid { h: gh, w: gw },
            move || {
                let (h, w, rgb) = match &jpeg {
                    Some(f) => {
                        let bytes = std::fs::read(f).unwrap();
                        let options = zune_core::options::DecoderOptions::default()
                            .jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGB)
                            .set_use_unsafe(false);
                        let mut d = zune_jpeg::JpegDecoder::new_with_options(
                            zune_core::bytestream::ZCursor::new(&bytes[..]),
                            options,
                        );
                        let rgb = d.decode().unwrap();
                        let (w, h) = d.output_dimensions().unwrap();
                        (h, w, rgb)
                    }
                    None => read_ppm(&file),
                };
                Ok(prepare_image(&rgb, h, w, limit)?.into_source_patches())
            },
        );
        b.set_images(vec![(Arc::new(src), 0)]);
        b.release().unwrap();
        let (mut toks, mut progress) = (Vec::new(), (0, 0));
        let t = std::time::Instant::now();
        let end = b
            .generate(From::Live, &ids, new, &greedy(), None, &mut |ev| match ev {
                GenEvent::Token(x) => toks.push(x),
                GenEvent::Progress(a, c) => progress = (a, c),
                _ => {}
            })
            .unwrap();
        eprintln!(
            "{name:11} {} prompt tokens, {} generated ({:?}) in {:.1} s, prefill {:.2} s, last progress {progress:?}",
            ids.len(),
            toks.len(),
            end.reason,
            t.elapsed().as_secs_f64(),
            end.prefill_s
        );
        answers.insert(name, serde_json::json!(toks));
    }
    std::fs::write(out, serde_json::to_string(&answers).unwrap()).unwrap();
}
