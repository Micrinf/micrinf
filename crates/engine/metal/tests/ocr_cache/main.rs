//! The recognizer's weight cache (converted FP16 buffers kept in files): a run that writes it, a run that maps it and a
//! run after the file was damaged all give the original model's text. A program of its own: the cache folder is a
//! process-wide setting, which the other OCR tests must not see.
//!
//! `MICRINF_OCR_DIR=<PaddleOCR-VL folder>`, `MICRINF_OCR_GOLDEN=<folder of the golden files>`; without them the test
//! prints `skipped: ...` and passes.
#![allow(dead_code)]
#[path = "../common/mod.rs"]
mod common;

use micrinf_engine_common::vision::{Grid, Patches};
use micrinf_engine_metal::ocr::{set_weight_cache, Job, Recognizer};
#[path = "../ocr/npy.rs"]
mod npy;

fn golden_english(golden: &std::path::Path) -> (Patches, Vec<u32>, Vec<u32>) {
    let d = golden.join("english");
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
    let mut data = Vec::with_capacity(px.len());
    for [r, c] in micrinf_engine_common::vision::patch_positions(grid) {
        let n = r as usize * grid.w + c as usize;
        data.extend_from_slice(&px[n * 588..][..588]);
    }
    let ids = npy::read(&d.join("input_ids.npy")).i64s().iter().map(|&v| v as u32).collect();
    let gen: Vec<i64> = npy::read(&d.join("gen_ids.npy")).i64s();
    let want = gen[..gen.len() - 1].iter().map(|&v| v as u32).collect();
    (Patches { grid, temporal: 1, data }, ids, want)
}

#[test]
fn cached_weights_give_the_same_text() {
    let (Some(model), Some(golden)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var_os("MICRINF_OCR_GOLDEN"))
    else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_OCR_GOLDEN not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let (patches, ids, want) = golden_english(std::path::Path::new(&golden));
    let dir = std::env::temp_dir().join(format!("micrinf-ocr-cache-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    set_weight_cache(Some(dir.clone()));
    let run = || {
        let mut rec = Recognizer::open(&gpu, std::path::Path::new(&model), 1, 200, 8).unwrap();
        let job = Job { patches: &patches, prompt: ids.clone() };
        rec.recognize(&[job]).unwrap().0.remove(0).tokens
    };
    assert_eq!(run(), want, "first run (writes the cache)");
    assert!(dir.join("lm.json").is_file() && dir.join("tower.json").is_file());
    assert_eq!(run(), want, "second run (maps the cache)");
    // a damaged file is not trusted: the cache is written again
    let bin = dir.join("lm.bin");
    let len = std::fs::metadata(&bin).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&bin).unwrap().set_len(len - 1).unwrap();
    assert_eq!(run(), want, "run after damage");
    assert_eq!(std::fs::metadata(&bin).unwrap().len(), len, "the cache was written again");
    assert_eq!(run(), want, "run on the new cache");
    set_weight_cache(None);
    let _ = std::fs::remove_dir_all(&dir);
}
