//! The tower against the ORIGINAL program's values for 12 pictures (float32: pixel_values, tower_out, projected, final).
//!
//! * `MICRINF_MUSE_VISION_DIR=<folder with vision-codes.safetensors>` (`muse_convert vision`; and `vision/` of tools/muse/vision_extract.py with `MICRINF_MUSE_VISION_FP16` set for the fp16 form)
//! * `MICRINF_MUSE_VISION_ORIGINAL=<ref folder>` (one `<name>.safetensors` per picture, `index.json`)
//! * `MICRINF_MUSE_VISION_PICS=<folder>` with `<name>.ppm`, the pictures of the ref folder as binary PPM
use std::{os::unix::fs::FileExt, path::PathBuf};

use micrinf_engine_common::{
    format::safetensors::SafeTensors,
    vision::muse_image::{prepare_image, MAX_TOKENS, PATCH_VALUES},
};
use micrinf_engine_metal::{
    muse::vision::{Precision, Tower},
    weights::npy::f16_to_f32,
};

use crate::{
    common,
    tower::{compare, read_ppm},
};

const NAMES: [&str; 12] = [
    "chart",
    "receipt_ko",
    "code_bug",
    "count",
    "ui",
    "table",
    "notice_ko",
    "math",
    "cat",
    "china",
    "flower",
    "hopper",
];

/// A float32 tensor of a safetensors file.
fn f32s(st: &SafeTensors, name: &str) -> Vec<f32> {
    let t = st.info(name).unwrap();
    assert_eq!(t.dtype, "F32");
    let mut b = vec![0u8; (t.end - t.begin) as usize];
    st.file.read_exact_at(&mut b, t.begin).unwrap();
    b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

#[test]
fn rows_match_the_original_program() {
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(vision), Some(orig), Some(pics)) =
        (get("MICRINF_MUSE_VISION_DIR"), get("MICRINF_MUSE_VISION_ORIGINAL"), get("MICRINF_MUSE_VISION_PICS"))
    else {
        eprintln!("skipped: MICRINF_MUSE_VISION_DIR / _ORIGINAL / _PICS not set");
        return;
    };
    // MICRINF_MUSE_VISION_FORMS: `fp16`, `codes` or both (one after the other, never both in memory)
    let forms = std::env::var("MICRINF_MUSE_VISION_FORMS").unwrap_or_else(|_| "fp16,codes".into());
    // 1. the picture preparation on the CPU
    let mut prepared = Vec::new();
    for name in NAMES {
        let (h, w, rgb) = read_ppm(&pics.join(format!("{name}.ppm")));
        let st = SafeTensors::open(&orig.join(format!("{name}.safetensors"))).unwrap();
        let patches = prepare_image(&rgb, h, w, MAX_TOKENS).unwrap();
        let want = f32s(&st, "pixel_values");
        let grid = f32s_i64(&st);
        assert_eq!((patches.grid.h as i64, patches.grid.w as i64), (grid[1], grid[2]), "{name}: grid");
        let first: Vec<f32> = want.chunks(2 * PATCH_VALUES).flat_map(|p| p[..PATCH_VALUES].to_vec()).collect();
        let second: Vec<f32> = want.chunks(2 * PATCH_VALUES).flat_map(|p| p[PATCH_VALUES..].to_vec()).collect();
        assert_eq!(first, second, "{name}: the two frames differ");
        let (worst, _, _, rel) = compare(&patches.data, &first);
        let off = patches.data.iter().zip(&first).filter(|(a, b)| (**a - **b).abs() > 1.5 / 255.0).count();
        eprintln!(
            "{name:11} {h} x {w} -> grid {} x {}: pixel_values largest difference {worst:.4} ({:.1} levels), norm error {rel:.5}, {off} values more than a level off",
            patches.grid.h, patches.grid.w, worst * 127.5
        );
        prepared.push(patches);
    }
    // 2. the tower with the original's own pixel values (isolates the tower) and with ours
    let Some(gpu) = common::gpu() else { return };
    for form in forms.split(',') {
        let precision = if form == "fp16" { Precision::Fp16 } else { Precision::Codes };
        let tower = Tower::open(&gpu, &vision, precision).unwrap();
        eprintln!("tower {precision:?}; per picture: tower_out / projected / final (norm error, cosine, worst row cosine) from our pictures, then final from the original's pixels");
        let t4 = SafeTensors::open(&orig.join("t4_final.safetensors")).ok();
        for (name, ours) in NAMES.iter().zip(&prepared) {
            let st = SafeTensors::open(&orig.join(format!("{name}.safetensors"))).unwrap();
            let line = |rows: &micrinf_engine_metal::muse::vision::ImageRows,
                        stages: &micrinf_engine_metal::muse::vision::Stages| {
                let to = |b: &micrinf_engine_metal::device::gpu::Buffer, n: usize, w: usize| -> Vec<f32> {
                    // SAFETY: the command buffer that wrote the buffer has completed (`run_stages` waits)
                    let all = unsafe { b.as_slice::<u16>() };
                    all[..n * w].iter().map(|&v| f16_to_f32(v)).collect()
                };
                let (n, mut out) = (rows.rows, String::new());
                for (label, got, want, w) in [
                    ("tower_out", to(&stages.tower_out, n, 6144), f32s(&st, "tower_out"), 6144),
                    ("projected", to(&stages.projected, n, 6656), f32s(&st, "projected"), 6656),
                    ("final", to(&rows.buf, n, 6656), f32s(&st, "final"), 6656),
                ] {
                    let (_, _, cos, rel) = compare(&got, &want);
                    let worst = got.chunks(w).zip(want.chunks(w)).map(|(a, b)| compare(a, b).2).fold(1.0f64, |m, c| {
                        if c.is_nan() {
                            f64::NEG_INFINITY
                        } else {
                            m.min(c)
                        }
                    });
                    out += &format!("  {label} {rel:.4}/{cos:.5}/{worst:.3}");
                }
                out
            };
            let (rows, stages) = tower.run_stages(ours).unwrap();
            let mine = line(&rows, &stages);
            // the original's pixel values: both frames are the same, so the first 588 values of each patch
            let px = f32s(&st, "pixel_values");
            let mut theirs = ours.clone();
            theirs.data = px.chunks(2 * PATCH_VALUES).flat_map(|p| p[..PATCH_VALUES].to_vec()).collect();
            let (rows2, stages2) = tower.run_stages(&theirs).unwrap();
            let n = rows2.rows;
            drop(stages2);
            // SAFETY: as above
            let all = unsafe { rows2.buf.as_slice::<u16>() };
            let fin: Vec<f32> = all[..n * 6656].iter().map(|&v| f16_to_f32(v)).collect();
            let (_, _, _, rel) = compare(&fin, &f32s(&st, "final"));
            // the rows the encoding side computed with the decoded codes in float32 (what the engine's decode must reproduce)
            let t4 = match &t4 {
                Some(t4) => {
                    let (_, _, _, r4) = compare(&fin, &f32s(t4, name));
                    format!(" vs t4_final L2 {r4:.4}")
                }
                None => String::new(),
            };
            eprintln!("{name:11}{mine}  | original pixels: final L2 {rel:.4}{t4}");
        }
        drop(tower);
        gpu.sync_residency();
    }
}

fn f32s_i64(st: &SafeTensors) -> Vec<i64> {
    let t = st.info("grid_thw").unwrap();
    let mut b = vec![0u8; (t.end - t.begin) as usize];
    st.file.read_exact_at(&mut b, t.begin).unwrap();
    b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Which resize the reference run used for the pictures that are resized: the processor's Lanczos, or the bicubic its code falls back
/// to when the torchvision at hand cannot do Lanczos. (CPU only.)
#[test]
fn the_reference_resize_is_known() {
    use micrinf_engine_common::vision::{
        muse_image::{normalise, patchify, resize_lanczos, smart_resize},
        resize_rgb,
    };
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    let (Some(orig), Some(pics)) = (get("MICRINF_MUSE_VISION_ORIGINAL"), get("MICRINF_MUSE_VISION_PICS")) else {
        eprintln!("skipped: MICRINF_MUSE_VISION_ORIGINAL / _PICS not set");
        return;
    };
    for name in ["cat", "china", "flower", "hopper"] {
        // the jpeg as the server decodes it
        let bytes = std::fs::read(orig.join(format!("images/{name}.jpg"))).unwrap();
        let options = zune_core::options::DecoderOptions::default()
            .jpeg_set_out_colorspace(zune_core::colorspace::ColorSpace::RGB)
            .set_use_unsafe(false);
        let mut dec =
            zune_jpeg::JpegDecoder::new_with_options(zune_core::bytestream::ZCursor::new(&bytes[..]), options);
        let rgb = dec.decode().unwrap();
        let (w, h) = dec.output_dimensions().unwrap();
        let _ = &pics;
        let st = SafeTensors::open(&orig.join(format!("{name}.safetensors"))).unwrap();
        let want: Vec<f32> =
            f32s(&st, "pixel_values").chunks(2 * PATCH_VALUES).flat_map(|p| p[..PATCH_VALUES].to_vec()).collect();
        let (nh, nw) = smart_resize(h, w, MAX_TOKENS).unwrap();
        let lanczos = resize_lanczos(&rgb, h, w, nh, nw).unwrap();
        let bicubic = resize_rgb(&rgb, h, w, nh, nw).unwrap();
        for (what, img) in [("lanczos", lanczos), ("bicubic", bicubic)] {
            let got = patchify(&normalise(&img), nh, nw).unwrap();
            let (worst, _, _, rel) = compare(&got.data, &want);
            let off = got.data.iter().zip(&want).filter(|(a, b)| (**a - **b).abs() > 1.5 / 255.0).count();
            eprintln!("{name:7} {what}: largest difference {:.1} levels, norm error {rel:.5}, {off} values more than a level off", worst * 127.5);
        }
    }
}
