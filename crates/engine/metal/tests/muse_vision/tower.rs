//! The preparation of a picture and the tower against the reference's dump.
use std::path::PathBuf;

use micrinf_engine_common::vision::muse_image::{prepare_image, MAX_TOKENS, PATCH_VALUES};
use micrinf_engine_metal::{
    muse::vision::{Precision, Tower},
    weights::npy::f16_to_f32,
};

use crate::{common, npy};

fn dirs() -> Option<(PathBuf, PathBuf, PathBuf)> {
    let get = |k: &str| std::env::var_os(k).map(PathBuf::from);
    match (get("MICRINF_MUSE_VISION_DIR"), get("MICRINF_MUSE_VISION_REF"), get("MICRINF_MUSE_VISION_IMAGE")) {
        (Some(a), Some(b), Some(c)) => Some((a, b, c)),
        _ => {
            eprintln!("skipped: MICRINF_MUSE_VISION_DIR / _REF / _IMAGE not set");
            None
        }
    }
}

/// A binary PPM (P6, 255): (height, width, bytes).
pub(crate) fn read_ppm(path: &PathBuf) -> (usize, usize, Vec<u8>) {
    let b = std::fs::read(path).unwrap();
    let mut pos = 2;
    let mut num = || {
        while b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let s = pos;
        while !b[pos].is_ascii_whitespace() {
            pos += 1;
        }
        std::str::from_utf8(&b[s..pos]).unwrap().parse::<usize>().unwrap()
    };
    let (w, h, _) = (num(), num(), num());
    (h, w, b[pos + 1..].to_vec())
}

/// (largest |a - b|, rms of b, cosine, norm of a - b over norm of b) of two equal-length arrays.
pub(crate) fn compare(a: &[f32], b: &[f32]) -> (f64, f64, f64, f64) {
    let (mut worst, mut nb, mut na, mut dot, mut nd) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        let (x, y) = (*x as f64, *y as f64);
        worst = worst.max((x - y).abs());
        nb += y * y;
        na += x * x;
        dot += x * y;
        nd += (x - y) * (x - y);
    }
    (worst, (nb / b.len() as f64).sqrt(), dot / (na.sqrt() * nb.sqrt()).max(1e-30), (nd / nb.max(1e-30)).sqrt())
}

#[test]
fn rows_match_the_reference() {
    let Some((vision, reference, image)) = dirs() else { return };
    let (h, w, rgb) = read_ppm(&image);
    let meta = std::fs::read_to_string(reference.join("grid.json")).unwrap();
    let tokens: usize = meta.split("\"tokens\": ").nth(1).unwrap().trim_end_matches('}').trim().parse().unwrap();
    // the reference was made for at most `tokens` merged tokens (its --max-tokens)
    let limit = std::env::var("MICRINF_MUSE_VISION_MAX_TOKENS").ok().and_then(|v| v.parse().ok()).unwrap_or(MAX_TOKENS);
    let t = std::time::Instant::now();
    let patches = prepare_image(&rgb, h, w, limit).unwrap();
    eprintln!(
        "prepared {} x {} patches ({} tokens) in {:.2?}",
        patches.grid.h,
        patches.grid.w,
        patches.grid.tokens(),
        t.elapsed()
    );
    assert_eq!(patches.grid.tokens(), tokens, "grid differs from the reference's");
    // preparation: the reference's patches hold the picture twice (two frames); the first frame is ours
    let want = npy::read(&reference.join("patches.npy")).f32s();
    let first: Vec<f32> = want.chunks(2 * PATCH_VALUES).flat_map(|p| p[..PATCH_VALUES].to_vec()).collect();
    let (worst, ..) = compare(&patches.data, &first);
    eprintln!("patches: largest difference to the reference {worst:.4} (a level is {:.4})", 2.0 / 255.0);
    assert!(worst <= 6.0 / 255.0, "patches differ by {worst}");

    let Some(gpu) = common::gpu() else { return };
    let precision =
        if std::env::var_os("MICRINF_MUSE_VISION_FP16").is_some() { Precision::Fp16 } else { Precision::Codes };
    eprintln!("precision {precision:?}");
    let gb = |g: &common::Held| g.allocated_bytes() as f64 / 1e9;
    let before = gb(&gpu);
    let tower = Tower::open(&gpu, &vision, precision).unwrap();
    let opened = gb(&gpu);
    let mut during = 0.0;
    let ref_layer = |name: String| npy::read(&reference.join(format!("{name}.npy"))).f32s();
    let mut report = Vec::new();
    let rows = tower
        .run_probe(&patches, |which, h| {
            if which == Some(25) {
                during = gb(&gpu);
            }
            let name = which.map_or("lnpre".to_string(), |i| format!("layer_{i:02}"));
            let (worst, rms, cos, rel) = compare(h, &ref_layer(name.clone()));
            report.push(format!(
                "{name:9} rms {rms:9.3}  largest diff {worst:9.3}  norm error {rel:.5}  cosine {cos:.7}"
            ));
        })
        .unwrap();
    for l in &report {
        eprintln!("{l}");
    }
    // SAFETY: `run_probe` returned after its last command buffer completed
    let got: Vec<f32> = unsafe { rows.buf.as_slice::<u16>() }.iter().map(|&b| f16_to_f32(b)).collect();
    let got = &got[..rows.rows * 6656];
    let want = ref_layer("features".into());
    let (worst, rms, cos, rel) = compare(got, &want);
    // which rows are worst: row = a 2 x 2 group of patches; is the group already extreme in the reference?
    let cosines: Vec<f64> = got.chunks(6656).zip(want.chunks(6656)).map(|(a, b)| compare(a, b).2).collect();
    let mut sorted = cosines.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let pct = |p: f64| sorted[((sorted.len() - 1) as f64 * p) as usize];
    eprintln!(
        "row cosine: min {:.4}  1% {:.4}  5% {:.4}  median {:.5}  rows below 0.99: {}",
        sorted[0],
        pct(0.01),
        pct(0.05),
        pct(0.5),
        sorted.iter().filter(|&&c| c < 0.99).count()
    );
    let (gh, gw) = (patches.grid.h, patches.grid.w);
    // size of each patch's residual stream in the reference after block 31 and after the last block
    let size = |layer: &str| -> Vec<f32> {
        ref_layer(layer.into()).chunks(1536).map(|r| r.iter().fold(0f32, |m, v| m.max(v.abs()))).collect()
    };
    let (m31, m49) = (size("layer_31"), size("layer_49"));
    let median = |v: &[f32]| {
        let mut s = v.to_vec();
        s.sort_by(|a, b| a.partial_cmp(b).unwrap());
        s[s.len() / 2]
    };
    let mut order: Vec<usize> = (0..cosines.len()).collect();
    order.sort_by(|&a, &b| cosines[a].partial_cmp(&cosines[b]).unwrap());
    for &g in order.iter().take(5) {
        let (gy, gx) = (g / (gw / 2), g % (gw / 2));
        let ps: Vec<usize> =
            [(0, 0), (0, 1), (1, 0), (1, 1)].iter().map(|(dy, dx)| (gy * 2 + dy) * gw + gx * 2 + dx).collect();
        eprintln!(
            "  row {g} (patch rows {}.., columns {}..): cosine {:.4}; reference max |h| after block 31 {:?} (median patch {:.0}), after block 49 {:?} (median {:.0})",
            gy * 2,
            gx * 2,
            cosines[g],
            ps.iter().map(|&p| m31[p] as i64).collect::<Vec<_>>(),
            median(&m31),
            ps.iter().map(|&p| m49[p] as i64).collect::<Vec<_>>(),
            median(&m49)
        );
    }
    let _ = gh;
    let bad = got.chunks(6656).filter(|r| r.iter().any(|v| !v.is_finite())).count();
    assert_eq!(bad, 0, "rows with a value that is not finite");
    let per_row_min = got.chunks(6656).zip(want.chunks(6656)).map(|(a, b)| compare(a, b).2).fold(1.0f64, f64::min);
    eprintln!("features: rms {rms:.3}  largest diff {worst:.3}  norm error {rel:.5}  cosine {cos:.6}  worst row cosine {per_row_min:.6}");
    // one more run in one command buffer: the GPU time; then the weights are given back
    let (_, gpu_s) = tower.run(&patches).unwrap();
    let after_run = gb(&gpu);
    drop(tower);
    gpu.sync_residency();
    eprintln!(
        "run: {} patches, GPU {gpu_s:.3} s. GPU memory in GB: before {before:.2}, tower open {opened:.2}, during a run {during:.2} \
         after the run {after_run:.2}, tower dropped {:.2}",
        patches.grid.patches(),
        gb(&gpu)
    );
    if precision == Precision::Fp16 {
        assert!(cos > 0.99 && per_row_min > 0.95, "the rows differ from the reference");
    }
}

/// Time and memory of pictures of several sizes (`MICRINF_MUSE_VISION_LIMIT`: PPM files separated by commas, each as it is: no
/// resize needed), the tower opened once; no reference. Each picture runs twice: the first run includes the first use of its buffers.
#[test]
fn time_and_memory_by_size() {
    let Some(vision) = std::env::var_os("MICRINF_MUSE_VISION_DIR").map(PathBuf::from) else {
        eprintln!("skipped: MICRINF_MUSE_VISION_DIR not set");
        return;
    };
    let Some(list) = std::env::var_os("MICRINF_MUSE_VISION_LIMIT") else {
        eprintln!("skipped: MICRINF_MUSE_VISION_LIMIT not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let precision =
        if std::env::var_os("MICRINF_MUSE_VISION_FP16").is_some() { Precision::Fp16 } else { Precision::Codes };
    let before = gpu.allocated_bytes();
    let tower = Tower::open(&gpu, &vision, precision).unwrap();
    let weights = gpu.allocated_bytes();
    eprintln!(
        "{precision:?}: memory before {:.2} GB, with the tower open {:.2} GB",
        before as f64 / 1e9,
        weights as f64 / 1e9
    );
    for file in list.to_str().unwrap().split(',') {
        let (h, w, rgb) = read_ppm(&std::path::PathBuf::from(file));
        let patches = prepare_image(&rgb, h, w, MAX_TOKENS).unwrap();
        let tokens = patches.grid.tokens();
        for run in 0..2 {
            let (rows, secs) = tower.run(&patches).unwrap();
            eprintln!(
                "{tokens} tokens ({} x {} patches), run {run}: GPU {secs:.3} s; memory after the run {:.2} GB (scratch {:.2} GB)",
                patches.grid.h,
                patches.grid.w,
                gpu.allocated_bytes() as f64 / 1e9,
                tower.scratch_bytes(patches.grid.patches()) as f64 / 1e9
            );
            drop(rows);
        }
    }
    drop(tower);
    gpu.sync_residency();
    eprintln!("tower dropped: memory {:.2} GB", gpu.allocated_bytes() as f64 / 1e9);
}

/// A cancel inside a picture (the tower stops between steps) leaves nothing behind: the memory is the weights' again after the
/// rows are dropped, and the same picture run afterwards on the same tower gives the rows of a run before it, bit for bit.
#[test]
fn a_cancel_inside_a_picture_gives_the_memory_back() {
    let (Some(vision), Some(pics)) = (
        std::env::var_os("MICRINF_MUSE_VISION_DIR").map(PathBuf::from),
        std::env::var_os("MICRINF_MUSE_VISION_PICS").map(PathBuf::from),
    ) else {
        eprintln!("skipped: MICRINF_MUSE_VISION_DIR / _PICS not set");
        return;
    };
    let Some(gpu) = common::gpu() else { return };
    let (h, w, rgb) = read_ppm(&pics.join("flower.ppm"));
    let patches = prepare_image(&rgb, h, w, MAX_TOKENS).unwrap();
    let tower = Tower::open(&gpu, &vision, Precision::Codes).unwrap();
    let weights = gpu.allocated_bytes();
    let bits = |r: &micrinf_engine_metal::muse::vision::ImageRows| -> Vec<u16> {
        // SAFETY: the run has completed
        let all = unsafe { r.buf.as_slice::<u16>() };
        all[..r.rows * 6656].to_vec()
    };
    let flag = std::sync::atomic::AtomicBool::new(false);
    let before = tower.run_steps(&patches, &flag, &mut |_, _| {}).unwrap().expect("not cancelled");
    let want = bits(&before);
    drop(before);
    let (mut steps, mut stopped) = (0, false);
    let cut = tower
        .run_steps(&patches, &flag, &mut |done, _| {
            steps += 1;
            if done >= 10 {
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            }
        })
        .unwrap();
    if cut.is_none() {
        stopped = true;
    }
    assert!(stopped && steps == 2, "stopped {stopped} after {steps} steps");
    drop(cut);
    gpu.sync_residency();
    assert_eq!(gpu.allocated_bytes(), weights, "buffers of the cancelled run are still held");
    flag.store(false, std::sync::atomic::Ordering::SeqCst);
    let after = tower.run_steps(&patches, &flag, &mut |_, _| {}).unwrap().expect("not cancelled");
    assert!(bits(&after) == want, "the run after a cancel gives other rows");
}
