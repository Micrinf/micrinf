//! The recognizer's image tower and projector against the original model's rows (fp32 reference).
use std::path::PathBuf;

use micrinf_engine_common::{ocr::image::PATCH_LEN, vision::Grid};
use micrinf_engine_metal::{ocr::VisionTower, weights::npy::f16_to_f32};

use crate::common;
use crate::npy;

pub(crate) fn dirs() -> Option<(PathBuf, PathBuf)> {
    let (Some(m), Some(g)) = (std::env::var_os("MICRINF_OCR_DIR"), std::env::var_os("MICRINF_OCR_GOLDEN")) else {
        eprintln!("skipped: MICRINF_OCR_DIR / MICRINF_OCR_GOLDEN not set");
        return None;
    };
    Some((m.into(), g.into()))
}

/// The grid (patches) of a golden image: `grid_thw` in its meta.json.
pub(crate) fn grid_of(dir: &std::path::Path) -> Grid {
    let t = std::fs::read_to_string(dir.join("meta.json")).unwrap();
    let nums: Vec<usize> = t
        .split("\"grid_thw\"")
        .nth(1)
        .unwrap()
        .split("]]")
        .next()
        .unwrap()
        .split(|c: char| !c.is_ascii_digit())
        .filter_map(|x| x.parse().ok())
        .collect();
    Grid { h: nums[1], w: nums[2] }
}

/// The original's patches are in raster order; the tower takes merge-group order.
pub(crate) fn to_groups(raster: &[f32], grid: Grid) -> Vec<f32> {
    let mut out = Vec::with_capacity(raster.len());
    for [r, c] in micrinf_engine_common::vision::patch_positions(grid) {
        let n = r as usize * grid.w + c as usize;
        out.extend_from_slice(&raster[n * PATCH_LEN..][..PATCH_LEN]);
    }
    out
}

#[test]
fn rows_match_the_original_model() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    let tower = VisionTower::open(&gpu, &model).unwrap();
    for name in ["formula", "english", "korean", "table", "page"] {
        let d = golden.join(name);
        if !d.is_dir() {
            eprintln!("skipped: {} not found", d.display());
            continue;
        }
        let grid = grid_of(&d);
        let pxn = npy::read(&d.join("pixel_values.npy"));
        assert_eq!(pxn.shape[0], grid.patches());
        let px = pxn.f32s();
        assert_eq!(px.len(), grid.patches() * PATCH_LEN);
        let want = npy::read(&d.join("proj.npy")).f32s();
        let t = std::time::Instant::now();
        let rows = tower.run_grid(grid, &to_groups(&px, grid)).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let got: Vec<f32> = rows.buf.to_vec::<u16>()[..rows.rows * 1024].iter().map(|&h| f16_to_f32(h)).collect();
        assert_eq!(got.len(), want.len(), "{name}: rows");
        let (mut max_abs, mut num, mut den, mut max_ref) = (0f32, 0f64, 0f64, 0f32);
        for (g, w) in got.iter().zip(&want) {
            assert!(g.is_finite(), "{name}: non-finite");
            max_abs = max_abs.max((g - w).abs());
            max_ref = max_ref.max(w.abs());
            num += ((g - w) as f64).powi(2);
            den += (*w as f64).powi(2);
        }
        let rel = (num / den).sqrt();
        println!("{name}: grid {}x{} rows {} max abs {max_abs:.4} (max |ref| {max_ref:.2}) relative RMS {rel:.5}, {ms:.1} ms (rough)", grid.h, grid.w, rows.rows);
        assert!(rel < 0.02, "{name}: relative RMS error {rel}");
    }
}

/// Where the tower's time goes: the same run with one part of every block left out (the rows are wrong; only the time
/// counts), three runs each. Printed, not asserted.
#[test]
fn tower_time_by_part() {
    let Some((model, golden)) = dirs() else { return };
    let Some(gpu) = common::gpu() else { return };
    // MICRINF_TOWER_INT8=1: the INT8 x INT8 tower (bit 512 then leaves out the inputs' rotation and quantization)
    let q8 = std::env::var_os("MICRINF_TOWER_INT8").is_some();
    let tower = VisionTower::open_with(&gpu, &model, q8).unwrap();
    let parts = [
        ("layernorms", 1u32),
        ("qkv product", 2),
        ("rotary", 4),
        ("attention", 8),
        ("output product", 16),
        ("residual adds", 32),
        ("mlp product 1", 64),
        ("gelu", 128),
        ("mlp product 2", 256),
        ("rotate + quantize", 512),
    ];
    for name in ["english", "page"] {
        let d = golden.join(name);
        let grid = grid_of(&d);
        let px = to_groups(&npy::read(&d.join("pixel_values.npy")).f32s(), grid);
        let time = |mask: u32| {
            tower.set_skip(mask);
            let mut best = f64::MAX;
            let mut all = 0.0;
            for _ in 0..3 {
                let t = std::time::Instant::now();
                tower.run_grid(grid, &px).unwrap();
                let ms = t.elapsed().as_secs_f64() * 1e3;
                best = best.min(ms);
                all += ms;
            }
            let _ = all;
            best
        };
        time(0);
        let full = time(0);
        let rest = time(0x3ff);
        println!(
            "{name}: {} patches, whole {full:.0} ms; embed, merger and host work (all parts left out) {rest:.0} ms",
            grid.patches()
        );
        for (what, bit) in parts {
            println!("  {what:15} {:6.0} ms", full - time(bit));
        }
        tower.set_skip(0);
    }
}
