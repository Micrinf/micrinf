//! The first start on a Mac: which prompts the Neural Engine reads and which the GPU, measured once
//! ([`crate::device::measured`]: the shared table, its file and the margin). Nothing changes while the model runs, so a
//! prompt gives the same answer every time on one Mac.
use std::path::Path;
use std::time::Instant;

use super::ane_pass::builtin_costs;
use super::{Model, Want};
use crate::device::measured::{self, Costs};
use crate::muse::ane::ROWS;
use crate::muse::kv::CHUNK;
use micrinf_engine_common::Result;

/// The reference already accounts for GPU width. On wider chips allow a further 2x improvement
/// from faster kernels on the fast side only. Keep the original M5 limits for everything else.
fn usable(c: &Costs, chip: &str) -> bool {
    let reference = builtin_costs(chip);
    let speedup = if measured::chip_speedup(chip) > 1.0 { 2.0 } else { 1.0 };
    c.plausible() && c.rows == reference.rows && c.near_with_gpu_speedup(&reference, 4.0, speedup)
}

/// Builds the calibrated table from one GPU pass (128 tokens) and two Neural Engine passes: 256 rows (`XW`, kept
/// directly as `pass_s[0]`) and 512 rows (`WX`, which scales `pass_s[1..]`, all `WX`, using the built-in ratios).
fn costs_from_samples(builtin: &Costs, g128: f64, t256: f64, t512: f64) -> Costs {
    let scale_wx = (t512 - builtin.token_s * 512.0) / builtin.pass_s[1];
    let mut pass_s = Vec::with_capacity(builtin.pass_s.len());
    pass_s.push(t256 - builtin.token_s * 256.0);
    pass_s.extend(builtin.pass_s[1..].iter().map(|s| s * scale_wx));
    Costs { rows: ROWS.to_vec(), pass_s, token_s: builtin.token_s, gpu_16_s: g128 / 8.0 }
}

impl Model {
    /// Plans the prompts of this Mac: the saved table of the machine in `cache`, else a measurement (kept there), else the
    /// built-in table when the Mac is pressed (thermally, or in low power mode: nothing is kept, the next start measures) or
    /// the measurement was nonsense or failed. `MICRINF_MUSE_ANE=1` takes the built-in table without measuring. A table that
    /// says the GPU is better at every length turns the Neural Engine's pass off (its graphs and 1.6 GB are not needed).
    /// The log says in one line what was found.
    pub fn tune_ane(&mut self, cache: Option<&Path>, dir: &Path) {
        if self.ane.is_none() {
            return;
        }
        let chip = self.gpu.name();
        let path = match self.kv_mode() {
            // (-w64: the GPU's products got faster with the 64-bit window decode: a table measured before is measured again)
            super::KvMode::Int8 => "muse-ane-xw256-w64",
            super::KvMode::Bf16 => "muse-ane-xw256-bf16-w64",
        };
        let key = measured::key(path, &edition(dir));
        let (costs, how) = if std::env::var("MICRINF_MUSE_ANE").as_deref() == Ok("1") {
            (builtin_costs(&chip), "forced on, built-in table".to_string())
        } else if let Some(c) = cache.and_then(|d| measured::load(d, &key)).filter(|c| usable(c, &chip)) {
            (c, "measured once on this Mac".to_string())
        } else if measured::pressed() {
            (builtin_costs(&chip), "Mac is hot or in low power mode, built-in table, measured at a later start".into())
        } else {
            let t = Instant::now();
            match self.measure_ane() {
                Ok(c) if usable(&c, &chip) => {
                    let kept = cache.is_some_and(|d| measured::save(d, &key, &c));
                    let note = if kept { "kept" } else { "could not be kept: measured again at the next start" };
                    (c, format!("measured now, once on this Mac, in {:.1} s, {note}", t.elapsed().as_secs_f64()))
                }
                Ok(c) => {
                    eprintln!("warning: the measurement of the Neural Engine was nonsense ({c:?}): built-in table");
                    (builtin_costs(&chip), "built-in table".to_string())
                }
                Err(e) => {
                    eprintln!("warning: the Neural Engine could not be measured ({}): built-in table", e.0);
                    (builtin_costs(&chip), "built-in table".to_string())
                }
            }
        };
        let plan = match costs.first_length() {
            Some(t) => format!("prompts of {t} tokens and more are read on the Neural Engine, shorter ones on the GPU"),
            None => "every prompt is read on the GPU".to_string(),
        };
        eprintln!(
            "{plan} ({how}; a full graph of 256 / 1024 / 2048 rows takes {:.1} / {:.1} / {:.1} s, 16 tokens on the GPU {:.0} ms)",
            costs.pass_s[0],
            costs.pass_s[2],
            costs.pass_s[3],
            costs.gpu_16_s * 1e3
        );
        if costs.never() {
            self.disable_ane();
        } else if let Some(a) = self.ane.as_mut() {
            a.costs = costs;
        }
    }

    /// Times what decides the crossover, once each, on a scratch cache: the GPU's own path on 128 tokens, the Neural Engine's
    /// 256-row `XW` graph directly for `pass_s[0]`, and its 512-row `WX` graph to scale `pass_s[1..]` (512, 1024, 2048, all
    /// `WX`, following the built-in ratios so the two layouts are never mixed). What a token adds (0.6 ms against 1 to 6 s a
    /// pass) is the built-in table's. About 3.3 seconds.
    pub fn measure_ane(&mut self) -> Result<Costs> {
        let ids: Vec<u32> = (0..CHUNK as u32).map(|i| 1000 + (i * 7919) % 50000).collect();
        let mut kv = self.new_kv(CHUNK)?;
        let mut time = |m: &mut Model, t: usize, ane: bool| -> Result<f64> {
            kv.len = 0;
            m.route.set(Some(ane));
            let start = Instant::now();
            let r = m.forward(&mut kv, &ids[..t], Want::Rows(1), None);
            m.route.set(None);
            r.map(|_| start.elapsed().as_secs_f64())
        };
        let g128 = time(self, 128, false)?;
        let t256 = time(self, 256, true)?;
        let t512 = time(self, 512, true)?;
        let builtin = builtin_costs(&self.gpu.name());
        Ok(costs_from_samples(&builtin, g128, t256, t512))
    }
}

/// What a saved table holds for: the size and time of the model's config and head files, and of its pack's manifest.
fn edition(dir: &Path) -> String {
    let mut files = vec![dir.join("config.json"), dir.join("head.safetensors")];
    // (the pack changes the times of the passes: a folder with another pack is another edition)
    files.extend(crate::muse::weights::pack_dir(dir).map(|p| p.join("manifest.json")));
    let stamp = |f: &std::path::PathBuf| {
        let m = std::fs::metadata(f).ok();
        let t = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
        format!("{}:{}", m.map_or(0, |m| m.len()), t.map_or(0, |t| t.as_secs()))
    };
    files.iter().map(stamp).collect::<Vec<_>>().join(" ")
}

#[test]
fn xw_256_and_wx_512_scale_independently() {
    let builtin = builtin_costs("Apple M5");
    let g128 = 0.80;
    let t256 = 0.70 + builtin.token_s * 256.0;
    let t512 = builtin.pass_s[1] * 1.5 + builtin.token_s * 512.0;
    let c = costs_from_samples(&builtin, g128, t256, t512);
    assert_eq!(c.rows, ROWS.to_vec());
    assert!((c.pass_s[0] - 0.70).abs() < 1e-12);
    for i in 1..builtin.pass_s.len() {
        assert!((c.pass_s[i] - builtin.pass_s[i] * 1.5).abs() < 1e-12, "row index {i}");
    }
    assert!((c.gpu_16_s - 0.10).abs() < 1e-12);
    assert!(c.plausible());
}

#[test]
fn fast_gpu_samples_keep_the_graph_and_slow_sample_limits() {
    for chip in ["Apple M5 Pro", "Apple M5 Max"] {
        let mut c = builtin_costs(chip);
        let gpu = c.gpu_16_s;
        for speed in [1.7, 2.0, 6.0, 8.0] {
            c.gpu_16_s = gpu / speed;
            assert!(usable(&c, chip));
        }
        for bad in [gpu / 9.0, gpu * 4.1, 0.0, f64::NAN] {
            c.gpu_16_s = bad;
            assert!(!usable(&c, chip));
        }
        c.gpu_16_s = gpu;
        c.pass_s[0] /= 5.0;
        assert!(!usable(&c, chip));
    }
    let mut base = builtin_costs("Apple M5");
    base.gpu_16_s /= 5.0;
    assert!(!usable(&base, "Apple M5"));
}
