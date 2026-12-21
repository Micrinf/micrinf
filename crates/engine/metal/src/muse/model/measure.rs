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
            super::KvMode::Int8 => "muse-ane-xw256",
            super::KvMode::Bf16 => "muse-ane-xw256-bf16",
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

    /// Times what decides the crossover, once each, on a scratch cache: the Neural Engine's graph of 256 rows and the GPU's own
    /// path on 128 tokens (the first call of either is no slower than the next: nothing is run twice; the engine's warm-up has
    /// run before). The larger graphs' times follow the built-in table's ratios to the 256-row graph (a Mac's graph costs scale
    /// together), and what a token adds (0.6 ms against 1 to 6 s a pass) is the built-in table's. About 2 seconds.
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
        let builtin = builtin_costs(&self.gpu.name());
        let scale = (t256 - builtin.token_s * 256.0) / builtin.pass_s[0];
        Ok(Costs {
            rows: ROWS.to_vec(),
            pass_s: builtin.pass_s.iter().map(|s| s * scale).collect(),
            token_s: builtin.token_s,
            gpu_16_s: g128 / 8.0,
        })
    }
}

/// What a saved table holds for: the size and time of the model's config and head files.
fn edition(dir: &Path) -> String {
    ["config.json", "head.safetensors"]
        .map(|f| {
            let m = std::fs::metadata(dir.join(f)).ok();
            let t = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
            format!("{}:{}", m.map_or(0, |m| m.len()), t.map_or(0, |t| t.as_secs()))
        })
        .join(" ")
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
