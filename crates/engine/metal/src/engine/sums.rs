//! Which of two settings the engine computes its sums with, chosen once per machine.
//!
//! [`Sums::Cores`]: every tensor in value order on the plain GPU cores. [`Sums::Mixed`] (the default): the wide
//! projections of the hidden state in the canonical order, which a verify pass of 3 or more rows computes on the matrix
//! units (trellis_dense.rs `c8_fa_of`, pipes.rs `a1f16_fits`). Which one is faster depends on the chip. The setting
//! fixes the order of the sums, so decode steps and verify passes must share it: it is settled before the first request
//! and the same with and without DFlash2.
//!
//! The first start with DFlash2 trees measures verify passes of 4 and 8 rows with both ([`Engine::measure_sums`]) and
//! saves the choice in the cache directory, one for each version, model, macOS build and GPU ([`key`]). A start without
//! DFlash2 uses what is saved; a choice that cannot be saved is not used, so that both always share one. Saved
//! conversations name the setting they were computed with (MetalBackend::arithmetic). MICRINF_VERIFY=cores / mixed
//! picks one and measures nothing.
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use super::trellis_dense::t_c8mvn;
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sums {
    Cores,
    Mixed,
}

static CORES: AtomicBool = AtomicBool::new(false);

/// The setting of the engines built from now on.
pub fn set_sums(s: Sums) {
    CORES.store(s == Sums::Cores, Ordering::Relaxed);
}

pub fn sums() -> Sums {
    match CORES.load(Ordering::Relaxed) {
        true => Sums::Cores,
        false => Sums::Mixed,
    }
}

impl Sums {
    pub fn name(self) -> &'static str {
        match self {
            Sums::Cores => "cores",
            Sums::Mixed => "mixed",
        }
    }

    fn parse(s: &str) -> Option<Sums> {
        [Sums::Cores, Sums::Mixed].into_iter().find(|x| x.name() == s)
    }

    /// MICRINF_VERIFY (read once)
    pub fn forced() -> Option<Sums> {
        static V: std::sync::OnceLock<Option<Sums>> = std::sync::OnceLock::new();
        *V.get_or_init(|| {
            let v = std::env::var("MICRINF_VERIFY").ok().filter(|v| !v.is_empty())?;
            let s = Sums::parse(&v);
            if s.is_none() {
                eprintln!("MICRINF_VERIFY={v} ignored: cores or mixed");
            }
            s
        })
    }
}

/// GPU ms of verify passes of [`ROWS`] rows, medians
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub cores: [f64; 2],
    pub mixed: [f64; 2],
}

/// Rows of the measured passes, and how often each is measured.
const ROWS: [usize; 2] = [4, 8];
const TIMES: usize = 5;

impl Measured {
    /// The plain cores only if they are at least 3 % faster over both sizes.
    pub fn choice(&self) -> Sums {
        let [c, m] = [self.cores, self.mixed].map(|x| x.iter().sum::<f64>());
        if c > 0.0 && c <= 0.97 * m {
            Sums::Cores
        } else {
            Sums::Mixed
        }
    }
}

/// What a saved choice holds for: this version, the model in `dir` (size and time of its weight files), the macOS build
/// and the GPU.
pub fn key(dir: &Path) -> String {
    let model = ["dense-remote.safetensors", "d4p-rows4/experts.bin"].map(|f| {
        let m = std::fs::metadata(dir.join(f)).ok();
        let t = m.as_ref().and_then(|m| m.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok());
        format!("{}:{}", m.map_or(0, |m| m.len()), t.map_or(0, |t| t.as_nanos()))
    });
    let os = crate::mlock::sysctl_string("kern.osversion").unwrap_or_default();
    let gpu = crate::gpu::default_name().unwrap_or_default();
    format!("{} | {} | {os} | {gpu}", env!("CARGO_PKG_VERSION"), model.join(" "))
}

/// The saved choices, a line each: the setting's name, a space, the key; the latest last.
const FILE: &str = "verify-sums.txt";
/// Choices kept (older versions, models and macOS builds fall out).
const KEPT: usize = 16;

/// The choice saved in `dir` for `key` (None: none, or unreadable).
pub fn load(dir: &Path, key: &str) -> Option<Sums> {
    let s = std::fs::read_to_string(dir.join(FILE)).ok()?;
    s.lines().filter_map(|l| l.split_once(' ')).filter(|l| l.1 == key).find_map(|l| Sums::parse(l.0))
}

/// Saves the choice beside those for other keys. False: it could not be written, and the next start will not know it.
#[must_use]
pub fn save(dir: &Path, key: &str, s: Sums) -> bool {
    let old = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
    let others = |l: &&str| l.split_once(' ').is_some_and(|(v, k)| Sums::parse(v).is_some() && k != key);
    let mut lines: Vec<String> = old.lines().filter(others).map(str::to_string).collect();
    lines.drain(..lines.len().saturating_sub(KEPT - 1));
    lines.push(format!("{} {key}", s.name()));
    let tmp = dir.join(format!("{FILE}.{}", std::process::id()));
    let _ = std::fs::create_dir_all(dir);
    let r = std::fs::write(&tmp, lines.join("\n") + "\n").and_then(|()| std::fs::rename(&tmp, dir.join(FILE)));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r.is_ok()
}

impl Engine {
    /// Verify passes of [`ROWS`] rows with both settings, alternating; None: the model has no tensor they treat
    /// differently, or the engine was not built with the default. For a fresh engine (no conversation yet), which it leaves
    /// as it was.
    pub fn measure_sums(&mut self) -> Result<Option<Measured>> {
        let wide: Vec<QLin> = self
            .layers
            .iter()
            .map(|l| match &l.mixer {
                Mixer::Lin(w) => w.qkvz,
                Mixer::Attn(w) => w.q,
            })
            .chain(self.lm_s1)
            .filter(|l| l.c8.is_some())
            .collect();
        if sums() != Sums::Mixed || wide.is_empty() || self.pos > 0 || self.mapped(self.slot) < ROWS[1] {
            return Ok(None);
        }
        let built = self.pipes.len();
        // the engine has the kernels of its own setting: those of the other one that it lacks, for the measurement only
        set_sums(Sums::Cores);
        let r = self.add_rows_kernels(&wide).and_then(|()| self.time_sums());
        set_sums(Sums::Mixed);
        self.forget_lists();
        self.pipes.truncate(built);
        self.pidx.retain(|_, i| *i < built);
        self.clear_spec();
        self.ngram.ctx.clear();
        r.map(Some)
    }

    fn add_rows_kernels(&mut self, wide: &[QLin]) -> Result<()> {
        let mut new: Vec<TArgs> = Vec::new();
        for t in wide.iter().flat_map(|l| ROWS.map(|r| t_c8mvn(l, r).0)) {
            if !self.pidx.contains_key(&pkey("kC8MvN", &t)) && !new.contains(&t) {
                new.push(t);
            }
        }
        let insts: Vec<Instance> = new.iter().map(|t| spec("kC8MvN").instance(t, &[])).collect();
        for (t, p) in new.iter().zip(specs::build(&self.gpu, &insts)?) {
            self.pidx.insert(pkey("kC8MvN", t), self.pipes.len());
            self.pipes.push(p);
        }
        Ok(())
    }

    fn time_sums(&mut self) -> Result<Measured> {
        let mut ms = [[[0.0; TIMES + 1]; 2]; 2];
        // (the first round brings the weights in and does not count)
        for i in 0..=TIMES {
            for (a, s) in [Sums::Cores, Sums::Mixed].into_iter().enumerate() {
                set_sums(s);
                self.forget_lists();
                for (b, rows) in ROWS.into_iter().enumerate() {
                    ms[a][b][i] = self.time_pass(rows)?;
                }
            }
        }
        let median = |x: &mut [f64; TIMES + 1]| {
            x[1..].sort_by(f64::total_cmp);
            x[1 + TIMES / 2]
        };
        let [cores, mixed] = ms.map(|mut a| [median(&mut a[0]), median(&mut a[1])]);
        Ok(Measured { cores, mixed })
    }

    /// GPU ms of a tree pass of `rows` rows in a line, which is not committed.
    fn time_pass(&mut self, rows: usize) -> Result<f64> {
        let ids: Vec<u32> = (0..rows as u32).map(|i| 1000 + 777 * i).collect();
        let parents: Vec<i32> = (0..rows as i32).map(|i| i - 1).collect();
        self.spec_verify_tree(&ids, &parents)?;
        let ms = self.tree_gpu_ms();
        self.clear_spec();
        Ok(ms)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_and_saved_choice() {
        let of = |c: f64, m: f64| Measured { cores: [c, 2.0 * c], mixed: [m, 2.0 * m] }.choice();
        assert_eq!(of(34.0, 33.0), Sums::Mixed);
        assert_eq!(of(33.0, 33.5), Sums::Mixed, "within 3 %");
        assert_eq!(of(30.0, 33.0), Sums::Cores);
        assert_eq!(of(0.0, 33.0), Sums::Mixed, "no measurement");
        assert_eq!(of(f64::NAN, 33.0), Sums::Mixed);

        let d = std::env::temp_dir().join(format!("micrinf-sums-{}", std::process::id()));
        assert_eq!(load(&d, "a 1"), None, "no file");
        assert!(save(&d, "a 1", Sums::Cores));
        assert_eq!(load(&d, "a 1"), Some(Sums::Cores));
        assert_eq!(load(&d, "a 2"), None, "another machine or version");
        // one choice per key
        assert!(save(&d, "a 2", Sums::Mixed) && save(&d, "a 1", Sums::Mixed) && save(&d, "a 1", Sums::Cores));
        assert_eq!((load(&d, "a 1"), load(&d, "a 2")), (Some(Sums::Cores), Some(Sums::Mixed)));
        for s in ["", "a 1", "fast a 1\n", "cores\n", "\u{0}\u{1}"] {
            std::fs::write(d.join(FILE), s).unwrap();
            assert_eq!(load(&d, "a 1"), None, "{s:?}");
        }
        (0..40).for_each(|k| assert!(save(&d, &format!("k {k}"), Sums::Mixed)));
        assert_eq!((load(&d, "k 0"), load(&d, "k 39")), (None, Some(Sums::Mixed)));
        assert_eq!(std::fs::read_to_string(d.join(FILE)).unwrap().lines().count(), KEPT);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "nothing but the file");
        let _ = std::fs::remove_dir_all(&d);
        // a place that cannot be written
        assert!(!save(Path::new("/dev/null/x"), "a 1", Sums::Cores));
        assert_eq!(load(Path::new("/dev/null/x"), "a 1"), None);
    }
}
