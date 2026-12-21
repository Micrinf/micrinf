//! Which unit reads a prompt, measured once on this Mac.
//!
//! The Neural Engine and the GPU both can run the weight products of a prompt pass; which one is faster at a length depends
//! on the chip (a Pro has about twice the GPU of an M5, a Max four times, and may win at every length). A model measures
//! its two paths once, at the first start on a Mac, keeps the seconds in the cache directory (the same folder and the same
//! kind of file as the verify setting of Qwen4, [`crate::device::choose::sums`]) and plans every prompt from them. The
//! graphs' row sizes and the pieces are fixed on every Mac (the Neural Engine rounds each piece: other pieces would give
//! other answers); only the seconds are measured.
//!
//! Power and heat count as well as speed: the Neural Engine path is taken unless the GPU path is more than
//! [`GPU_MARGIN`] faster for that length. The margin is not in the saved file (which holds seconds only), so it can change
//! without measuring again. A cold measurement flatters the GPU: alone it falls by a third within two minutes on a fanless
//! Mac, the Neural Engine path by about 15 %.
use std::path::Path;

/// The Neural Engine path is taken unless the GPU path is more than this much faster (1.15: 15 %). The same on every Mac.
pub const GPU_MARGIN: f64 = 1.15;

/// What a pass costs on the two paths, in seconds: the graphs of the Neural Engine by their rows, what each token of a
/// pass adds, and the GPU's own path per 16 tokens.
#[derive(Clone, Debug, PartialEq)]
pub struct Costs {
    /// rows of the graphs, ascending
    pub rows: Vec<usize>,
    /// seconds of a pass whose graph has that many rows, not counting its tokens
    pub pass_s: Vec<f64>,
    /// what each token of a pass adds
    pub token_s: f64,
    /// seconds of 16 tokens on the GPU
    pub gpu_16_s: f64,
}

impl Costs {
    /// The table of a chip that was not measured: `pass_s`, `token_s` and `gpu_16_s` of the M5 they were taken on, the GPU's
    /// seconds divided by what the chip's name says it has more of ([`chip_speedup`]).
    pub fn builtin(rows: &[usize], pass_s: &[f64], token_s: f64, gpu_16_s: f64, chip: &str) -> Costs {
        Costs { rows: rows.to_vec(), pass_s: pass_s.to_vec(), token_s, gpu_16_s: gpu_16_s / chip_speedup(chip) }
    }

    /// Whether the numbers can be real: finite, positive, and a bigger graph takes longer. A measurement that is not is
    /// thrown away.
    pub fn plausible(&self) -> bool {
        let ok = |x: f64| x.is_finite() && x > 0.0 && x < 1000.0;
        !self.rows.is_empty()
            && self.rows.len() == self.pass_s.len()
            && self.rows.windows(2).all(|w| w[0] < w[1])
            && self.pass_s.windows(2).all(|w| w[0] < w[1])
            && self.pass_s.iter().all(|&x| ok(x))
            && self.token_s.is_finite()
            && (0.0..1.0).contains(&self.token_s)
            && ok(self.gpu_16_s)
    }

    /// Whether the GPU's time and the first graph's time are within `factor` times (either way) those of `reference` (a chip's
    /// built-in table): one inflated measurement (a busy Mac, a first call) must not be kept for good.
    pub fn near(&self, reference: &Costs, factor: f64) -> bool {
        self.near_with_gpu_speedup(reference, factor, 1.0)
    }

    /// Allow faster GPU kernels without relaxing the limits on slow samples or the Neural Engine.
    pub(crate) fn near_with_gpu_speedup(&self, reference: &Costs, factor: f64, speedup: f64) -> bool {
        let close = |x: f64, r: f64| x >= r / factor && x <= r * factor;
        match (self.pass_s.first(), reference.pass_s.first()) {
            (Some(&p), Some(&r)) => {
                close(p, r)
                    && self.gpu_16_s >= reference.gpu_16_s / factor / speedup
                    && self.gpu_16_s <= reference.gpu_16_s * factor
            }
            _ => false,
        }
    }

    /// The cheapest way to run `t` tokens in one pass: the rows of the graph, or None for the GPU's kernels; and its seconds.
    pub fn one_pass(&self, t: usize) -> (Option<usize>, f64) {
        let ane =
            self.rows.iter().zip(&self.pass_s).find(|(r, _)| **r >= t).map(|(&r, &s)| (r, s + self.token_s * t as f64));
        let gpu = self.gpu_16_s * t.div_ceil(16) as f64;
        match ane {
            Some((r, s)) if s <= GPU_MARGIN * gpu => (Some(r), s),
            _ => (None, gpu),
        }
    }

    /// No length of a graph's rows is read on the Neural Engine: the graphs need not be loaded at all.
    pub fn never(&self) -> bool {
        self.rows.iter().all(|&r| self.one_pass(r).0.is_none())
    }

    /// The shortest prompt that goes to the Neural Engine, for the log line (None: never).
    pub fn first_length(&self) -> Option<usize> {
        let top = *self.rows.last()?;
        (1..=top).find(|&t| self.one_pass(t).0.is_some())
    }

    /// How `n` tokens are cut into passes with the Neural Engine on: full graphs of `chunk` rows and at the end the rest
    /// in the next larger one, whichever takes the least time. (Not the tightest fit: every pass decodes all the weights
    /// and waits for the attention of every layer.)
    pub fn cut(&self, n: usize, chunk: usize) -> Vec<usize> {
        let mut out = vec![chunk; (n / chunk).saturating_sub(1)];
        let rest = n - out.len() * chunk;
        out.extend(self.best(rest, chunk).1);
        out.retain(|&t| t > 0);
        out
    }

    fn best(&self, n: usize, chunk: usize) -> (f64, Vec<usize>) {
        let mut b = if n <= chunk { (self.one_pass(n).1, vec![n]) } else { (f64::INFINITY, vec![]) };
        for (&r, &s) in self.rows.iter().zip(&self.pass_s).filter(|(r, _)| **r < n) {
            let (t, tail) = self.best(n - r, chunk);
            let s = s + self.token_s * r as f64;
            if s + t < b.0 {
                b = (s + t, [vec![r], tail].concat());
            }
        }
        b
    }

    fn encode(&self) -> String {
        let rows: Vec<String> = self.rows.iter().zip(&self.pass_s).map(|(r, s)| format!("{r}:{s:e}")).collect();
        format!("{};{:e};{:e}", rows.join(","), self.token_s, self.gpu_16_s)
    }

    fn decode(s: &str) -> Option<Costs> {
        let mut p = s.split(';');
        let (rows, token, gpu) = (p.next()?, p.next()?, p.next()?);
        let (mut r, mut t) = (Vec::new(), Vec::new());
        for x in rows.split(',') {
            let (a, b) = x.split_once(':')?;
            r.push(a.parse().ok()?);
            t.push(b.parse().ok()?);
        }
        let c = Costs { rows: r, pass_s: t, token_s: token.parse().ok()?, gpu_16_s: gpu.parse().ok()? };
        (p.next().is_none() && c.plausible()).then_some(c)
    }
}

/// How many times the GPU of a chip is the GPU of the M5 the built-in tables come from, by its name: a Pro about 2, a Max 4,
/// an Ultra 8.
pub fn chip_speedup(chip: &str) -> f64 {
    ["Ultra", "Max", "Pro"]
        .iter()
        .zip([8.0, 4.0, 2.0])
        .find(|(w, _)| chip.split_whitespace().any(|part| part.eq_ignore_ascii_case(w)))
        .map_or(1.0, |(_, f)| f)
}

/// What a saved table holds for: the path (a model's name for it), the model edition, this engine version, the macOS build
/// and the chip with its memory.
pub fn key(path: &str, edition: &str) -> String {
    let os = crate::device::mlock::sysctl_string("kern.osversion").unwrap_or_default();
    let gpu = crate::device::gpu::default_name().unwrap_or_default();
    let memory = crate::device::mlock::sysctl_string("hw.memsize").unwrap_or_default();
    format!("{path} | {edition} | {} | {os} | {gpu} | {memory}", env!("CARGO_PKG_VERSION"))
}

/// The saved tables, a line each: the table, a space, the key; the latest last.
const FILE: &str = "measured-costs.txt";
/// Tables kept (older versions, models and macOS builds fall out).
const KEPT: usize = 16;

/// The table saved in `dir` for `key` (None: none, unreadable, or not plausible).
pub fn load(dir: &Path, key: &str) -> Option<Costs> {
    let s = std::fs::read_to_string(dir.join(FILE)).ok()?;
    s.lines().filter_map(|l| l.split_once(' ')).filter(|l| l.1 == key).find_map(|l| Costs::decode(l.0))
}

/// Saves the table beside those for other keys. False: it could not be written, and the next start measures again.
#[must_use]
pub fn save(dir: &Path, key: &str, costs: &Costs) -> bool {
    let old = std::fs::read_to_string(dir.join(FILE)).unwrap_or_default();
    let others = |l: &&str| l.split_once(' ').is_some_and(|(v, k)| Costs::decode(v).is_some() && k != key);
    let mut lines: Vec<String> = old.lines().filter(others).map(str::to_string).collect();
    lines.drain(..lines.len().saturating_sub(KEPT - 1));
    lines.push(format!("{} {key}", costs.encode()));
    let tmp = dir.join(format!("{FILE}.{}", std::process::id()));
    let _ = std::fs::create_dir_all(dir);
    let r = std::fs::write(&tmp, lines.join("\n") + "\n").and_then(|()| std::fs::rename(&tmp, dir.join(FILE)));
    if r.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    r.is_ok()
}

/// Whether the Mac is in a state that would give a wrong table: thermally pressed, or in low power mode (`pmset`'s
/// words). Then the built-in table is used and nothing is kept.
pub fn pressed() -> bool {
    let run = |args: &[&str]| {
        std::process::Command::new("/usr/bin/pmset")
            .args(args)
            .output()
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
            .unwrap_or_default()
    };
    pressed_by(&run(&["-g", "therm"]), &run(&["-g"]))
}

fn pressed_by(therm: &str, settings: &str) -> bool {
    let limit = |key: &str| {
        therm
            .lines()
            .find_map(|l| l.trim().strip_prefix(key)?.trim_start_matches([' ', '=']).trim().parse::<i64>().ok())
    };
    let limited =
        limit("CPU_Speed_Limit").is_some_and(|v| v < 100) || limit("GPU_Speed_Limit").is_some_and(|v| v < 100);
    let low_power = settings.lines().any(|l| {
        let mut w = l.split_whitespace();
        w.next() == Some("lowpowermode") && w.next() == Some("1")
    });
    limited || low_power
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(gpu_16_s: f64) -> Costs {
        Costs { rows: vec![256, 512, 1024, 2048], pass_s: vec![0.92, 1.35, 2.2, 3.9], token_s: 0.0006, gpu_16_s }
    }

    /// The M5 Air's numbers: the Neural Engine from about 170 tokens, as the table has always planned.
    #[test]
    fn a_slow_gpu_sends_long_prompts_to_the_neural_engine() {
        let c = table(0.094);
        assert_eq!(c.one_pass(256).0, Some(256));
        assert_eq!(c.one_pass(12).0, None);
        let first = c.first_length().unwrap();
        assert!((130..=200).contains(&first), "{first}");
        assert_eq!(c.cut(6144, 2048), [2048, 2048, 2048]);
        assert_eq!(c.cut(2060, 2048), [2048, 12]);
        assert_eq!(c.cut(700, 2048), [700]);
    }

    /// A faster GPU moves the crossover up, and a GPU fast enough never loses to it: "never" is an answer.
    #[test]
    fn the_crossover_moves_with_the_gpu_and_never_is_possible() {
        let first = |g: f64| table(g).first_length().unwrap_or(usize::MAX);
        let (m5, pro, max) = (first(0.094), first(0.047), first(0.0235));
        assert!(m5 < pro && pro < max, "{m5} {pro} {max}");
        let fast = table(0.001);
        assert!(fast.never() && fast.first_length().is_none());
        assert!(!table(0.094).never());
    }

    /// The margin: the Neural Engine at up to 15 % more seconds than the GPU still wins; past it the GPU does.
    #[test]
    fn the_neural_engine_wins_within_the_margin() {
        let c = table(1.0);
        let ane_256 = 0.92 + 0.0006 * 256.0;
        let at = |g: f64| Costs { gpu_16_s: g, ..c.clone() }.one_pass(256).0;
        assert_eq!(at(ane_256 / 16.0 / 1.10), Some(256), "the GPU 10 % faster");
        assert_eq!(at(ane_256 / 16.0 / 1.20), None, "the GPU 20 % faster");
    }

    #[test]
    fn an_inflated_measurement_is_not_near_the_built_in_table() {
        let built_in = table(0.094);
        assert!(table(0.094).near(&built_in, 4.0));
        assert!(table(0.3).near(&built_in, 4.0));
        assert!(!table(0.5).near(&built_in, 4.0), "a GPU five times slower");
        assert!(!table(0.01).near(&built_in, 4.0), "a GPU ten times faster");
        let mut slow = table(0.094);
        slow.pass_s = vec![4.0, 5.0, 6.0, 7.0];
        assert!(!slow.near(&built_in, 4.0), "a graph of 256 rows that took 4 s");
        slow.pass_s.clear();
        assert!(!slow.near(&built_in, 4.0));
    }

    #[test]
    fn nonsense_is_not_plausible() {
        assert!(table(0.1).plausible());
        let bad = |f: fn(&mut Costs)| {
            let mut c = table(0.1);
            f(&mut c);
            c.plausible()
        };
        assert!(!bad(|c| c.pass_s[1] = 0.0));
        assert!(!bad(|c| c.pass_s[2] = f64::NAN));
        assert!(!bad(|c| c.pass_s[3] = 1.0), "not growing with the size");
        assert!(!bad(|c| c.gpu_16_s = f64::INFINITY));
        assert!(!bad(|c| c.gpu_16_s = 0.0));
        assert!(!bad(|c| c.token_s = -1.0));
        assert!(!bad(|c| c.rows = vec![]));
    }

    #[test]
    fn the_file_keeps_a_table_per_machine() {
        let d = std::env::temp_dir().join(format!("micrinf-costs-{}", std::process::id()));
        assert_eq!(load(&d, "a 1"), None, "no file");
        let c = table(0.094);
        assert!(save(&d, "a 1", &c));
        assert_eq!(load(&d, "a 1"), Some(c.clone()));
        assert_eq!(load(&d, "a 2"), None, "another chip or version");
        assert!(save(&d, "a 2", &table(0.02)) && save(&d, "a 1", &c));
        assert_eq!(load(&d, "a 2").map(|x| x.gpu_16_s), Some(0.02));
        for s in ["", "a 1", "256:1;5;0.1 a 1\n", "x;y;z a 1", "\u{0}\u{1}", "256:0,512:1;0.1;0.1 a 1"] {
            std::fs::write(d.join(FILE), s).unwrap();
            assert_eq!(load(&d, "a 1"), None, "{s:?}");
        }
        (0..40).for_each(|k| assert!(save(&d, &format!("k {k}"), &c)));
        assert_eq!((load(&d, "k 0"), load(&d, "k 39").is_some()), (None, true));
        assert_eq!(std::fs::read_to_string(d.join(FILE)).unwrap().lines().count(), KEPT);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "nothing but the file");
        let _ = std::fs::remove_dir_all(&d);
        assert!(!save(Path::new("/dev/null/x"), "a 1", &c));
    }

    #[test]
    fn a_pressed_mac_is_not_measured() {
        assert!(!pressed_by(
            "Note: No thermal warning level has been recorded\nCPU_Speed_Limit = 100\n",
            " lowpowermode 0\n"
        ));
        assert!(pressed_by("CPU_Speed_Limit = 80\n", " lowpowermode 0\n"));
        assert!(pressed_by("", " lowpowermode         1\n"));
        assert!(!pressed_by("", ""));
        assert_eq!(chip_speedup("Apple M5"), 1.0);
        assert_eq!(chip_speedup("Apple M5 Prototype"), 1.0);
        assert_eq!(chip_speedup("Apple M5 MAX"), 4.0);
        assert_eq!((chip_speedup("Apple M5 Pro"), chip_speedup("Apple M5 Max")), (2.0, 4.0));
    }
}
