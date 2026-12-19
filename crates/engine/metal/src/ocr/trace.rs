//! A timeline of the recognizer's GPU submissions for measuring (`MICRINF_OCR_TRACE=<file>`): one line per
//! submission, `kind start_ms end_ms gpu_ms`. Kinds: `S` tower encoded and committed (CPU), `T` tower run and waited,
//! `W` waited for a tower that ran ahead, `H` the language model's input made on the CPU, `P` prefill, `D` decode
//! step, `G` the CPU's work between steps.
use std::time::Instant;

pub struct Trace {
    t0: Instant,
    path: std::path::PathBuf,
    lines: Vec<(char, f64, f64, f64)>,
}

impl Trace {
    pub fn from_env() -> Option<Trace> {
        let path = std::env::var_os("MICRINF_OCR_TRACE")?;
        Some(Trace { t0: Instant::now(), path: path.into(), lines: Vec::new() })
    }

    pub fn add(&mut self, kind: char, start: Instant, end: Instant, gpu_ms: f64) {
        let ms = |t: Instant| t.duration_since(self.t0).as_secs_f64() * 1e3;
        self.lines.push((kind, ms(start), ms(end), gpu_ms));
    }

    pub fn write(&self) {
        let text: String = self.lines.iter().map(|(k, a, b, g)| format!("{k} {a:.3} {b:.3} {g:.3}\n")).collect();
        let _ = std::fs::write(&self.path, text);
    }
}
