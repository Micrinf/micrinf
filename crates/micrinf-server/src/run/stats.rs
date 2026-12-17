//! Usage statistics (`serve --stats` or MICRINF_STATS=1; docs/server.md): the engine's counters
//! (`micrinf_engine::stats`) merged into `<state dir>/stats/` every [`SAVE_EVERY`], on `GET /engine/v1/stats` and at
//! shutdown:
//!
//! * `stats.json`: the counters (n-gram lookups per phase and head from RAM / SSD, routing selections per phase,
//!   layer and expert, the MTP router's) and the derived [`Summary`];
//! * `ngram-rows.npy`: uint32 [n, 2] = (n-gram row id, lookups) of every row looked up, by lookups (descending).
//!
//! No prompt text and no token ids, but the row file is derived from the text processed: an n-gram row id is a
//! deterministic hash of a token n-gram, so the rows can reveal which phrases occurred. Keep the files private. Files
//! are replaced atomically (written aside, renamed).
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::Duration;

use anyhow::{Context, Result};
use micrinf_engine::stats::{Delta, EXPERTS};
use serde::{Deserialize, Serialize};

pub const SAVE_EVERY: Duration = Duration::from_secs(600);
const JSON: &str = "stats.json";
const ROWS: &str = "ngram-rows.npy";

/// MICRINF_STATS=1
pub fn enabled_by_env() -> bool {
    std::env::var("MICRINF_STATS").is_ok_and(|v| v == "1")
}

/// `<state dir>/stats`
pub fn dir(state_dir: &Path) -> PathBuf {
    state_dir.join("stats")
}

/// Counters of one phase.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhaseAgg {
    /// tokens looked up in the n-gram table (MTP drafts of verify passes included)
    pub ngram_tokens: u64,
    /// row lookups per n-gram head served from RAM / read from the SSD
    pub ram: Vec<u64>,
    pub ssd: Vec<u64>,
    /// routing selections [layer][expert] (tokens kept in the context)
    pub experts: Vec<Vec<u64>>,
    /// routing selections of the MTP head's router [expert] (every draft row)
    pub mtp: Vec<u64>,
}

/// stats.json
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Aggregate {
    pub since_unix: u64,
    pub updated_unix: u64,
    /// n-gram rows held in RAM (last engine start)
    pub resident_rows: u64,
    pub prefill: PhaseAgg,
    pub decode: PhaseAgg,
    pub summary: Summary,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Summary {
    pub ngram: NgramSummary,
    pub experts: ExpertSummary,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NgramPhase {
    pub tokens: u64,
    pub lookups: u64,
    /// share of the lookups served from RAM
    pub ram_hit: f64,
    pub ssd_reads_per_token: f64,
    pub ram_hit_per_head: Vec<f64>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct NgramSummary {
    pub resident_rows: u64,
    /// distinct rows looked up
    pub rows_touched: u64,
    pub lookups: u64,
    pub prefill: NgramPhase,
    pub decode: NgramPhase,
    /// share of all lookups served by the resident rows
    pub resident_coverage: f64,
    /// share the `resident_rows` most-demanded rows would have served (in-sample: an upper bound)
    pub ideal_coverage: f64,
    /// most-demanded rows needed for 50 % / 90 % of the lookups
    pub rows_for_50pct: u64,
    pub rows_for_90pct: u64,
}

/// Concentration of one router's selections.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Concentration {
    pub selections: u64,
    /// share of the selections taken by the 10 / 32 / 64 most-selected experts
    pub top10: f64,
    pub top32: f64,
    pub top64: f64,
    /// entropy of the selection distribution in bits (uniform over 256 experts: 8)
    pub entropy_bits: f64,
    /// experts never selected
    pub unused: u32,
    /// the 3 least-selected experts of those selected at least once: [expert, selections]
    pub least: Vec<[u64; 2]>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpertPhase {
    pub tokens: u64,
    pub layers: Vec<Concentration>,
    /// means over the layers
    pub mean_top10: f64,
    pub mean_entropy_bits: f64,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ExpertSummary {
    pub prefill: ExpertPhase,
    pub decode: ExpertPhase,
    /// prefill + decode
    pub all: ExpertPhase,
    /// the MTP head's router, prefill + decode
    pub mtp: Concentration,
}

/// `GET /engine/v1/stats`
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Report {
    /// collection on in the running server
    pub enabled: bool,
    pub dir: PathBuf,
    pub since_unix: u64,
    pub updated_unix: u64,
    pub summary: Summary,
}

impl Report {
    pub fn new(enabled: bool, dir: &Path, a: &Aggregate) -> Report {
        Report {
            enabled,
            dir: dir.to_path_buf(),
            since_unix: a.since_unix,
            updated_unix: a.updated_unix,
            summary: a.summary.clone(),
        }
    }
}

fn add_vec(dst: &mut Vec<u64>, src: &[u64]) {
    if dst.len() < src.len() {
        dst.resize(src.len(), 0);
    }
    for (d, s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

impl PhaseAgg {
    fn add(&mut self, c: &micrinf_engine::stats::PhaseCounts) {
        self.ngram_tokens += c.ngram_tokens;
        add_vec(&mut self.ram, &c.ram);
        add_vec(&mut self.ssd, &c.ssd);
        for (l, chunk) in c.experts.chunks(EXPERTS).enumerate() {
            if self.experts.len() <= l {
                self.experts.resize(l + 1, vec![0; EXPERTS]);
            }
            add_vec(&mut self.experts[l], chunk);
        }
        add_vec(&mut self.mtp, &c.mtp);
    }
}

impl Aggregate {
    /// Adds the counters of `d` (not its rows).
    pub fn add(&mut self, d: &Delta) {
        self.prefill.add(&d.phase[0]);
        self.decode.add(&d.phase[1]);
        if let Some(r) = d.resident_rows {
            self.resident_rows = r;
        }
    }
}

/// Merges new row counts into `old` ((row, lookups) in any order); the result is sorted by lookups, descending
/// (ties by row id).
pub fn merge_rows(mut old: Vec<(u32, u32)>, new: HashMap<u32, u32>) -> Vec<(u32, u32)> {
    let mut new: Vec<(u32, u32)> = new.into_iter().collect();
    new.sort_unstable();
    old.sort_unstable();
    let mut out = Vec::with_capacity(old.len() + new.len());
    let (mut i, mut j) = (0, 0);
    while i < old.len() || j < new.len() {
        if j == new.len() || (i < old.len() && old[i].0 < new[j].0) {
            out.push(old[i]);
            i += 1;
        } else if i == old.len() || new[j].0 < old[i].0 {
            out.push(new[j]);
            j += 1;
        } else {
            out.push((old[i].0, old[i].1.saturating_add(new[j].1)));
            i += 1;
            j += 1;
        }
    }
    out.sort_unstable_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    out
}

fn ratio(a: u64, b: u64) -> f64 {
    if b == 0 {
        0.0
    } else {
        a as f64 / b as f64
    }
}

fn ngram_phase(p: &PhaseAgg) -> NgramPhase {
    let (ram, ssd): (u64, u64) = (p.ram.iter().sum(), p.ssd.iter().sum());
    let heads = p.ram.len().max(p.ssd.len());
    let get = |v: &[u64], h: usize| v.get(h).copied().unwrap_or(0);
    NgramPhase {
        tokens: p.ngram_tokens,
        lookups: ram + ssd,
        ram_hit: ratio(ram, ram + ssd),
        ssd_reads_per_token: ratio(ssd, p.ngram_tokens),
        ram_hit_per_head: (0..heads).map(|h| ratio(get(&p.ram, h), get(&p.ram, h) + get(&p.ssd, h))).collect(),
    }
}

/// Concentration of the selection counts of one router (one entry per expert).
pub fn concentration(counts: &[u64]) -> Concentration {
    let total: u64 = counts.iter().sum();
    let mut order: Vec<(u64, usize)> = counts.iter().enumerate().map(|(e, &c)| (c, e)).collect();
    order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    let top = |k: usize| ratio(order.iter().take(k).map(|x| x.0).sum(), total);
    let entropy_bits = counts
        .iter()
        .filter(|&&c| c > 0)
        .map(|&c| {
            let p = c as f64 / total as f64;
            -p * p.log2()
        })
        .sum();
    let unused = (EXPERTS.saturating_sub(counts.len()) + counts.iter().filter(|&&c| c == 0).count()) as u32;
    let least = order.iter().rev().filter(|x| x.0 > 0).take(3).map(|&(c, e)| [e as u64, c]).collect();
    Concentration { selections: total, top10: top(10), top32: top(32), top64: top(64), entropy_bits, unused, least }
}

fn expert_phase(layers: &[Vec<u64>]) -> ExpertPhase {
    let layers: Vec<Concentration> = layers.iter().map(|c| concentration(c)).collect();
    let n = layers.len().max(1) as f64;
    ExpertPhase {
        tokens: layers.first().map_or(0, |l| l.selections / micrinf_engine::stats::TOPK as u64),
        mean_top10: layers.iter().map(|l| l.top10).sum::<f64>() / n,
        mean_entropy_bits: layers.iter().map(|l| l.entropy_bits).sum::<f64>() / n,
        layers,
    }
}

/// The derived summary of the counters and the merged rows (sorted by lookups, descending).
pub fn summarize(a: &Aggregate, rows: &[(u32, u32)]) -> Summary {
    let (pf, dc) = (ngram_phase(&a.prefill), ngram_phase(&a.decode));
    let lookups = pf.lookups + dc.lookups;
    let ram: u64 = a.prefill.ram.iter().chain(&a.decode.ram).sum();
    let demand: u64 = rows.iter().map(|r| r.1 as u64).sum();
    let top: u64 = rows.iter().take(a.resident_rows as usize).map(|r| r.1 as u64).sum();
    let rows_for = |share: f64| {
        let mut acc = 0u64;
        for (i, r) in rows.iter().enumerate() {
            acc += r.1 as u64;
            if acc as f64 >= share * demand as f64 {
                return i as u64 + 1;
            }
        }
        rows.len() as u64
    };
    let mut all = a.prefill.experts.clone();
    for (l, c) in a.decode.experts.iter().enumerate() {
        if all.len() <= l {
            all.push(vec![0; EXPERTS]);
        }
        add_vec(&mut all[l], c);
    }
    let mut mtp = a.prefill.mtp.clone();
    add_vec(&mut mtp, &a.decode.mtp);
    Summary {
        ngram: NgramSummary {
            resident_rows: a.resident_rows,
            rows_touched: rows.len() as u64,
            lookups,
            prefill: pf,
            decode: dc,
            resident_coverage: ratio(ram, lookups),
            ideal_coverage: ratio(top, demand),
            rows_for_50pct: if demand > 0 { rows_for(0.5) } else { 0 },
            rows_for_90pct: if demand > 0 { rows_for(0.9) } else { 0 },
        },
        experts: ExpertSummary {
            prefill: expert_phase(&a.prefill.experts),
            decode: expert_phase(&a.decode.experts),
            all: expert_phase(&all),
            mtp: if mtp.is_empty() { Concentration::default() } else { concentration(&mtp) },
        },
    }
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("{}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("{}", path.display()))?;
    Ok(())
}

/// uint32 [n, 2] .npy of (row, lookups)
fn rows_npy(rows: &[(u32, u32)]) -> Vec<u8> {
    let mut h = format!("{{'descr': '<u4', 'fortran_order': False, 'shape': ({}, 2), }}", rows.len());
    let pad = (64 - (10 + h.len() + 1) % 64) % 64;
    h.push_str(&" ".repeat(pad));
    h.push('\n');
    let mut b = Vec::with_capacity(10 + h.len() + rows.len() * 8);
    b.extend_from_slice(b"\x93NUMPY\x01\x00");
    b.extend_from_slice(&(h.len() as u16).to_le_bytes());
    b.extend_from_slice(h.as_bytes());
    for &(r, c) in rows {
        b.extend_from_slice(&r.to_le_bytes());
        b.extend_from_slice(&c.to_le_bytes());
    }
    b
}

fn read_rows(path: &Path) -> Result<Vec<(u32, u32)>> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let (shape, v) = micrinf_engine::npy::read::<u32>(path, "'<u4'").map_err(|e| anyhow::anyhow!("{e}"))?;
    anyhow::ensure!(shape.len() == 2 && shape[1] == 2, "{}: shape {shape:?}", path.display());
    Ok(v.chunks_exact(2).map(|p| (p[0], p[1])).collect())
}

/// stats.json of `dir` (default when missing).
pub fn load(dir: &Path) -> Result<Aggregate> {
    let p = dir.join(JSON);
    if !p.exists() {
        return Ok(Aggregate::default());
    }
    let s = std::fs::read_to_string(&p).with_context(|| format!("{}", p.display()))?;
    serde_json::from_str(&s).with_context(|| format!("{}", p.display()))
}

/// Serializes the file updates of this process.
static FILES: Mutex<()> = Mutex::new(());

/// Merges the engine's counters since the last flush into the files of `dir` (nothing is written when there are
/// none); returns the aggregate.
pub fn flush(dir: &Path) -> Result<Aggregate> {
    let _g = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let mut a = load(dir)?;
    let d = micrinf_engine::stats::take();
    if d.is_empty() {
        return Ok(a);
    }
    let rows_path = dir.join(ROWS);
    let old = read_rows(&rows_path)?;
    let now = crate::run::daemon::now_unix();
    if a.since_unix == 0 {
        a.since_unix = now;
    }
    a.updated_unix = now;
    a.add(&d);
    let new_rows = !d.rows.is_empty();
    let rows = merge_rows(old, d.rows);
    a.summary = summarize(&a, &rows);
    std::fs::create_dir_all(dir).with_context(|| format!("{}", dir.display()))?;
    if new_rows {
        write_atomic(&rows_path, &rows_npy(&rows))?;
    }
    write_atomic(&dir.join(JSON), serde_json::to_string_pretty(&a)?.as_bytes())?;
    Ok(a)
}

/// Drops the counters (the engine's pending ones and the files of `dir`).
pub fn reset(dir: &Path) -> Result<()> {
    let _g = FILES.lock().unwrap_or_else(|e| e.into_inner());
    let _ = micrinf_engine::stats::take();
    for f in [JSON, ROWS] {
        let p = dir.join(f);
        if p.exists() {
            std::fs::remove_file(&p).with_context(|| format!("{}", p.display()))?;
        }
    }
    Ok(())
}

/// Saves every [`SAVE_EVERY`] on a background thread.
pub fn spawn_saver(dir: PathBuf) {
    std::thread::Builder::new()
        .name("stats".into())
        .spawn(move || loop {
            std::thread::sleep(SAVE_EVERY);
            if let Err(e) = flush(&dir) {
                tracing::warn!("usage statistics: {e:#}");
            }
        })
        .expect("stats thread");
}

fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

/// `micrinf stats`: the report as text.
pub fn human(r: &Report) -> String {
    let mut o = Vec::new();
    let s = &r.summary;
    let now = crate::run::daemon::now_unix();
    o.push(format!(
        "usage statistics in {}{}",
        r.dir.display(),
        if r.enabled { "" } else { " (not collecting now: start the server with --stats or MICRINF_STATS=1)" }
    ));
    if r.since_unix == 0 {
        o.push("no data yet".into());
        return o.join("\n");
    }
    o.push(format!(
        "collected over {} (last saved {} ago)",
        crate::run::daemon::fmt_duration(now.saturating_sub(r.since_unix) as f64),
        crate::run::daemon::fmt_duration(now.saturating_sub(r.updated_unix) as f64)
    ));
    let n = &s.ngram;
    o.push(String::new());
    o.push(format!("n-gram table ({} rows resident in RAM)", n.resident_rows));
    for (name, p) in [("prefill", &n.prefill), ("decode", &n.decode)] {
        o.push(format!(
            "  {name:<8} {:>10} tokens  RAM hits {:>6}  SSD reads/token {:>5.2}",
            p.tokens,
            pct(p.ram_hit),
            p.ssd_reads_per_token
        ));
    }
    if !n.decode.ram_hit_per_head.is_empty() {
        let heads: Vec<String> = n.decode.ram_hit_per_head.iter().map(|h| format!("{:.0}", 100.0 * h)).collect();
        o.push(format!("  RAM hit % per head (decode): {}", heads.join(" ")));
    }
    o.push(format!("  rows touched {} ({} lookups)", n.rows_touched, n.lookups));
    o.push(format!(
        "  demand covered: resident set {} · ideal {} rows {} (in-sample upper bound)",
        pct(n.resident_coverage),
        n.resident_rows,
        pct(n.ideal_coverage)
    ));
    o.push(format!("  most-demanded rows for 50% / 90% of the lookups: {} / {}", n.rows_for_50pct, n.rows_for_90pct));
    let e = &s.experts;
    o.push(String::new());
    o.push(format!(
        "experts: {} prefill + {} decode tokens; uniform routing = top10 3.9%, entropy 8.00 bits",
        e.prefill.tokens, e.decode.tokens
    ));
    for (name, p) in [("prefill", &e.prefill), ("decode", &e.decode)] {
        if !p.layers.is_empty() {
            o.push(format!(
                "  {name:<8} mean over layers: top10 {} · entropy {:.2} bits",
                pct(p.mean_top10),
                p.mean_entropy_bits
            ));
        }
    }
    let line = |label: &str, c: &Concentration| {
        let least: Vec<String> = c.least.iter().map(|x| format!("{}:{}", x[0], x[1])).collect();
        format!(
            "  {label:<5} {:>6} {:>6} {:>6} {:>7.2} {:>6}  {}",
            pct(c.top10),
            pct(c.top32),
            pct(c.top64),
            c.entropy_bits,
            c.unused,
            least.join(" ")
        )
    };
    if !e.all.layers.is_empty() {
        o.push("  layer  top10  top32  top64 entropy unused  least used (expert:selections) · prefill + decode".into());
        for (l, c) in e.all.layers.iter().enumerate() {
            o.push(line(&format!("L{l:02}"), c));
        }
    }
    if e.mtp.selections > 0 {
        o.push(line("MTP", &e.mtp));
    }
    o.join("\n")
}

/// `micrinf stats [--reset] [--json]`: through the running server (which saves its counters first), else from the
/// files.
pub fn cli(state_dir: &Path, reset_all: bool, json: bool) -> Result<String> {
    let running = crate::run::daemon::find_running(state_dir);
    let key = running.as_ref().and_then(|r| r.file.api_key.clone());
    let to = Duration::from_secs(120);
    if reset_all {
        match &running {
            Some(r) => {
                crate::api::client::post_json(
                    &r.file.url,
                    "/engine/v1/stats/reset",
                    key.as_deref(),
                    &serde_json::json!({}),
                    to,
                )?;
            }
            None => reset(&dir(state_dir))?,
        }
        return Ok("usage statistics reset".into());
    }
    let r: Report = match &running {
        Some(r) => {
            serde_json::from_value(crate::api::client::get_json(&r.file.url, "/engine/v1/stats", key.as_deref(), to)?)?
        }
        None => Report::new(false, &dir(state_dir), &load(&dir(state_dir))?),
    };
    Ok(if json { serde_json::to_string_pretty(&r)? } else { human(&r) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use micrinf_engine::stats::PhaseCounts;

    fn delta() -> Delta {
        let mut d = Delta::default();
        d.resident_rows = Some(2);
        d.phase[1] = PhaseCounts {
            ngram_tokens: 2,
            ram: vec![3, 1],
            ssd: vec![1, 3],
            experts: (0..2 * EXPERTS as u64).map(|i| if i % EXPERTS as u64 == 7 { 8 } else { 0 }).collect(),
            mtp: vec![0, 4],
        };
        d.phase[0].ngram_tokens = 1;
        d.phase[0].ssd = vec![2];
        d.rows = HashMap::from([(10, 5), (11, 2), (12, 1), (13, 2)]);
        d
    }

    #[test]
    fn merge_rows_sums_and_sorts() {
        let m = merge_rows(vec![(12, 9), (5, 1)], HashMap::from([(12, 1), (3, 4), (5, 4)]));
        assert_eq!(m, vec![(12, 10), (5, 5), (3, 4)]);
        assert_eq!(merge_rows(vec![(1, u32::MAX)], HashMap::from([(1, 3)])), vec![(1, u32::MAX)]);
    }

    #[test]
    fn concentration_of_skewed_and_uniform() {
        let u = concentration(&[1; EXPERTS]);
        assert!((u.entropy_bits - 8.0).abs() < 1e-9 && (u.top10 - 10.0 / 256.0).abs() < 1e-12);
        assert_eq!(u.unused, 0);
        let mut c = vec![0u64; EXPERTS];
        c[3] = 6;
        c[9] = 2;
        let k = concentration(&c);
        assert_eq!((k.selections, k.top10, k.unused), (8, 1.0, 254));
        assert!((k.entropy_bits - 0.811278).abs() < 1e-5);
        assert_eq!(k.least, vec![[9, 2], [3, 6]]);
    }

    #[test]
    fn summary_numbers() {
        let mut a = Aggregate::default();
        let d = delta();
        a.add(&d);
        a.add(&d);
        let rows = merge_rows(Vec::new(), d.rows.clone());
        let s = summarize(&a, &rows);
        let n = &s.ngram;
        assert_eq!((n.resident_rows, n.rows_touched, n.lookups), (2, 4, 20));
        assert_eq!(n.decode.ram_hit, 0.5);
        assert_eq!(n.decode.ram_hit_per_head, vec![0.75, 0.25]);
        assert_eq!(n.decode.ssd_reads_per_token, 2.0);
        assert_eq!(n.prefill.ssd_reads_per_token, 2.0);
        assert!((n.resident_coverage - 8.0 / 20.0).abs() < 1e-12);
        // rows 10 (5) + one of the 2s out of 10
        assert!((n.ideal_coverage - 0.7).abs() < 1e-12);
        assert_eq!((n.rows_for_50pct, n.rows_for_90pct), (1, 3));
        let e = &s.experts;
        assert_eq!((e.decode.tokens, e.decode.layers.len(), e.prefill.layers.len()), (2, 2, 0));
        assert_eq!(e.all.layers[1].top10, 1.0);
        assert_eq!(e.mtp.selections, 8);
    }

    #[test]
    fn save_merge_reset() {
        let dir = std::env::temp_dir().join(format!("micrinf-stats-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        // the files' merge path (flush itself drains the process-wide engine counters: the integration test)
        let d = delta();
        let mut a = Aggregate { since_unix: 1, updated_unix: 1, ..Default::default() };
        a.add(&d);
        let rows = merge_rows(read_rows(&dir.join(ROWS)).unwrap(), d.rows.clone());
        a.summary = summarize(&a, &rows);
        std::fs::create_dir_all(&dir).unwrap();
        write_atomic(&dir.join(ROWS), &rows_npy(&rows)).unwrap();
        write_atomic(&dir.join(JSON), serde_json::to_string(&a).unwrap().as_bytes()).unwrap();
        let back = read_rows(&dir.join(ROWS)).unwrap();
        assert_eq!(back, vec![(10, 5), (11, 2), (13, 2), (12, 1)]);
        let rows2 = merge_rows(back, d.rows.clone());
        assert_eq!(rows2[0], (10, 10));
        let l = load(&dir).unwrap();
        assert_eq!((l.decode.ram.clone(), l.summary.clone()), (a.decode.ram.clone(), a.summary.clone()));
        let text = human(&Report::new(true, &dir, &l));
        assert!(text.contains("rows touched 4"), "{text}");
        assert!(text.contains("L01"), "{text}");
        assert!(!dir.join("stats.tmp").exists());
        reset(&dir).unwrap();
        assert!(!dir.join(JSON).exists() && !dir.join(ROWS).exists());
        assert_eq!(load(&dir).unwrap().since_unix, 0);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
