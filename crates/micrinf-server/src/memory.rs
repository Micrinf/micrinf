//! Memory estimate of the Metal engine for a KV capacity, checked before the model loads.
//!
//! ```text
//! gpu(cap)   = gpu_fixed + per_token x cap          (every engine buffer is GPU memory, mlocked: micrinf_engine::mlock)
//! gpu_fixed  = experts.bin + dense-remote.safetensors + lm_head-q4.bin (+ mtp-int8.safetensors with MTP)
//! per_token  = K + V of the 10 attention layers + indexer keys + pooled group keys (+ MTP layer K + V)
//!              (micrinf_engine::kv::kv_bytes_per_token) + the prefill chunk's long-context score matrix
//!              (PREFILL_ROWS x cap / 4 f32 = 2,048 bytes per token) + indexer score rows (decode 1, verify 4)
//! total(cap) = gpu(cap) + n-gram tiers resident on the CPU (0.4 GB) + CPU_OVERHEAD
//! ```
//!
//! The limit that matters is the GPU working set: Metal command buffers fail with "Insufficient Memory" once the
//! process's GPU allocations approach `MTLDevice.recommendedMaxWorkingSetSize` (26.8 GB on a 32 GB M5; the
//! `iogpu.wired_limit_mb` sysctl raises it). Measured on a 32 GB M5 with fp16 KV: 131072 tokens (GPU resident set
//! 25.9 GB at load, more once the MTP cache and verify buffers exist) failed with out-of-memory while other apps
//! used the GPU; 32768 tokens (22.3 GB) worked. So `serve` refuses a capacity whose `gpu` estimate exceeds the
//! working set minus [`GPU_MARGIN`], and warns when `total` exceeds the physical memory minus [`RAM_MARGIN`] or
//! when the system is already under memory pressure.
//!
//! Calibration (on a larger build of the model: experts 18.3 GB, n-gram tiers 2.5 GB): at 131072 tokens, fp16 KV
//! and MTP on, the server's physical footprint after loading was 29.16 GB; the formula gives 29.2 GB. Not in the
//! estimate: the host copy of the filled KV prefix kept for the prefix cache (`snap`, slots), up to
//! `kv_bytes_per_token x tokens` more at a full context ([`Estimate::snapshot`]).
use std::path::Path;

use micrinf_engine::kv::{kv_bytes_per_token, KvCache};

pub const GB: f64 = 1e9;
/// GPU working set kept free for other apps (window server, browsers) below `recommendedMaxWorkingSetSize`
pub const GPU_MARGIN: u64 = 1_500_000_000;
/// physical memory kept free for macOS and other apps (warning only)
pub const RAM_MARGIN: u64 = 6_000_000_000;
/// largest supported context (Qwen4 max_position_embeddings)
pub const MAX_CONTEXT_LIMIT: usize = 1 << 20;
/// CPU memory beyond the n-gram tiers: tokenizer, states, runtime (calibrated, see the module docs)
const CPU_OVERHEAD: u64 = 500_000_000;
/// prefill chunk rows (EngineOpts::prefill_rows)
const PREFILL_ROWS: u64 = 2048;
/// the engine's KV capacity granularity
pub const CAP_STEP: usize = 2048;
/// CUDA engine only: FP16 copies of the INT8 projections for the cuBLAS prefill GEMMs (3.44 GB) and the prefill
/// chunk's activation buffers (~1.5 GB at 4096 rows)
#[cfg(not(target_os = "macos"))]
pub const CUDA_PREFILL: u64 = 5_000_000_000;
#[cfg(target_os = "macos")]
pub const CUDA_PREFILL: u64 = 0;

/// Weight files read at load (bytes); the published model's sizes when a file is missing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Files {
    pub experts: u64,
    pub dense: u64,
    pub lm4: u64,
    pub mtp: u64,
    pub ngram_resident: u64,
}

impl Files {
    pub const PUBLISHED: Files = Files {
        experts: 16_545_430_016,
        dense: 3_277_197_792,
        lm4: 161_141_248,
        mtp: 887_341_795,
        ngram_resident: 412_500_128,
    };

    pub fn read(model_dir: &Path) -> Files {
        let size = |p: &str, dflt: u64| std::fs::metadata(model_dir.join(p)).map(|m| m.len()).unwrap_or(dflt);
        let d = Files::PUBLISHED;
        Files {
            experts: size("d4p-rows4/experts.bin", d.experts),
            dense: size("dense-remote.safetensors", d.dense),
            lm4: size("lm_head-q4.bin", d.lm4),
            mtp: size("mtp/mtp-int8.safetensors", d.mtp),
            ngram_resident: size("ngram-tiers/resident.bin", 400_000_000)
                + size("ngram-tiers/resident-ids.npy", 12_500_128),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    /// KV capacity (rounded up like the engine)
    pub capacity: usize,
    pub kv: KvCache,
    pub mtp: bool,
    /// context-independent GPU memory (weights)
    pub gpu_fixed: u64,
    /// CPU memory (n-gram tiers, runtime)
    pub cpu_fixed: u64,
    /// GPU bytes per token of capacity
    pub per_token: u64,
    /// host copy of a full context's KV prefix (prefix cache snapshot), not in `total`
    pub snapshot: u64,
}

impl Estimate {
    pub fn context(&self) -> u64 {
        self.per_token * self.capacity as u64
    }
    /// GPU working set (all engine buffers)
    pub fn gpu(&self) -> u64 {
        self.gpu_fixed + self.context()
    }
    /// the process's footprint after loading
    pub fn total(&self) -> u64 {
        self.gpu() + self.cpu_fixed
    }
    /// with the prefix-cache copy of a full context
    pub fn peak(&self) -> u64 {
        self.total() + self.snapshot
    }
    /// what `mlock` wires after loading (micrinf_engine::mlock, default on): every GPU buffer and the n-gram tiers
    /// (prefix-cache snapshots come on top while they live, up to the engine's snapshot cap)
    pub fn locked(&self) -> u64 {
        self.gpu() + self.cpu_fixed.saturating_sub(CPU_OVERHEAD)
    }

    pub fn describe(&self) -> String {
        format!(
            "memory estimate {:.1} GB: GPU {:.1} GB (weights {:.1} GB + context {:.1} GB for {} tokens, KV {}{}) + CPU \
             {:.1} GB; a full context adds up to {:.1} GB (prefix cache copy); up to {:.1} GB locked in memory (mlock{}, within the system wiring limit)",
            self.total() as f64 / GB,
            self.gpu() as f64 / GB,
            self.gpu_fixed as f64 / GB,
            self.context() as f64 / GB,
            self.capacity,
            self.kv,
            if self.mtp { ", MTP" } else { "" },
            self.cpu_fixed as f64 / GB,
            self.snapshot as f64 / GB,
            match micrinf_engine::mlock::mode() {
                micrinf_engine::mlock::Mode::All => self.locked(),
                micrinf_engine::mlock::Mode::Cpu => self.cpu_fixed.saturating_sub(CPU_OVERHEAD),
                micrinf_engine::mlock::Mode::Off => 0,
            } as f64
                / GB,
            match micrinf_engine::mlock::mode() {
                micrinf_engine::mlock::Mode::All => "",
                micrinf_engine::mlock::Mode::Cpu => ", CPU side only",
                micrinf_engine::mlock::Mode::Off => " off",
            }
        )
    }
}

/// Context-dependent bytes per token of capacity.
pub fn per_token(kv: KvCache, mtp: bool) -> u64 {
    kv_bytes_per_token(kv, mtp) as u64 + PREFILL_ROWS + 1 + if mtp { 8 } else { 0 }
}

pub fn estimate(files: &Files, capacity: usize, kv: KvCache, mtp: bool) -> Estimate {
    let capacity = capacity.div_ceil(CAP_STEP) * CAP_STEP;
    Estimate {
        capacity,
        kv,
        mtp,
        gpu_fixed: files.experts + files.dense + files.lm4 + CUDA_PREFILL + if mtp { files.mtp } else { 0 },
        cpu_fixed: files.ngram_resident + CPU_OVERHEAD,
        per_token: per_token(kv, mtp),
        snapshot: kv_bytes_per_token(kv, mtp) as u64 * capacity as u64,
    }
}

/// Largest capacity (a multiple of 8192, at most [`MAX_CONTEXT_LIMIT`]) whose GPU estimate fits in `budget` bytes.
pub fn max_fitting_context(files: &Files, kv: KvCache, mtp: bool, budget: u64) -> usize {
    let e = estimate(files, 0, kv, mtp);
    if budget <= e.gpu_fixed {
        return 0;
    }
    let n = ((budget - e.gpu_fixed) / e.per_token) as usize;
    (n / 8192 * 8192).min(MAX_CONTEXT_LIMIT)
}

/// Peak GPU memory while the KV capacity changes from `from` to `to` tokens at run time (live context resizing,
/// micrinf-engine engine/resize.rs). The caches are replaced one buffer at a time, each old one freed right after
/// its copy: growing peaks at the new estimate plus one K (or V) cache buffer of one layer (2 rows per token; measured
/// on a 32 GB M5, 131072 -> 245760 tokens: footprint 23.93 -> 25.90 GB, peak 26.03 GB). Shrinking only frees memory
/// (measured 245760 -> 131072: peak 0.27 GB above the start, then 2 GB less), so it counts as the current estimate.
pub fn resize_peak(files: &Files, from: usize, to: usize, kv: KvCache, mtp: bool) -> u64 {
    let (a, b) = (estimate(files, from, kv, mtp), estimate(files, to, kv, mtp));
    if b.capacity <= a.capacity {
        a.gpu()
    } else {
        b.gpu() + 2 * kv.row_bytes() as u64 * b.capacity as u64
    }
}

/// Largest capacity (a multiple of 8192, at most [`MAX_CONTEXT_LIMIT`]) a running engine at `from` tokens can grow to
/// within `budget` ([`resize_peak`]); at least `from` (rounded): shrinking is never refused for memory.
pub fn max_resize_context(files: &Files, from: usize, kv: KvCache, mtp: bool, budget: u64) -> usize {
    let e = estimate(files, from, kv, mtp);
    let per = e.per_token + 2 * kv.row_bytes() as u64;
    let grow = ((budget.saturating_sub(e.gpu_fixed) / per) as usize / 8192 * 8192).min(MAX_CONTEXT_LIMIT);
    grow.max(e.capacity)
}

/// What the machine offers (0 = unknown: not checked).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Limits {
    /// MTLDevice.recommendedMaxWorkingSetSize
    pub working_set: u64,
    /// hw.memsize
    pub physical: u64,
    /// kern.memorystatus_level: percentage of memory available (0 = unknown)
    pub free_percent: u32,
    /// iogpu.wired_limit_mb (0 = the macOS default)
    pub wired_limit_mb: u64,
}

impl Limits {
    pub fn describe(&self) -> String {
        format!(
            "GPU working set {:.1} GB ({}{}), memory {:.1} GB{}",
            self.working_set as f64 / GB,
            if cfg!(target_os = "macos") { "recommendedMaxWorkingSetSize" } else { "CUDA device memory" },
            if self.wired_limit_mb > 0 {
                format!(", iogpu.wired_limit_mb {}", self.wired_limit_mb)
            } else {
                String::new()
            },
            self.physical as f64 / GB,
            if self.free_percent > 0 { format!(" ({} % available)", self.free_percent) } else { String::new() }
        )
    }
}

/// The result of [`check`]: the estimate and warnings (fits, but tight).
#[derive(Debug, Clone, PartialEq)]
pub struct Checked {
    pub estimate: Estimate,
    pub warnings: Vec<String>,
}

/// Checks `--max-context` and the estimate: an error when the GPU estimate exceeds the working set minus
/// [`GPU_MARGIN`] (it names the largest context that fits); warnings for the physical memory and memory pressure.
pub fn check(model_dir: &Path, capacity: usize, kv: KvCache, mtp: bool, lim: &Limits) -> Result<Checked, String> {
    if capacity == 0 || capacity > MAX_CONTEXT_LIMIT {
        return Err(format!(
            "--max-context must be between 1 and {MAX_CONTEXT_LIMIT} (Qwen4's maximum), got {capacity}"
        ));
    }
    let files = Files::read(model_dir);
    let e = estimate(&files, capacity, kv, mtp);
    let mut warnings = Vec::new();
    if lim.working_set > 0 {
        let budget = lim.working_set.saturating_sub(GPU_MARGIN);
        if e.gpu() > budget {
            let fit = max_fitting_context(&files, kv, mtp, budget);
            let mut hint = if fit >= 8192 {
                format!("use --max-context {fit} or less")
            } else {
                "the model does not fit".to_string()
            };
            if kv == KvCache::F16 {
                let fit8 = max_fitting_context(&files, KvCache::Int8, mtp, budget);
                if fit8 >= e.capacity {
                    hint.push_str(", or --kv-cache int8");
                } else if fit8 > fit {
                    hint.push_str(&format!(", or --kv-cache int8 with --max-context {fit8}"));
                }
            }
            return Err(format!(
                "{}: the GPU part exceeds {}'s GPU working set of {:.1} GB minus {:.1} GB for other apps ({} \
                 would fail with out-of-memory); {hint} (--skip-checks starts anyway)",
                e.describe(),
                crate::brand::THIS_MACHINE,
                lim.working_set as f64 / GB,
                GPU_MARGIN as f64 / GB,
                crate::brand::GPU_API
            ));
        }
    }
    if lim.physical > 0 && e.total() > lim.physical.saturating_sub(RAM_MARGIN) {
        warnings.push(format!(
            "the estimate ({:.1} GB) leaves less than {:.0} GB of {}'s {:.1} GB for {} and other apps; expect \
             swapping",
            e.total() as f64 / GB,
            RAM_MARGIN as f64 / GB,
            crate::brand::THIS_MACHINE,
            lim.physical as f64 / GB,
            crate::brand::OS_NAME
        ));
    }
    if lim.free_percent > 0 && lim.physical > 0 {
        let free = lim.physical / 100 * lim.free_percent as u64;
        if free < e.total() {
            warnings.push(format!(
                "memory pressure: about {:.1} GB available now, the engine needs {:.1} GB (other apps will be swapped \
                 out; close some for full speed)",
                free as f64 / GB,
                e.total() as f64 / GB
            ));
        }
    }
    Ok(Checked { estimate: e, warnings })
}

// calibrated on the Metal engine (no CUDA prefill buffers)
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    /// this Mac class: 32 GB M5, recommendedMaxWorkingSetSize 26,800,603,136
    const M5_32: Limits =
        Limits { working_set: 26_800_603_136, physical: 32 << 30, free_percent: 0, wired_limit_mb: 0 };

    /// a larger build of the model (all experts at 4 or 6 bits, n-gram tiers 0+1 resident), on which the formula was
    /// calibrated
    const LARGER: Files = Files {
        experts: 18_274_793_984,
        dense: 3_277_197_792,
        lm4: 161_141_248,
        mtp: 887_341_795,
        ngram_resident: 2_475_000_128,
    };

    #[test]
    fn calibration_and_table() {
        // the measured footprint at 131072, fp16 KV, MTP on: 29.16 GB
        let e = estimate(&LARGER, 131072, KvCache::F16, true);
        assert!((e.total() as f64 / GB - 29.16).abs() < 0.2, "{}", e.describe());
        let f = Files::PUBLISHED;
        for kv in [KvCache::Int8, KvCache::F16] {
            for cap in [131072usize, 262144, 524288, 1048576] {
                let e = estimate(&f, cap, kv, true);
                println!(
                    "{kv} {cap:>8}: GPU {:5.1} GB, total {:5.1} GB, full-context peak {:5.1} GB",
                    e.gpu() as f64 / GB,
                    e.total() as f64 / GB,
                    e.peak() as f64 / GB
                );
            }
            let budget = M5_32.working_set - GPU_MARGIN;
            println!(
                "{kv}: largest context on a 32 GB M5: {} (MTP), {} (no MTP)",
                max_fitting_context(&f, kv, true, budget),
                max_fitting_context(&f, kv, false, budget)
            );
        }
    }

    #[test]
    fn resize_on_a_32gb_m5() {
        let f = Files::PUBLISHED;
        let budget = M5_32.working_set - GPU_MARGIN;
        let kv = KvCache::Int8;
        // growing from the default: the new estimate plus one layer's K cache
        let peak = resize_peak(&f, 131072, 262144, kv, true);
        assert_eq!(peak, estimate(&f, 262144, kv, true).gpu() + 2 * 272 * 262144);
        let max = max_resize_context(&f, 131072, kv, true, budget);
        assert!(max > 131072 && max < 253952, "{max}");
        assert!(resize_peak(&f, 131072, max, kv, true) <= budget);
        assert!(resize_peak(&f, 131072, max + 8192, kv, true) > budget);
        // shrinking frees memory: never more than now
        assert_eq!(resize_peak(&f, 131072, 65536, kv, true), estimate(&f, 131072, kv, true).gpu());
        assert_eq!(max_resize_context(&f, 131072, kv, true, 21_000_000_000), 131072);
    }

    #[test]
    fn check_on_a_32gb_m5() {
        let dir = Path::new("/nonexistent"); // published sizes
                                             // the default (INT8 KV, MTP, 128K) starts
        let c = check(dir, 131072, KvCache::Int8, true, &M5_32).unwrap();
        assert!(c.warnings.is_empty(), "{:?}", c.warnings);
        assert!(check(dir, 131072, KvCache::F16, true, &M5_32).is_ok());
        // too large for fp16 KV: refused, with hints
        let err = check(dir, 262144, KvCache::F16, true, &M5_32).unwrap_err();
        assert!(err.contains("use --max-context") && err.contains("--kv-cache int8"), "{err}");
        let err = check(dir, 1 << 20, KvCache::Int8, true, &M5_32).unwrap_err();
        assert!(err.contains("use --max-context 253952 or less"), "{err}");
        // the larger build's limit (the fp16 KV at 128K that failed with out-of-memory is refused there)
        let budget = M5_32.working_set - GPU_MARGIN;
        assert_eq!(max_fitting_context(&LARGER, KvCache::Int8, true, budget), 155648);
        assert!(estimate(&LARGER, 131072, KvCache::F16, true).gpu() > budget);
        assert!(check(dir, 32768, KvCache::F16, true, &M5_32).is_ok());
        assert!(check(dir, (1 << 20) + 1, KvCache::Int8, true, &Limits::default()).is_err());
        assert!(check(dir, 1 << 20, KvCache::Int8, true, &Limits::default()).is_ok());
        // memory pressure warns
        let busy = Limits { free_percent: 50, ..M5_32 };
        assert!(!check(dir, 131072, KvCache::Int8, true, &busy).unwrap().warnings.is_empty());
    }
}
