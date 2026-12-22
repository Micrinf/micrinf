//! Memory estimate of the Metal engine for a KV capacity, checked before the model loads.
//!
//! ```text
//! gpu(cap)   = gpu_fixed + per_token x cap          (every engine buffer is GPU memory, mlocked: micrinf_engine::mlock)
//! gpu_fixed  = experts.bin + dense-remote.safetensors (excluding the unused head and streamed Metal embeddings) +
//!              mtp-int8.safetensors and the MTP expert store mtp/experts/experts.bin, when the model has one, with MTP
//!              (+ the DFlash2 draft's INT8 weights)
//!              + fixed Metal trellis prefill buffers (when used) + the raw indexer key rings (micrinf_engine::kv::ik_ring_bytes, 4 sequences: 84 MB)
//! per_token  = K + V of the 10 attention layers + pooled indexer group keys (+ MTP layer K + V)
//!              (micrinf_engine::kv::kv_bytes_per_token) + the prefill chunk's long-context score matrix
//!              (PREFILL_ROWS x cap / 4 f32 = 2,048 bytes per token) + indexer score rows (decode 1, verify 4)
//! total(cap) = gpu(cap) + n-gram tiers resident on the CPU (0.4 GB; C8 store: the kept rows of ngram-c8b-tiers/ and
//!              the row index) + CPU_OVERHEAD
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
/// sequences whose raw indexer key rings are counted (the largest --max-concurrency on the Mac; the CUDA engine's
/// default on Thor)
const RING_SEQS: usize = 4;
/// the raw indexer key rings of `RING_SEQS` sequences (both engines keep one ring per sequence)
fn ring_bytes() -> u64 {
    micrinf_engine::kv::ik_ring_bytes(RING_SEQS) as u64
}

/// Weight files read at load (bytes); the published model's sizes when a file is missing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Files {
    pub experts: u64,
    pub mtp_experts: u64,
    pub dense: u64,
    pub mtp: u64,
    pub ngram_resident: u64,
    /// the DFlash2 draft's weights on the GPU (`--speculate dflash2`; [`configure`])
    pub draft: u64,
    /// the cache bytes of a token when the family says them (`micrinf_models::Profile::token_bytes`); None: from the
    /// engine's cache kind
    pub token: Option<micrinf_models::family::CacheBytes>,
    /// the largest context of the model's family
    pub most: usize,
}

/// What this server loads beyond what the model folder says (set once at start by `serve`, [`configure`]).
static FULL_HEAD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static DRAFT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The language mode's lm head (`global`: the full-vocabulary one) and the DFlash2 draft directory, for every
/// [`Files::read`] of this process.
pub fn configure(mode: micrinf_models::LangMode, draft: Option<&Path>) {
    use std::sync::atomic::Ordering;
    FULL_HEAD.store(mode == micrinf_models::LangMode::Global, Ordering::Relaxed);
    DRAFT.store(draft.map_or(0, draft_bytes), Ordering::Relaxed);
}

/// GPU bytes of a DFlash2 draft (`dir`: config.json + one .safetensors file in BF16 / F16 / F32): its matrices are
/// quantized to INT8 at load, about half of a 16-bit file (an F32 file is counted the same: an over-estimate).
pub use micrinf_models::draft_bytes;

impl Files {
    #[cfg(target_os = "macos")]
    pub const PUBLISHED: Files = Files {
        experts: 16_549_984_768,
        mtp_experts: 406_845_952,
        dense: 3_630_542_568,
        // mtp-int8.safetensors 52,861,984 + mtp/experts/experts.bin 406,845,952
        mtp: 459_707_936,
        ngram_resident: 412_500_128,
        draft: 0,
        token: None,
        most: MAX_CONTEXT_LIMIT,
    };
    #[cfg(not(target_os = "macos"))]
    pub const PUBLISHED: Files = Files {
        experts: 16_545_430_016,
        mtp_experts: 0,
        dense: 3_438_339_040,
        mtp: 887_341_795,
        ngram_resident: 412_500_128,
        draft: 0,
        token: None,
        most: MAX_CONTEXT_LIMIT,
    };

    pub fn read(model_dir: &Path) -> Files {
        use std::sync::atomic::Ordering;
        if let Some(f) = Files::of_family(model_dir) {
            return f;
        }
        let mode = match FULL_HEAD.load(Ordering::Relaxed) {
            true => micrinf_models::LangMode::Global,
            false => micrinf_models::LangMode::Korean,
        };
        Files { draft: DRAFT.load(Ordering::Relaxed), ..Files::read_mode(model_dir, mode) }
    }

    /// A family whose memory is its weights and a cost per token (`Profile::dense_bytes`, `token_bytes`); None for one
    /// whose files are counted one by one.
    fn of_family(model_dir: &Path) -> Option<Files> {
        let profile = micrinf_models::family_of(model_dir).profile();
        let dense = (profile.dense_bytes)(model_dir)?;
        Some(Files {
            experts: 0,
            mtp_experts: 0,
            dense,
            mtp: 0,
            ngram_resident: 0,
            draft: 0,
            token: profile.token_bytes,
            most: profile.max_context,
        })
    }

    /// The weight files of the model in `model_dir` as the engine loads them in language mode `mode` (only that
    /// mode's lm head), without a draft.
    pub fn read_mode(model_dir: &Path, mode: micrinf_models::LangMode) -> Files {
        let size = |p: &str, dflt: u64| std::fs::metadata(model_dir.join(p)).map(|m| m.len()).unwrap_or(dflt);
        let d = Files::PUBLISHED;
        let heads = micrinf_models::dense_heads(model_dir, mode);
        Files {
            experts: size("d4p-rows4/experts.bin", d.experts),
            mtp_experts: size("mtp/experts/experts.bin", 0),
            dense: size("dense-remote.safetensors", d.dense).saturating_sub(heads.map_or(0, |h| h.unloaded))
                + if cfg!(target_os = "macos") && heads.is_some_and(|h| h.trellis) {
                    micrinf_models::TRELLIS_PREFILL_BYTES
                } else {
                    0
                },
            // (an MTP expert store mtp/experts/ replaces the file's INT8 experts: both counted)
            mtp: size("mtp/mtp-int8.safetensors", d.mtp) + size("mtp/experts/experts.bin", 0),
            // (the C8 table's resident tier; without a readable ngram-c8b/format.json, the published size)
            ngram_resident: micrinf_models::c8_ngram_resident(model_dir).unwrap_or(412_500_128),
            draft: 0,
            token: None,
            most: MAX_CONTEXT_LIMIT,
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
    /// Routed expert stores included in gpu_fixed, regardless of pinning policy.
    pub routed_experts: u64,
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
                #[cfg(target_os = "macos")]
                micrinf_engine::mlock::Mode::All | micrinf_engine::mlock::Mode::NonExperts => {
                    let pageable = 100 - micrinf_engine::mlock::expert_share() as u64;
                    self.locked().saturating_sub(self.routed_experts * pageable / 100)
                }
                #[cfg(not(target_os = "macos"))]
                micrinf_engine::mlock::Mode::All => self.locked(),
                micrinf_engine::mlock::Mode::Cpu => self.cpu_fixed.saturating_sub(CPU_OVERHEAD),
                micrinf_engine::mlock::Mode::Off => 0,
            } as f64
                / GB,
            match micrinf_engine::mlock::mode() {
                #[cfg(target_os = "macos")]
                micrinf_engine::mlock::Mode::All | micrinf_engine::mlock::Mode::NonExperts =>
                    format!(", {} % of the routed experts", micrinf_engine::mlock::expert_share()),
                #[cfg(not(target_os = "macos"))]
                micrinf_engine::mlock::Mode::All => String::new(),
                micrinf_engine::mlock::Mode::Cpu => ", CPU side only".to_string(),
                micrinf_engine::mlock::Mode::Off => " off".to_string(),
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
    let token = files.token.map(|t| t.for_precision(kv == KvCache::F16));
    Estimate {
        capacity,
        kv,
        mtp,
        routed_experts: files.experts + if mtp { files.mtp_experts } else { 0 },
        gpu_fixed: files.experts
            + files.dense
            + CUDA_PREFILL
            + if mtp { files.mtp } else { 0 }
            + files.draft
            + if files.token.is_some() { 0 } else { ring_bytes() },
        cpu_fixed: files.ngram_resident + CPU_OVERHEAD,
        per_token: token.unwrap_or_else(|| per_token(kv, mtp)),
        snapshot: token.unwrap_or(kv_bytes_per_token(kv, mtp) as u64) * capacity as u64,
    }
}

/// Largest capacity (a multiple of 8192, at most [`MAX_CONTEXT_LIMIT`]) whose GPU estimate fits in `budget` bytes.
pub fn max_fitting_context(files: &Files, kv: KvCache, mtp: bool, budget: u64) -> usize {
    let e = estimate(files, 0, kv, mtp);
    if budget <= e.gpu_fixed {
        return 0;
    }
    let n = ((budget - e.gpu_fixed) / e.per_token) as usize;
    (n / 8192 * 8192).min(files.most)
}

/// The smallest context the server starts with by itself (the app offers no smaller one either).
#[cfg(target_os = "macos")]
const MIN_DEFAULT: usize = 32768;

/// The default context on this machine: the model family's default (`default`), or the largest size that fits when the
/// model leaves less room. Below [`MIN_DEFAULT`] it stays the default, and [`check`] refuses the model.
#[cfg(target_os = "macos")]
pub fn fitted_default(files: &Files, kv: KvCache, mtp: bool, lim: &Limits, default: usize) -> usize {
    if lim.working_set == 0 {
        return default;
    }
    match max_fitting_context(files, kv, mtp, lim.working_set.saturating_sub(GPU_MARGIN)) {
        fit if (MIN_DEFAULT..default).contains(&fit) => fit,
        _ => default,
    }
}

/// Peak GPU memory while the KV capacity changes from `from` to `to` tokens at run time (live context resizing,
/// micrinf-engine engine/resize.rs). Dense caches reuse the sliding rings and replace all global layers together,
/// even on shrink. For Qwen4 the caches are replaced one buffer at a time, each old one freed right after
/// its copy: growing peaks at the new estimate plus one K (or V) cache buffer of one layer (2 rows per token; measured
/// on a 32 GB M5, 131072 -> 245760 tokens: footprint 23.93 -> 25.90 GB, peak 26.03 GB). Shrinking only frees memory
/// (measured 245760 -> 131072: peak 0.27 GB above the start, then 2 GB less), so it counts as the current estimate.
pub fn resize_peak(files: &Files, from: usize, to: usize, kv: KvCache, mtp: bool) -> u64 {
    let (a, b) = (estimate(files, from, kv, mtp), estimate(files, to, kv, mtp));
    if files.token.is_some() && a.capacity != b.capacity {
        a.gpu() + b.context()
    } else if b.capacity <= a.capacity {
        a.gpu()
    } else {
        b.gpu() + 2 * kv.row_bytes() as u64 * b.capacity as u64
    }
}

/// Largest capacity (a multiple of 8192, at most [`MAX_CONTEXT_LIMIT`]) a running engine at `from` tokens can grow to
/// within `budget` ([`resize_peak`]); at least `from` (rounded): the current capacity needs no allocation.
pub fn max_resize_context(files: &Files, from: usize, kv: KvCache, mtp: bool, budget: u64) -> usize {
    let e = estimate(files, from, kv, mtp);
    if files.token.is_some() {
        return max_fitting_context(files, kv, mtp, budget.saturating_sub(e.context())).max(e.capacity);
    }
    let per = e.per_token + 2 * kv.row_bytes() as u64;
    let grow = ((budget.saturating_sub(e.gpu_fixed) / per) as usize / 8192 * 8192).min(files.most);
    grow.max(e.capacity)
}

/// GPU bytes per token of a beyond-RAM context (SSD KV tier, micrinf_engine engine/longseq.rs) on top of the RAM
/// pool, while its prefill runs: the pooled group keys of the whole context (640), the prefill window holding one
/// layer's K and V (4 rows), the prefill's long-context score matrix (`pf_rows` x 1 f32 per 4 tokens) and the decode
/// scores (10 layers + 1, 1 f32 per 4 tokens). During decoding only the group keys and scores remain.
pub fn long_per_token(kv: KvCache, lcap: usize) -> u64 {
    let pf_rows: u64 = if lcap > 524_288 { 1024 } else { 2048 };
    640 + 4 * kv.row_bytes() as u64 + pf_rows + 11
}

/// GPU bytes per token of a beyond-RAM context while decoding: its group keys and the decode scores.
pub const LONG_DECODE_PER_TOKEN: u64 = 640 + 11;

/// The RAM KV pool of a server with the SSD tier for contexts up to `lcap` tokens: the largest pool (a multiple of
/// 8192) such that the decode (pool + the context's group keys) fits `budget`, and so does a long prefill (the pool's
/// K / V and score matrix are freed while it runs; the window, the lcap-sized score matrix and the group keys take
/// their place); `lcap` itself when that fits (no tier needed). None: not even a minimal pool fits.
pub fn long_pool(files: &Files, lcap: usize, kv: KvCache, mtp: bool, budget: u64) -> Option<usize> {
    let lcap = lcap.div_ceil(CAP_STEP) * CAP_STEP;
    let full = max_fitting_context(files, kv, mtp, budget);
    if full >= lcap {
        return Some(lcap);
    }
    let e = estimate(files, 0, kv, mtp);
    let kept = e.per_token - kv_bytes_per_token(kv, mtp) as u64 - PREFILL_ROWS;
    let decode = budget.checked_sub(e.gpu_fixed + LONG_DECODE_PER_TOKEN * lcap as u64)? / e.per_token;
    let prefill = budget.checked_sub(e.gpu_fixed + long_per_token(kv, lcap) * lcap as u64)? / kept.max(1);
    let n = (decode.min(prefill) as usize / 8192 * 8192).min(lcap);
    (n >= 32768).then_some(n)
}

/// Peak GPU bytes of a server with the SSD tier: the larger of the decode and the long prefill (see [`long_pool`]).
pub fn long_peak(files: &Files, pool: usize, lcap: usize, kv: KvCache, mtp: bool) -> u64 {
    let e = estimate(files, pool, kv, mtp);
    let kept = e.per_token - kv_bytes_per_token(kv, mtp) as u64 - PREFILL_ROWS;
    let decode = e.gpu() + LONG_DECODE_PER_TOKEN * lcap as u64;
    let prefill = e.gpu_fixed + kept * pool as u64 + long_per_token(kv, lcap) * lcap as u64;
    decode.max(prefill)
}

/// Smallest KV pool when several requests run at once ([`pool_tokens`]).
pub const SHARED_POOL: usize = 131072;

/// KV pool of a server whose requests may each use up to `context` tokens, `concurrency` of them at once. One at a
/// time: the context itself. Several: at least [`SHARED_POOL`] tokens when that fits (`fits`), so a few agent-sized
/// conversations (Claude Code's ~21K-token prompts) stay side by side instead of being swapped out or read again;
/// the per-request limit stays `context`. A multiple of [`CAP_STEP`].
pub fn pool_tokens(context: usize, concurrency: usize, fits: impl Fn(usize) -> bool) -> usize {
    let c = context.div_ceil(CAP_STEP) * CAP_STEP;
    if concurrency <= 1 || c >= SHARED_POOL || !fits(SHARED_POOL) {
        c
    } else {
        SHARED_POOL
    }
}

/// [`pool_tokens`] with the start-up check's budget (GPU working set minus [`GPU_MARGIN`]; unknown: fits).
pub fn pool_for(files: &Files, context: usize, concurrency: usize, kv: KvCache, mtp: bool, lim: &Limits) -> usize {
    let budget = (lim.working_set > 0).then(|| lim.working_set.saturating_sub(GPU_MARGIN));
    pool_tokens(context, concurrency, |n| budget.is_none_or(|b| estimate(files, n, kv, mtp).gpu() <= b))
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
    let most = micrinf_models::family_of(model_dir).profile().max_context;
    if capacity == 0 || capacity > most {
        return Err(format!("--max-context must be between 1 and {most} (this model's maximum), got {capacity}"));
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
                "the model does not fit: choose a smaller one".to_string()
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
                crate::run::brand::THIS_MACHINE,
                lim.working_set as f64 / GB,
                GPU_MARGIN as f64 / GB,
                crate::run::brand::GPU_API
            ));
        }
    }
    if lim.physical > 0 && e.total() > lim.physical.saturating_sub(RAM_MARGIN) {
        warnings.push(format!(
            "the estimate ({:.1} GB) leaves less than {:.0} GB of {}'s {:.1} GB for {} and other apps; expect \
             swapping",
            e.total() as f64 / GB,
            RAM_MARGIN as f64 / GB,
            crate::run::brand::THIS_MACHINE,
            lim.physical as f64 / GB,
            crate::run::brand::OS_NAME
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
    /// The requests a Muse Glimmer server runs at once (the profile) are the sequences its engine has.
    #[cfg(target_os = "macos")]
    #[test]
    fn muse_requests_at_once_are_the_engine_sequences() {
        assert_eq!(micrinf_models::family::MUSE_SEQUENCES, micrinf_engine::muse::seqs::MAX_SEQS);
    }

    use super::*;

    /// this Mac class: 32 GB M5, recommendedMaxWorkingSetSize 26,800,603,136
    const M5_32: Limits =
        Limits { working_set: 26_800_603_136, physical: 32 << 30, free_percent: 0, wired_limit_mb: 0 };

    /// a larger build of the model (all experts at 4 or 6 bits, n-gram tiers 0+1 resident), on which the formula was
    /// calibrated
    const LARGER: Files = Files {
        experts: 18_274_793_984,
        mtp_experts: 0,
        dense: 3_438_339_040,
        mtp: 887_341_795,
        ngram_resident: 2_475_000_128,
        draft: 0,
        token: None,
        most: MAX_CONTEXT_LIMIT,
    };

    /// A family with a cost per token (Muse Glimmer) is its weights plus the token bytes, up to its own largest context.
    #[test]
    fn a_family_with_a_token_cost_is_counted_by_its_profile() {
        let d = std::env::temp_dir().join(format!("micrinf-memory-muse-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), r#"{"model_type": "muse_glimmer"}"#).unwrap();
        std::fs::write(d.join("a.safetensors"), vec![0u8; 1000]).unwrap();
        let f = Files::read(&d);
        let p = micrinf_models::Family::MuseGlimmer.profile();
        assert_eq!((f.token, f.most), (p.token_bytes, p.max_context));
        let e = estimate(&f, 262_144, KvCache::Int8, false);
        assert_eq!(e.per_token, micrinf_models::family::MUSE_TOKEN_BYTES);
        let fixed = micrinf_models::family::MUSE_PASSES_BYTES + micrinf_models::family::MUSE_ANE_HALVES;
        assert_eq!(e.gpu(), 1000 + fixed + micrinf_models::family::MUSE_TOKEN_BYTES * 262_144);
        let full = estimate(&f, 262_144, KvCache::F16, false);
        assert_eq!(full.per_token, 13_312);
        assert_eq!(full.snapshot, 13_312 * 262_144);
        assert_eq!(full.gpu(), e.gpu_fixed + full.snapshot);
        let full_both = full.gpu() + full.snapshot / 2;
        assert_eq!(resize_peak(&f, 131_072, 262_144, KvCache::F16, false), full_both);
        assert_eq!(resize_peak(&f, 262_144, 131_072, KvCache::F16, false), full_both);
        assert_eq!(resize_peak(&f, 262_144, 262_144, KvCache::F16, false), full.gpu());
        assert_eq!(max_resize_context(&f, 131_072, KvCache::F16, false, full_both), 262_144);
        assert!(max_fitting_context(&f, KvCache::F16, false, e.gpu()) < 262_144);
        let peak = |from, to| resize_peak(&f, from, to, KvCache::Int8, false);
        let both = e.gpu() + e.context() / 2;
        assert_eq!(peak(262_144, 131_072), both);
        assert_eq!(peak(131_072, 262_144), both);
        assert_eq!(peak(262_144, 262_144), e.gpu());
        assert_eq!(max_resize_context(&f, 131_072, KvCache::Int8, false, both), 262_144);
        // never more than its own largest context, however much memory there is
        assert_eq!(max_fitting_context(&f, KvCache::Int8, false, 1 << 40), p.max_context);
        let lim = Limits { working_set: 26_800_603_136, physical: 32 << 30, free_percent: 0, wired_limit_mb: 0 };
        assert!(check(&d, 262_144, KvCache::Int8, false, &lim).is_ok());
        let over = check(&d, (1 << 20) + 1, KvCache::Int8, false, &lim).unwrap_err();
        assert!(over.contains("1048576"), "{over}");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn files_of_the_language_mode() {
        use micrinf_models::LangMode;
        let d = std::env::temp_dir().join(format!("micrinf-memory-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        // both heads, trellis: lm_head.* 300 bytes, lm_head_full.* 500
        let t = |a: u64, b: u64| serde_json::json!({"dtype": "U8", "shape": [b - a], "data_offsets": [a, b]});
        let h = serde_json::to_vec(&serde_json::json!({"model.norm.weight": t(0, 100),
            "lm_head.c8_words": t(100, 300), "lm_head.s1_words": t(300, 400),
            "lm_head_full.c8_words": t(400, 800), "lm_head_full.s1_words": t(800, 900)}))
        .unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(&h);
        f.extend(vec![0u8; 900]);
        std::fs::write(d.join("dense-remote.safetensors"), &f).unwrap();
        let n = f.len() as u64 + if cfg!(target_os = "macos") { micrinf_models::TRELLIS_PREFILL_BYTES } else { 0 };
        let (k, g) = (Files::read_mode(&d, LangMode::Korean), Files::read_mode(&d, LangMode::Global));
        assert_eq!(k.dense, n - 500);
        assert_eq!(g.dense, n - 300);
        assert_eq!(k.ngram_resident, Files::PUBLISHED.ngram_resident, "no n-gram store: the published tiers");
        let _ = std::fs::remove_dir_all(&d);
    }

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
    fn shared_pool() {
        let f = Files::PUBLISHED;
        let kv = KvCache::Int8;
        // one request at a time: the context; several: at least 128K when it fits, never below the context
        assert_eq!(pool_for(&f, 65536, 1, kv, true, &M5_32), 65536);
        assert_eq!(pool_for(&f, 65536, 4, kv, true, &M5_32), 131072);
        assert_eq!(pool_for(&f, 65537, 2, kv, true, &M5_32), 131072);
        assert_eq!(pool_for(&f, 262144, 4, kv, true, &M5_32), 262144);
        assert_eq!(pool_for(&f, 100_000, 4, kv, true, &M5_32), 131072);
        assert_eq!(pool_tokens(65536, 4, |_| false), 65536);
        assert_eq!(pool_for(&f, 65536, 4, kv, true, &Limits::default()), 131072);
        // the default with 4 at once stays below 24 GB (128K: about 0.8 GB more than 64K)
        let e = estimate(&f, pool_for(&f, 65536, 4, kv, true, &M5_32), kv, true);
        assert!(e.total() < 24_000_000_000, "{}", e.describe());
    }

    #[test]
    fn ssd_tier_pool_on_a_32gb_m5() {
        let f = Files::PUBLISHED;
        let kv = KvCache::Int8;
        let budget = M5_32.working_set - GPU_MARGIN;
        // fits in memory: the context itself (no tier)
        assert_eq!(long_pool(&f, 262144, kv, true, budget), Some(262144));
        // 512K / 1M: a RAM pool beside the tier's buffers, the whole within the budget
        for lcap in [524288usize, 1 << 20] {
            let p = long_pool(&f, lcap, kv, true, budget).unwrap();
            assert!((32768..lcap).contains(&p), "{lcap}: {p}");
            let gpu = long_peak(&f, p, lcap, kv, true);
            eprintln!(
                "{lcap}: pool {p} ({:.0} %), peak GPU {:.2} GB",
                100.0 * p as f64 / lcap as f64,
                gpu as f64 / 1e9
            );
            assert!(gpu <= budget, "{lcap}: {gpu}");
        }
        // no room at all
        assert_eq!(long_pool(&f, 1 << 20, kv, true, 21_000_000_000), None);
    }

    /// the 0.2.x 3.8-bit model's files (the limits below were measured with them)
    const V02: Files = Files {
        experts: 16_545_430_016,
        mtp_experts: 0,
        dense: 3_438_339_040,
        mtp: 887_341_795,
        ngram_resident: 412_500_128,
        draft: 0,
        token: None,
        most: MAX_CONTEXT_LIMIT,
    };

    #[test]
    fn resize_on_a_32gb_m5() {
        let f = V02;
        let budget = M5_32.working_set - GPU_MARGIN;
        let kv = KvCache::Int8;
        // growing from the default: the new estimate plus one layer's K cache
        let peak = resize_peak(&f, 131072, 262144, kv, true);
        assert_eq!(peak, estimate(&f, 262144, kv, true).gpu() + 2 * 272 * 262144);
        let max = max_resize_context(&f, 131072, kv, true, budget);
        assert!(max > 131072 && max < 294912, "{max}"); // 278528 (raw indexer keys in rings)
        assert!(resize_peak(&f, 131072, max, kv, true) <= budget);
        assert!(resize_peak(&f, 131072, max + 8192, kv, true) > budget);
        // shrinking frees memory: never more than now
        assert_eq!(resize_peak(&f, 131072, 65536, kv, true), estimate(&f, 131072, kv, true).gpu());
        assert_eq!(max_resize_context(&f, 131072, kv, true, 21_000_000_000), 131072);
    }

    /// Smaller Macs: what decides is whether the model fits, not the size of the memory.
    #[test]
    fn smaller_macs() {
        let mac = |gib: u64, working_set| Limits { working_set, physical: gib << 30, ..Limits::default() };
        let (m24, m16, m8) = (mac(24, 19_069_670_000), mac(16, 12_713_120_000), mac(8, 5_726_620_000));
        // the 1.9-bit model in korean mode with its DFlash2 draft
        let small = Files {
            experts: 7_803_943_424,
            mtp_experts: 0,
            dense: 2_180_000_000,
            mtp: 0,
            ngram_resident: 412_500_128,
            draft: 395_000_000,
            token: None,
            most: MAX_CONTEXT_LIMIT,
        };
        let kv = KvCache::Int8;
        let default = crate::run::brand::DEFAULT_MAX_CONTEXT;
        assert_eq!(fitted_default(&small, kv, false, &M5_32, default), default);
        assert_eq!(fitted_default(&small, kv, false, &m24, default), default);
        // 16 GB: a smaller default, which the check accepts
        let c = fitted_default(&small, kv, false, &m16, default);
        assert!((MIN_DEFAULT..default).contains(&c), "{c}");
        assert!(estimate(&small, c, kv, false).gpu() <= m16.working_set - GPU_MARGIN);
        // 8 GB: no context fits
        assert_eq!(max_fitting_context(&small, kv, false, m8.working_set - GPU_MARGIN), 0);
        assert_eq!(fitted_default(&small, kv, false, &m8, default), default);
        // the 3.8-bit model on 24 GB: refused, with what to do
        let e = check(Path::new("/nonexistent"), default, kv, true, &m24).unwrap_err();
        assert!(e.contains("choose a smaller one"), "{e}");
    }

    /// Muse Glimmer's default context (256K) shrinks to what fits when nothing is chosen, as Qwen4's does.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_default_context_of_a_family_with_a_token_cost_shrinks_to_what_fits() {
        let muse = Files {
            experts: 0,
            mtp_experts: 0,
            dense: 11_100_000_000,
            mtp: 0,
            ngram_resident: 0,
            draft: 0,
            token: micrinf_models::Family::MuseGlimmer.profile().token_bytes,
            most: 262_144,
        };
        let kv = KvCache::Int8;
        let e = estimate(&muse, 0, kv, false);
        let lim = |tokens: u64| Limits {
            working_set: e.gpu_fixed + GPU_MARGIN + tokens * e.per_token,
            physical: 32 << 30,
            ..Limits::default()
        };
        // room for the whole default: it stays
        assert_eq!(fitted_default(&muse, kv, false, &lim(300_000), 262_144), 262_144);
        // room for about 100K tokens: the largest size that fits, from the family's default
        let c = fitted_default(&muse, kv, false, &lim(100_000), 262_144);
        assert!((MIN_DEFAULT..262_144).contains(&c) && c.is_multiple_of(8192), "{c}");
        assert!(estimate(&muse, c, kv, false).gpu() <= lim(100_000).working_set - GPU_MARGIN);
        // a size that was chosen is taken as it is (the memory check then refuses or accepts it)
        assert_eq!(crate::run::model::resolve_context(262_144, None, kv, 0), 262_144);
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
        // the 0.2.x model: 294912 (253952 before the raw indexer keys became per-sequence rings)
        let budget = M5_32.working_set - GPU_MARGIN;
        assert_eq!(max_fitting_context(&V02, KvCache::Int8, true, budget), 294912);
        let max = max_fitting_context(&Files::read(dir), KvCache::Int8, true, budget);
        assert!(err.contains(&format!("use --max-context {max} or less")), "{err}");
        // the larger build's limit (the fp16 KV at 128K that failed with out-of-memory is refused there)
        assert_eq!(max_fitting_context(&LARGER, KvCache::Int8, true, budget), 172032); // 155648 with capacity-sized raw indexer keys
        assert!(estimate(&LARGER, 131072, KvCache::F16, true).gpu() > budget);
        assert!(check(dir, 32768, KvCache::F16, true, &M5_32).is_ok());
        assert!(check(dir, (1 << 20) + 1, KvCache::Int8, true, &Limits::default()).is_err());
        assert!(check(dir, 1 << 20, KvCache::Int8, true, &Limits::default()).is_ok());
        // memory pressure warns
        let busy = Limits { free_percent: 50, ..M5_32 };
        assert!(!check(dir, 131072, KvCache::Int8, true, &busy).unwrap().warnings.is_empty());
    }
}
