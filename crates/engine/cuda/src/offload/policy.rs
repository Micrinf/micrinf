// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Load-time policy from the hardware and the model's file sizes: expert residency (Resident / Offload), the default
//! KV context, MTP, the prefill chunk rows (VRAM), and the pinned expert-store and n-gram budgets (RAM). Environment
//! variables and CLI options stay explicit overrides. docs/cuda.md describes the rules; the numbers they use are below.
use std::path::Path;

use crate::config::Config;
use crate::context::pages::{kv_bytes_per_token, KvCache};
use crate::device::hw::Gpu;
use crate::safetensors::SafeTensors;
use crate::weights::store;

const GB: f64 = 1e9;

/// Device memory the engine uses besides the weights, KV, prefill buffers and slots (activations, recurrent states,
/// cuBLAS workspace, graphs, router copies): Offload measured on the RTX 3080 (planned slot pool = actual 5.56 GB
/// with D4+); Resident measured with an 8-layer subset on the 3080 (~0.2 GB), rounded up for 40 layers.
pub const WORK_OFFLOAD: u64 = 630_000_000;
pub const WORK_RESIDENT: u64 = 600_000_000;
/// Kept free on a discrete GPU (MICRINF_OFFLOAD_RESERVE_MB is the slot pool's own reserve).
pub const VRAM_MARGIN: u64 = 700_000_000;
/// Offload prefill staging (MICRINF_OFFLOAD_STAGING_MB default).
pub const STAGING: u64 = 256 << 20;
/// Contexts the default and the "use --max-context N or less" hints pick from (largest first). The default never goes
/// above [`AUTO_MAX_CONTEXT`]; larger contexts are asked for explicitly.
pub const CONTEXTS: [usize; 8] = [1048576, 524288, 262144, 131072, 65536, 32768, 16384, 8192];
/// The context when nothing limits it (brand default).
pub const DEFAULT_CONTEXT: usize = 131072;
/// Largest context a default picks (Resident on a large discrete GPU, unified memory).
pub const AUTO_MAX_CONTEXT: usize = 262144;
/// Unified memory (Jetson Thor): the default context when the memory holds it (else the largest of [`CONTEXTS`] that
/// fits, at most this).
pub const INTEGRATED_CONTEXT: usize = 262144;
/// Largest context the engine takes (Qwen4's max_position_embeddings). Above [`AUTO_MAX_CONTEXT`] it is experimental:
/// decode reads every pooled indexer key per step (~0.64 KB per token of context), prefill grows quadratically in the
/// indexer scoring.
pub const MAX_CONTEXT: usize = 1 << 20;
/// Smallest slot pool per layer, in records of the store's mean size: the 8 experts of one token.
pub const MIN_POOL_RECORDS: u64 = 8;
/// Offload MTP default: on when the slot pool left after the MTP head holds at least this fraction of the store.
/// Measured on the RTX 3080 with D4+ (qa prompts, MTP 1 vs 0 at the same pool): -2 % ms/token at 11 % of the store,
/// -5 % at 16 %, -6 % at 22 %, -9 % at 25 %; the head's 1.03 GB costs as much at 25 % (10 GB card: 12.66 ms/token
/// with MTP and a 4.56 GB pool, 12.64-12.78 without it and 5.58 GB), so MTP pays from about 30 % (11-12 GB cards).
pub const MTP_POOL_FRACTION: f64 = 0.30;

/// Sizes the policy needs (bytes), from the model directory without loading it.
#[derive(Clone, Debug, Default)]
pub struct Sizes {
    pub layers: usize,
    pub store: u64,
    /// store as laid out in device memory (records 256-byte aligned)
    pub store_dev: u64,
    pub max_record: u64,
    pub records: u64,
    pub dense_dev: u64,
    pub embed: u64,
    pub lm4: u64,
    pub f16_copies: u64,
    /// MTP head in device memory without its KV (0: no head file)
    pub mtp_head: u64,
    pub ngram_resident: u64,
    pub ngram_full: u64,
}

impl Sizes {
    pub fn from_model(model_dir: &Path, store_dir: Option<&Path>, lm_full: bool) -> crate::util::Result<Sizes> {
        let cfg = Config::load(&model_dir.join("cpp-meta.txt"))?;
        let st = SafeTensors::open(&model_dir.join("dense-remote.safetensors"))?;
        let mut s = Sizes { layers: cfg.layers, ..Default::default() };
        let mut off = 0u64;
        let c8t = crate::weights::c8::Table::of(&st)?;
        for g in crate::weights::dense::dense_groups(&st, cfg.layers, lm_full) {
            off = off.div_ceil(256) * 256;
            off += crate::weights::dense::group_bytes(&st, &c8t, &g)? as u64;
        }
        s.dense_dev = off.div_ceil(256) * 256;
        if let Ok(t) = st.info("model.embed_tokens.weight") {
            s.embed += t.end - t.begin;
        }
        let vocab_a =
            if lm_full { cfg.vocab as u64 } else { st.info("vocab_map").map(|t| (t.end - t.begin) / 4).unwrap_or(0) };
        let h = cfg.hidden as u64;
        // stage 1 trellis-coded (tag s1): its words, or (not run directly: the Mac editions) the FP16 rows
        if let Ok(t) = st.info(if lm_full { "lm_head_full.s1_words" } else { "lm_head.s1_words" }) {
            s.lm4 = t.end - t.begin + vocab_a * 4 + h;
        }
        let sd = store_dir.map(|p| p.to_path_buf()).unwrap_or_else(|| model_dir.join("d4p-rows4"));
        if let Ok(index) = store::read_index(&sd.join("index.npy")) {
            for e in index.iter().filter(|e| (e.layer as usize) < cfg.layers) {
                s.store += e.size;
                s.store_dev += e.size.div_ceil(256) * 256;
                s.max_record = s.max_record.max(e.size);
                s.records += 1;
            }
        }
        if let Ok(m) = std::fs::metadata(model_dir.join("mtp").join("mtp-int8.safetensors")) {
            // (a quantized head keeps its routed experts in a one-layer store, mtp/experts/)
            let ex =
                std::fs::metadata(model_dir.join("mtp").join("experts").join("experts.bin")).map_or(0, |e| e.len());
            s.mtp_head = m.len() + ex + 150_000_000;
        }
        // the table the engine will read (ngram-c8b/)
        if let Ok(ng) = crate::weights::ngram::Store::locate(&cfg, model_dir) {
            s.ngram_resident = std::fs::metadata(ng.resident_path()).map(|m| m.len()).unwrap_or(0);
            s.ngram_full = ng.full_bytes();
        }
        Ok(s)
    }

    pub fn kv(&self, kv: KvCache, ctx: usize, mtp: bool) -> u64 {
        (kv_bytes_per_token(kv, mtp) * ctx) as u64
    }

    /// The smallest slot pool (all layers): MIN_POOL_RECORDS records of the store's mean size per layer.
    pub fn min_pool(&self) -> u64 {
        MIN_POOL_RECORDS * self.layers as u64 * (self.store_dev / self.records.max(1))
    }
}

/// What the caller asks for.
#[derive(Clone, Debug)]
pub struct Request {
    /// KV capacity (None: chosen here)
    pub capacity: Option<usize>,
    pub kv: KvCache,
    /// MTP drafts per cycle asked for (0: off)
    pub mtp: usize,
    /// MICRINF_RESIDENCY / EngineOpts::residency when forced
    pub residency: Option<bool>,
    /// MICRINF_OFFLOAD_MTP=1|0
    pub offload_mtp: Option<bool>,
    /// prefill chunk rows asked for (EngineOpts::prefill_rows)
    pub prefill_rows: usize,
}

/// The decisions.
#[derive(Clone, Debug)]
pub struct Plan {
    pub offload: bool,
    /// FP16 prefill weight copies (Resident)
    pub f16_copies: bool,
    pub mtp: bool,
    pub capacity: usize,
    /// expected slot pool with an empty context (Offload)
    pub pool: u64,
    /// prefill chunk rows and the largest chunk with VRAM borrowed from the slots (Offload)
    pub pf_rows: usize,
    pub pf_max_rows: usize,
    pub reason: String,
}

fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / GB)
}

/// Prefill buffer bytes for chunks of `rows` (`pf_bufs` sizes, 0 without chunks).
fn pf_bytes(rows: usize, cap: usize) -> u64 {
    if rows == 0 {
        return 0;
    }
    crate::run::prefill::prefill_buffer_bytes(rows, cap) as u64
}

/// The plan for a GPU with `free0` bytes of device memory free before the engine allocated anything (`gpu`: the
/// MICRINF_VRAM_GB emulation already applied to `free0`).
pub fn choose(gpu: &Gpu, free0: u64, s: &Sizes, r: &Request) -> Result<Plan, String> {
    let mtp_ok = r.mtp > 0 && s.mtp_head > 0;
    let resident_need = |ctx: usize, mtp: bool, copies: bool, rows: usize| -> u64 {
        s.store_dev
            + s.dense_dev
            + s.lm4
            + s.kv(r.kv, ctx, mtp)
            + if mtp { s.mtp_head } else { 0 }
            + if copies { s.f16_copies } else { 0 }
            + WORK_RESIDENT
            + pf_bytes(rows, ctx)
            + VRAM_MARGIN
    };
    if r.capacity.is_some_and(|c| c > MAX_CONTEXT) {
        return Err(format!(
            "context {} is above the model's maximum of {MAX_CONTEXT} tokens: use --max-context {MAX_CONTEXT} or less",
            r.capacity.unwrap_or(0)
        ));
    }
    // ------------------------------------------------------------------ unified memory (Jetson): always Resident
    if gpu.integrated {
        // everything (store, dense, FP16 prefill copies, KV, MTP head) in the unified memory free now
        let fits = |c: usize| resident_need(c, mtp_ok, true, r.prefill_rows) <= free0;
        let fit = CONTEXTS.iter().copied().find(|&c| fits(c));
        let cap = match r.capacity {
            Some(c) if fits(c) => c,
            Some(c) => {
                return Err(format!(
                    "{} of free unified memory cannot hold the model and the KV cache for {c} tokens ({} needed){}",
                    gb(free0),
                    gb(resident_need(c, mtp_ok, true, r.prefill_rows)),
                    match fit {
                        Some(x) => format!(": use --max-context {x} or less"),
                        None => String::new(),
                    }
                ))
            }
            None => CONTEXTS.iter().copied().filter(|&c| c <= INTEGRATED_CONTEXT).find(|&c| fits(c)).unwrap_or(8192),
        };
        let mut why = format!(
            "integrated GPU (unified memory): every expert in device memory; KV for {cap} tokens {}",
            gb(s.kv(r.kv, cap, mtp_ok))
        );
        if cap > AUTO_MAX_CONTEXT {
            why += &format!(" (above {}K: experimental, slower prefill and decode)", AUTO_MAX_CONTEXT / 1024);
        } else if r.capacity.is_none() && cap < INTEGRATED_CONTEXT {
            why += &format!(" (reduced: {} of free memory)", gb(free0));
        }
        return Ok(Plan {
            offload: false,
            f16_copies: true,
            mtp: mtp_ok,
            capacity: cap,
            pool: 0,
            pf_rows: r.prefill_rows,
            pf_max_rows: r.prefill_rows,
            reason: why,
        });
    }
    if r.residency == Some(false) {
        let cap = r.capacity.unwrap_or(DEFAULT_CONTEXT);
        let copies = resident_need(cap, mtp_ok, true, r.prefill_rows) <= free0;
        return Ok(Plan {
            offload: false,
            f16_copies: copies,
            mtp: mtp_ok,
            capacity: cap,
            pool: 0,
            pf_rows: r.prefill_rows,
            pf_max_rows: r.prefill_rows,
            reason: "MICRINF_RESIDENCY=resident".into(),
        });
    }
    // ------------------------------------------------------------------ discrete GPU: Resident when everything fits
    // (the context first: 256K only with everything else as asked; then MTP, then larger prefill chunks are dropped
    // before giving up Resident; FP16 prefill copies only when they fit too)
    if r.residency.is_none() {
        let rows_opts: Vec<usize> = [r.prefill_rows, 2048, 1024].into_iter().filter(|&x| x <= r.prefill_rows).collect();
        let mut found = None;
        if r.capacity.is_none() && resident_need(AUTO_MAX_CONTEXT, mtp_ok, false, r.prefill_rows) <= free0 {
            found = Some((AUTO_MAX_CONTEXT, mtp_ok, r.prefill_rows));
        }
        let cap = r.capacity.unwrap_or(DEFAULT_CONTEXT);
        'search: for mtp in [mtp_ok, false] {
            for &rows in &rows_opts {
                if found.is_some() {
                    break 'search;
                }
                if resident_need(cap, mtp, false, rows) <= free0 {
                    found = Some((cap, mtp, rows));
                }
            }
        }
        if let Some((cap, mtp, rows)) = found {
            let copies = resident_need(cap, mtp, true, rows) <= free0;
            let mut notes = Vec::new();
            if !copies {
                notes.push("without FP16 prefill weight copies".to_string());
            }
            if mtp_ok && !mtp {
                notes.push("MTP off (its head does not fit next to the store)".to_string());
            }
            if rows < r.prefill_rows {
                notes.push(format!("prefill chunks of {rows} rows"));
            }
            return Ok(Plan {
                offload: false,
                f16_copies: copies,
                mtp,
                capacity: cap,
                pool: 0,
                pf_rows: rows,
                pf_max_rows: rows,
                reason: format!(
                    "the store ({}) + dense ({}) + KV for {cap} tokens ({}) + buffers fit in {} of free VRAM: Resident{}",
                    gb(s.store_dev),
                    gb(s.dense_dev + s.lm4),
                    gb(s.kv(r.kv, cap, mtp)),
                    gb(free0),
                    if notes.is_empty() { String::new() } else { format!(" ({})", notes.join(", ")) }
                ),
            });
        }
    }
    // ------------------------------------------------------------------ Offload
    let base_fixed = s.dense_dev + s.lm4 + WORK_OFFLOAD + STAGING + VRAM_MARGIN;
    // the slot pool with an empty context, before the prefill buffers (they depend on the rows chosen from it)
    let pool_of = |cap: usize, rows: usize, mtp: bool| -> i64 {
        free0 as i64
            - (base_fixed + pf_bytes(rows, cap) + s.kv(r.kv, 4096, mtp) + if mtp { s.mtp_head } else { 0 }) as i64
    };
    let rows_for = |pool: i64| -> (usize, usize) {
        let base = r.prefill_rows.min(match pool {
            p if p >= 3_000_000_000 => 1024,
            p if p >= 1_500_000_000 => 512,
            _ => 256,
        });
        let max = match pool {
            p if p >= 4_000_000_000 => 4096,
            p if p >= 2_000_000_000 => 2048,
            _ => base,
        };
        (base, max.max(base))
    };
    let min_pool = s.min_pool() as i64;
    let full_ok = |cap: usize| {
        let (rows, _) = rows_for(pool_of(cap, 1024, false));
        let p = pool_of(cap, rows, false);
        p - s.kv(r.kv, cap, false) as i64 >= min_pool && p >= 0
    };
    let cap = match r.capacity {
        Some(c) => {
            if !full_ok(c) {
                let fit = CONTEXTS.iter().copied().find(|&x| full_ok(x));
                return Err(match fit {
                    Some(x) => format!(
                        "{} of free VRAM cannot hold the KV cache for {c} tokens and the smallest expert slot pool ({}): use --max-context {x} or less",
                        gb(free0),
                        gb(min_pool as u64)
                    ),
                    None => too_small(s, r, free0),
                });
            }
            c
        }
        None => {
            // the largest context whose full KV cache takes at most half of the slot pool
            let half = |c: usize| {
                let (rows, _) = rows_for(pool_of(c, 1024, false));
                s.kv(r.kv, c, false) as i64 * 2 <= pool_of(c, rows, false) && full_ok(c)
            };
            match CONTEXTS
                .iter()
                .copied()
                .filter(|&c| c <= AUTO_MAX_CONTEXT)
                .find(|&c| half(c))
                .or_else(|| CONTEXTS.iter().copied().rev().find(|&c| full_ok(c)))
            {
                Some(c) => c,
                None => return Err(too_small(s, r, free0)),
            }
        }
    };
    let (rows, max_rows) = rows_for(pool_of(cap, 1024, false));
    let pool_nomtp = pool_of(cap, rows, false);
    let pool_mtp = pool_of(cap, rows, true);
    let (mtp, mtp_why) = match (mtp_ok, r.offload_mtp) {
        (false, _) => {
            (false, if r.mtp == 0 { "MTP off (asked)".to_string() } else { "MTP off (no head file)".to_string() })
        }
        (true, Some(on)) => (on, format!("MTP {} (MICRINF_OFFLOAD_MTP)", if on { "on" } else { "off" })),
        (true, None) => {
            let left = pool_mtp;
            let need = (MTP_POOL_FRACTION * s.store as f64) as i64;
            (
                left >= need,
                format!(
                    "MTP {}: the slot pool after the head would be {} ({} needed: {:.0} % of the store)",
                    if left >= need { "on" } else { "off" },
                    gb(left.max(0) as u64),
                    gb(need as u64),
                    MTP_POOL_FRACTION * 100.0
                ),
            )
        }
    };
    let pool = if mtp { pool_mtp } else { pool_nomtp };
    let ctx_why = match r.capacity {
        Some(_) => format!("context {cap} (asked)"),
        None if cap < DEFAULT_CONTEXT => format!("context reduced to {cap}: a full KV cache for {DEFAULT_CONTEXT} tokens would take more than half of the slot pool"),
        None => format!("context {cap}: its full KV cache ({}) takes at most half of the slot pool", gb(s.kv(r.kv, cap, mtp))),
    };
    let why = match r.residency {
        Some(true) => "MICRINF_RESIDENCY=offload".to_string(),
        _ => format!(
            "the store ({}) does not fit in {} of free VRAM with the dense weights and KV: Offload",
            gb(s.store_dev),
            gb(free0)
        ),
    };
    Ok(Plan {
        offload: true,
        f16_copies: false,
        mtp,
        capacity: cap,
        pool: pool.max(0) as u64,
        pf_rows: rows,
        pf_max_rows: max_rows,
        reason: format!(
            "{why}; {ctx_why}; {mtp_why}; prefill chunks of {rows} rows (up to {max_rows} with borrowed slot VRAM)"
        ),
    })
}

fn too_small(s: &Sizes, r: &Request, free0: u64) -> String {
    let need = s.dense_dev
        + s.lm4
        + WORK_OFFLOAD
        + STAGING
        + VRAM_MARGIN
        + pf_bytes(256, 8192)
        + s.kv(r.kv, 8192, false)
        + s.min_pool();
    format!(
        "the GPU has {} of free VRAM; the Offload strategy needs at least {} (dense weights {} + lm_head {} + buffers {} + \
         KV for 8192 tokens {} + the smallest expert slot pool {}). Use a GPU with more memory, a smaller --max-context, or \
         a smaller store (D4++2)",
        gb(free0),
        gb(need),
        gb(s.dense_dev),
        gb(s.lm4),
        gb(WORK_OFFLOAD + STAGING + VRAM_MARGIN + pf_bytes(256, 8192)),
        gb(s.kv(r.kv, 8192, false)),
        gb(s.min_pool())
    )
}

/// The DFlash2 draft the engine will load beside the model (`EngineOpts::dflash`), for [`default_context`] and
/// [`preflight`] of a model that runs one (set once at start by the server; None: no draft).
static DRAFT: std::sync::Mutex<Option<std::path::PathBuf>> = std::sync::Mutex::new(None);

pub fn set_draft(dir: Option<std::path::PathBuf>) {
    *DRAFT.lock().unwrap_or_else(|e| e.into_inner()) = dir;
}

fn draft() -> Option<std::path::PathBuf> {
    DRAFT.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// The default KV context for a model on this machine (`micrinf serve` / `micrinf` without --max-context): the plan's
/// context, or the brand default when there is no GPU or the model cannot be sized.
pub fn default_context(model_dir: &Path, kv: KvCache, mtp: usize) -> (usize, String) {
    if crate::muse::is_muse(model_dir) {
        let default = micrinf_engine_common::model::muse::DEFAULT_CONTEXT;
        return crate::muse::engine::default_context(model_dir, draft().as_deref(), default);
    }
    let Ok(c) = crate::device::cuda::Cuda::new() else { return (DEFAULT_CONTEXT, "no CUDA device".into()) };
    let g = Gpu::from_cuda(&c);
    let Ok(s) = Sizes::from_model(model_dir, None, crate::weights::dense::lm_head_full_env()) else {
        return (DEFAULT_CONTEXT, "model sizes unknown".into());
    };
    let r = request_from_env(None, kv, mtp, None, prefill_rows_env());
    match choose(&g, g.free(g.vram_free), &s, &r) {
        Ok(p) => (p.capacity, p.reason),
        Err(e) => (DEFAULT_CONTEXT, e),
    }
}

/// The load plan for `capacity` (the server's start-up memory check): Ok(a log line: residency and why) when it can
/// load or there is no GPU / the model cannot be sized, Err(why not) when the VRAM is too small for the context or
/// for the smallest slot pool.
pub fn preflight(model_dir: &Path, capacity: usize, kv: KvCache, mtp: bool) -> Result<Option<String>, String> {
    if crate::muse::is_muse(model_dir) {
        return crate::muse::engine::preflight(model_dir, draft().as_deref(), capacity);
    }
    let Ok(c) = crate::device::cuda::Cuda::new() else { return Ok(None) };
    let g = Gpu::from_cuda(&c);
    let Ok(s) = Sizes::from_model(model_dir, None, crate::weights::dense::lm_head_full_env()) else { return Ok(None) };
    let r = request_from_env(Some(capacity), kv, mtp as usize, None, prefill_rows_env());
    let p = choose(&g, g.free(g.vram_free), &s, &r)?;
    Ok(Some(format!(
        "load plan: {} · context {capacity}: {}",
        if p.offload { "Offload" } else { "Resident" },
        p.reason
    )))
}

pub fn prefill_rows_env() -> usize {
    std::env::var("MICRINF_PREFILL_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096)
}

/// A request with the environment overrides (MICRINF_RESIDENCY, MICRINF_OFFLOAD_MTP) applied.
pub fn request_from_env(
    capacity: Option<usize>,
    kv: KvCache,
    mtp: usize,
    residency: Option<bool>,
    prefill_rows: usize,
) -> Request {
    Request {
        capacity,
        kv,
        mtp,
        residency: match std::env::var("MICRINF_RESIDENCY").as_deref() {
            Ok("offload") => Some(true),
            Ok("resident") => Some(false),
            _ => residency,
        },
        offload_mtp: match std::env::var("MICRINF_OFFLOAD_MTP").as_deref() {
            Ok("1") => Some(true),
            Ok("0") => Some(false),
            _ => None,
        },
        prefill_rows,
    }
}

// ------------------------------------------------------------------------------------------------------------ RAM

/// RAM the engine still allocates after the pinned store (bytes): a host copy of a full KV cache (the server's prefix
/// cache snapshot), prefix checkpoints, CPU-side buffers.
pub fn ram_after_store(kv_full: u64) -> u64 {
    kv_full + 512_000_000 + 500_000_000
}

/// Pinned store budget (bytes) from the effective available RAM now: min(store, available - reserve), where reserve =
/// OS headroom + what the engine allocates later; MICRINF_OFFLOAD_RAM_GB overrides. Returns (budget, reason).
pub fn pinned_budget(store: u64, avail: u64, kv_full: u64) -> (u64, String) {
    if let Some(g) = std::env::var("MICRINF_OFFLOAD_RAM_GB").ok().and_then(|v| v.parse::<f64>().ok()) {
        let b = ((g * GB) as u64).min(store);
        return (b, format!("MICRINF_OFFLOAD_RAM_GB {g}"));
    }
    let reserve = crate::device::hw::os_headroom() + ram_after_store(kv_full);
    let b = avail.saturating_sub(reserve).min(store);
    (
        b,
        format!(
            "min(store {}, available {} - reserve {} (OS {} + KV snapshot {} + checkpoints / buffers 1.0 GB))",
            gb(store),
            gb(avail),
            gb(reserve),
            gb(crate::device::hw::os_headroom()),
            gb(kv_full)
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{EXPERTS, LAYERS};

    fn d4p() -> Sizes {
        Sizes {
            layers: LAYERS,
            store: 18_274_793_984,
            store_dev: 18_280_000_000,
            max_record: 6_300_000,
            records: (LAYERS * EXPERTS) as u64,
            dense_dev: 2_260_000_000,
            embed: 1_017_000_000,
            lm4: 160_000_000,
            f16_copies: 3_000_000_000,
            mtp_head: 1_030_000_000,
            ngram_resident: 2_048_045_824,
            ngram_full: 20_000_000_000,
        }
    }
    fn gpu(gb: f64) -> Gpu {
        Gpu { name: "test".into(), vram_total: (gb * 1e9) as u64, ..Default::default() }
    }
    fn req(cap: Option<usize>) -> Request {
        Request { capacity: cap, kv: KvCache::Int8, mtp: 1, residency: None, offload_mtp: None, prefill_rows: 4096 }
    }

    #[test]
    fn strategies() {
        let s = d4p();
        // 24 GB card, D4+: 128K does not fit Resident; Offload with a pool of nearly the whole store and MTP
        let p = choose(&gpu(24.0), 23_500_000_000, &s, &req(None)).unwrap();
        assert!(p.offload && p.mtp && p.capacity >= 131072 && p.pool > 15_000_000_000, "{p:?}");
        // ... Resident at 64K
        let p = choose(&gpu(24.0), 23_500_000_000, &s, &req(Some(65536))).unwrap();
        assert!(!p.offload, "{p:?}");
        // 24 GB, D4++2 (16.5 GB): Resident at 128K (MTP dropped if it does not fit)
        let s2 = Sizes { store: 16_500_000_000, store_dev: 16_510_000_000, ..d4p() };
        let p = choose(&gpu(24.0), 23_500_000_000, &s2, &req(None)).unwrap();
        assert!(!p.offload && p.capacity == 131072, "{p:?}");
        // 32 GB: Resident, 256K, MTP
        let p = choose(&gpu(32.0), 31_500_000_000, &s, &req(None)).unwrap();
        assert!(!p.offload && p.capacity == 262144 && p.mtp, "{p:?}");
        // RTX 3080 (10 GB, ~10.1 GB free): Offload, 128K, MTP off
        let p = choose(&gpu(10.0), 10_100_000_000, &s, &req(None)).unwrap();
        assert!(p.offload && p.capacity == 131072 && !p.mtp, "{p:?}");
        // 12 GB: MTP on
        let p = choose(&gpu(12.0), 12_100_000_000, &s, &req(None)).unwrap();
        assert!(p.offload && p.mtp, "{p:?}");
        // 8 GB: 128K too since the raw indexer keys are a ring (64K before: KV 1.85 GB > half of the 3.3 GB pool)
        let p = choose(&gpu(8.0), 7_900_000_000, &s, &req(None)).unwrap();
        assert!(p.offload && p.capacity == 131072, "{p:?}");
        // 7 GB: smaller context
        let p = choose(&gpu(7.0), 6_900_000_000, &s, &req(None)).unwrap();
        assert!(p.offload && p.capacity < 131072, "{p:?}");
        // a 48 GB card: Resident, the default stays at 256K
        let p = choose(&gpu(48.0), 47_500_000_000, &s, &req(None)).unwrap();
        assert!(!p.offload && p.capacity == AUTO_MAX_CONTEXT, "{p:?}");
        // a 24 GB card under Offload: the default never goes above 256K (half-pool rule alone would allow 512K)
        let p = choose(&gpu(24.0), 23_500_000_000, &s, &req(None)).unwrap();
        assert!(p.capacity <= AUTO_MAX_CONTEXT, "{p:?}");
        // above the model's maximum: refused everywhere
        assert!(choose(&gpu(48.0), 47_500_000_000, &s, &req(Some(MAX_CONTEXT + 2048))).is_err());
        // 4 GB: error
        assert!(choose(&gpu(4.0), 3_900_000_000, &s, &req(None)).is_err());
        // explicit context too large for 6 GB
        assert!(choose(&gpu(6.0), 5_900_000_000, &s, &req(Some(262144))).is_err());
        // integrated: Resident always
        let mut g = gpu(128.0);
        g.integrated = true;
        assert!(!choose(&g, 100_000_000_000, &s, &req(Some(262144))).unwrap().offload);
    }

    /// Unified memory (Thor): 256K by default, up to 1M in RAM when asked for (experimental), refused when the free
    /// memory cannot hold it (with the largest that fits as the hint).
    #[test]
    fn integrated_contexts() {
        let s = d4p();
        let mut g = gpu(128.0);
        g.integrated = true;
        let p = choose(&g, 84_000_000_000, &s, &req(None)).unwrap();
        assert!(!p.offload && p.f16_copies && p.capacity == INTEGRATED_CONTEXT && p.mtp, "{p:?}");
        for c in [294912, 524288, MAX_CONTEXT] {
            let p = choose(&g, 84_000_000_000, &s, &req(Some(c))).unwrap();
            assert!(p.capacity == c && p.reason.contains("experimental"), "{p:?}");
        }
        // 1M with MTP and the ring: 13.2 GB of KV
        assert_eq!(s.kv(KvCache::Int8, MAX_CONTEXT, true), 13_220_446_208);
        assert!(choose(&g, 84_000_000_000, &s, &req(Some(MAX_CONTEXT + 2048))).is_err());
        // little free memory: a smaller default; an explicit context that does not fit names the largest that does
        let p = choose(&g, 29_000_000_000, &s, &req(None)).unwrap();
        assert!(p.capacity < INTEGRATED_CONTEXT && p.capacity >= 65536 && p.reason.contains("reduced"), "{p:?}");
        let e = choose(&g, 29_000_000_000, &s, &req(Some(MAX_CONTEXT))).unwrap_err();
        assert!(e.contains(&format!("--max-context {}", p.capacity)), "{e}");
    }

    #[test]
    fn pinned() {
        let (b, _) = pinned_budget(18_000_000_000, 26_000_000_000, 1_800_000_000);
        assert_eq!(b, 18_000_000_000);
        let (b, _) = pinned_budget(18_000_000_000, 14_000_000_000, 1_800_000_000);
        assert!(b < 10_000_000_000);
    }
}
