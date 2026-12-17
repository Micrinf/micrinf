//! The memory estimate shown next to the context size.
use std::path::Path;

use serde_json::{json, Value};

use super::*;

/// Context sizes offered in Settings (64K, 128K, 256K, 512K, 1M), besides the largest for this Mac and a custom size.
pub const CONTEXT_CHOICES: &[usize] = &[65536, 131072, 262144, 524288, 1 << 20];
/// "Max for this Mac" in Settings is the largest size that fits, rounded down to a multiple of this.
const MAC_MAX_STEP: u64 = 16384;
/// GPU working set the server keeps free for other apps (micrinf-server `memory::GPU_MARGIN`).
const GPU_MARGIN: u64 = 1_500_000_000;
/// Physical memory the server keeps free for macOS and other apps (micrinf-server `memory::RAM_MARGIN`; it warns).
const RAM_MARGIN: u64 = 6_000_000_000;
/// A size that fits with less GPU memory than this to spare is "tight".
const TIGHT_GPU: u64 = 1_000_000_000;
/// Memory sizes Macs are sold with (GB), for "needs N GB or more".
const MAC_MEMORY_GB: &[u64] = &[16, 24, 32, 36, 48, 64, 96, 128, 192, 256, 512];

/// A context size typed by the user: a number of tokens with an optional K (1024) or M (1048576) suffix, e.g.
/// "300K", "1M", "1.5M", "200000" (not range-checked).
pub fn parse_context(text: &str) -> Option<usize> {
    let t = text.trim().replace([',', '_', ' '], "");
    let (num, unit) = match t.chars().last()?.to_ascii_uppercase() {
        'K' => (&t[..t.len() - 1], 1024.0),
        'M' => (&t[..t.len() - 1], 1048576.0),
        _ => (t.as_str(), 1.0),
    };
    let n: f64 = num.parse().ok().filter(|n: &f64| n.is_finite() && *n >= 0.0)?;
    Some((n * unit).round() as usize)
}

/// Weight sizes from the model folder (the published sizes of the model the folder is named after, else of the
/// default model, when a file is missing), as micrinf-server `memory::Files` reads them.
#[derive(Clone, Copy, Debug)]
pub struct Files {
    pub(super) experts: u64,
    pub(super) dense: u64,
    pub(super) lm4: u64,
    pub(super) mtp: u64,
    pub(super) draft: u64,
    pub(super) ngram: u64,
}

impl Files {
    /// [`Files::read_mode`] in the korean mode.
    #[cfg(test)]
    pub fn read(model: Option<&Path>) -> Files {
        Files::read_mode(model, micrinf_models::LangMode::Korean)
    }

    /// [`Files::read_mode`] in the settings' language mode.
    pub fn for_settings(s: &Settings, model: Option<&Path>) -> Files {
        let mut f = Files::read_mode(model, micrinf_models::LangMode::parse(&s.lang_mode).unwrap_or_default());
        match effective_speculate(s, model) {
            "dflash2" => {
                f.mtp = 0;
                f.draft = model.and_then(micrinf_models::draft_in).map_or(0, |d| micrinf_models::draft_bytes(&d));
            }
            "off" => f.mtp = 0,
            _ => {}
        }
        f
    }

    /// As the engine loads them in language mode `mode`: only that mode's lm head, no 4-bit copy of a trellis one.
    pub fn read_mode(model: Option<&Path>, mode: micrinf_models::LangMode) -> Files {
        let size =
            |p: &str, dflt: u64| model.and_then(|m| std::fs::metadata(m.join(p)).ok()).map(|m| m.len()).unwrap_or(dflt);
        let published = model.and_then(crate::server::daemon::known_model).unwrap_or(&crate::server::daemon::MODELS[0]);
        let heads = model.and_then(|m| micrinf_models::dense_heads(m, mode));
        Files {
            experts: size("d4p-rows4/experts.bin", published.experts),
            // defaults: the 3.8-bit Mac model's files (as micrinf-server memory::Files::PUBLISHED)
            dense: size("dense-remote.safetensors", 3_630_542_568).saturating_sub(heads.map_or(0, |h| h.unloaded))
                + if heads.is_some_and(|h| h.trellis) { micrinf_models::TRELLIS_PREFILL_BYTES } else { 0 },
            draft: 0,
            lm4: if heads.is_some_and(|h| h.trellis) || model.is_none() { 0 } else { size("lm_head-q4.bin", 0) },
            // (with the MTP expert store mtp/experts/, as micrinf-server memory::Files)
            mtp: size("mtp/mtp-int8.safetensors", 52_861_984) + size("mtp/experts/experts.bin", 406_845_952),
            ngram: model.and_then(micrinf_models::c8_ngram_resident).unwrap_or(412_500_128),
        }
    }

    pub(super) fn kv_bytes(&self, kv_cache: &str) -> u64 {
        let row = if kv_cache == "f16" { 512 } else { 272 };
        640 + 4 * row * (10 + u64::from(self.mtp > 0))
    }

    /// GPU bytes of the engine (micrinf-server `memory::estimate(..).gpu()`; KV bytes per token from
    /// micrinf-engine `kv.rs`).
    pub fn gpu(&self, context: usize, kv_cache: &str) -> u64 {
        // raw indexer keys: fixed rings (4 sequences x 10 layers x 8192 rows x 256 B), not per token
        let kv = self.kv_bytes(kv_cache);
        let per_token = kv + 2048 + 1 + if self.mtp > 0 { 8 } else { 0 };
        let cap = context.div_ceil(2048) * 2048;
        self.experts + self.dense + self.lm4 + self.mtp + self.draft + 83_886_080 + per_token * cap as u64
    }

    pub fn total(&self, context: usize, kv_cache: &str) -> u64 {
        self.gpu(context, kv_cache) + self.ngram + 500_000_000
    }

    /// The server's memory check: the GPU part must fit in the working set minus the margin (`None`: unknown, so
    /// not checked, as the server does without a Metal device).
    pub fn fits(&self, context: usize, kv_cache: &str, working_set: Option<u64>) -> bool {
        working_set.is_none_or(|ws| self.gpu(context, kv_cache) <= ws.saturating_sub(GPU_MARGIN))
    }

    /// The RAM pool with the SSD tier at `context` (micrinf-server `memory::long_pool`): the largest pool (a multiple
    /// of 8192, at least 32K) that fits next to the tier's buffers (group keys of the whole context, the prefill window
    /// and score matrix); None when it does not fit or is not needed.
    pub fn tier_pool(&self, context: usize, kv_cache: &str, working_set: Option<u64>) -> Option<usize> {
        let ws = working_set?;
        if self.fits(context, kv_cache, Some(ws)) {
            return None;
        }
        let row: u64 = if kv_cache == "f16" { 512 } else { 272 };
        let pf_rows: u64 = if context > 524_288 { 1024 } else { 2048 };
        // decode: pool + the context's group keys; prefill: the pool's K / V and score matrix are freed, the window,
        // the context-sized score matrix and the group keys take their place
        let budget = ws.saturating_sub(GPU_MARGIN);
        let fixed = self.gpu(0, kv_cache);
        let per = self.gpu(2048, kv_cache).saturating_sub(fixed) / 2048;
        let kv = self.kv_bytes(kv_cache);
        let kept = per - kv - 2048;
        let decode = budget.checked_sub(fixed + 651 * context as u64)? / per;
        let prefill = budget.checked_sub(fixed + (640 + 4 * row + pf_rows + 11) * context as u64)? / kept.max(1);
        let n = (decode.min(prefill) as usize / 8192 * 8192).min(context);
        (n >= 32768).then_some(n)
    }

    /// Largest context (a multiple of 2048) that passes the check.
    pub fn max_context(&self, kv_cache: &str, working_set: Option<u64>) -> Option<usize> {
        let ws = working_set?;
        let (mut lo, mut hi) = (0usize, MAX_CONTEXT_LIMIT / 2048);
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.fits(mid * 2048, kv_cache, Some(ws)) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        Some(lo * 2048)
    }
}

/// What this Mac offers: `MTLDevice.recommendedMaxWorkingSetSize` (what the server's check uses) and the physical
/// memory (`hw.memsize`); `None` when unknown.
#[derive(Clone, Copy, Debug, Default)]
pub struct Mac {
    pub working_set: Option<u64>,
    pub physical: Option<u64>,
}

impl Mac {
    pub fn this() -> Mac {
        Mac { working_set: working_set(), physical: physical_memory() }
    }

    fn physical_gb(&self) -> Option<u64> {
        self.physical.map(|p| (p as f64 / (1u64 << 30) as f64).round() as u64)
    }
}

/// Smallest KV pool when several requests run at once (micrinf-server `memory::SHARED_POOL`).
pub const SHARED_POOL: usize = 131072;

/// The KV pool the server allocates for a per-request context (micrinf-server `memory::pool_tokens`): with several
/// requests at once at least [`SHARED_POOL`] tokens when that fits, else the context.
pub fn pool_tokens(context: usize, concurrency: u16, files: &Files, kv_cache: &str, working_set: Option<u64>) -> usize {
    let c = context.div_ceil(2048) * 2048;
    if concurrency <= 1 || c >= SHARED_POOL || !files.fits(SHARED_POOL, kv_cache, working_set) {
        c
    } else {
        SHARED_POOL
    }
}

/// One context size in Settings: its memory (with the KV pool for `concurrency` requests at once), the extra memory
/// compared with the default, and whether it fits on this Mac (`tight`: it passes the check with little to spare;
/// `needs_gb`: the smallest Mac memory it would fit in).
#[cfg(test)]
pub fn context_option(context: usize, concurrency: u16, kv_cache: &str, files: &Files, mac: Mac) -> Value {
    context_option_tier(context, concurrency, kv_cache, files, mac, false)
}

/// [`context_option`]; `tier`: the SSD tier is on (a size beyond memory then fits with a RAM pool, `ssd` says how).
pub fn context_option_tier(
    context: usize,
    concurrency: u16,
    kv_cache: &str,
    files: &Files,
    mac: Mac,
    tier: bool,
) -> Value {
    let tpool = if tier { files.tier_pool(context, kv_cache, mac.working_set) } else { None };
    if let Some(p) = tpool {
        let row: u64 = if kv_cache == "f16" { 512 } else { 272 };
        let total = files.total(p, kv_cache);
        return json!({
            "context": context,
            "total_bytes": total,
            "extra_bytes": total as i64 - files.total(pool_tokens(DEFAULT_CONTEXT, concurrency, files, kv_cache, mac.working_set), kv_cache) as i64,
            "fits": true,
            "tight": false,
            "needs_gb": null,
            "ssd": {
                "pool": p,
                "resident_percent": (100 * p / context.max(1)),
                "disk_bytes": 10 * 4 * row * context.div_ceil(16) as u64 * 16,
            },
        });
    }
    let pool = |c: usize| pool_tokens(c, concurrency, files, kv_cache, mac.working_set);
    let gpu = files.gpu(pool(context), kv_cache);
    let total = files.total(pool(context), kv_cache);
    let fits = files.fits(context, kv_cache, mac.working_set);
    let tight = fits
        && (mac.working_set.is_some_and(|ws| gpu + TIGHT_GPU > ws.saturating_sub(GPU_MARGIN))
            || mac.physical.is_some_and(|p| total > p.saturating_sub(RAM_MARGIN)));
    // the working set grows with the memory (about 3/4 of it); scale this Mac's ratio
    let needs_gb = (!fits).then(|| {
        let ratio = match (mac.working_set, mac.physical) {
            (Some(ws), Some(p)) if p > 0 => ws as f64 / p as f64,
            _ => 0.75,
        };
        let mine = mac.physical_gb().unwrap_or(0);
        MAC_MEMORY_GB.iter().copied().find(|g| *g > mine && ((g << 30) as f64 * ratio) as u64 >= gpu + GPU_MARGIN)
    });
    json!({
        "context": context,
        "total_bytes": total,
        "extra_bytes": total as i64 - files.total(pool(DEFAULT_CONTEXT), kv_cache) as i64,
        "fits": fits,
        "tight": tight,
        "needs_gb": needs_gb.flatten(),
    })
}

/// The context choices for Settings (and a custom size as typed, if any): each [`context_option`], the largest size
/// that fits (and as "Max for this Mac", [`mac_max`]), and this Mac's memory.
#[cfg(test)]
pub fn context_plan(kv_cache: &str, concurrency: u16, files: &Files, mac: Mac, custom: Option<&str>) -> Value {
    context_plan_tier(kv_cache, concurrency, files, mac, custom, false)
}

/// [`context_plan`] with the SSD tier setting.
pub fn context_plan_tier(
    kv_cache: &str,
    concurrency: u16,
    files: &Files,
    mac: Mac,
    custom: Option<&str>,
    tier: bool,
) -> Value {
    let option = |c: usize| context_option_tier(c, concurrency, kv_cache, files, mac, tier);
    let (custom, custom_error) = match custom.map(str::trim).filter(|t| !t.is_empty()) {
        None => (Value::Null, Value::Null),
        Some(t) => match parse_context(t) {
            Some(n) if (4096..=MAX_CONTEXT_LIMIT).contains(&n) => (option(n), Value::Null),
            Some(_) => (Value::Null, json!("4K – 1M")),
            None => (Value::Null, json!("e.g. 300K, 1M, 200000")),
        },
    };
    let max_fits = files.max_context(kv_cache, mac.working_set);
    json!({
        "options": CONTEXT_CHOICES.iter().map(|c| option(*c)).collect::<Vec<_>>(),
        "custom": custom,
        "custom_error": custom_error,
        "max_fits": max_fits,
        "mac_max": mac_max(max_fits.map(|m| m as u64)),
        "physical_gb": mac.physical_gb(),
    })
}

/// The "Max for this Mac" choice: the largest size that fits, rounded down to a multiple of 16K (`None`: unknown).
fn mac_max(max_fits: Option<u64>) -> Option<u64> {
    max_fits.map(|m| m / MAC_MAX_STEP * MAC_MAX_STEP).filter(|m| *m > 0)
}

/// The running server's figures (`GET /engine/v1/context/plan`) in place of the app's for the sizes it lists: its own
/// estimate, and whether a live change to the size fits (the peak while resizing, which the server checks), also for
/// "Max for this Mac" (`max_context_fits`). The app's `needs_gb` stays for a size that fits neither way; `tight` also
/// keeps the app's RAM check. Without a server the app's estimate stands, which is the server's start-up check
/// (`max_context_fits_restart`).
pub fn merge_server_plan(plan: &mut Value, server: &Value) {
    let Some(cands) = server["candidates"].as_array() else { return };
    let find = |n: u64| cands.iter().find(|c| c["max_context"].as_u64() == Some(n.div_ceil(2048) * 2048));
    let base = find(DEFAULT_CONTEXT as u64).and_then(|c| c["total_bytes"].as_i64());
    let available = server["available_bytes"].as_u64();
    let apply = |o: &mut Value| {
        let Some(c) = o["context"].as_u64().and_then(find) else { return };
        if let (Some(t), Some(b)) = (c["total_bytes"].as_i64(), base) {
            o["total_bytes"] = json!(t);
            o["extra_bytes"] = json!(t - b);
        }
        let fits = c["fits"].as_bool().unwrap_or(true);
        let peak = c["peak_bytes"].as_u64().unwrap_or(0);
        let tight = o["tight"].as_bool().unwrap_or(false) || available.is_some_and(|a| peak + TIGHT_GPU > a);
        o["tight"] = json!(fits && tight);
        if fits {
            o["needs_gb"] = Value::Null;
        }
        o["fits"] = json!(fits);
    };
    if let Some(opts) = plan["options"].as_array_mut() {
        opts.iter_mut().for_each(apply);
    }
    if plan["custom"].is_object() {
        apply(&mut plan["custom"]);
    }
    if let Some(m) = server["max_context_fits"].as_u64() {
        plan["max_fits"] = json!(m);
        plan["mac_max"] = json!(mac_max(Some(m)));
    }
    plan["source"] = json!("server");
}

/// Why the server would refuse this context at start-up (its memory check; it never gets `--skip-checks`), with
/// the largest size that fits.
#[cfg(test)]
pub fn context_refusal(context: usize, kv_cache: &str, files: &Files, ws: Option<u64>) -> Option<(String, usize)> {
    context_refusal_tier(context, kv_cache, files, ws, false)
}

/// [`context_refusal`]; with the SSD tier a size beyond memory is refused only when no RAM pool fits beside it.
pub fn context_refusal_tier(
    context: usize,
    kv_cache: &str,
    files: &Files,
    ws: Option<u64>,
    tier: bool,
) -> Option<(String, usize)> {
    if files.fits(context, kv_cache, ws) || (tier && files.tier_pool(context, kv_cache, ws).is_some()) {
        return None;
    }
    let max = files.max_context(kv_cache, ws).unwrap_or(0);
    Some((format!("too large for this Mac's memory: at most {max} tokens with {kv_cache} KV"), max))
}

/// `MTLDevice.recommendedMaxWorkingSetSize` of this Mac (what the server's check uses), once.
pub fn working_set() -> Option<u64> {
    static WS: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    use objc2_metal::MTLDevice;
    *WS.get_or_init(|| objc2_metal::MTLCreateSystemDefaultDevice().map(|d| d.recommendedMaxWorkingSetSize()))
}

/// Memory estimate of the Metal engine for these settings (mirrors micrinf-server `src/memory.rs`), and the largest
/// context that fits.
pub fn estimate(s: &Settings, model: Option<&Path>) -> Value {
    estimate_with(s, &Files::for_settings(s, model), Mac::this())
}

pub(super) fn estimate_with(s: &Settings, files: &Files, mac: Mac) -> Value {
    // with the SSD tier a context beyond memory runs with a RAM pool (and the rest on the disk)
    let tier = if s.kv_tier { files.tier_pool(s.max_context, &s.kv_cache, mac.working_set) } else { None };
    let pool =
        tier.unwrap_or_else(|| pool_tokens(s.max_context, s.max_concurrency, files, &s.kv_cache, mac.working_set));
    json!({
        "gpu_bytes": files.gpu(pool, &s.kv_cache),
        "total_bytes": files.total(pool, &s.kv_cache),
        "physical_bytes": mac.physical,
        "working_set": mac.working_set,
        "ssd_pool": tier,
        "fits": tier.is_some() || files.fits(s.max_context, &s.kv_cache, mac.working_set),
        "max_fits": files.max_context(&s.kv_cache, mac.working_set),
    })
}

fn physical_memory() -> Option<u64> {
    static MEM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEM.get_or_init(|| {
        let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output().ok()?;
        String::from_utf8_lossy(&out.stdout).trim().parse().ok()
    })
}
