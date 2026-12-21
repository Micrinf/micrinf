//! The memory estimate shown next to the context size.
use std::path::Path;

use serde_json::{json, Value};

use super::*;

/// GPU working set the server keeps free for other apps (micrinf-server `memory::GPU_MARGIN`).
const GPU_MARGIN: u64 = 1_500_000_000;
/// Physical memory the server keeps free for macOS and other apps (micrinf-server `memory::RAM_MARGIN`; it warns).
const RAM_MARGIN: u64 = 6_000_000_000;
/// A size that fits with less GPU memory than this to spare is "tight".
const TIGHT_GPU: u64 = 1_000_000_000;
/// The smallest context Settings offers, and the step of its slider.
pub const MIN_CONTEXT: usize = 32768;
const CONTEXT_STEP: usize = 16384;
/// What the engine keeps free below the system's wiring limit (micrinf-engine `mlock::HEADROOM`).
const WIRE_HEADROOM: u64 = 3 << 30;
/// What the wiring of macOS takes from the rest, about (a 32 GB M5 locked 22.8 GB of the 23.9 GB below the headroom).
const OTHERS_WIRED: u64 = 1_000_000_000;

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
    pub(super) mtp: u64,
    pub(super) draft: u64,
    pub(super) ngram: u64,
    /// the family of the model: what its token costs, its largest context, whether it has an SSD tier
    pub(crate) profile: micrinf_models::Profile,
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
        if !f.profile.speculation_choice {
            return f;
        }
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

    /// As the engine loads them in language mode `mode`: only that mode's lm head.
    pub fn read_mode(model: Option<&Path>, mode: micrinf_models::LangMode) -> Files {
        let profile = model.map_or(micrinf_models::Family::Qwen4, micrinf_models::family_of).profile();
        // a family whose weights are one sum (its other memory is its token's cache rows)
        if let Some(dense) = model.and_then(|m| (profile.dense_bytes)(m)) {
            return Files { experts: 0, dense, mtp: 0, draft: 0, ngram: 0, profile };
        }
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
            // (with the MTP expert store mtp/experts/, as micrinf-server memory::Files)
            mtp: size("mtp/mtp-int8.safetensors", 52_861_984) + size("mtp/experts/experts.bin", 406_845_952),
            ngram: model.and_then(micrinf_models::c8_ngram_resident).unwrap_or(412_500_128),
            profile,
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
        if let Some(token) = self.profile.token_bytes {
            return self.dense + token.for_precision(kv_cache == "f16") * cap as u64;
        }
        self.experts + self.dense + self.mtp + self.draft + 83_886_080 + per_token * cap as u64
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
        if !self.profile.ssd_tier || self.fits(context, kv_cache, Some(ws)) {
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
        let most = self.profile.max_context;
        let (mut lo, mut hi) = (0usize, most / 2048);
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
    /// how much memory programs may lock in all (`vm.global_user_wire_limit`)
    pub wire_limit: Option<u64>,
}

impl Mac {
    pub fn this() -> Mac {
        Mac { working_set: working_set(), physical: physical_memory(), wire_limit: wire_limit() }
    }

    /// How much of the model and its context the server can keep locked, about (micrinf-engine `mlock`).
    fn lockable(&self) -> Option<u64> {
        Some(self.wire_limit?.saturating_sub(WIRE_HEADROOM + OTHERS_WIRED).min(self.physical?.saturating_sub(6 << 30)))
    }

    /// The share of the routed experts the server locks by itself: none on Macs with less than 32 GB (micrinf-engine
    /// `mlock::expert_share`).
    fn expert_share(&self) -> u8 {
        if self.physical.is_none_or(|p| p >= 32 << 30) {
            100
        } else {
            0
        }
    }
}

/// Smallest KV pool when several requests run at once (micrinf-server `memory::SHARED_POOL`).
pub const SHARED_POOL: usize = 131072;

/// The KV pool the server allocates for a per-request context (micrinf-server `memory::pool_tokens`): with several
/// requests at once at least [`SHARED_POOL`] tokens when that fits; never less than the context.
pub fn pool_tokens(context: usize, concurrency: u16, files: &Files, kv_cache: &str, working_set: Option<u64>) -> usize {
    let c = context.div_ceil(2048) * 2048;
    if concurrency <= 1
        || !files.profile.shared_pool
        || c >= SHARED_POOL
        || !files.fits(SHARED_POOL, kv_cache, working_set)
    {
        c
    } else {
        SHARED_POOL
    }
}

/// One context size of the slider: the memory with it (with the KV pool for `concurrency` requests at once), what of it
/// the server can lock, and how it runs with the SSD tier when it is beyond memory.
fn context_point(context: usize, concurrency: u16, kv_cache: &str, files: &Files, mac: Mac, tier: bool) -> Value {
    let ssd = if tier { files.tier_pool(context, kv_cache, mac.working_set) } else { None };
    let pool = ssd.unwrap_or_else(|| pool_tokens(context, concurrency, files, kv_cache, mac.working_set));
    let row: u64 = if kv_cache == "f16" { 512 } else { 272 };
    json!({
        "context": context,
        "pool": pool,
        "total_bytes": files.total(pool, kv_cache),
        "lock_bytes": files.gpu(pool, kv_cache) + files.ngram,
        "ssd_bytes": ssd.map(|_| 10 * 4 * row * context.div_ceil(16) as u64 * 16),
    })
}

/// The context slider of Settings: its sizes from [`MIN_CONTEXT`] to the largest that fits on this Mac (with the SSD
/// tier: to 1M), the size to recommend, and this Mac's limits.
pub fn context_plan(kv_cache: &str, concurrency: u16, files: &Files, mac: Mac, tier: bool) -> Value {
    let tier = tier && files.profile.ssd_tier;
    let max_fits = files.max_context(kv_cache, mac.working_set);
    let max = mac_max(max_fits.unwrap_or(MAX_CONTEXT_LIMIT) as u64);
    let top = if tier { MAX_CONTEXT_LIMIT } else { max.unwrap_or(0) as usize };
    let budget = mac.working_set.map(|ws| ws.saturating_sub(GPU_MARGIN));
    // with some memory to spare; the smallest size when only that fits
    let roomy = |c: usize| {
        let pool = pool_tokens(c, concurrency, files, kv_cache, mac.working_set);
        budget.is_none_or(|b| files.gpu(pool, kv_cache) + TIGHT_GPU <= b)
            && mac.physical.is_none_or(|p| files.total(pool, kv_cache) <= p.saturating_sub(RAM_MARGIN))
    };
    let sizes = files.profile.context_choices;
    let recommended = sizes.into_iter().find(|&c| roomy(c)).or(max.map(|_| MIN_CONTEXT));
    json!({
        "family":files.profile.key,
        "points": (MIN_CONTEXT..=top).step_by(CONTEXT_STEP)
            .map(|c| context_point(c, concurrency, kv_cache, files, mac, tier)).collect::<Vec<_>>(),
        "recommended": recommended,
        "mac_max": max,
        "model_bytes": files.total(0, kv_cache),
        "expert_bytes": files.experts,
        "expert_share": mac.expert_share(),
        "limit_bytes": budget.map(|b| b + files.total(0, kv_cache) - files.gpu(0, kv_cache)),
        "lockable_bytes": mac.lockable(),
        "ssd": tier,
    })
}

/// [`context_plan`] for these settings, with what the page needs of them: the setting that holds the size (`field`;
/// Muse Glimmer has its own), the size the server starts with (`current`: the setting, else the family's default), and
/// whether the model has an SSD tier (`ssd_tier`).
pub fn context_plan_of(s: &Settings, files: &Files, mac: Mac) -> Value {
    let family = files.profile.family;
    let mut plan = context_plan(&s.kv_cache, s.max_concurrency, files, mac, s.kv_tier);
    plan["field"] = json!(Settings::context_field(family));
    plan["current"] = json!(s.context_of(family));
    plan["ssd_tier"] = json!(files.profile.ssd_tier);
    plan
}

/// The largest size the slider offers: what fits, rounded down to a step (`None`: not even [`MIN_CONTEXT`] fits).
fn mac_max(max_fits: u64) -> Option<u64> {
    let step = CONTEXT_STEP as u64;
    Some(max_fits / step * step).filter(|m| *m >= MIN_CONTEXT as u64)
}

/// The running server knows better how far it can grow without a restart (`max_context_fits`): the slider ends there.
pub fn merge_server_plan(plan: &mut Value, server: &Value) {
    if plan["family"] != server["family"] {
        return;
    }
    let Some(max) = server["max_context_fits"].as_u64().and_then(mac_max) else { return };
    plan["mac_max"] = json!(max);
    if plan["ssd"] != json!(true) {
        if let Some(points) = plan["points"].as_array_mut() {
            points.retain(|p| p["context"].as_u64().is_some_and(|c| c <= max));
        }
    }
    if plan["recommended"].as_u64().is_some_and(|r| r > max) {
        plan["recommended"] = json!(max);
    }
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
    let context = s.context_of(files.profile.family);
    let tier = if s.kv_tier { files.tier_pool(context, &s.kv_cache, mac.working_set) } else { None };
    let pool = tier.unwrap_or_else(|| pool_tokens(context, s.max_concurrency, files, &s.kv_cache, mac.working_set));
    json!({
        "gpu_bytes": files.gpu(pool, &s.kv_cache),
        "total_bytes": files.total(pool, &s.kv_cache),
        "physical_bytes": mac.physical,
        "working_set": mac.working_set,
        "ssd_pool": tier,
        "fits": tier.is_some() || files.fits(context, &s.kv_cache, mac.working_set),
        "max_fits": files.max_context(&s.kv_cache, mac.working_set),
    })
}

fn wire_limit() -> Option<u64> {
    static LIMIT: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *LIMIT.get_or_init(|| sysctl("vm.global_user_wire_limit"))
}

fn physical_memory() -> Option<u64> {
    static MEM: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *MEM.get_or_init(|| sysctl("hw.memsize"))
}

fn sysctl(name: &str) -> Option<u64> {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", name]).output().ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}
