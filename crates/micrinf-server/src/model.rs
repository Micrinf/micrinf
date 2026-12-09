//! Where the model lives, and the start-up checks (hardware, OS, model files) with friendly errors.
//!
//! A model directory is laid out like the Hugging Face upload (`hf download Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac
//! --local-dir <dir>`): `cpp-meta.txt`, `dense-remote.safetensors`, `d4p-rows4/`, `ngram-fp8/`, `ngram-tiers/`,
//! `tokenizer/`, optional `mtp/`. By default it is `<home>/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac` (`micrinf
//! download` puts it there); `--model <dir>` or the `MICRINF_MODEL` environment variable override it.
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};

/// Environment variable naming the model directory when `--model` is not given.
pub const MODEL_ENV: &str = "MICRINF_MODEL";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    /// the model directory (tokenizer/, d4p-rows4/, ...), canonical
    pub model_dir: PathBuf,
}

impl ModelPaths {
    pub fn tokenizer_json(&self) -> PathBuf {
        self.model_dir.join("tokenizer/tokenizer.json")
    }
    pub fn chat_template(&self) -> PathBuf {
        self.model_dir.join("tokenizer/chat_template.jinja")
    }
}

/// The default model directory: `<home>/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac`.
pub fn default_dir() -> PathBuf {
    crate::daemon::home_dir().join("models").join(crate::brand::MODEL_DIR_NAME)
}

/// Resolve `--model <dir>`, else `$MICRINF_MODEL`, else [`default_dir`].
pub fn resolve(model: Option<&Path>) -> Result<ModelPaths> {
    let env = std::env::var_os(MODEL_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    resolve_with(model, env.as_deref(), &default_dir())
}

/// [`resolve`] with the environment value and the default passed in.
pub fn resolve_with(model: Option<&Path>, env: Option<&Path>, default: &Path) -> Result<ModelPaths> {
    let Some(model_dir) = model.or(env) else {
        if !default.join("cpp-meta.txt").is_file() {
            bail!(
                "the model is not downloaded ({}): run `{} download` (or pass --model <dir> / set {MODEL_ENV}=<dir>)",
                default.display(),
                crate::brand::CLI
            )
        }
        return Ok(ModelPaths { model_dir: default.canonicalize()? });
    };
    let model_dir =
        model_dir.canonicalize().with_context(|| format!("model directory {} does not exist", model_dir.display()))?;
    if !model_dir.is_dir() {
        bail!("{} is not a directory (--model expects the model directory)", model_dir.display());
    }
    Ok(ModelPaths { model_dir })
}

/// Engine options for the model in `paths`: KV capacity, MTP drafts per cycle, derived files cached in
/// `state_dir/cache`.
pub fn engine_opts(
    paths: &ModelPaths,
    capacity: usize,
    mtp: usize,
    state_dir: &Path,
) -> micrinf_engine::engine::EngineOpts {
    let mut o = micrinf_engine::engine::EngineOpts::new(&paths.model_dir);
    o.capacity = capacity;
    o.mtp = mtp;
    o.cache_dir = Some(state_dir.join("cache"));
    o
}

// ---- checks ------------------------------------------------------------------------------------------------

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Report {
    pub errors: Vec<String>,
    pub warnings: Vec<String>,
}

impl Report {
    pub fn merge(&mut self, o: Report) {
        self.errors.extend(o.errors);
        self.warnings.extend(o.warnings);
    }

    /// Ok (warnings are logged) or one error listing every problem.
    pub fn into_result(self) -> Result<()> {
        for w in &self.warnings {
            tracing::warn!("{w}");
        }
        if self.errors.is_empty() {
            return Ok(());
        }
        let mut msg = String::from("start-up checks failed:");
        for e in &self.errors {
            msg.push_str("\n  - ");
            msg.push_str(e);
        }
        msg.push_str("\n(pass --skip-checks to start anyway)");
        bail!(msg)
    }
}

fn sysctl_string(name: &str) -> Option<String> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut len: libc::size_t = 0;
    // SAFETY: size query, then a read into a buffer of that size
    unsafe {
        if libc::sysctlbyname(cname.as_ptr(), std::ptr::null_mut(), &mut len, std::ptr::null_mut(), 0) != 0 || len == 0
        {
            return None;
        }
        let mut buf = vec![0u8; len];
        if libc::sysctlbyname(cname.as_ptr(), buf.as_mut_ptr().cast(), &mut len, std::ptr::null_mut(), 0) != 0 {
            return None;
        }
        buf.truncate(len);
        while buf.last() == Some(&0) {
            buf.pop();
        }
        String::from_utf8(buf).ok()
    }
}

fn sysctl_u64(name: &str) -> Option<u64> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len: libc::size_t = std::mem::size_of::<u64>();
    // SAFETY: reads a 64-bit integer sysctl into `v`
    let r =
        unsafe { libc::sysctlbyname(cname.as_ptr(), (&mut v as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0 && len == std::mem::size_of::<u64>()).then_some(v)
}

#[derive(Debug, Clone, PartialEq)]
pub struct SystemInfo {
    /// machdep.cpu.brand_string, e.g. "Apple M5"
    pub chip: String,
    /// hw.memsize
    pub memory_bytes: u64,
    /// kern.osproductversion, e.g. "26.1"
    pub macos: String,
}

impl SystemInfo {
    pub fn detect() -> Self {
        Self {
            chip: sysctl_string("machdep.cpu.brand_string").unwrap_or_default(),
            memory_bytes: sysctl_u64("hw.memsize").unwrap_or(0),
            macos: sysctl_string("kern.osproductversion").unwrap_or_default(),
        }
    }
}

pub const MIN_MEMORY_GB: u64 = 32;
pub const MIN_CHIP: u32 = 5;
/// Metal 4 (MTL4 command queues / tensor ops in the prefill kernels) ships with macOS 26.
pub const MIN_MACOS: u32 = 26;

/// `Apple M5 Pro` -> Some(5); None if not an Apple M-series name.
pub fn apple_m_generation(chip: &str) -> Option<u32> {
    let rest = chip.trim().strip_prefix("Apple M")?;
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub fn check_system(s: &SystemInfo) -> Report {
    let mut r = Report::default();
    match apple_m_generation(&s.chip) {
        Some(g) if g >= MIN_CHIP => {}
        Some(g) => r.errors.push(format!(
            "this Mac has an Apple M{g} ({}); Apple M{MIN_CHIP} or later is required (the prefill kernels use the \
             GPU neural accelerators, which M1-M4 lack)",
            s.chip
        )),
        None if s.chip.is_empty() => {
            r.warnings.push("could not read the chip name (sysctl machdep.cpu.brand_string)".into())
        }
        None => r.errors.push(format!("unsupported processor {:?}; Apple M{MIN_CHIP} or later is required", s.chip)),
    }
    let gib = 1u64 << 30;
    if s.memory_bytes == 0 {
        r.warnings.push("could not read the memory size (sysctl hw.memsize)".into());
    } else if s.memory_bytes < MIN_MEMORY_GB * gib {
        r.errors.push(format!(
            "{:.0} GB of memory; at least {MIN_MEMORY_GB} GB is required (the model keeps about 23 GB resident)",
            s.memory_bytes as f64 / gib as f64
        ));
    }
    match s.macos.split('.').next().and_then(|m| m.parse::<u32>().ok()) {
        Some(m) if m >= MIN_MACOS => {}
        Some(_) => {
            r.errors.push(format!("macOS {} is too old; macOS {MIN_MACOS} or later is required (Metal 4)", s.macos))
        }
        None => r.warnings.push("could not read the macOS version (sysctl kern.osproductversion)".into()),
    }
    r
}

/// (relative path, minimum size in bytes)
pub const REQUIRED_FILES: &[(&str, u64)] = &[
    ("cpp-meta.txt", 100),
    ("dense-remote.safetensors", 1 << 30),
    ("d4p-rows4/experts.bin", 10 << 30),
    ("d4p-rows4/index.npy", 1),
    ("d4p-rows4/store.json", 1),
    ("ngram-fp8/ngram-fp8-00.safetensors", 1 << 30),
    ("ngram-fp8/ngram-fp8-01.safetensors", 1 << 30),
    ("ngram-fp8/ngram-fp8-02.safetensors", 1 << 30),
    ("ngram-fp8/ngram-fp8-03.safetensors", 1 << 30),
    ("ngram-tiers/resident.bin", 1 << 20),
    ("ngram-tiers/resident-ids.npy", 1),
    ("tokenizer/tokenizer.json", 1 << 20),
    ("tokenizer/chat_template.jinja", 100),
];
pub const OPTIONAL_FILES: &[&str] = &["mtp/mtp-int8.safetensors"];
/// `cpp-meta.txt` lines that identify Qwen4-35B-A3B
pub const EXPECTED_CONFIG: &[&str] = &[
    "config hidden_size 2048",
    "config num_hidden_layers 40",
    "config vocab_size 248320",
    "config num_experts 256",
    "config num_experts_per_tok 8",
];

/// Every file the engine needs, with plausible sizes, and the model config.
pub fn check_model(dir: &Path) -> Report {
    let mut r = Report::default();
    let mut missing = vec![];
    for (rel, min) in REQUIRED_FILES {
        let p = dir.join(rel);
        match std::fs::metadata(&p) {
            Ok(m) if m.len() >= *min => {}
            Ok(m) => r.errors.push(format!("{} is only {} bytes (incomplete download?)", p.display(), m.len())),
            Err(_) => missing.push(*rel),
        }
    }
    if !missing.is_empty() {
        r.errors.push(format!(
            "the model directory {} is incomplete; missing: {} (finish the download: open the Micrinf app, or run \
             `micrinf download`, which resumes)",
            dir.display(),
            missing.join(", ")
        ));
    }
    if let Ok(meta) = std::fs::read_to_string(dir.join("cpp-meta.txt")) {
        let lines: Vec<&str> = meta.lines().map(str::trim).collect();
        let wrong: Vec<&str> = EXPECTED_CONFIG.iter().copied().filter(|e| !lines.contains(e)).collect();
        if !wrong.is_empty() {
            r.errors.push(format!(
                "{} does not describe Qwen4-35B-A3B (expected: {})",
                dir.join("cpp-meta.txt").display(),
                wrong.join("; ")
            ));
        }
    }
    for rel in OPTIONAL_FILES {
        if !dir.join(rel).is_file() {
            r.warnings.push(format!("optional {rel} not found (MTP speculative decoding unavailable)"));
        }
    }
    r
}

/// System + model checks for loading the real model.
pub fn check_all(model_dir: &Path) -> Result<()> {
    let mut r = check_system(&SystemInfo::detect());
    r.merge(check_model(model_dir));
    r.into_result()
}

/// Physical footprint of a process (what Activity Monitor shows as Memory; includes GPU allocations) and its
/// resident set size.
pub fn process_memory(pid: u32) -> Option<(u64, u64)> {
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: proc_pid_rusage writes a rusage_info_v2 for flavor RUSAGE_INFO_V2
    let r = unsafe {
        libc::proc_pid_rusage(pid as libc::c_int, libc::RUSAGE_INFO_V2, (&mut info as *mut libc::rusage_info_v2).cast())
    };
    (r == 0).then_some((info.ri_phys_footprint, info.ri_resident_size))
}

/// `ProcessInfo.thermalState`: nominal, fair, serious or critical (from serious on macOS lowers CPU and GPU speed).
pub fn thermal_state() -> &'static str {
    use objc2_foundation::{NSProcessInfo, NSProcessInfoThermalState as T};
    match NSProcessInfo::processInfo().thermalState() {
        T::Nominal => "nominal",
        T::Fair => "fair",
        T::Serious => "serious",
        T::Critical => "critical",
        _ => "unknown",
    }
}

/// An integer sysctl of 4 or 8 bytes.
fn sysctl_int(name: &str) -> Option<u64> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len: libc::size_t = std::mem::size_of::<u64>();
    // SAFETY: reads an integer sysctl of at most 8 bytes into `v` (little-endian: a 4-byte value lands in the low half)
    let r =
        unsafe { libc::sysctlbyname(cname.as_ptr(), (&mut v as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
    match (r, len) {
        (0, 4) => Some(v & 0xFFFF_FFFF),
        (0, 8) => Some(v),
        _ => None,
    }
}

/// The machine's limits for the memory check: the Metal device's recommended working set (`$MICRINF_WORKING_SET`, in
/// bytes, overrides it: tests), the physical memory, the memory available now and the `iogpu.wired_limit_mb` override.
pub fn memory_limits() -> crate::memory::Limits {
    let ws = std::env::var("MICRINF_WORKING_SET").ok().and_then(|v| v.trim().parse::<u64>().ok());
    crate::memory::Limits {
        working_set: ws.or_else(micrinf_engine::gpu::recommended_working_set).unwrap_or(0),
        physical: sysctl_u64("hw.memsize").unwrap_or(0),
        free_percent: sysctl_int("kern.memorystatus_level").unwrap_or(0) as u32,
        wired_limit_mb: sysctl_int("iogpu.wired_limit_mb").unwrap_or(0),
    }
}

/// The memory check of a Metal engine with KV capacity `capacity` (see `crate::memory`): prints the limits, the
/// estimate and any warning on stderr with `print` (always to the log); an error when the GPU part does not fit
/// (with `skip`: a warning).
pub fn check_memory(
    model_dir: &Path,
    capacity: usize,
    kv: micrinf_engine::kv::KvCache,
    mtp: bool,
    skip: bool,
    print: bool,
) -> Result<crate::memory::Estimate> {
    let lim = memory_limits();
    let say = |m: &str| {
        if print {
            eprintln!("{m}");
        }
        tracing::info!("{m}");
    };
    say(&lim.describe());
    match crate::memory::check(model_dir, capacity, kv, mtp, &lim) {
        Ok(c) => {
            say(&c.estimate.describe());
            for w in &c.warnings {
                say(&format!("warning: {w}"));
            }
            Ok(c.estimate)
        }
        Err(msg) if skip && capacity <= crate::memory::MAX_CONTEXT_LIMIT => {
            say(&format!("warning: {msg}"));
            Ok(crate::memory::estimate(&crate::memory::Files::read(model_dir), capacity, kv, mtp))
        }
        Err(msg) => Err(anyhow::anyhow!(msg)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chip_names() {
        assert_eq!(apple_m_generation("Apple M5"), Some(5));
        assert_eq!(apple_m_generation("Apple M5 Pro"), Some(5));
        assert_eq!(apple_m_generation("Apple M12 Max"), Some(12));
        assert_eq!(apple_m_generation("Intel(R) Core(TM) i9"), None);
    }

    #[test]
    fn system_checks() {
        let ok = SystemInfo { chip: "Apple M5".into(), memory_bytes: 32 << 30, macos: "26.1".into() };
        assert_eq!(check_system(&ok), Report::default());
        let bad = SystemInfo { chip: "Apple M4 Max".into(), memory_bytes: 24 << 30, macos: "15.6".into() };
        let r = check_system(&bad);
        assert_eq!(r.errors.len(), 3, "{r:?}");
        assert!(r.errors[0].contains("M4") && r.errors[0].contains("M5 or later"));
        assert!(r.errors[1].contains("24 GB"));
        assert!(r.errors[2].contains("macOS 15.6"));
        let intel = SystemInfo { chip: "Intel(R) Core(TM) i9".into(), ..ok.clone() };
        assert_eq!(check_system(&intel).errors.len(), 1);
        // this machine: the sysctls are readable
        let me = SystemInfo::detect();
        assert!(me.memory_bytes > 0 && !me.macos.is_empty(), "{me:?}");
    }

    #[test]
    fn model_checks_and_resolution() {
        let tmp = std::env::temp_dir().join(format!("micrinf-model-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let m = tmp.join("MyModel");
        std::fs::create_dir_all(m.join("tokenizer")).unwrap();
        std::fs::write(m.join("cpp-meta.txt"), "config hidden_size 1024\n".repeat(10)).unwrap();
        let r = check_model(&m);
        assert!(r.errors.iter().any(|e| e.contains("incomplete") && e.contains("d4p-rows4/experts.bin")), "{r:?}");
        assert!(r.errors.iter().any(|e| e.contains("does not describe")), "{r:?}");
        assert!(r.warnings[0].contains("mtp"));
        assert!(r.clone().into_result().unwrap_err().to_string().contains("--skip-checks"));

        // --model wins over the environment; the environment is used without --model
        let other = tmp.join("Other");
        std::fs::create_dir_all(&other).unwrap();
        let nope = tmp.join("nope");
        let p = resolve_with(Some(&m), Some(&other), &nope).unwrap();
        assert_eq!(p.model_dir, m.canonicalize().unwrap());
        assert_eq!(resolve_with(None, Some(&other), &nope).unwrap().model_dir, other.canonicalize().unwrap());
        // neither: the default directory, if the model is there
        let e = resolve_with(None, None, &nope).unwrap_err().to_string();
        assert!(e.contains("download") && e.contains("--model") && e.contains(MODEL_ENV), "{e}");
        assert_eq!(resolve_with(None, None, &m).unwrap().model_dir, m.canonicalize().unwrap());
        assert!(resolve_with(Some(&nope), None, &m).is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
