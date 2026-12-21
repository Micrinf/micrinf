//! Where the model lives, and the start-up checks (hardware, OS, model files) with friendly errors.
//!
//! A model directory is laid out like the Hugging Face upload (`hf download Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac
//! --local-dir <dir>`): `cpp-meta.txt`, `dense-remote.safetensors`, `d4p-rows4/`, the C8 n-gram table
//! `ngram-c8b/` + `ngram-c8b-tiers/`, `tokenizer/`, optional `mtp/`. `micrinf download` puts it in
//! `<home>/models/<repository name>`. Which one starts: `--model <dir>`, else the `MICRINF_MODEL` environment
//! variable, else the remembered default or an installed published model (`micrinf_models::start_dir`).
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};

use crate::text::template::ChatTemplate;
use crate::text::tokenizer::Tok;

/// Environment variable naming the model directory when `--model` is not given.
pub const MODEL_ENV: &str = micrinf_models::MODEL_ENV;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPaths {
    /// the model directory (tokenizer/, d4p-rows4/, ...), canonical
    pub model_dir: PathBuf,
}

impl ModelPaths {
    /// The model's family (`micrinf_models::family_of`).
    pub fn family(&self) -> micrinf_models::Family {
        micrinf_models::family_of(&self.model_dir)
    }
    /// Qwen4 keeps the tokenizer files in `tokenizer/`; a Hugging Face folder (Muse Glimmer) at its root.
    fn tokenizer_dir(&self) -> PathBuf {
        self.model_dir.join(self.family().profile().tokenizer_dir)
    }
    /// The tokenizer and the chat template of the model, with its dialect.
    pub fn load_text(&self) -> Result<(Arc<Tok>, Arc<ChatTemplate>)> {
        crate::text::dialect::load_text(self.family(), &self.model_dir, &self.tokenizer_json(), &self.chat_template())
    }
    pub fn tokenizer_json(&self) -> PathBuf {
        self.tokenizer_dir().join("tokenizer.json")
    }
    pub fn chat_template(&self) -> PathBuf {
        self.tokenizer_dir().join("chat_template.jinja")
    }
}

/// The default model's directory: `<home>/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac`.
pub fn default_dir() -> PathBuf {
    micrinf_models::DEFAULT.dir()
}

/// `--model <dir>`, else `$MICRINF_MODEL`, else the remembered or an installed model; `None` when there is no model
/// at all (the CLI then asks which one to download).
pub fn find(model: Option<&Path>) -> Result<Option<ModelPaths>> {
    let env = std::env::var_os(MODEL_ENV).filter(|v| !v.is_empty()).map(PathBuf::from);
    find_with(model, env.as_deref(), micrinf_models::start_dir)
}

/// [`find`] with the environment value and the default (`start`, asked only without the other two) passed in.
pub fn find_with(
    model: Option<&Path>,
    env: Option<&Path>,
    start: impl FnOnce() -> Option<PathBuf>,
) -> Result<Option<ModelPaths>> {
    let Some(model_dir) = model.or(env).map(Path::to_path_buf).or_else(start) else { return Ok(None) };
    // absolute, but a symbolic link is kept as it is (a model folder in the models directory that links to the files
    // elsewhere keeps its name: the published model it is)
    if !model_dir.exists() {
        bail!("model directory {} does not exist", model_dir.display());
    }
    let model_dir = std::path::absolute(&model_dir)
        .with_context(|| format!("model directory {} does not exist", model_dir.display()))?;
    if !model_dir.is_dir() {
        bail!("{} is not a directory (--model expects the model directory)", model_dir.display());
    }
    Ok(Some(ModelPaths { model_dir }))
}

/// [`find`], or an error that says how to download a model.
pub fn resolve(model: Option<&Path>) -> Result<ModelPaths> {
    find(model)?.ok_or_else(|| anyhow::anyhow!(no_model()))
}

/// No model downloaded: the commands that download one.
pub fn no_model() -> String {
    let cli = crate::run::brand::CLI;
    let mut s = format!(
        "no model is downloaded yet ({}). Download one, then run this again:",
        micrinf_models::models_dir().display()
    );
    let offered: Vec<_> = micrinf_models::by_bits().into_iter().filter(|m| m.available).collect();
    let w = offered.iter().map(|m| m.repo.len()).max().unwrap_or(0);
    for m in offered {
        let rec = if m.is_recommended() { " (recommended)" } else { "" };
        s += &format!("\n  {cli} download --repo {:w$}  # {}{rec}", m.repo, m.about());
    }
    s += &format!(
        "\n(`{cli}` in a terminal asks which model to download; or pass --model <dir> / set {MODEL_ENV}=<dir>)"
    );
    s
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

/// The engine's lm head for a language mode: korean = `a`, global = `full`.
#[cfg(target_os = "macos")]
pub fn lm_head(m: micrinf_models::LangMode) -> micrinf_engine::engine::LmHeadChoice {
    match m {
        micrinf_models::LangMode::Korean => micrinf_engine::engine::LmHeadChoice::A,
        micrinf_models::LangMode::Global => micrinf_engine::engine::LmHeadChoice::Full,
    }
}

/// Why the model in `model_dir` cannot run in mode `m` (only `global` can be missing).
pub fn mode_unavailable(m: micrinf_models::LangMode, model_dir: &Path) -> Option<String> {
    (!micrinf_models::modes_in(model_dir).contains(&m)).then(|| {
        format!(
            "the global mode (all languages) is not available for this model: {} has only the korean vocabulary (one \
             output head). Use the korean mode, or a model with both heads",
            model_dir.display()
        )
    })
}

/// `--mode` for the model in `model_dir`: an error when the model does not offer it.
pub fn check_mode(m: micrinf_models::LangMode, model_dir: &Path) -> Result<()> {
    match mode_unavailable(m, model_dir) {
        Some(e) => bail!("--mode {m}: {e}"),
        None => Ok(()),
    }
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

#[cfg(target_os = "macos")]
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

#[cfg(target_os = "macos")]
fn sysctl_u64(name: &str) -> Option<u64> {
    let cname = std::ffi::CString::new(name).ok()?;
    let mut v: u64 = 0;
    let mut len: libc::size_t = std::mem::size_of::<u64>();
    // SAFETY: `cname` is NUL-terminated; oldp / oldlenp describe the 8 bytes of `v`; no new value; the result and the
    // returned length are checked
    let r =
        unsafe { libc::sysctlbyname(cname.as_ptr(), (&mut v as *mut u64).cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0 && len == std::mem::size_of::<u64>()).then_some(v)
}

#[cfg(not(target_os = "macos"))]
fn sysctl_string(_: &str) -> Option<String> {
    None
}
#[cfg(not(target_os = "macos"))]
fn sysctl_u64(name: &str) -> Option<u64> {
    // Linux: the physical memory from /proc/meminfo stands in for hw.memsize
    (name == "hw.memsize").then(|| meminfo_kb("MemTotal:")).flatten().map(|kb| kb * 1024)
}
#[cfg(not(target_os = "macos"))]
fn sysctl_int(name: &str) -> Option<u64> {
    // Linux: kern.memorystatus_level (percent of memory available) from /proc/meminfo
    if name != "kern.memorystatus_level" {
        return None;
    }
    let (a, t) = (meminfo_kb("MemAvailable:")?, meminfo_kb("MemTotal:")?);
    (t > 0).then(|| a * 100 / t)
}
/// A field of /proc/meminfo in kB.
#[cfg(not(target_os = "macos"))]
fn meminfo_kb(field: &str) -> Option<u64> {
    let m = std::fs::read_to_string("/proc/meminfo").ok()?;
    m.lines().find(|l| l.starts_with(field))?.split_whitespace().nth(1)?.parse().ok()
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

/// What the CUDA engine's system check asks for. A Mac needs what the model needs ([`check_memory`]).
#[cfg(not(target_os = "macos"))]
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
    if s.memory_bytes == 0 {
        r.warnings.push("could not read the memory size (sysctl hw.memsize)".into());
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
    // at least the end of the last record of d4p-rows4/index.npy (expert_store_bytes); this floor when the index
    // cannot be read (the smallest published store, 1.9bit, is 7.8 GB)
    ("d4p-rows4/experts.bin", 4 << 30),
    ("d4p-rows4/index.npy", 1),
    ("d4p-rows4/store.json", 1),
    ("tokenizer/tokenizer.json", 1 << 20),
    ("tokenizer/chat_template.jinja", 100),
];

/// Bytes of experts.bin its index.npy describes: the end of the last record, max(offset + size) over the entries
/// (structured array of 32-byte entries: layer, expert, format, pad i4; offset, size i8; little endian). None when
/// the index cannot be read or has another layout.
pub fn expert_store_bytes(index: &Path) -> Option<u64> {
    let b = std::fs::read(index).ok()?;
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return None;
    }
    let (hl, h0) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        _ => (u32::from_le_bytes(b.get(8..12)?.try_into().ok()?) as usize, 12),
    };
    let hdr = std::str::from_utf8(b.get(h0..h0 + hl)?).ok()?;
    let fields =
        ["'layer', '<i4'", "'expert', '<i4'", "'format', '<i4'", "'pad', '<i4'", "'offset', '<i8'", "'size', '<i8'"];
    if fields.iter().any(|f| !hdr.contains(f)) || hdr.contains("'fortran_order': True") {
        return None;
    }
    let data = b.get(h0 + hl..)?;
    if data.is_empty() || data.len() % 32 != 0 {
        return None;
    }
    data.chunks_exact(32)
        .map(|e| {
            let o = i64::from_le_bytes(e[16..24].try_into().unwrap());
            let n = i64::from_le_bytes(e[24..32].try_into().unwrap());
            (o.max(0) + n.max(0)) as u64
        })
        .max()
}

/// The C8 n-gram table (fmt2 spec 8.2 Part C; its shard files are listed in format.json) and its resident tier
pub const NGRAM_C8_FILES: &[(&str, u64)] = &[
    ("ngram-c8b/format.json", 100),
    ("ngram-c8b-tiers/resident.bin", 1 << 20),
    ("ngram-c8b-tiers/resident-ids.npy", 1),
    ("ngram-c8b-tiers/resident-rank.npy", 1),
];

/// The n-gram files of `dir` (relative path, minimum size): the C8 table's, with the shard files its format.json lists
/// at their exact sizes. A folder of an old edition (FP8 or trellis n-gram table) has no ngram-c8b/format.json: it is
/// reported as incomplete, and downloading again replaces it.
fn ngram_files(dir: &Path) -> Vec<(String, u64)> {
    let cj = dir.join("ngram-c8b/format.json");
    let mut v: Vec<(String, u64)> = NGRAM_C8_FILES.iter().map(|(p, n)| (p.to_string(), *n)).collect();
    let j: serde_json::Value =
        std::fs::read_to_string(&cj).ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_default();
    // records per block: 31 at 8 bits per value, 60 at 4
    let per = j["records_per_block"].as_u64().filter(|&n| n > 0).unwrap_or(31);
    for f in j["shards"].as_array().into_iter().flatten() {
        if let (Some(name), Some(rows)) = (f["file"].as_str(), f["rows"].as_u64()) {
            // a 4096-byte header page, then the blocks of 4096 bytes
            v.push((format!("ngram-c8b/{name}"), 4096 + rows.div_ceil(per) * 4096));
        }
    }
    v
}
pub const OPTIONAL_FILES: &[&str] = &["mtp/mtp-int8.safetensors"];
/// `cpp-meta.txt` lines that identify Qwen4-35B-A3B
pub const EXPECTED_CONFIG: &[&str] = &[
    "config hidden_size 2048",
    "config num_hidden_layers 40",
    "config vocab_size 248320",
    "config num_experts 256",
    "config num_experts_per_tok 8",
];

/// The expert store's three sizes disagree: experts.bin larger than the end of its index's last record, or
/// store.json's `total_bytes` not that end (or, without a readable index, not experts.bin's size). Files of two
/// model versions (e.g. a re-download that kept an older file) give this.
fn store_mismatch(dir: &Path, index_end: Option<u64>) -> Option<String> {
    let st = dir.join("d4p-rows4");
    let size = std::fs::metadata(st.join("experts.bin")).ok().map(|m| m.len());
    let total = std::fs::read(st.join("store.json"))
        .ok()
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|v| v.get("total_bytes").and_then(|t| t.as_u64()));
    let what = match (index_end, size, total) {
        (Some(e), Some(s), _) if s > e => format!("experts.bin is {s} bytes, its index.npy describes {e}"),
        (Some(e), _, Some(t)) if t != e => format!("store.json says {t} bytes, index.npy describes {e}"),
        (None, Some(s), Some(t)) if s > t => format!("experts.bin is {s} bytes, store.json says {t}"),
        _ => return None,
    };
    Some(format!(
        "the expert store in {} does not match itself ({what}): files of two model versions? Download the model \
         again (`micrinf download` replaces the files that differ)",
        st.display()
    ))
}

/// Every file the engine needs, with plausible sizes, and the model config.
pub fn check_model(dir: &Path) -> Report {
    let mut r = Report::default();
    // a family that is complete or not as a whole (Muse Glimmer: its shards, tokenizer and template)
    if let Some(complete) = micrinf_models::family_of(dir).profile().complete {
        if !complete(dir) {
            r.errors.push(format!(
                "the model in {} is incomplete (weights, tokenizer.json, chat_template.jinja): download it again with `{} download`",
                dir.display(),
                crate::run::brand::CLI
            ));
        }
        return r;
    }
    // a folder of an earlier edition (or a retired package): downloading what is missing would not make it current
    let retired = micrinf_models::retired(dir);
    let in_place = !retired && micrinf_models::updates_in_place(dir);
    if retired || micrinf_models::earlier_edition(dir) {
        let cli = crate::run::brand::CLI;
        r.errors.push(if in_place {
            // `download` fetches the current files into this very folder and removes the old ones afterwards
            format!(
                "the model in {} is of an earlier edition, which this version does not read: update it in place with \
                 `{cli} download` (it fetches the current files into this folder and removes the old ones; do not \
                 delete the folder)",
                dir.display()
            )
        } else {
            format!(
                "the model in {} is of an earlier edition or a retired package, which this version does not read: \
                 download the current model with `{cli} download` (it goes into its own folder; this one can then \
                 be deleted)",
                dir.display()
            )
        });
        return r;
    }
    let mut missing = vec![];
    let store = expert_store_bytes(&dir.join("d4p-rows4/index.npy"));
    let files = REQUIRED_FILES
        .iter()
        .map(|(p, n)| (p.to_string(), if *p == "d4p-rows4/experts.bin" { store.unwrap_or(*n).max(*n) } else { *n }))
        .chain(ngram_files(dir));
    for (rel, min) in files {
        let p = dir.join(&rel);
        match std::fs::metadata(&p) {
            Ok(m) if m.len() >= min => {}
            Ok(m) => r.errors.push(format!("{} is only {} bytes (incomplete download?)", p.display(), m.len())),
            Err(_) => missing.push(rel),
        }
    }
    if let Some(e) = store_mismatch(dir, store) {
        r.errors.push(e);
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

/// Linux / CUDA: a CUDA device and enough memory (the Apple checks above do not apply); with the model directory also
/// the CPU (AVX2 for the CPU experts) and the RAM the Offload strategy needs at least (micrinf-cuda `hw::system_check`).
#[cfg(not(target_os = "macos"))]
pub fn check_system_cuda(model_dir: Option<&Path>) -> Report {
    let (summary, errors, warnings) = micrinf_engine::hw::system_check(model_dir, MIN_MEMORY_GB);
    tracing::info!("{summary}");
    Report { errors, warnings }
}

/// `--max-context` default of `micrinf serve` / `micrinf`: by the memory ([`resolve_context`]).
pub const MAX_CONTEXT_ARG: usize = 0;

/// The KV context for a `--max-context` value: as given (the memory check refuses what does not fit), except 0: the
/// brand default without a model directory, else what suits the model in `model_dir` on this machine. On a Mac that is
/// the brand default or the largest size that fits (`memory::fitted_default`), on Linux the CUDA engine's default for
/// this GPU (micrinf-cuda `policy::default_context`: smaller on small GPUs, 256K when there is room).
pub fn resolve_context(arg: usize, model_dir: Option<&Path>, kv: micrinf_engine::kv::KvCache, mtp: usize) -> usize {
    if arg != 0 {
        return arg;
    }
    let default = crate::run::brand::DEFAULT_MAX_CONTEXT;
    let Some(dir) = model_dir else { return default };
    // a family with a context of its own that does not depend on the memory left
    let profile = micrinf_models::family_of(dir).profile();
    if !profile.shrinks_to_fit {
        return profile.default_context;
    }
    #[cfg(not(target_os = "macos"))]
    {
        let (c, why) = micrinf_engine::policy::default_context(dir, kv, mtp);
        tracing::info!("default context {c}: {why}");
        c
    }
    #[cfg(target_os = "macos")]
    {
        let default = profile.default_context;
        let files = crate::run::memory::Files::read(dir);
        let fit = crate::run::memory::fitted_default(&files, kv, mtp > 0, &memory_limits(), default);
        if fit < default {
            let m = format!("the default context of {default} tokens does not fit in this Mac's memory: using {fit}");
            eprintln!("note: {m}");
            tracing::info!("{m}");
        }
        fit
    }
}

/// System + model checks for loading the real model.
pub fn check_all(model_dir: &Path) -> Result<()> {
    #[cfg(target_os = "macos")]
    let mut r = check_system(&SystemInfo::detect());
    #[cfg(not(target_os = "macos"))]
    let mut r = check_system_cuda(Some(model_dir));
    r.merge(check_model(model_dir));
    r.into_result()
}

/// Resident memory of a process as (footprint, resident set size) (Linux: both the resident set of
/// /proc/<pid>/statm; on Jetson this includes the GPU allocations).
#[cfg(not(target_os = "macos"))]
pub fn process_memory(pid: u32) -> Option<(u64, u64)> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/statm")).ok()?;
    let pages: u64 = s.split_whitespace().nth(1)?.parse().ok()?;
    // SAFETY: sysconf query
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let b = pages * page.max(4096) as u64;
    Some((b, b))
}

/// Physical footprint of a process (what Activity Monitor shows as Memory; includes GPU allocations) and its
/// resident set size.
#[cfg(target_os = "macos")]
pub fn process_memory(pid: u32) -> Option<(u64, u64)> {
    // SAFETY: rusage_info_v2 is a plain C struct of integers and byte arrays: all-zero is a valid value
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: proc_pid_rusage writes one rusage_info_v2 (flavor RUSAGE_INFO_V2) through the pointer to `info`; the
    // result is checked
    let r = unsafe {
        libc::proc_pid_rusage(pid as libc::c_int, libc::RUSAGE_INFO_V2, (&mut info as *mut libc::rusage_info_v2).cast())
    };
    (r == 0).then_some((info.ri_phys_footprint, info.ri_resident_size))
}

/// `ProcessInfo.thermalState`: nominal, fair, serious or critical (from serious on macOS lowers CPU and GPU speed).
#[cfg(target_os = "macos")]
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

/// Linux: no portable equivalent of macOS's thermal state (GPU clocks are throttled by the driver itself).
#[cfg(not(target_os = "macos"))]
pub fn thermal_state() -> &'static str {
    "unknown"
}

/// An integer sysctl of 4 or 8 bytes.
#[cfg(target_os = "macos")]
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
pub fn memory_limits() -> crate::run::memory::Limits {
    let ws = std::env::var("MICRINF_WORKING_SET").ok().and_then(|v| v.trim().parse::<u64>().ok());
    crate::run::memory::Limits {
        working_set: ws.or_else(micrinf_engine::gpu::recommended_working_set).unwrap_or(0),
        physical: sysctl_u64("hw.memsize").unwrap_or(0),
        free_percent: sysctl_int("kern.memorystatus_level").unwrap_or(0) as u32,
        wired_limit_mb: sysctl_int("iogpu.wired_limit_mb").unwrap_or(0),
    }
}

/// The memory check of a Metal engine with KV capacity `capacity` (see `crate::run::memory`): prints the limits, the
/// estimate and any warning on stderr with `print` (always to the log); an error when the GPU part does not fit
/// (with `skip`: a warning).
pub fn check_memory(
    model_dir: &Path,
    capacity: usize,
    kv: micrinf_engine::kv::KvCache,
    mtp: bool,
    skip: bool,
    print: bool,
) -> Result<crate::run::memory::Estimate> {
    let lim = memory_limits();
    let say = |m: &str| {
        if print {
            eprintln!("{m}");
        }
        tracing::info!("{m}");
    };
    say(&lim.describe());
    #[cfg(not(target_os = "macos"))]
    match micrinf_engine::policy::preflight(model_dir, capacity, kv, mtp) {
        Ok(plan) => plan.iter().for_each(|p| tracing::info!("{p}")),
        Err(msg) if !skip => return Err(anyhow::anyhow!(msg)),
        Err(msg) => say(&format!("warning: {msg}")),
    }
    match crate::run::memory::check(model_dir, capacity, kv, mtp, &lim) {
        Ok(c) => {
            say(&c.estimate.describe());
            for w in &c.warnings {
                say(&format!("warning: {w}"));
            }
            Ok(c.estimate)
        }
        Err(msg) if skip && capacity <= micrinf_models::family_of(model_dir).profile().max_context => {
            say(&format!("warning: {msg}"));
            Ok(crate::run::memory::estimate(&crate::run::memory::Files::read(model_dir), capacity, kv, mtp))
        }
        Err(msg) => Err(anyhow::anyhow!(msg)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A size somebody chose stays, the default's number too; only 0 is decided here.
    #[test]
    fn a_chosen_context_is_not_changed() {
        let default = crate::run::brand::DEFAULT_MAX_CONTEXT;
        let of = |arg, dir| resolve_context(arg, dir, micrinf_engine::kv::KvCache::Int8, 1);
        for size in [4096, default, 2 * default] {
            assert_eq!(of(size, Some(Path::new("/nonexistent"))), size);
        }
        assert_eq!(of(0, None), default);
    }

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
        // (24 GB of memory is no error: what counts is the model, memory::check)
        assert_eq!(r.errors.len(), 2, "{r:?}");
        assert!(r.errors[0].contains("M4") && r.errors[0].contains("M5 or later"));
        assert!(r.errors[1].contains("macOS 15.6"));
        let intel = SystemInfo { chip: "Intel(R) Core(TM) i9".into(), ..ok.clone() };
        assert_eq!(check_system(&intel).errors.len(), 1);
        // this machine: the sysctls are readable (Linux: the memory size from /proc/meminfo)
        let me = SystemInfo::detect();
        assert!(me.memory_bytes > 0, "{me:?}");
        #[cfg(target_os = "macos")]
        assert!(!me.macos.is_empty(), "{me:?}");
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
        // a folder of an old edition (FP8 n-gram table) has no C8 table: reported as incomplete
        assert!(r.errors.iter().any(|e| e.contains("ngram-c8b/format.json")), "{r:?}");
        // a folder of an earlier edition: one clear message, not a list of missing files
        let old = tmp.join("Qwen4-35B-A3B-Trellis-6bit-Cuda");
        std::fs::create_dir_all(old.join("ngram-trellis")).unwrap();
        std::fs::write(old.join("lm_head-q4.bin"), b"x").unwrap();
        let r = check_model(&old);
        assert_eq!(r.errors.len(), 1, "{r:?}");
        assert!(r.errors[0].contains("earlier edition") && r.errors[0].contains("download"), "{r:?}");
        assert!(!r.errors[0].contains("missing"), "{r:?}");
        // the retired 6-bit folder: download the current model; this one can be deleted
        #[cfg(not(target_os = "macos"))]
        {
            assert!(r.errors[0].contains("can then be deleted") && !r.errors[0].contains("in place"), "{r:?}");
            // a same-name folder of an earlier edition is updated in place and must never be deleted
            let same = tmp.join(micrinf_models::DEFAULT.name());
            std::fs::create_dir_all(same.join("ngram-fp8")).unwrap();
            std::fs::write(same.join("lm_head-q4.bin"), b"x").unwrap();
            let r = check_model(&same);
            assert_eq!(r.errors.len(), 1, "{r:?}");
            assert!(r.errors[0].contains("in place") && r.errors[0].contains("do not delete"), "{r:?}");
            assert!(!r.errors[0].contains("can then be deleted"), "{r:?}");
            std::fs::remove_dir_all(&same).unwrap();
            // a custom folder of an earlier edition has its own download
            let custom = tmp.join("MyOldEdition");
            std::fs::create_dir_all(&custom).unwrap();
            std::fs::write(custom.join("lm_head-q4.bin"), b"x").unwrap();
            assert!(check_model(&custom).errors[0].contains("can then be deleted"));
        }
        // with the C8 table: its shard files (from format.json, exact sizes)
        std::fs::create_dir_all(m.join("ngram-c8b")).unwrap();
        std::fs::write(
            m.join("ngram-c8b/format.json"),
            r#"{"format": "fmt2-ngram-c8-block-v1", "records_per_block": 31, "shards": [{"file": "ngram-c8b-000.bin", "rows": 3}]}"#,
        )
        .unwrap();
        std::fs::write(m.join("ngram-c8b/ngram-c8b-000.bin"), [0u8; 200]).unwrap();
        let r = check_model(&m);
        assert!(r.errors.iter().any(|e| e.contains("ngram-c8b-000.bin is only 200 bytes")), "{r:?}");
        assert!(r.errors.iter().any(|e| e.contains("ngram-c8b-tiers/resident.bin")), "{r:?}");
        std::fs::remove_dir_all(m.join("ngram-c8b")).unwrap();

        // --model wins over the environment; the environment is used without --model; the default without both
        let other = tmp.join("Other");
        std::fs::create_dir_all(&other).unwrap();
        let nope = tmp.join("nope");
        let never = || -> Option<PathBuf> { panic!("not asked when --model or the environment names one") };
        let p = find_with(Some(&m), Some(&other), never).unwrap().unwrap();
        assert_eq!(p.model_dir, m);
        assert_eq!(find_with(None, Some(&other), never).unwrap().unwrap().model_dir, other);
        assert_eq!(find_with(None, None, || Some(m.clone())).unwrap().unwrap().model_dir, m);
        // a symbolic link to the model folder stays the link (its name is the published model's), and checks through it
        let link = tmp.join(micrinf_models::DEFAULT.name());
        std::os::unix::fs::symlink(&m, &link).unwrap();
        assert_eq!(find_with(Some(&link), None, never).unwrap().unwrap().model_dir, link);
        assert_eq!(check_model(&link).errors.len(), check_model(&m).errors.len());
        assert_eq!(find_with(None, None, || None).unwrap(), None);
        assert!(find_with(Some(&nope), None, || Some(m.clone())).is_err());
        let e = no_model();
        assert!(e.contains("download --repo") && e.contains("--model") && e.contains(MODEL_ENV), "{e}");
        assert!(e.contains(&format!("{} ", micrinf_models::DEFAULT.repo)) && e.contains("(recommended)"), "{e}");
        #[cfg(target_os = "macos")]
        for m in micrinf_models::MODELS {
            assert_eq!(e.contains(&format!("download --repo {} ", m.repo)), m.available, "{e}");
        }
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

#[cfg(test)]
mod store_size_tests {
    use super::*;

    /// index.npy of `(offset, size)` records as the store writer saves it (numpy 1.0 header, structured dtype)
    fn write_index(path: &Path, recs: &[(i64, i64)]) {
        let descr = "[('layer', '<i4'), ('expert', '<i4'), ('format', '<i4'), ('pad', '<i4'), ('offset', '<i8'), ('size', '<i8')]";
        let mut h = format!("{{'descr': {descr}, 'fortran_order': False, 'shape': ({},), }}", recs.len());
        while (10 + h.len() + 1) % 64 != 0 {
            h.push(' ');
        }
        h.push('\n');
        let mut b = b"\x93NUMPY\x01\x00".to_vec();
        b.extend_from_slice(&(h.len() as u16).to_le_bytes());
        b.extend_from_slice(h.as_bytes());
        for (i, &(o, n)) in recs.iter().enumerate() {
            for v in [0i32, i as i32, 64, 0] {
                b.extend_from_slice(&v.to_le_bytes());
            }
            b.extend_from_slice(&o.to_le_bytes());
            b.extend_from_slice(&n.to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    fn experts_bin_error(dir: &Path) -> bool {
        check_model(dir).errors.iter().any(|e| e.contains("experts.bin is only"))
    }

    #[test]
    fn experts_bin_size_from_the_index() {
        let dir = std::env::temp_dir().join(format!("micrinf-store-size-{}", std::process::id()));
        let st = dir.join("d4p-rows4");
        std::fs::create_dir_all(&st).unwrap();
        // records not in file order; the store ends at 5 GiB + 4 KiB, above the 4 GiB floor (a 9.99 GB store passes
        // the same way)
        let end = (5i64 << 30) + 4096;
        write_index(&st.join("index.npy"), &[(1 << 30, 4096), (end - 4096, 4096), (0, 4096)]);
        assert_eq!(expert_store_bytes(&st.join("index.npy")), Some(end as u64));
        let f = std::fs::File::create(st.join("experts.bin")).unwrap();
        f.set_len(end as u64).unwrap(); // sparse
        assert!(!experts_bin_error(&dir), "a complete store under 10 GB passes");
        f.set_len(end as u64 - 1).unwrap();
        assert!(experts_bin_error(&dir), "a truncated store fails");
        // an unreadable index: the floor (4 GiB) applies
        std::fs::write(st.join("index.npy"), b"junk").unwrap();
        assert_eq!(expert_store_bytes(&st.join("index.npy")), None);
        f.set_len(4 << 30).unwrap();
        assert!(!experts_bin_error(&dir));
        f.set_len((4 << 30) - 1).unwrap();
        assert!(experts_bin_error(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// An index of an older version beside a newer experts.bin (or store.json) is refused with a re-download hint.
    #[test]
    fn expert_store_parts_must_agree() {
        let dir = std::env::temp_dir().join(format!("micrinf-store-match-{}", std::process::id()));
        let st = dir.join("d4p-rows4");
        std::fs::create_dir_all(&st).unwrap();
        let end = (5i64 << 30) + 4096;
        write_index(&st.join("index.npy"), &[(0, 4096), (end - 4096, 4096)]);
        let f = std::fs::File::create(st.join("experts.bin")).unwrap();
        f.set_len(end as u64).unwrap();
        let mismatch = |d: &Path| check_model(d).errors.iter().any(|e| e.contains("does not match itself"));
        assert!(!mismatch(&dir));
        std::fs::write(st.join("store.json"), format!("{{\"total_bytes\": {end}}}")).unwrap();
        assert!(!mismatch(&dir));
        // the newer experts.bin is larger than the old index's records
        f.set_len(end as u64 + 4096).unwrap();
        assert!(mismatch(&dir));
        f.set_len(end as u64).unwrap();
        // store.json of another version
        std::fs::write(st.join("store.json"), format!("{{\"total_bytes\": {}}}", end + 4096)).unwrap();
        assert!(mismatch(&dir));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
