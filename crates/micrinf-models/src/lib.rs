//! The published models, and which model to start: one place for the `micrinf` CLI, the server and the Mac app.
//!
//! Without `--model` or `$MICRINF_MODEL`, the model to start is ([`start_dir`]):
//!   1. the folder remembered as the default (`model_dir` in the app's settings file, [`settings_path`]: the app's
//!      model choice and the CLI's first-run choice both write it), while the folder exists and any managed download is complete;
//!   2. else a published model fully downloaded in [`models_dir`] (the app's models folder; the default model
//!      first), which is then remembered;
//!   3. else none: the caller asks which model to download (the app's first-run panel, the CLI in a terminal) or
//!      says how to download one. Nothing is downloaded without that choice.
use std::path::{Path, PathBuf};

pub mod family;
pub mod ocr;
pub mod one_model;
pub mod update;

pub use family::{family_of, Family, Profile};

/// Micrinf's home directory (`$MICRINF_HOME`, else `~/.micrinf`): models/, the app's settings, the server's state.
pub const HOME_ENV: &str = "MICRINF_HOME";
/// The model directory to use instead of the remembered one (`--model` wins over it).
pub const MODEL_ENV: &str = "MICRINF_MODEL";
/// The app's settings file instead of `<home>/app.json`.
pub const SETTINGS_ENV: &str = "MICRINF_APP_SETTINGS";
/// Linux: the models directory instead of `<home>/models`.
#[cfg(not(target_os = "macos"))]
pub const MODELS_DIR_ENV: &str = "MICRINF_MODELS_DIR";

/// A published model (a Hugging Face repository of the Micrinf organization).
#[derive(Debug, PartialEq)]
pub struct Model {
    pub repo: &'static str,
    /// the model family the lists and dialogs name it by, e.g. "Qwen4-35B-A3B" (the bits are `label`)
    pub family: &'static str,
    /// e.g. "3.8-bit": in the model lists, the menu bar item and the status line
    pub label: &'static str,
    /// about the memory it needs at a 64K context (GB); 0 = not stated
    pub memory_gb: f32,
    /// a few words after the numbers (English, Korean)
    pub note: (&'static str, &'static str),
    /// about the download size (`micrinf download` reports the exact total when it starts)
    pub bytes: u64,
    /// `d4p-rows4/experts.bin` (the app's memory estimate while the model is not downloaded)
    pub experts: u64,
    /// public on Hugging Face: offered for download. A model that is not (yet) is listed as coming soon and cannot be
    /// chosen for download; a copy already on this machine still runs.
    pub available: bool,
    /// the language modes its download offers ([`LangMode`]): [`KOREAN_ONLY`], or [`BOTH_MODES`] for a model with
    /// two output heads, none for a family without modes. A copy on this machine may be older: [`modes_in`] reads its files.
    pub heads: &'static [LangMode],
    /// a word that sets it apart in the lists (English, Korean)
    pub tag: Option<(&'static str, &'static str)>,
}

/// The language mode of a model with two output heads (lm heads):
///   * `korean` - head `a`: vocabulary A (148,104 tokens: Korean, English, code and common text); the default and a
///     little faster;
///   * `global` - head `full`: all 248,320 tokens (every language), ~3-5 % slower decode.
///
/// Only the chosen head's tensors are loaded. A model with one head has only `korean`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash)]
pub enum LangMode {
    #[default]
    Korean,
    Global,
}

/// The modes of a model with only the head `a`.
pub const KOREAN_ONLY: &[LangMode] = &[LangMode::Korean];
/// The modes of a model with both heads.
pub const BOTH_MODES: &[LangMode] = &[LangMode::Korean, LangMode::Global];

impl LangMode {
    pub const ALL: [LangMode; 2] = [LangMode::Korean, LangMode::Global];

    /// `korean` / `global`, and the lm head names `a` / `full` (`--lm-head`); any case.
    pub fn parse(s: &str) -> Option<LangMode> {
        match s.trim().to_ascii_lowercase().as_str() {
            "korean" | "a" => Some(LangMode::Korean),
            "global" | "full" => Some(LangMode::Global),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            LangMode::Korean => "korean",
            LangMode::Global => "global",
        }
    }

    /// The engine's name of the head (`a` / `full`).
    pub fn lm_head(self) -> &'static str {
        match self {
            LangMode::Korean => "a",
            LangMode::Global => "full",
        }
    }

    /// A few words on it (English, Korean).
    pub fn about(self) -> (&'static str, &'static str) {
        match self {
            LangMode::Korean => (
                "vocabulary tuned for Korean, English and code, slightly faster",
                "한국어·영어·코드에 맞춘 어휘, 조금 더 빠름",
            ),
            LangMode::Global => ("all languages, ~3-5 % slower", "모든 언어, 약 3-5 % 느림"),
        }
    }
}

impl std::str::FromStr for LangMode {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        LangMode::parse(s).ok_or_else(|| format!("mode {s:?}: expected korean or global (lm head a or full)"))
    }
}

impl std::fmt::Display for LangMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The folder of a model directory that holds its DFlash 2 draft model, when the download includes one.
pub const DRAFT_DIR: &str = "dflash2";

/// The DFlash 2 draft model inside the model in `dir` (`<dir>/dflash2/`: its `config.json` and a `.safetensors`
/// file), if there is one.
pub fn draft_in(dir: &Path) -> Option<PathBuf> {
    let d = dir.join(DRAFT_DIR);
    let weights = std::fs::read_dir(&d)
        .ok()?
        .flatten()
        .any(|e| e.path().extension().is_some_and(|x| x == "safetensors") && e.path().is_file());
    (weights && d.join("config.json").is_file()).then_some(d)
}

/// Estimate INT8 draft weights from the size of the 16-bit files. Follow HF cache links.
pub fn draft_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .filter_map(|p| p.metadata().ok().filter(|m| m.is_file()))
        .map(|m| m.len())
        .sum::<u64>()
        / 2
}

/// Fixed Metal allocations for the default 2048-row trellis prefill, excluding the KV-dependent
/// score matrix. The measured buffer delta is about 0.76 GB (4096 KV slots, prefill on vs off).
pub const TRELLIS_PREFILL_BYTES: u64 = 750_000_000;

/// The language modes the model in `dir` offers, from its files: `global` when `dense-remote.safetensors` holds the
/// full-vocabulary head (C5 or C8 rescore plus S1). Only the file's header is read.
pub fn modes_in(dir: &Path) -> &'static [LangMode] {
    if family_of(dir) == Family::MuseGlimmer {
        return &[];
    }
    if has_full_head(&dir.join("dense-remote.safetensors")) {
        BOTH_MODES
    } else {
        KOREAN_ONLY
    }
}

/// The JSON header of a safetensors file (None: unreadable, or over 64 MB).
fn safetensors_header(file: &Path) -> Option<Vec<u8>> {
    use std::io::Read;
    let mut f = std::fs::File::open(file).ok()?;
    let mut n = [0u8; 8];
    f.read_exact(&mut n).ok()?;
    let n = u64::from_le_bytes(n);
    if n > 64 << 20 {
        return None;
    }
    let mut h = Vec::with_capacity(n as usize);
    f.take(n).read_to_end(&mut h).ok()?;
    Some(h)
}

fn has_full_head(file: &Path) -> bool {
    let Some(h) = safetensors_header(file) else { return false };
    let has = |key: &[u8]| h.windows(key.len()).any(|w| w == key);
    (has(b"\"lm_head_full.c8_words\"") || has(b"\"lm_head_full.c5_words\"")) && has(b"\"lm_head_full.s1_words\"")
}

/// The lm heads in a model's `dense-remote.safetensors` as the Metal engine loads them in `mode` (the mode the model
/// runs with, [`effective_mode`]): bytes excluded from the GPU arena (unused head and, on Mac, streamed embeddings) and
/// whether the selected head is trellis (its stage 1 `.s1_*` is in the file: no 4-bit copy `lm_head-q4.bin`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DenseHeads {
    pub unloaded: u64,
    pub trellis: bool,
}

/// [`DenseHeads`] of the model in `dir` (None: no readable dense file).
pub fn dense_heads(dir: &Path, mode: LangMode) -> Option<DenseHeads> {
    let h = safetensors_header(&dir.join("dense-remote.safetensors"))?;
    let v: serde_json::Value = serde_json::from_slice(&h).ok()?;
    let (used, other) = match effective_mode(mode, dir) {
        LangMode::Korean => ("lm_head.", "lm_head_full."),
        LangMode::Global => ("lm_head_full.", "lm_head."),
    };
    let mut d = DenseHeads { unloaded: 0, trellis: false };
    for (name, t) in v.as_object()? {
        if name.starts_with(other) || (cfg!(target_os = "macos") && name.starts_with("model.embed_tokens.")) {
            let off = t.get("data_offsets")?.as_array()?;
            let (a, b) = (off.first()?.as_u64()?, off.get(1)?.as_u64()?);
            d.unloaded = d.unloaded.checked_add(b.checked_sub(a)?)?;
        } else if name.strip_prefix(used) == Some("s1_words") {
            d.trellis = true;
        }
    }
    Some(d)
}

/// Rows of a C8 n-gram store's resident tier kept in memory (micrinf-engine `engine::ngram::C8_RESIDENT_ROWS`;
/// `MICRINF_NGRAM_RESIDENT_ROWS` changes it).
pub const C8_RESIDENT_ROWS: u64 = 3_030_303;

/// Host memory of the resident n-gram tier of a model with a C8 n-gram store (`ngram-c8b/`): the kept rows (records
/// of 132 bytes, or as format.json says) and their ids, at most `ngram-c8b-tiers/`'s rows, and the row index over the whole table (64 bytes per
/// 448 rows). None: no C8 store.
pub fn c8_ngram_resident(dir: &Path) -> Option<u64> {
    let format = std::fs::read(dir.join("ngram-c8b/format.json")).ok()?;
    let format: serde_json::Value = serde_json::from_slice(&format).ok()?;
    let total = format.get("rows_total")?.as_u64()?;
    let record = format.get("record_bytes").and_then(|v| v.as_u64()).unwrap_or(132);
    // resident-ids.npy: int32 ids after the npy header (128 bytes in the published stores)
    let ids =
        std::fs::metadata(dir.join("ngram-c8b-tiers/resident-ids.npy")).map_or(0, |m| m.len().saturating_sub(128));
    let budget = std::env::var("MICRINF_NGRAM_RESIDENT_ROWS").ok().and_then(|v| v.parse().ok());
    Some((ids / 4).min(budget.unwrap_or(C8_RESIDENT_ROWS)) * (record + 4) + total.div_ceil(448) * 64)
}

/// The mode a model in `dir` runs with when `want` is asked for: `want` if the model offers it, else `korean`.
pub fn effective_mode(want: LangMode, dir: &Path) -> LangMode {
    if modes_in(dir).contains(&want) {
        want
    } else {
        LangMode::Korean
    }
}

/// The family of the published Qwen4 models.
const FAMILY_QWEN4: &str = "Qwen4-35B-A3B";
/// The family of the published Muse Glimmer model (its own engine and server path, see [`family`]).
const FAMILY_MUSE: &str = "Muse-Glimmer-1.5-30B";

/// The published models; the first is the default and the recommended one. Lists show them by bits.
#[cfg(target_os = "macos")]
pub const MODELS: &[Model] = &[
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac",
        label: "3.8-bit",
        memory_gb: 22.0,
        note: ("the default", "기본"),
        bytes: 45_734_000_000,
        experts: 16_549_984_768,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac",
        label: "2.5-bit",
        memory_gb: 15.0,
        note: ("small, all languages", "작은 모델 · 모든 언어"),
        bytes: 38_699_000_000,
        experts: 10_304_993_792,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Mac",
        label: "1.9-bit",
        memory_gb: 13.0,
        note: ("smallest, lower quality", "가장 작은 모델 · 품질이 낮음"),
        bytes: 24_624_000_000,
        experts: 7_803_943_424,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac",
        label: "5.2-bit",
        memory_gb: 27.5,
        note: ("48 GB+ Macs, closer to the original", "48 GB 이상 Mac, 원본에 더 가까움"),
        bytes: 51_354_000_000,
        experts: 22_169_958_912,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    // Muse Glimmer: three editions of the same model (the sizes are estimates until the packages are published); the
    // first is the one to choose without a reason for another
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Mac",
        label: "2.8-bit",
        memory_gb: 16.5,
        note: (
            "the default Muse, balanced; every token uses the whole model: needs much more computation and memory bandwidth than the Qwen4 models; starts with a 256K context (about 18 GB)",
            "Muse 기본 · 균형. 토큰마다 모델 전체를 사용합니다. Qwen4 모델보다 연산량과 메모리 대역폭이 훨씬 많이 필요합니다. 기본 문맥 256K (메모리 약 18 GB)",
        ),
        bytes: 12_110_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac",
        label: "2.5-bit",
        memory_gb: 15.5,
        note: (
            "smaller and faster; every token uses the whole model: needs much more computation and memory bandwidth than the Qwen4 models; starts with a 256K context (about 17 GB)",
            "작고 빠름. 토큰마다 모델 전체를 사용합니다. Qwen4 모델보다 연산량과 메모리 대역폭이 훨씬 많이 필요합니다. 기본 문맥 256K (메모리 약 17 GB)",
        ),
        bytes: 11_310_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-3.1bit-Mac",
        label: "3.1-bit",
        memory_gb: 17.5,
        note: (
            "closest to the original; every token uses the whole model: needs much more computation and memory bandwidth than the Qwen4 models; starts with a 256K context (about 19 GB)",
            "원본에 가장 가까움. 토큰마다 모델 전체를 사용합니다. Qwen4 모델보다 연산량과 메모리 대역폭이 훨씬 많이 필요합니다. 기본 문맥 256K (메모리 약 19 GB)",
        ),
        bytes: 13_130_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
];
/// Linux (the CUDA engine): the published models packaged for the CUDA engine (the first is the default).
#[cfg(not(target_os = "macos"))]
pub const MODELS: &[Model] = &[
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda",
        label: "3.8-bit",
        memory_gb: 0.0,
        note: ("the default", "기본"),
        bytes: 44_035_895_696,
        experts: 16_549_984_768,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda",
        label: "2.5-bit",
        memory_gb: 0.0,
        note: ("small", "작음"),
        bytes: 37_000_738_166,
        experts: 10_304_993_792,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-1.9bit-Cuda",
        label: "1.9-bit",
        memory_gb: 0.0,
        note: ("the smallest, lower quality", "가장 작음 · 품질이 낮음"),
        bytes: 34_167_519_627,
        experts: 7_803_943_424,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    Model {
        family: FAMILY_QWEN4,
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Cuda",
        label: "5.2-bit",
        memory_gb: 0.0,
        note: ("closer to the original", "원본에 더 가까움"),
        bytes: 49_655_865_566,
        experts: 22_169_958_912,
        available: true,
        heads: BOTH_MODES,
        tag: None,
    },
    // Muse Glimmer: three editions with their v5 pack (smaller codes for most layer matrices) and the draft's re-encodes,
    // resident on the GPU with the DFlash2 draft (the sizes are estimates until the packages are published); the first
    // fits a 10 GB GPU
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.5bit-Cuda",
        label: "2.5-bit",
        memory_gb: 0.0,
        note: (
            "the default Muse; every token uses the whole model; fits a 10 GB GPU with its DFlash2 draft",
            "Muse 기본. 토큰마다 모델 전체를 사용합니다. DFlash2 초안과 함께 10 GB GPU에 들어갑니다",
        ),
        bytes: 11_310_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-2.8bit-Cuda",
        label: "2.8-bit",
        memory_gb: 0.0,
        note: (
            "balanced; every token uses the whole model; for GPUs of 12 GB and more",
            "균형. 토큰마다 모델 전체를 사용합니다. 12 GB 이상 GPU",
        ),
        bytes: 12_110_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
    Model {
        family: FAMILY_MUSE,
        repo: "Micrinf/Muse-Glimmer-1.5-30B-Trellis-3.1bit-Cuda",
        label: "3.1-bit",
        memory_gb: 0.0,
        note: (
            "closest to the original; every token uses the whole model; for GPUs of 12 to 16 GB and more",
            "원본에 가장 가까움. 토큰마다 모델 전체를 사용합니다. 12–16 GB 이상 GPU",
        ),
        bytes: 13_130_000_000,
        experts: 0,
        available: true,
        heads: &[],
        tag: Some(("Dense Model", "Dense Model")),
    },
];

/// The default model (the first of [`MODELS`]).
pub const DEFAULT: &Model = &MODELS[0];

/// The model to recommend on a machine with `physical` bytes of memory (0: unknown): the default, on smaller Macs the
/// largest that fits.
fn recommended_for(physical: u64) -> &'static Model {
    let label = match physical >> 30 {
        _ if physical == 0 || cfg!(not(target_os = "macos")) => DEFAULT.label,
        32.. => DEFAULT.label,
        24.. => "2.5-bit",
        _ => "1.9-bit",
    };
    MODELS.iter().find(|m| m.family == DEFAULT.family && m.label == label && m.available).unwrap_or(DEFAULT)
}

/// The model to recommend on this machine.
pub fn recommended() -> &'static Model {
    static R: std::sync::OnceLock<&Model> = std::sync::OnceLock::new();
    R.get_or_init(|| recommended_for(physical_memory()))
}

#[cfg(target_os = "macos")]
fn physical_memory() -> u64 {
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output();
    out.ok().and_then(|o| String::from_utf8_lossy(&o.stdout).trim().parse().ok()).unwrap_or(0)
}
#[cfg(not(target_os = "macos"))]
fn physical_memory() -> u64 {
    0
}

impl Model {
    /// The folder name (the repository's name).
    pub fn name(&self) -> &'static str {
        self.repo.rsplit('/').next().unwrap_or(self.repo)
    }
    /// Where `micrinf download` puts it: `<models dir>/<name>`.
    pub fn dir(&self) -> PathBuf {
        models_dir().join(self.name())
    }
    /// Is this the model to recommend on this machine ([`recommended`])?
    pub fn is_recommended(&self) -> bool {
        self.repo == recommended().repo
    }
    /// The name every list and dialog shows: "Qwen4-35B-A3B-3.8bit".
    pub fn display_name(&self) -> String {
        format!("{}-{}", self.family, self.label.replace("-bit", "bit"))
    }
    /// The download size in whole GB.
    pub fn disk_gb(&self) -> u64 {
        (self.bytes as f64 / 1e9).round() as u64
    }
    /// One line: size on disk, memory, note (`micrinf download --help`, the CLI's model list).
    pub fn about(&self) -> String {
        let mut s = format!("{}: about {} GB on disk", self.display_name(), self.disk_gb());
        if self.memory_gb > 0.0 {
            s += &format!(", about {} GB of memory at 64K", gb(self.memory_gb));
        }
        s += &format!(", {}", self.note.0);
        if let Some((tag, _)) = self.tag {
            s += &format!(", {tag}");
        }
        if self.heads.len() > 1 {
            s += ", language modes korean and global";
        }
        if !self.available {
            s += " (coming soon)";
        }
        s
    }
}

/// A memory size: `15.5` -> "15.5", `22.0` -> "22".
pub fn gb(v: f32) -> String {
    if v.fract() == 0.0 {
        format!("{:.0}", v)
    } else {
        format!("{:.1}", v)
    }
}

/// The models by bits, the default family first (the order of every list).
pub fn by_bits() -> Vec<&'static Model> {
    let mut v: Vec<&Model> = MODELS.iter().collect();
    let other = |m: &Model| m.family != DEFAULT.family;
    v.sort_by(|a, b| other(a).cmp(&other(b)).then(bits(a).total_cmp(&bits(b))));
    v
}

fn bits(m: &Model) -> f32 {
    m.label.trim_end_matches("-bit").parse().unwrap_or(0.0)
}

/// A published model by its repository.
pub fn by_repo(repo: &str) -> Option<&'static Model> {
    MODELS.iter().find(|m| m.repo == repo)
}

/// The published model a folder holds, by its name.
pub fn known(dir: &Path) -> Option<&'static Model> {
    MODELS.iter().find(|m| dir.file_name().is_some_and(|n| n == m.name()))
}

fn env_dir(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).filter(|p| !p.is_empty()).map(PathBuf::from)
}

fn user_home() -> PathBuf {
    env_dir("HOME").unwrap_or_else(|| PathBuf::from("/tmp"))
}

/// `$MICRINF_HOME`, else `~/.micrinf`.
pub fn home() -> PathBuf {
    env_dir(HOME_ENV).unwrap_or_else(|| user_home().join(".micrinf"))
}

/// The models directory (`micrinf download`, the app's model table): the app's setting `models_dir` (Settings › Models
/// folder) when it is set, else [`default_models_dir`]. Linux: `$MICRINF_MODELS_DIR` overrides both (e.g. the model on
/// a fast local disk, the binaries and settings in a home on a network drive). A model folder in it may be a symbolic
/// link to the files elsewhere.
pub fn models_dir() -> PathBuf {
    #[cfg(not(target_os = "macos"))]
    if let Some(d) = env_dir(MODELS_DIR_ENV) {
        return d;
    }
    settings().as_ref().and_then(models_dir_in).unwrap_or_else(default_models_dir)
}

/// `<home>/models`: the models directory unless the settings name another.
pub fn default_models_dir() -> PathBuf {
    home().join("models")
}

/// The models directory a settings file names (`models_dir`; `~/` is the user's home), if any.
pub fn models_dir_in(settings: &serde_json::Value) -> Option<PathBuf> {
    let d = settings.get("models_dir")?.as_str()?.trim();
    if d.is_empty() {
        return None;
    }
    Some(match d.strip_prefix("~/") {
        Some(rest) => user_home().join(rest),
        None => PathBuf::from(d),
    })
}

/// The language mode to start with when none is given (`--mode`) or remembered by the chat (`/mode`): the app's
/// setting `lang_mode` when the settings file has one (the user's last choice), else [`system_lang_mode`].
pub fn default_lang_mode() -> LangMode {
    settings()
        .and_then(|v| v.get("lang_mode").and_then(|m| m.as_str()).and_then(LangMode::parse))
        .unwrap_or_else(system_lang_mode)
}

/// The language mode for this Mac's language and region: `korean` when they are Korean ([`korean_locale`]), else
/// `global` (every language). Read once.
pub fn system_lang_mode() -> LangMode {
    static MODE: std::sync::OnceLock<LangMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let (languages, locale) = system_locale();
        if korean_locale(&languages, &locale) {
            LangMode::Korean
        } else {
            LangMode::Global
        }
    })
}

/// Korean: a preferred language that is Korean (`ko`, `ko-KR`, ...) or the region Korea (`en_KR`, `ko_KR`).
pub fn korean_locale(languages: &[String], locale: &str) -> bool {
    let ko = |s: &str| {
        let s = s.trim().to_ascii_lowercase();
        s == "ko" || s.starts_with("ko-") || s.starts_with("ko_")
    };
    let region_kr = |s: &str| {
        let s = s.trim().split(['.', '@']).next().unwrap_or("").to_ascii_uppercase();
        s.rsplit(['_', '-']).next().is_some_and(|r| r == "KR") && s.contains(['_', '-'])
    };
    languages.iter().any(|l| ko(l) || region_kr(l)) || ko(locale) || region_kr(locale)
}

/// The preferred languages and the locale: macOS's (`AppleLanguages`, `AppleLocale`), else `LC_ALL` / `LC_MESSAGES` /
/// `LANG`.
fn system_locale() -> (Vec<String>, String) {
    #[cfg(target_os = "macos")]
    {
        let read = |key: &str| {
            std::process::Command::new("/usr/bin/defaults")
                .args(["read", "-g", key])
                .stderr(std::process::Stdio::null())
                .output()
                .ok()
                .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
                .unwrap_or_default()
        };
        // a plist array: ( "en-KR", "ko-KR" )
        let languages: Vec<String> = read("AppleLanguages")
            .split(['(', ')', ',', '\n'])
            .map(|s| s.trim().trim_matches('"').to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let locale = read("AppleLocale").trim().to_string();
        if !languages.is_empty() || !locale.is_empty() {
            return (languages, locale);
        }
    }
    let env = ["LC_ALL", "LC_MESSAGES", "LANG"]
        .iter()
        .find_map(|v| std::env::var(v).ok().filter(|x| !x.is_empty()))
        .unwrap_or_default();
    (vec![], env)
}

/// The app's settings file, which also remembers the default model (`model_dir`): `$MICRINF_APP_SETTINGS`, else
/// `<home>/app.json`.
pub fn settings_path() -> PathBuf {
    env_dir(SETTINGS_ENV).unwrap_or_else(|| home().join("app.json"))
}

/// The app's settings file, if it reads.
pub fn settings() -> Option<serde_json::Value> {
    std::fs::read_to_string(settings_path()).ok().and_then(|t| serde_json::from_str(&t).ok())
}

/// The folder remembered as the default model (it may be gone).
pub fn remembered() -> Option<PathBuf> {
    let d = settings()?.get("model_dir")?.as_str()?.trim().to_string();
    (!d.is_empty()).then(|| PathBuf::from(d))
}

/// Remember `dir` as the default model, keeping the rest of the settings file (written whole, then renamed).
pub fn remember(dir: &Path) -> std::io::Result<()> {
    let p = settings_path();
    let mut v = match std::fs::read_to_string(&p) {
        Ok(t) => serde_json::from_str::<serde_json::Value>(&t).map_err(std::io::Error::other)?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::json!({}),
        Err(e) => return Err(e),
    };
    let Some(o) = v.as_object_mut() else { return Err(std::io::Error::other("the settings file is not an object")) };
    o.insert("model_dir".into(), dir.display().to_string().into());
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&v).unwrap_or_default())?;
    std::fs::rename(tmp, p)
}

/// A published Muse Glimmer edition whose `L<ll>.safetensors` files are slim: the matrices its v5 pack replaces are in the
/// pack only (`pack/` or `cuda/`, [`family::muse_pack_dir`]), so the folder needs the pack. Not the Mac's 2.5-bit edition:
/// its folders of 0.6 have every matrix and no pack, and stay complete.
pub fn ships_pack(model: &Model) -> bool {
    model.family == FAMILY_MUSE && (cfg!(not(target_os = "macos")) || model.label != "2.5-bit")
}

/// Files that distinguish the current editions from older downloads in the same repositories.
pub fn edition_files(model: &Model) -> &'static [&'static str] {
    #[cfg(not(target_os = "macos"))]
    if model.family == FAMILY_MUSE {
        // (the CUDA edition: the Mac edition's files; its pack is `cuda/` or `pack/`, see `ships_pack`)
        return &["config.json", "head.safetensors"];
    }
    #[cfg(not(target_os = "macos"))]
    return match model.label {
        // the mul1-C editions of the CUDA engine
        "1.9-bit" | "2.5-bit" => &["ngram-c8b/format.json", "embed-c8b/format.json"],
        "3.8-bit" | "5.2-bit" => &["ngram-c8b/format.json"],
        _ => &[],
    };
    #[cfg(target_os = "macos")]
    if model.family == FAMILY_MUSE {
        // (its own files: the labels of the other families' lists are bits as well)
        return &["config.json", "head.safetensors", "dflash2/config.json"];
    }
    #[cfg(target_os = "macos")]
    match model.label {
        "1.9-bit" | "2.5-bit" => &[
            "ngram-c8b/format.json",
            "dflash2/config.json",
            "dflash2/model.safetensors",
            "embed-c8b/format.json",
            "embed-c8b/embed-c8b.bin",
        ],
        "5.2-bit" => &["ngram-c8b/format.json", "dflash2/config.json", "dflash2/model.safetensors"],
        _ => &[],
    }
}

/// Packages that are no longer published (the 3-bit and 6-bit Mac models, the 6-bit CUDA model).
const RETIRED: &[&str] =
    &["Qwen4-35B-A3B-Trellis-3bit-Mac", "Qwen4-35B-A3B-Trellis-6bit-Mac", "Qwen4-35B-A3B-Trellis-6bit-Cuda"];

/// Retired packages must not be rediscovered as custom models, nor started from a remembered choice.
pub fn retired(dir: &Path) -> bool {
    dir.file_name().is_some_and(|n| RETIRED.iter().any(|r| n == *r))
}

/// Linux: a model folder of an earlier edition: it has files of the earlier layout (4-bit `lm_head` copy, FP8 / trellis
/// n-gram tables) and no C8 n-gram table. This version cannot read it. Never on macOS: the published Mac editions
/// have no such files, and an updated Mac folder may keep an old `lm_head-q4.bin` beside the current files.
pub fn earlier_edition(dir: &Path) -> bool {
    !cfg!(target_os = "macos")
        && !dir.join("ngram-c8b/format.json").is_file()
        && LEGACY_PATHS.iter().any(|p| dir.join(p).exists())
}

/// The folder is a published CUDA edition's own (its name is the repository's), so `micrinf download` brings it up to
/// date in place: the new files are fetched into it and the earlier layout's files removed afterwards. Not the retired
/// 6-bit package or a custom folder, which are never updated.
pub fn updates_in_place(dir: &Path) -> bool {
    !cfg!(target_os = "macos") && known(dir).is_some_and(|m| m.available && !edition_files(m).is_empty())
}

/// A full download is committed only after the CLI has verified all files.
pub const INSTALL_PENDING: &str = ".micrinf-download.pending";

/// Files of the earlier editions' layout (4-bit lm_head copy, FP8 / trellis n-gram tables): they mark a legacy folder,
/// and the new revisions do not contain them.
const LEGACY_FILES: &[&str] = &["ngram-trellis/format.json", "ngram-fp8/format.json", "lm_head-q4.bin"];
/// ... and what [`obsolete_files`] may delete.
const LEGACY_PATHS: &[&str] = &["lm_head-q4.bin", "ngram-trellis", "ngram-fp8", "ngram-tiers"];

/// Legacy packages share their repository name with the current edition (Linux: the 1.9 / 2.5 / 3.8 / 5.2-bit CUDA
/// editions). A completed update can still have the old files alongside the new ones.
pub fn needs_update(dir: &Path) -> bool {
    known(dir).is_some_and(|m| m.available && (cfg!(target_os = "macos") || !edition_files(m).is_empty()))
        && !dir.join("ngram-c8b/format.json").is_file()
        && LEGACY_FILES.iter().any(|f| dir.join(f).is_file())
}

/// Linux: the files of an earlier edition left in `dir` after an update (up to ~21 GB), as paths relative to `dir`:
/// only in the folder of a published CUDA edition whose current files are all there, and only the known legacy paths
/// (`lm_head-q4.bin`, `ngram-trellis/`, `ngram-fp8/`, `ngram-tiers/`) that the update did not bring. Empty on macOS and
/// for anything else.
pub fn obsolete_files(dir: &Path, listed: &std::collections::HashSet<&str>) -> Vec<String> {
    let Some(m) = known(dir).filter(|m| m.available && !edition_files(m).is_empty() && !cfg!(target_os = "macos"))
    else {
        return vec![];
    };
    if !edition_files(m).iter().all(|f| dir.join(f).is_file()) {
        return vec![];
    }
    let mut out = vec![];
    let mut stack: Vec<PathBuf> = LEGACY_PATHS.iter().map(|p| dir.join(p)).collect();
    while let Some(p) = stack.pop() {
        let Ok(md) = p.symlink_metadata() else { continue };
        if md.is_dir() {
            stack.extend(std::fs::read_dir(&p).into_iter().flatten().flatten().map(|e| e.path()));
        } else if let Some(rel) = p.strip_prefix(dir).ok().and_then(|r| r.to_str()) {
            if !listed.contains(rel) {
                out.push(rel.to_string());
            }
        }
    }
    out.sort();
    out
}

/// A download is half done: the marker of a full download (written before the first file, removed after the last,
/// so it also covers a stop inside `vision/`), or a `.part` file outside `vision/`.
pub fn pending(dir: &Path) -> bool {
    dir.join(INSTALL_PENDING).is_file() || has_part_files(dir)
}

/// A complete model folder: the main files are there and no download is half done (`.part` files).
pub fn is_complete(dir: &Path) -> bool {
    // (the OCR models are not a chat model)
    if retired(dir) || ocr::is_folder(dir) {
        return false;
    }
    if let Some(m) = known(dir) {
        if !edition_files(m).iter().all(|p| dir.join(p).is_file()) {
            return false;
        }
    }
    if family_of(dir) == Family::MuseGlimmer {
        return family::muse_complete(dir)
            && (!known(dir).is_some_and(ships_pack) || family::muse_pack_dir(dir).is_some());
    }
    let files = ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"];
    files.iter().all(|f| dir.join(f).is_file()) && !needs_update(dir) && !pending(dir)
}

/// `.part` files of the model's own download. The vision part is separate (`micrinf download --vision`): a stopped
/// one must not make a working model incomplete.
fn has_part_files(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => {
                    if !(d == dir && e.file_name() == micrinf_engine_common::vision::DIR) {
                        stack.push(e.path());
                    }
                }
                _ if e.path().extension().is_some_and(|x| x == "part") => return true,
                _ => {}
            }
        }
    }
    false
}

/// The folder of the vision part in a model folder.
pub use micrinf_engine_common::vision::DIR as VISION_DIR;

/// The vision part of a model folder (what lets the model take images): `ready` when the engine accepts it (the same
/// test as the engine's, `vision_in`), `partial` when `vision/` holds something else (a download that stopped),
/// else `missing`. It does not affect [`is_complete`] or [`download_state`].
pub fn vision_state(dir: &Path) -> &'static str {
    if micrinf_engine_common::vision::vision_in(dir).is_some() {
        "ready"
    } else if std::fs::read_dir(dir.join(micrinf_engine_common::vision::DIR)).is_ok_and(|mut r| r.next().is_some()) {
        "partial"
    } else {
        "missing"
    }
}

/// The local folder size is not a reliable progress counter during a repository upgrade.
/// Only the downloader knows the hashes and resumable ranges for the current remote revision.
pub fn download_state(dir: &Path) -> &'static str {
    if is_complete(dir) {
        "ready"
    } else if pending(dir) {
        "partial"
    } else if needs_update(dir) {
        "legacy"
    } else if dir.join("dense-remote.safetensors").exists() || dir.join("d4p-rows4/experts.bin").exists() {
        "partial"
    } else {
        "missing"
    }
}

/// Bytes already in `dir` (a partial download to resume). A `.part` downloaded in ranges has its full length from
/// the start (sparse), so a file counts the blocks written, if fewer than its length.
pub fn dir_bytes(dir: &Path) -> u64 {
    use std::os::unix::fs::MetadataExt;
    let mut n = 0;
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                Ok(t) if t.is_file() => {
                    if let Ok(m) = e.metadata() {
                        n += m.len().min(m.blocks() * 512);
                    }
                }
                _ => {}
            }
        }
    }
    n
}

/// The model to start, found in `models` (the models directory) with `remembered` as the default: see the module
/// documentation. The bool says the folder is not the remembered one (remember it).
pub fn choose_in(models: &Path, remembered: Option<&Path>) -> Option<(PathBuf, bool)> {
    // a same-name folder of an earlier edition stays here: it is updated in place, and the checks below ask for that
    if let Some(r) = remembered.filter(|r| r.is_dir() && !retired(r) && (updates_in_place(r) || !earlier_edition(r))) {
        // Keep a custom folder selectable, but never auto-start a mixed or incomplete managed package.
        if r.join(INSTALL_PENDING).exists() || (known(r).is_some_and(|m| m.available) && !is_complete(r)) {
            return None;
        }
        return Some((r.to_path_buf(), false));
    }
    // the default first, then the others in the table's order (one that is not offered yet runs too)
    MODELS.iter().map(|m| models.join(m.name())).find(|d| is_complete(d)).map(|d| (d, true))
}

/// The model to start without `--model` / `$MICRINF_MODEL`: the remembered one, else an installed one (remembered from
/// now on), else `None` (ask, or say how to download one).
pub fn start_dir() -> Option<PathBuf> {
    let (dir, new) = choose_in(&models_dir(), remembered().as_deref())?;
    if new {
        // best effort: the next start finds it again anyway
        let _ = remember(&dir);
    }
    Some(dir)
}

/// The model offered first when none is downloaded: the remembered one when it is a published model that can be
/// downloaded (a download to resume), else the default.
pub fn suggested(remembered: Option<&Path>) -> &'static Model {
    remembered.and_then(known).filter(|m| m.available).unwrap_or(recommended())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-models-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    /// A folder with the files [`is_complete`] looks for (empty).
    fn fake_model(dir: &Path) {
        for f in ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"] {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::write(dir.join(f), b"x").unwrap();
        }
    }

    /// The files of the current edition of `m` (empty).
    fn fake_edition(dir: &Path, m: &Model) {
        for f in edition_files(m) {
            std::fs::create_dir_all(dir.join(f).parent().unwrap()).unwrap();
            std::fs::write(dir.join(f), b"x").unwrap();
        }
    }

    /// Linux: a folder of an updated CUDA edition (1.9 / 2.5 / 3.8 / 5.2-bit) with the earlier layout's files is "legacy";
    /// with the new files it is ready; the earlier files are then offered for deletion, nothing else.
    #[cfg(not(target_os = "macos"))]
    #[test]
    fn legacy_cuda_folders() {
        let root = tmp("legacy-cuda");
        let none = std::collections::HashSet::new();
        for m in MODELS.iter().filter(|m| m.family == FAMILY_QWEN4) {
            let d = root.join(m.name());
            fake_model(&d);
            assert_ne!(download_state(&d), "legacy", "{}: no legacy marker yet", m.label);
            // the earlier layouts: 4-bit lm_head copy, trellis n-gram (2.5) or FP8 n-gram + tiers (3.8 / 5.2)
            std::fs::write(d.join("lm_head-q4.bin"), b"old").unwrap();
            for f in ["ngram-trellis/ngram-t6-00.bin", "ngram-fp8/ngram-fp8-00.safetensors", "ngram-tiers/resident.bin"]
            {
                std::fs::create_dir_all(d.join(f).parent().unwrap()).unwrap();
                std::fs::write(d.join(f), b"old").unwrap();
            }
            std::fs::write(d.join("ngram-trellis/format.json"), b"{}").unwrap();
            assert!(needs_update(&d) && !is_complete(&d));
            assert_eq!(download_state(&d), "legacy", "{}", m.label);
            assert!(choose_in(&root, Some(&d)).is_none(), "a legacy folder is not started without asking");
            assert!(obsolete_files(&d, &none).is_empty(), "nothing is deleted before the new files are there");
            // the update arrives (the old files are still alongside)
            fake_edition(&d, m);
            assert_eq!(download_state(&d), "ready", "{}", m.label);
            assert!(!needs_update(&d));
            let old = obsolete_files(&d, &none);
            assert!(old.contains(&"lm_head-q4.bin".to_string()), "{old:?}");
            assert!(old.contains(&"ngram-fp8/ngram-fp8-00.safetensors".to_string()), "{old:?}");
            assert!(old
                .iter()
                .all(|p| !p.starts_with("d4p-rows4") && !p.starts_with("ngram-c8b") && !p.starts_with("tokenizer")));
            assert_eq!(old.len(), 5, "{old:?}");
            // a file the new revision lists is kept
            let listed: std::collections::HashSet<&str> = ["ngram-tiers/resident.bin"].into_iter().collect();
            assert!(!obsolete_files(&d, &listed).contains(&"ngram-tiers/resident.bin".to_string()));
            // a partial download is not ready
            std::fs::write(d.join(INSTALL_PENDING), b"").unwrap();
            assert_eq!(download_state(&d), "partial");
        }
        // a folder that is not a published edition is never touched
        let other = root.join("my-model");
        fake_model(&other);
        std::fs::write(other.join("lm_head-q4.bin"), b"x").unwrap();
        fake_edition(&other, &MODELS[0]);
        assert!(obsolete_files(&other, &none).is_empty() && !needs_update(&other));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The vision part has a state of its own: a stopped download of it never makes a working model incomplete, and a
    /// full download that stops inside `vision/` stays resumable (its marker is still there).
    #[test]
    fn vision_part_is_separate() {
        let root = tmp("vision");
        let m = &MODELS[0];
        let d = root.join(m.name());
        fake_model(&d);
        fake_edition(&d, m);
        assert_eq!((vision_state(&d), download_state(&d)), ("missing", "ready"));
        // stopped inside the vision files: the model is still complete, the part is partial
        std::fs::create_dir_all(d.join("vision")).unwrap();
        std::fs::write(d.join("vision/vision.safetensors.part"), b"x").unwrap();
        std::fs::write(d.join("vision/vision.safetensors.part.ranges"), b"x").unwrap();
        assert_eq!((vision_state(&d), download_state(&d)), ("partial", "ready"));
        assert!(is_complete(&d) && !pending(&d));
        assert_eq!(choose_in(&root, Some(&d)), Some((d.clone(), false)));
        // ready exactly when the engine accepts the folder
        std::fs::write(d.join("vision/config.json"), b"{}").unwrap();
        assert_eq!(vision_state(&d), "partial");
        std::fs::write(d.join("vision/vision.safetensors"), b"x").unwrap();
        assert_eq!(vision_state(&d), "ready");
        assert!(micrinf_engine_common::vision::vision_in(&d).is_some());
        // a part file elsewhere still means a half done download of the model
        std::fs::write(d.join("d4p-rows4/experts.bin.part"), b"x").unwrap();
        assert!(!is_complete(&d) && pending(&d));
        std::fs::remove_file(d.join("d4p-rows4/experts.bin.part")).unwrap();
        // a full download that stopped inside vision/: the marker says so
        std::fs::write(d.join(INSTALL_PENDING), b"").unwrap();
        assert_eq!(download_state(&d), "partial");
        assert!(choose_in(&root, Some(&d)).is_none());
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Muse Glimmer's image part is one file with no config beside it: that is "ready"; a stopped download is not.
    #[test]
    fn muse_image_part_is_one_file() {
        let d = tmp("muse-vision");
        std::fs::create_dir_all(d.join("vision")).unwrap();
        assert_eq!(vision_state(&d), "missing");
        std::fs::write(d.join("vision/vision-codes.safetensors.part"), b"x").unwrap();
        assert_eq!(vision_state(&d), "partial");
        std::fs::write(d.join("vision/vision-codes.safetensors"), b"x").unwrap();
        assert_eq!(vision_state(&d), "ready");
        let _ = std::fs::remove_dir_all(&d);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn upgrade_and_resume_before_autostart() {
        let root = tmp("upgrade");
        for m in MODELS.iter().filter(|m| m.available) {
            let d = root.join(m.name());
            fake_model(&d);
            std::fs::write(d.join("lm_head-q4.bin"), b"legacy").unwrap();
            assert_eq!(download_state(&d), "legacy");
            assert!(choose_in(&root, Some(&d)).is_none());
            std::fs::write(d.join(INSTALL_PENDING), b"").unwrap();
            for f in edition_files(m).iter().copied().chain(["ngram-c8b/format.json"]) {
                let file = d.join(f);
                std::fs::create_dir_all(file.parent().unwrap()).unwrap();
                std::fs::write(file, b"current").unwrap();
            }
            assert_eq!(download_state(&d), "partial");
            assert!(choose_in(&root, Some(&d)).is_none());
            std::fs::remove_file(d.join(INSTALL_PENDING)).unwrap();
            assert_eq!(download_state(&d), "ready");
            assert_eq!(choose_in(&root, Some(&d)), Some((d.clone(), false)));
            assert!(d.join("lm_head-q4.bin").exists());
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    /// A same-name folder of an earlier edition is updated in place: it is never skipped for another model, never
    /// "retired"; the retired 6-bit folder and custom folders are not updated. On macOS nothing is an earlier edition.
    #[test]
    fn same_name_legacy_folder_is_updated_in_place() {
        let root = tmp("in-place");
        let legacy = |d: &Path| {
            fake_model(d);
            std::fs::write(d.join("lm_head-q4.bin"), b"old").unwrap();
        };
        #[cfg(not(target_os = "macos"))]
        {
            // another model is complete: a remembered legacy folder must not silently switch to it
            let other = MODELS.iter().find(|m| m.available && !edition_files(m).is_empty()).unwrap();
            let cur = MODELS.iter().filter(|m| m.available && !edition_files(m).is_empty()).nth(1).unwrap();
            fake_model(&root.join(cur.name()));
            fake_edition(&root.join(cur.name()), cur);
            assert!(is_complete(&root.join(cur.name())));
            let d = root.join(other.name());
            legacy(&d);
            assert!(earlier_edition(&d) && updates_in_place(&d) && !retired(&d));
            assert_eq!(choose_in(&root, Some(&d)), None);
            // the retired 6-bit folder and a custom folder are not updated
            let six = root.join("Qwen4-35B-A3B-Trellis-6bit-Cuda");
            legacy(&six);
            let custom = root.join("custom");
            legacy(&custom);
            assert!(!updates_in_place(&six) && !updates_in_place(&custom));
            assert!(earlier_edition(&custom));
        }
        #[cfg(target_os = "macos")]
        for m in MODELS.iter().filter(|m| m.available) {
            let d = root.join(m.name());
            legacy(&d);
            assert!(!earlier_edition(&d) && !updates_in_place(&d), "{}", m.label);
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn linked_draft_has_the_same_cost() {
        let root = tmp("linked-draft");
        let d = root.join(DRAFT_DIR);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), b"{}").unwrap();
        std::fs::write(root.join("blob"), [0u8; 256]).unwrap();
        std::os::unix::fs::symlink(root.join("blob"), d.join("model.safetensors")).unwrap();
        assert_eq!(draft_bytes(&draft_in(&root).unwrap()), 128);
        std::fs::remove_file(root.join("blob")).unwrap();
        assert!(draft_in(&root).is_none());
        std::fs::remove_dir_all(root).unwrap();
    }

    /// The published Muse folder (its name is the repository's) is complete with Muse's own files, not the file list
    /// of Qwen4's 2.5-bit edition that has the same label.
    #[cfg(target_os = "macos")]
    #[test]
    fn the_published_muse_folder_is_checked_by_its_own_files() {
        let root = tmp("muse-published");
        let d = root.join("Muse-Glimmer-1.5-30B-Trellis-2.5bit-Mac");
        let m = known(&d).expect("the published name is a known model");
        assert_eq!(m.family, "Muse-Glimmer-1.5-30B");
        assert!(
            edition_files(m).iter().all(|f| !f.contains("ngram") && !f.contains("embed-c8b")),
            "{:?}",
            edition_files(m)
        );
        std::fs::create_dir_all(d.join("dflash2")).unwrap();
        std::fs::write(
            d.join("config.json"),
            br#"{"model_type": "muse_glimmer","text_config":{"num_hidden_layers":3}}"#,
        )
        .unwrap();
        std::fs::write(d.join("dflash2/config.json"), br#"{"num_hidden_layers":1}"#).unwrap();
        for f in [
            "tokenizer.json",
            "chat_template.jinja",
            "head.safetensors",
            "embed.safetensors",
            "norms.safetensors",
            "dflash2/bf16_tensors.safetensors",
            "dflash2/fc.safetensors",
            "dflash2/selector.safetensors",
            "dflash2/L0.safetensors",
            "L00.safetensors",
            "L01.safetensors",
            "L02.safetensors",
        ] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(is_complete(&d));
        for f in [INSTALL_PENDING, "dflash2/L1.safetensors.part"] {
            std::fs::write(d.join(f), b"x").unwrap();
            assert_eq!(download_state(&d), "partial");
            std::fs::remove_file(d.join(f)).unwrap();
        }
        for f in ["L02.safetensors", "dflash2/L0.safetensors"] {
            std::fs::remove_file(d.join(f)).unwrap();
            assert!(!is_complete(&d));
            std::fs::write(d.join(f), b"x").unwrap();
        }
        // a missing file of its own list makes it incomplete
        std::fs::remove_file(d.join("head.safetensors")).unwrap();
        assert!(!is_complete(&d));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// A published slim Muse edition is complete only with its pack (in either folder); the Mac's 2.5-bit folder of 0.6
    /// (no pack) stays complete, and with a pack it is checked as well.
    #[test]
    fn slim_muse_editions_need_their_pack() {
        let root = tmp("muse-slim");
        let muse_files = |d: &Path| {
            std::fs::create_dir_all(d.join("dflash2")).unwrap();
            std::fs::write(
                d.join("config.json"),
                br#"{"model_type":"muse_glimmer","text_config":{"num_hidden_layers":1}}"#,
            )
            .unwrap();
            std::fs::write(d.join("dflash2/config.json"), br#"{"num_hidden_layers":1}"#).unwrap();
            for f in [
                "tokenizer.json",
                "chat_template.jinja",
                "head.safetensors",
                "embed.safetensors",
                "norms.safetensors",
                "L00.safetensors",
                "dflash2/bf16_tensors.safetensors",
                "dflash2/fc.safetensors",
                "dflash2/selector.safetensors",
                "dflash2/L0.safetensors",
            ] {
                std::fs::write(d.join(f), b"x").unwrap();
            }
        };
        let manifest = br#"{"matrices": {"model.language_model.layers.0.mlp.down_proj.weight": {"fmt": "t4_2"}}}"#;
        for m in MODELS.iter().filter(|m| m.family == FAMILY_MUSE) {
            let d = root.join(m.name());
            muse_files(&d);
            assert_eq!(is_complete(&d), !ships_pack(m), "{}: no pack", m.label);
            let pack = d.join(family::MUSE_PACK_DIRS[1]);
            std::fs::create_dir_all(pack.join("L00")).unwrap();
            std::fs::write(pack.join("manifest.json"), manifest).unwrap();
            assert!(!is_complete(&d), "{}: the pack's matrix is missing", m.label);
            std::fs::write(pack.join("L00/down_proj.t4_2.safetensors"), b"x").unwrap();
            assert!(is_complete(&d), "{}: with its pack", m.label);
            assert_eq!(download_state(&d), "ready");
            std::fs::write(d.join("L00.safetensors.part"), b"x").unwrap();
            assert_eq!(download_state(&d), "partial");
        }
        let _ = std::fs::remove_dir_all(&root);
    }

    /// The family is a field of its own: `label` stays the bits (the CLI, the server status and the app compare it).
    #[test]
    fn family_and_bits_are_separate_fields() {
        assert!(MODELS.iter().all(|m| m.label.ends_with("-bit")));
        let others: Vec<String> =
            MODELS.iter().filter(|m| m.family != "Qwen4-35B-A3B").map(|m| m.display_name()).collect();
        #[cfg(target_os = "macos")]
        assert_eq!(
            others,
            ["Muse-Glimmer-1.5-30B-2.8bit", "Muse-Glimmer-1.5-30B-2.5bit", "Muse-Glimmer-1.5-30B-3.1bit"]
        );
        #[cfg(not(target_os = "macos"))]
        assert_eq!(
            others,
            ["Muse-Glimmer-1.5-30B-2.5bit", "Muse-Glimmer-1.5-30B-2.8bit", "Muse-Glimmer-1.5-30B-3.1bit"]
        );
        // every edition a folder name of its own
        let names: std::collections::HashSet<&str> = MODELS.iter().map(|m| m.name()).collect();
        assert_eq!(names.len(), MODELS.len());
        assert!(MODELS.iter().all(|m| !m.family.contains("bit")));
        assert_eq!(DEFAULT.display_name(), "Qwen4-35B-A3B-3.8bit");
    }

    #[test]
    fn table() {
        assert!(DEFAULT.available);
        assert_eq!(recommended_for(0), DEFAULT);
        assert_eq!(recommended_for(32 << 30), DEFAULT);
        #[cfg(target_os = "macos")]
        for (gib, label) in [(64, "3.8-bit"), (24, "2.5-bit"), (18, "1.9-bit"), (16, "1.9-bit"), (8, "1.9-bit")] {
            assert_eq!(recommended_for(gib << 30).label, label, "{gib} GB");
        }
        assert_eq!(by_repo(DEFAULT.repo), Some(DEFAULT));
        let labels: Vec<&str> = by_bits().iter().map(|m| m.label).collect();
        // the second family after the first, though its bits are fewer; both by bits
        assert_eq!(labels, ["1.9-bit", "2.5-bit", "3.8-bit", "5.2-bit", "2.5-bit", "2.8-bit", "3.1-bit"]);
        let muse: Vec<&Model> = by_bits().into_iter().filter(|m| m.family == FAMILY_MUSE).collect();
        assert!(muse.iter().all(|m| m.available && m.about().contains("Dense Model") && m.heads.is_empty()));
        #[cfg(target_os = "macos")]
        {
            assert_eq!(recommended_for(24 << 30).family, DEFAULT.family);
            assert!(
                muse[0].about().starts_with("Muse-Glimmer-1.5-30B-2.5bit: about 11 GB on disk"),
                "{}",
                muse[0].about()
            );
            assert!(muse.iter().all(|m| m.about().contains("memory bandwidth")));
            assert_eq!(muse.iter().map(|m| m.memory_gb).collect::<Vec<_>>(), [15.5, 16.5, 17.5]);
            // the default Muse is the first of its family in the table
            assert_eq!(MODELS.iter().find(|m| m.family == FAMILY_MUSE).map(|m| m.label), Some("2.8-bit"));
            assert_eq!(edition_files(muse[0]), ["config.json", "head.safetensors", "dflash2/config.json"]);
        }
        #[cfg(not(target_os = "macos"))]
        {
            assert_eq!(MODELS.iter().find(|m| m.family == FAMILY_MUSE).map(|m| m.label), Some("2.5-bit"));
            assert!(muse[0].about().contains("10 GB GPU"), "{}", muse[0].about());
            assert!(muse.iter().all(|m| edition_files(m) == ["config.json", "head.safetensors"]));
        }
        // the slim editions need their pack, the Mac's 2.5-bit one (a 0.6 folder) does not
        let slim: Vec<&str> = muse.iter().filter(|m| ships_pack(m)).map(|m| m.label).collect();
        let want: &[&str] =
            if cfg!(target_os = "macos") { &["2.8-bit", "3.1-bit"] } else { &["2.5-bit", "2.8-bit", "3.1-bit"] };
        assert_eq!(slim, want);
        assert!(MODELS.iter().filter(|m| m.family == FAMILY_QWEN4).all(|m| !ships_pack(m)));
        assert_eq!(known(&Path::new("/x").join(DEFAULT.name())).map(|m| m.label), Some("3.8-bit"));
        assert_eq!((gb(15.5), gb(22.0)), ("15.5".into(), "22".into()));
        #[cfg(target_os = "macos")]
        {
            assert!(MODELS[0]
                .about()
                .starts_with("Qwen4-35B-A3B-3.8bit: about 46 GB on disk, about 22 GB of memory at 64K"));
            assert!(MODELS[0].about().ends_with("the default, language modes korean and global"));
            assert_eq!(
                by_bits().into_iter().filter(|m| m.available).map(|m| m.label).collect::<Vec<_>>(),
                ["1.9-bit", "2.5-bit", "3.8-bit", "5.2-bit", "2.5-bit", "2.8-bit", "3.1-bit"]
            );
            assert!(by_repo("Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac").is_none());
        }
    }

    /// The remembered folder while it exists; else an installed model (the default first), to be remembered; else
    /// none. A half-done download (a `.part` file) is not installed.
    #[test]
    fn which_model_starts() {
        let home = tmp("choose");
        let models = home.join("models");
        let hand = home.join("picked-by-hand");
        std::fs::create_dir_all(&hand).unwrap();
        // nothing: ask
        assert_eq!(choose_in(&models, None), None);
        assert_eq!(choose_in(&models, Some(&home.join("gone"))), None);
        // the remembered folder, as it is (the start-up checks judge it)
        assert_eq!(choose_in(&models, Some(&hand)), Some((hand.clone(), false)));
        // a half-done download is not used
        #[cfg(target_os = "macos")]
        for bits in [3, 6] {
            let old = models.join(format!("Qwen4-35B-A3B-Trellis-{bits}bit-Mac"));
            fake_model(&old);
            assert!(!is_complete(&old));
            assert_eq!(choose_in(&models, Some(&old)), None);
        }
        // a remembered folder of a retired package or of an earlier edition does not start (and does not loop): ask
        let six = models.join("Qwen4-35B-A3B-Trellis-6bit-Cuda");
        fake_model(&six);
        std::fs::write(six.join("lm_head-q4.bin"), b"x").unwrap();
        assert!(retired(&six) && !is_complete(&six));
        assert_eq!(choose_in(&models, Some(&six)), None);
        // the earlier CUDA layouts are recognised on Linux only (the Mac keeps its own upgrade path)
        #[cfg(not(target_os = "macos"))]
        {
            assert!(earlier_edition(&six));
            let custom = home.join("my-old-edition");
            fake_model(&custom);
            std::fs::create_dir_all(custom.join("ngram-trellis")).unwrap();
            std::fs::write(custom.join("ngram-trellis/format.json"), b"{}").unwrap();
            assert!(!retired(&custom) && earlier_edition(&custom));
            assert_eq!(choose_in(&models, Some(&custom)), None);
            // with the current n-gram table the old files beside it do not matter
            std::fs::create_dir_all(custom.join("ngram-c8b")).unwrap();
            std::fs::write(custom.join("ngram-c8b/format.json"), b"{}").unwrap();
            assert!(!earlier_edition(&custom));
            assert_eq!(choose_in(&models, Some(&custom)), Some((custom.clone(), false)));
        }
        #[cfg(target_os = "macos")]
        assert!(!earlier_edition(&six));
        // and an installed current model is chosen instead of the retired one
        let cur = MODELS.first().unwrap();
        fake_model(&models.join(cur.name()));
        fake_edition(&models.join(cur.name()), cur);
        assert_eq!(choose_in(&models, Some(&six)), Some((models.join(cur.name()), true)));
        std::fs::remove_dir_all(models.join(cur.name())).unwrap();
        // (the last one offered for download: a listed model that is not yet published is not installed by itself)
        let last = MODELS.iter().rev().find(|m| m.available).unwrap();
        fake_model(&models.join(last.name()));
        fake_edition(&models.join(last.name()), last);
        std::fs::write(models.join(last.name()).join("d4p-rows4/experts.bin.part"), b"x").unwrap();
        assert_eq!(choose_in(&models, None), None);
        // complete: used when the remembered folder is gone
        std::fs::remove_file(models.join(last.name()).join("d4p-rows4/experts.bin.part")).unwrap();
        assert_eq!(choose_in(&models, Some(&home.join("gone"))), Some((models.join(last.name()), true)));
        // the default before the others
        fake_model(&models.join(DEFAULT.name()));
        fake_edition(&models.join(DEFAULT.name()), DEFAULT);
        assert_eq!(choose_in(&models, None), Some((models.join(DEFAULT.name()), true)));
        assert_eq!(choose_in(&models, Some(&hand)), Some((hand.clone(), false)));
        // offered first when nothing is installed: a remembered published model that can be downloaded
        assert_eq!(suggested(None), recommended());
        let want = if last.available { last } else { recommended() };
        assert_eq!(suggested(Some(&models.join(last.name()))), want);
        assert_eq!(suggested(Some(&hand)), recommended());
        let _ = std::fs::remove_dir_all(&home);
    }

    /// A model folder in the models directory may be a symbolic link to the files elsewhere: it is complete, found,
    /// named after its link (the published model), and its draft is found through it.
    #[test]
    fn symlinked_model_folder() {
        let home = tmp("symlink");
        let models = home.join("models");
        let files = home.join("elsewhere/hf-download");
        fake_model(&files);
        fake_edition(&files, DEFAULT);
        std::fs::create_dir_all(files.join(DRAFT_DIR)).unwrap();
        std::fs::write(files.join(DRAFT_DIR).join("config.json"), b"{}").unwrap();
        std::fs::write(files.join(DRAFT_DIR).join("model.safetensors"), b"x").unwrap();
        std::fs::create_dir_all(&models).unwrap();
        let link = models.join(DEFAULT.name());
        std::os::unix::fs::symlink(&files, &link).unwrap();
        assert!(is_complete(&link));
        assert_eq!(dir_bytes(&link), dir_bytes(&files));
        assert_eq!(choose_in(&models, None), Some((link.clone(), true)));
        assert_eq!(known(&link), Some(DEFAULT));
        assert_eq!(draft_in(&link), Some(link.join(DRAFT_DIR)));
        let _ = std::fs::remove_dir_all(&home);
    }

    /// The models directory a settings file names (`~/` is the home); none when unset or empty.
    #[test]
    fn models_dir_setting() {
        let v = |t: &str| serde_json::from_str::<serde_json::Value>(t).unwrap();
        assert_eq!(models_dir_in(&v(r#"{"models_dir": "/Volumes/ssd/models"}"#)), Some("/Volumes/ssd/models".into()));
        assert_eq!(models_dir_in(&v(r#"{"models_dir": "~/m"}"#)), Some(user_home().join("m")));
        assert_eq!(models_dir_in(&v(r#"{"models_dir": " "}"#)), None);
        assert_eq!(models_dir_in(&v(r#"{"model_dir": "/x/y"}"#)), None);
    }

    /// Korean when a preferred language is Korean or the region is Korea; else global.
    #[test]
    fn language_mode_from_the_locale() {
        let l = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(korean_locale(&l(&["ko-KR", "en-US"]), "ko_KR"));
        assert!(korean_locale(&l(&["en-KR", "ko-KR"]), "en_KR"), "English with the region Korea");
        assert!(korean_locale(&l(&["en-US", "ko"]), "en_US"), "Korean among the preferred languages");
        assert!(korean_locale(&[], "ko_KR.UTF-8"));
        assert!(!korean_locale(&l(&["en-US"]), "en_US"));
        assert!(!korean_locale(&l(&["ja-JP", "en-US"]), "ja_JP"));
        assert!(!korean_locale(&[], "en_US.UTF-8"));
        assert!(!korean_locale(&[], ""));
        assert!(!korean_locale(&l(&["kok-IN"]), "en_US"), "Konkani is not Korean");
    }

    /// A draft model inside the model directory: `dflash2/` with its config and weights.
    #[test]
    fn draft_inside_the_model() {
        let d = tmp("draft");
        assert_eq!(draft_in(&d), None);
        std::fs::create_dir_all(d.join(DRAFT_DIR)).unwrap();
        std::fs::write(d.join(DRAFT_DIR).join("config.json"), b"{}").unwrap();
        assert_eq!(draft_in(&d), None);
        std::fs::write(d.join(DRAFT_DIR).join("model.safetensors"), b"x").unwrap();
        assert_eq!(draft_in(&d), Some(d.join(DRAFT_DIR)));
        let _ = std::fs::remove_dir_all(&d);
    }

    /// The table says which downloads offer both language modes; a folder's own files decide for a copy here.
    #[test]
    fn language_modes() {
        #[cfg(target_os = "macos")]
        {
            assert_eq!(DEFAULT.heads, BOTH_MODES);
            let both: Vec<&str> = MODELS.iter().filter(|m| m.heads.len() == 2).map(|m| m.label).collect();
            assert_eq!(both, ["3.8-bit", "2.5-bit", "1.9-bit", "5.2-bit"]);
        }
        // Linux: the mul1-C editions carry both heads (Muse Glimmer has no language modes)
        #[cfg(not(target_os = "macos"))]
        assert!(MODELS.iter().filter(|m| m.family == DEFAULT.family).all(|m| m.heads == BOTH_MODES));
        assert!(MODELS.iter().filter(|m| m.family != DEFAULT.family).all(|m| m.heads.is_empty()));
        let qwen = || MODELS.iter().filter(|m| m.family == DEFAULT.family);
        assert!(qwen().all(|m| m.heads.first() == Some(&LangMode::Korean)));
        for (s, m) in [
            ("korean", LangMode::Korean),
            ("A", LangMode::Korean),
            (" Global ", LangMode::Global),
            ("full", LangMode::Global),
        ] {
            assert_eq!(LangMode::parse(s), Some(m));
            assert_eq!(s.parse::<LangMode>(), Ok(m));
        }
        assert!("english".parse::<LangMode>().is_err());
        assert_eq!((LangMode::default().to_string(), LangMode::Global.lm_head()), ("korean".into(), "full"));

        // the header of dense-remote.safetensors (8-byte length, then JSON) names the tensors
        let d = tmp("modes");
        let write = |keys: &[&str]| {
            let h = serde_json::to_vec(
                &keys.iter().map(|k| (k.to_string(), serde_json::json!({}))).collect::<serde_json::Map<_, _>>(),
            )
            .unwrap();
            let mut b = (h.len() as u64).to_le_bytes().to_vec();
            b.extend(h);
            std::fs::write(d.join("dense-remote.safetensors"), b).unwrap();
        };
        assert_eq!(modes_in(&d), KOREAN_ONLY); // no file
        write(&["lm_head.c8_words", "lm_head.s1_words"]);
        assert_eq!(modes_in(&d), KOREAN_ONLY);
        write(&["lm_head.weight", "lm_head_full.c8_words"]); // half a head is no head
        assert_eq!(modes_in(&d), KOREAN_ONLY);
        assert_eq!(effective_mode(LangMode::Global, &d), LangMode::Korean);
        write(&["lm_head.c5_words", "lm_head_full.c5_words", "lm_head_full.s1_words"]);
        assert_eq!(modes_in(&d), BOTH_MODES);
        write(&["lm_head.c8_words", "lm_head_full.c8_words", "lm_head_full.s1_words"]);
        assert_eq!(modes_in(&d), BOTH_MODES);
        assert_eq!(effective_mode(LangMode::Global, &d), LangMode::Global);
        assert_eq!(effective_mode(LangMode::Korean, &d), LangMode::Korean);
        let _ = std::fs::remove_dir_all(&d);
    }

    #[test]
    fn complete_and_partial_bytes() {
        let d = tmp("complete");
        assert!(!is_complete(&d));
        fake_model(&d);
        assert!(is_complete(&d));
        assert_eq!(dir_bytes(&d), 4);
        std::fs::write(d.join("tokenizer/x.part"), b"").unwrap();
        assert!(!is_complete(&d));
        let _ = std::fs::remove_dir_all(&d);
    }
    /// A dense file of a model with both heads (trellis): lm_head.* 300 bytes, lm_head_full.* 500, 100 other.
    fn fake_dense(dir: &Path) {
        let t = |a: u64, b: u64| serde_json::json!({"dtype": "U8", "shape": [b - a], "data_offsets": [a, b]});
        let h = serde_json::json!({
            "model.norm.weight": t(0, 40), "model.embed_tokens.c8_words": t(40,100),
            "lm_head.c8_words": t(100, 300), "lm_head.s1_words": t(300, 400),
            "lm_head_full.c8_words": t(400, 800), "lm_head_full.s1_words": t(800, 900),
        });
        let h = serde_json::to_vec(&h).unwrap();
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h);
        f.extend(vec![0u8; 900]);
        std::fs::write(dir.join("dense-remote.safetensors"), f).unwrap();
    }

    #[test]
    fn dense_heads_and_c8_ngram() {
        let d = tmp("heads");
        assert_eq!(dense_heads(&d, LangMode::Korean), None);
        fake_dense(&d);
        assert_eq!(modes_in(&d), BOTH_MODES);
        let embed = if cfg!(target_os = "macos") { 60 } else { 0 };
        assert_eq!(dense_heads(&d, LangMode::Korean), Some(DenseHeads { unloaded: 500 + embed, trellis: true }));
        assert_eq!(dense_heads(&d, LangMode::Global), Some(DenseHeads { unloaded: 300 + embed, trellis: true }));
        assert_eq!(c8_ngram_resident(&d), None);
        std::fs::create_dir_all(d.join("ngram-c8b")).unwrap();
        std::fs::create_dir_all(d.join("ngram-c8b-tiers")).unwrap();
        std::fs::write(d.join("ngram-c8b/format.json"), r#"{"rows_total": 4480}"#).unwrap();
        // 1000 resident rows (all kept) and the index of 10 blocks
        std::fs::write(d.join("ngram-c8b-tiers/resident-ids.npy"), vec![0u8; 128 + 4000]).unwrap();
        assert_eq!(c8_ngram_resident(&d), Some(1000 * 136 + 640));
        std::fs::write(d.join("ngram-c8b/format.json"), r#"{"rows_total": 4480, "record_bytes": 68}"#).unwrap();
        assert_eq!(c8_ngram_resident(&d), Some(1000 * 72 + 640));
        let _ = std::fs::remove_dir_all(&d);
    }
}
