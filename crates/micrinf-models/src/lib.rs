//! The published models, and which model to start: one place for the `micrinf` CLI, the server and the Mac app.
//!
//! Without `--model` or `$MICRINF_MODEL`, the model to start is ([`start_dir`]):
//!   1. the folder remembered as the default (`model_dir` in the app's settings file, [`settings_path`]: the app's
//!      model choice and the CLI's first-run choice both write it), while that folder exists;
//!   2. else a published model fully downloaded in [`models_dir`] (the default model first), which is then
//!      remembered;
//!   3. else none: the caller asks which model to download (the app's first-run panel, the CLI in a terminal) or
//!      says how to download one. Nothing is downloaded without that choice.
use std::path::{Path, PathBuf};

pub mod update;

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
}

/// The published models; the first is the default and the recommended one. Lists show them by bits.
#[cfg(target_os = "macos")]
pub const MODELS: &[Model] = &[
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Mac",
        label: "3.8-bit",
        memory_gb: 22.0,
        note: ("the default", "기본"),
        bytes: 41_800_000_000,
        experts: 16_545_430_016,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac",
        label: "3-bit",
        memory_gb: 18.0,
        note: ("smaller, room for long context", "더 작음, 긴 문맥에 여유"),
        bytes: 32_260_000_000,
        experts: 12_499_991_040,
        available: false,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Mac",
        label: "2.5-bit",
        memory_gb: 15.5,
        note: ("the smallest, faster than 3.8-bit", "가장 작고 3.8비트보다 빠름"),
        bytes: 29_760_000_000,
        experts: 9_999_989_248,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Mac",
        label: "5.2-bit",
        memory_gb: 27.5,
        note: ("48 GB+ Macs, closer to the original", "48 GB 이상 Mac, 원본에 더 가까움"),
        bytes: 47_420_000_000,
        experts: 22_169_991_680,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-6bit-Mac",
        label: "6-bit",
        memory_gb: 31.0,
        note: ("48 GB+ Macs, closest to the original", "48 GB 이상 Mac, 원본에 가장 가까움"),
        bytes: 50_600_000_000,
        experts: 25_352_681_984,
        available: true,
    },
];
/// Linux (the CUDA engine): the published models packaged for the CUDA engine (the first is the default).
#[cfg(not(target_os = "macos"))]
pub const MODELS: &[Model] = &[
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-3.8bit-Cuda",
        label: "3.8-bit",
        memory_gb: 0.0,
        note: ("the default", "기본"),
        bytes: 43_470_000_000,
        experts: 16_545_430_016,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-2.5bit-Cuda",
        label: "2.5-bit",
        memory_gb: 0.0,
        note: ("the smallest", "가장 작음"),
        bytes: 31_080_000_000,
        experts: 9_999_989_248,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-5.2bit-Cuda",
        label: "5.2-bit",
        memory_gb: 0.0,
        note: ("closer to the original", "원본에 더 가까움"),
        bytes: 49_100_000_000,
        experts: 22_169_991_680,
        available: true,
    },
    Model {
        repo: "Micrinf/Qwen4-35B-A3B-Trellis-6bit-Cuda",
        label: "6-bit",
        memory_gb: 0.0,
        note: ("closest to the original", "원본에 가장 가까움"),
        bytes: 52_280_000_000,
        experts: 25_352_681_984,
        available: true,
    },
];

/// The default model (the first of [`MODELS`]).
pub const DEFAULT: &Model = &MODELS[0];

impl Model {
    /// The folder name (the repository's name).
    pub fn name(&self) -> &'static str {
        self.repo.rsplit('/').next().unwrap_or(self.repo)
    }
    /// Where `micrinf download` puts it: `<models dir>/<name>`.
    pub fn dir(&self) -> PathBuf {
        models_dir().join(self.name())
    }
    pub fn is_default(&self) -> bool {
        self.repo == DEFAULT.repo
    }
    /// The download size in whole GB.
    pub fn disk_gb(&self) -> u64 {
        (self.bytes as f64 / 1e9).round() as u64
    }
    /// One line: size on disk, memory, note (`micrinf download --help`, the CLI's model list).
    pub fn about(&self) -> String {
        let mut s = format!("{}: about {} GB on disk", self.label, self.disk_gb());
        if self.memory_gb > 0.0 {
            s += &format!(", about {} GB of memory at 64K", gb(self.memory_gb));
        }
        s += &format!(", {}", self.note.0);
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

/// The models by bits (the order of every list).
pub fn by_bits() -> Vec<&'static Model> {
    let mut v: Vec<&Model> = MODELS.iter().collect();
    v.sort_by(|a, b| bits(a).total_cmp(&bits(b)));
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

/// The models directory (`micrinf download`): `<home>/models`. Linux: `$MICRINF_MODELS_DIR` overrides it (e.g. the
/// model on a fast local disk, the binaries and settings in a home on a network drive).
pub fn models_dir() -> PathBuf {
    #[cfg(not(target_os = "macos"))]
    if let Some(d) = env_dir(MODELS_DIR_ENV) {
        return d;
    }
    home().join("models")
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

/// A complete model folder: the main files are there and no download is half done (`.part` files).
pub fn is_complete(dir: &Path) -> bool {
    let files = ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"];
    files.iter().all(|f| dir.join(f).is_file()) && !has_part_files(dir)
}

fn has_part_files(dir: &Path) -> bool {
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(e.path()),
                _ if e.path().extension().is_some_and(|x| x == "part") => return true,
                _ => {}
            }
        }
    }
    false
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
    if let Some(r) = remembered.filter(|r| r.is_dir()) {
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
    remembered.and_then(known).filter(|m| m.available).unwrap_or(DEFAULT)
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

    #[test]
    fn table() {
        assert!(DEFAULT.available && DEFAULT.is_default());
        assert_eq!(by_repo(DEFAULT.repo), Some(DEFAULT));
        let labels: Vec<&str> = by_bits().iter().map(|m| m.label).collect();
        #[cfg(target_os = "macos")]
        assert_eq!(labels, ["2.5-bit", "3-bit", "3.8-bit", "5.2-bit", "6-bit"]);
        #[cfg(not(target_os = "macos"))]
        assert_eq!(labels, ["2.5-bit", "3.8-bit", "5.2-bit", "6-bit"]);
        assert_eq!(known(&Path::new("/x").join(DEFAULT.name())).map(|m| m.label), Some("3.8-bit"));
        assert_eq!((gb(15.5), gb(22.0)), ("15.5".into(), "22".into()));
        #[cfg(target_os = "macos")]
        {
            assert!(MODELS[0].about().starts_with("3.8-bit: about 42 GB on disk, about 22 GB of memory at 64K"));
            assert!(by_repo("Micrinf/Qwen4-35B-A3B-Trellis-3bit-Mac").unwrap().about().ends_with("(coming soon)"));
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
        let last = MODELS.last().unwrap();
        fake_model(&models.join(last.name()));
        std::fs::write(models.join(last.name()).join("d4p-rows4/experts.bin.part"), b"x").unwrap();
        assert_eq!(choose_in(&models, None), None);
        // complete: used when the remembered folder is gone
        std::fs::remove_file(models.join(last.name()).join("d4p-rows4/experts.bin.part")).unwrap();
        assert_eq!(choose_in(&models, Some(&home.join("gone"))), Some((models.join(last.name()), true)));
        // the default before the others
        fake_model(&models.join(DEFAULT.name()));
        assert_eq!(choose_in(&models, None), Some((models.join(DEFAULT.name()), true)));
        assert_eq!(choose_in(&models, Some(&hand)), Some((hand.clone(), false)));
        // offered first when nothing is installed: a remembered published model that can be downloaded
        assert_eq!(suggested(None), DEFAULT);
        assert_eq!(suggested(Some(&models.join(last.name()))), last);
        assert_eq!(suggested(Some(&hand)), DEFAULT);
        let _ = std::fs::remove_dir_all(&home);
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
}
