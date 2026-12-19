//! The OCR models (PaddleOCR-VL and PP-DocLayoutV4) as one folder in the models directory, next to the chat models:
//! `<models dir>/PaddleOCR-VL-1.8-Mac/` with `vl/` (`model.safetensors`, `tokenizer.json`) and `layout/`
//! (`model.safetensors`; `lay/` is accepted for it). `micrinf ocr` and the app find it there when nothing else names
//! the models. The published `vl/model.safetensors` holds the INT8 weights the engine computes with
//! (`micrinf_engine_metal::ocr::convert`); the folder of the original PaddleOCR-VL works too. It is not a chat model:
//! the chat model lists, the server's model choice and the download checks skip it.
use std::path::{Path, PathBuf};

/// The Hugging Face repository `micrinf download --repo` takes.
pub const REPO: &str = "Micrinf/PaddleOCR-VL-1.8-Mac";
/// The folder's name in the models directory (the repository's name).
pub const FOLDER: &str = "PaddleOCR-VL-1.8-Mac";
/// About the download size (the exact total is reported when it starts).
pub const BYTES: u64 = 1_200_000_000;
/// About the memory the models take while converting (rounded up from the measured 2.3 to 2.8 GB peak).
pub const MEMORY_BYTES: u64 = 3_000_000_000;
/// The files without which the models cannot be read, relative to the folder (the layout model may be in `lay/`).
pub const FILES: &[&str] = &["vl/model.safetensors", "vl/tokenizer.json", "layout/model.safetensors"];
/// The names the layout model's folder may have (the first that holds the model wins).
const LAYOUT_DIRS: &[&str] = &["layout", "lay"];

/// An OCR model as a row of Settings › Models › OCR models: the folder it lives in (in the models directory) and the
/// repository it is downloaded from. More models are more entries of [`MODELS`].
#[derive(Debug, PartialEq)]
pub struct OcrModel {
    /// stable name for the page and the app's commands
    pub id: &'static str,
    /// the name in the table
    pub name: &'static str,
    /// what else is in it (shown beside the name)
    pub secondary: &'static str,
    pub repo: &'static str,
    /// the folder's name in the models directory
    pub folder: &'static str,
    /// about the download size
    pub bytes: u64,
    /// about the memory it takes while it converts (measured peak GPU memory of a conversion: 2.3 to 2.8 GB); it is
    /// in memory only then
    pub memory_bytes: u64,
}

/// The OCR models the app offers; the first is the one that reads documents.
pub const MODELS: &[OcrModel] = &[OcrModel {
    id: "paddleocr-vl",
    name: "PaddleOCR-VL-1.8",
    secondary: "",
    repo: REPO,
    folder: FOLDER,
    bytes: BYTES,
    memory_bytes: MEMORY_BYTES,
}];

impl OcrModel {
    /// `<models dir>/<folder>`; the models directory is the app's `models_dir` setting.
    pub fn dir(&self) -> PathBuf {
        crate::models_dir().join(self.folder)
    }
}

/// An OCR model by its id.
pub fn by_id(id: &str) -> Option<&'static OcrModel> {
    MODELS.iter().find(|m| m.id == id)
}

/// The two model folders inside an OCR model folder.
#[derive(Clone, Debug, PartialEq)]
pub struct Found {
    pub vl: PathBuf,
    pub layout: PathBuf,
}

/// Whether `dir` is the folder of an OCR model in the models directory (by its name; it may be a link).
pub fn is_folder(dir: &Path) -> bool {
    dir.file_name().is_some_and(|n| MODELS.iter().any(|m| n == m.folder))
}

/// `<models dir>/PaddleOCR-VL-1.8-Mac`.
pub fn default_dir() -> PathBuf {
    crate::models_dir().join(FOLDER)
}

/// The models in `dir`, or the files that are missing (`vl/model.safetensors`, … relative to `dir`).
pub fn check(dir: &Path) -> Result<Found, Vec<String>> {
    let layout = LAYOUT_DIRS
        .iter()
        .map(|n| dir.join(n))
        .find(|d| d.join("model.safetensors").is_file())
        .unwrap_or_else(|| dir.join(LAYOUT_DIRS[0]));
    let vl = dir.join("vl");
    let missing: Vec<String> = FILES
        .iter()
        .filter(|f| match f.strip_prefix("layout/") {
            Some(rest) => !layout.join(rest).is_file(),
            None => !dir.join(f).is_file(),
        })
        .map(|f| f.to_string())
        .collect();
    if missing.is_empty() {
        Ok(Found { vl, layout })
    } else {
        Err(missing)
    }
}

/// The models in the default folder, when it is complete.
pub fn default_found() -> Option<Found> {
    check(&default_dir()).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-ocr-found-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for f in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        d
    }

    #[test]
    fn layout_or_lay_and_what_is_missing() {
        let d = folder("a", FILES);
        assert_eq!(check(&d), Ok(Found { vl: d.join("vl"), layout: d.join("layout") }));
        let d = folder("b", &["vl/model.safetensors", "vl/tokenizer.json", "lay/model.safetensors"]);
        assert_eq!(check(&d).unwrap().layout, d.join("lay"));
        let d = folder("c", &["vl/model.safetensors"]);
        assert_eq!(check(&d), Err(vec!["vl/tokenizer.json".to_string(), "layout/model.safetensors".to_string()]));
    }

    #[test]
    fn the_models_are_rows_with_their_own_folders() {
        assert_eq!(MODELS[0].dir(), default_dir());
        assert_eq!(by_id("paddleocr-vl"), MODELS.first());
        assert!(by_id("nope").is_none());
        let ids: std::collections::HashSet<_> = MODELS.iter().map(|m| m.id).collect();
        assert_eq!(ids.len(), MODELS.len());
    }

    #[test]
    fn the_folder_is_known_by_its_name() {
        assert!(is_folder(Path::new("/m/models/PaddleOCR-VL-1.8-Mac")));
        assert!(!is_folder(Path::new("/m/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac")));
        assert_eq!(REPO.rsplit('/').next(), Some(FOLDER));
    }

    /// The OCR folder is never a chat model, even with every file a chat model has, and a scan of the models
    /// directory (a temporary `MICRINF_HOME`, never the user's) does not pick it.
    #[test]
    fn the_ocr_folder_is_not_a_chat_model() {
        let models = std::env::temp_dir().join(format!("micrinf-ocr-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&models);
        let d = models.join(FOLDER);
        for f in ["cpp-meta.txt", "dense-remote.safetensors", "d4p-rows4/experts.bin", "tokenizer/tokenizer.json"]
            .iter()
            .chain(FILES)
        {
            std::fs::create_dir_all(d.join(f).parent().unwrap()).unwrap();
            std::fs::write(d.join(f), b"x").unwrap();
        }
        assert!(!crate::is_complete(&d));
        assert_eq!(crate::choose_in(&models, None), None);
        assert_eq!(crate::choose_in(&models, Some(&d)).map(|(p, _)| p).filter(|p| crate::is_complete(p)), None);
        assert!(check(&d).is_ok());
        let _ = std::fs::remove_dir_all(&models);
    }
}
