//! The OCR models as the app finds them: ALWAYS the folder in the models directory (`<models dir>/PaddleOCR-VL-1.8-Mac`,
//! see `micrinf_models::ocr`) with `vl/` (PaddleOCR-VL: `model.safetensors`, `tokenizer.json`) and `layout/`
//! (PP-DocLayoutV4: `model.safetensors`; `lay/` is accepted for it). The models directory is the app's one setting
//! (Settings › Models › Models folder). The app passes `--model <dir>/vl --layout <dir>/layout` to `micrinf ocr`, which
//! cannot find the models by itself when the app is started from Finder. Only when `$MICRINF_OCR_MODEL` and
//! `$MICRINF_OCR_LAYOUT` are both set do they stay the way the CLI finds them.
use std::ffi::OsString;
use std::path::Path;

use serde::Serialize;

/// The two model folders found inside an OCR model folder.
pub type Models = micrinf_models::ocr::Found;

/// Why the models cannot be used; the page words it (in both languages), so this carries only what to say.
#[derive(Serialize, Clone, Debug, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Problem {
    NotAFolder {
        path: String,
    },
    /// the files that are not there, relative to the folder (`vl/model.safetensors`, …)
    Missing {
        path: String,
        files: Vec<String>,
    },
}

/// The models in the folder `dir`, or what is missing from it.
pub fn check(dir: &Path) -> Result<Models, Problem> {
    if !dir.is_dir() {
        return Err(Problem::NotAFolder { path: dir.display().to_string() });
    }
    micrinf_models::ocr::check(dir).map_err(|files| Problem::Missing { path: dir.display().to_string(), files })
}

/// What a read uses, in the order of the CLI: both environment variables (`Ok(None)`: the CLI reads them itself), else
/// the OCR model folder `default` of the models directory (it must be complete).
pub fn resolve(
    env_model: Option<OsString>,
    env_layout: Option<OsString>,
    default: &Path,
) -> Result<Option<Models>, Problem> {
    let set = |v: &Option<OsString>| v.as_ref().is_some_and(|v| !v.is_empty());
    if set(&env_model) && set(&env_layout) {
        return Ok(None);
    }
    check(default).map(Some)
}

/// [`resolve`] for this process's environment and the OCR model folder of the models directory (which follows the
/// saved `models_dir` setting).
pub fn current() -> Result<Option<Models>, Problem> {
    resolve(
        std::env::var_os("MICRINF_OCR_MODEL"),
        std::env::var_os("MICRINF_OCR_LAYOUT"),
        &micrinf_models::ocr::default_dir(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn folder(name: &str, files: &[&str]) -> PathBuf {
        let d = std::env::temp_dir().join(format!("micrinf-ocr-models-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        for f in files {
            let p = d.join(f);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, b"x").unwrap();
        }
        d
    }

    const ALL: &[&str] = &["vl/model.safetensors", "vl/tokenizer.json", "layout/model.safetensors"];

    #[test]
    fn a_complete_folder_gives_both_model_folders() {
        let d = folder("complete", ALL);
        assert_eq!(check(&d), Ok(Models { vl: d.join("vl"), layout: d.join("layout") }));
    }

    #[test]
    fn lay_is_accepted_for_the_layout_model() {
        let d = folder("lay", &["vl/model.safetensors", "vl/tokenizer.json", "lay/model.safetensors"]);
        assert_eq!(check(&d).unwrap().layout, d.join("lay"));
        // both there: layout/ wins
        std::fs::create_dir_all(d.join("layout")).unwrap();
        std::fs::write(d.join("layout/model.safetensors"), b"x").unwrap();
        assert_eq!(check(&d).unwrap().layout, d.join("layout"));
    }

    #[test]
    fn what_is_missing_is_named() {
        let d = folder("missing", &["vl/model.safetensors"]);
        let Err(Problem::Missing { files, .. }) = check(&d) else { panic!("expected missing files") };
        assert_eq!(files, ["vl/tokenizer.json", "layout/model.safetensors"]);
        assert!(matches!(check(&d.join("nope")), Err(Problem::NotAFolder { .. })));
    }

    #[test]
    fn environment_then_the_folder_of_the_models_directory() {
        let d = folder("resolve", ALL);
        let env = |s: &str| Some(OsString::from(s));
        // both variables: the CLI reads them, whatever the folder is
        assert_eq!(resolve(env("/a"), env("/b"), &d.join("nope")), Ok(None));
        // the folder of the models directory
        assert_eq!(resolve(None, None, &d), Ok(Some(Models { vl: d.join("vl"), layout: d.join("layout") })));
        // one variable alone is not enough; an empty one does not count
        assert_eq!(resolve(env("/a"), None, &d), Ok(Some(Models { vl: d.join("vl"), layout: d.join("layout") })));
        assert!(matches!(resolve(env(""), env("/b"), &d.join("nope")), Err(Problem::NotAFolder { .. })));
        // not downloaded, and downloaded in part
        assert!(matches!(resolve(None, None, &d.join("nope")), Err(Problem::NotAFolder { .. })));
        let part = folder("resolve-part", &["vl/model.safetensors"]);
        assert!(matches!(resolve(None, None, &part), Err(Problem::Missing { .. })));
    }
}
