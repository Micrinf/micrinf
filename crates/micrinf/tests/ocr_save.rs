//! Where `micrinf ocr` saves, without a GPU: inputs that fail before a model is opened. Every test sets `MICRINF_HOME` (and
//! `HOME`) to a temporary folder, so nothing touches the user's own `~/.micrinf`.
#![cfg(target_os = "macos")]

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn temp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("micrinf-ocr-save-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// `micrinf ocr ARGS` with the home in `dir/home` and the user's `HOME` in `dir/user`.
fn ocr(dir: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_micrinf"))
        .env("MICRINF_HOME", dir.join("home"))
        .env("HOME", dir.join("user"))
        .env_remove("MICRINF_OCR_MODEL")
        .env_remove("MICRINF_OCR_LAYOUT")
        .args(["ocr", "--model", "/nonexistent/model", "--layout", "/nonexistent/layout"])
        .args(args)
        .output()
        .unwrap()
}

fn index(root: &Path) -> serde_json::Value {
    serde_json::from_str(&std::fs::read_to_string(root.join("index.json")).unwrap()).unwrap()
}

#[test]
fn the_cli_saves_under_micrinf_home_and_a_bad_file_is_a_failed_entry() {
    let dir = temp("home");
    let bad = dir.join("bad.png");
    std::fs::write(&bad, b"this is not an image").unwrap();
    let out = ocr(&dir, &[bad.to_str().unwrap()]);
    assert!(!out.status.success());
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("bad.png"), "{err}");
    let i = index(&dir.join("home/ocr"));
    let e = &i["docs"][0];
    assert_eq!(
        (i["version"].clone(), e["name"].clone(), e["status"].clone()),
        (1.into(), "bad.png".into(), "failed".into())
    );
    assert!(e["error"].as_str().unwrap().contains("image"), "{e}");
    assert_eq!(e["id"].as_str().unwrap().len(), 12);
    // the folder names are hashes only, and nothing was written outside MICRINF_HOME
    assert!(!dir.join("user").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn out_dir_replaces_the_home_and_no_save_writes_nothing() {
    let dir = temp("outdir");
    let bad = dir.join("bad.jpg");
    std::fs::write(&bad, b"x").unwrap();
    let target = dir.join("elsewhere");
    assert!(!ocr(&dir, &["--out-dir", target.to_str().unwrap(), bad.to_str().unwrap()]).status.success());
    assert_eq!(index(&target)["docs"][0]["status"], "failed");
    assert!(!dir.join("home").exists(), "--out-dir leaves the home alone");
    assert!(!ocr(&dir, &["--no-save", bad.to_str().unwrap()]).status.success());
    assert!(!dir.join("home").exists(), "--no-save writes nothing");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_folder_is_not_an_input() {
    let dir = temp("folder");
    let out = ocr(&dir, &[dir.to_str().unwrap()]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("folder"));
    assert!(!dir.join("home").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

fn pdf_fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-ocr/tests/fixtures/pages.pdf")
}

#[test]
fn a_pdf_is_a_document_of_the_selected_pages_and_a_bad_selection_is_a_failed_entry() {
    let dir = temp("pdf");
    let pdf = pdf_fixture();
    // the models do not exist: the run fails after the entry is made, which says how many pages it was to read
    let out = ocr(&dir, &[pdf.to_str().unwrap(), "--pages", "2-3"]);
    assert!(!out.status.success());
    let e = index(&dir.join("home/ocr"))["docs"][0].clone();
    assert_eq!(
        (e["name"].clone(), e["pages"].clone(), e["status"].clone()),
        ("pages.pdf".into(), 2.into(), "failed".into())
    );
    assert_eq!(e["progress"], serde_json::json!({ "done": 0, "total": 2 }));
    // a selection past the end names the file's page count, before any model is opened
    let out = ocr(&dir, &[pdf.to_str().unwrap(), "--pages", "3-9"]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("--pages") && err.contains("4 page"), "{err}");
    let out = ocr(&dir, &[pdf.to_str().unwrap(), "--pages", "x"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("--pages"));
    // a damaged PDF
    let bad = dir.join("broken.pdf");
    std::fs::write(&bad, b"%PDF-1.4\nnot really").unwrap();
    let out = ocr(&dir, &[bad.to_str().unwrap()]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(!out.status.success() && err.contains("broken.pdf"), "{err}");
    let docs = index(&dir.join("home/ocr"))["docs"].clone();
    assert!(docs.as_array().unwrap().iter().any(|d| d["name"] == "broken.pdf" && d["status"] == "failed"));
    let _ = std::fs::remove_dir_all(dir);
}

#[test]
fn a_pdf_is_not_a_crop() {
    let dir = temp("pdf-task");
    let out = ocr(&dir, &[pdf_fixture().to_str().unwrap(), "--task", "ocr"]);
    assert!(String::from_utf8_lossy(&out.stderr).contains("not a PDF"));
    let _ = std::fs::remove_dir_all(dir);
}

/// Several files, two of them unreadable: each is a failed entry with its OWN reason (not the reason of the first), so the
/// app can show it per file; the call still ends with an error.
#[test]
fn files_that_cannot_be_opened_fail_one_by_one() {
    let dir = temp("several");
    let (a, b) = (dir.join("first.png"), dir.join("second.pdf"));
    std::fs::write(&a, b"this is not an image").unwrap();
    std::fs::write(&b, b"%PDF-1.7 broken").unwrap();
    let out = ocr(&dir, &[a.to_str().unwrap(), b.to_str().unwrap()]);
    assert!(!out.status.success());
    let i = index(&dir.join("home/ocr"));
    let docs = i["docs"].as_array().unwrap();
    assert_eq!(docs.len(), 2);
    let err = |name: &str| {
        let d = docs.iter().find(|d| d["name"] == name).unwrap();
        assert_eq!(d["status"], "failed");
        d["error"].as_str().unwrap().to_string()
    };
    let (ea, eb) = (err("first.png"), err("second.pdf"));
    assert!(ea.contains("first.png") && !ea.contains("second.pdf"), "{ea}");
    assert!(eb.contains("second.pdf") && !eb.contains("first.png"), "{eb}");
    let _ = std::fs::remove_dir_all(&dir);
}
