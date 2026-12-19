//! `micrinf ocr` on a PDF, end to end: its pages become one document with one page per PDF page. Runs with
//! `MICRINF_OCR_MODEL=<PaddleOCR-VL folder>` and `MICRINF_OCR_LAYOUT=<PP-DocLayoutV4 folder>` (Mac, M5); without them it
//! prints `skipped: ...` and passes.
#![cfg(target_os = "macos")]

#[test]
fn a_pdf_is_read_page_by_page_into_one_document() {
    let (Some(model), Some(layout)) = (std::env::var_os("MICRINF_OCR_MODEL"), std::env::var_os("MICRINF_OCR_LAYOUT"))
    else {
        eprintln!("skipped: MICRINF_OCR_MODEL / MICRINF_OCR_LAYOUT not set");
        return;
    };
    let fixtures = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-ocr/tests/fixtures");
    let home = std::env::temp_dir().join(format!("micrinf-ocr-pdf-test-{}", std::process::id()));
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_micrinf"))
        .env("MICRINF_HOME", &home)
        .args(["ocr", "--model"])
        .arg(&model)
        .arg("--layout")
        .arg(&layout)
        .arg(fixtures.join("pages.pdf"))
        .arg(fixtures.join("page.png"))
        .args(["--pages", "1-2,4"])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    let md = String::from_utf8(out.stdout).unwrap();
    // the PDF's three selected pages, then the image as the second document
    let docs: Vec<&str> = md.split("\n\n---\n\n").collect();
    assert_eq!(docs.len(), 4, "{md}");
    for (page, word) in docs.iter().zip(["one", "two", "four"]) {
        assert!(page.to_lowercase().contains(&format!("page {word}")), "{word}: {md}");
    }
    assert!(docs[3].contains("Document Parsing on a Laptop"), "{md}");
    // two documents were saved: the PDF with three pages, the image with one; both are done
    let index: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(home.join("ocr/index.json")).unwrap()).unwrap();
    let entries = index["docs"].as_array().unwrap();
    assert_eq!(entries.len(), 2);
    let pdf = entries.iter().find(|d| d["name"] == "pages.pdf").unwrap();
    assert_eq!((pdf["pages"].clone(), pdf["status"].clone()), (3.into(), "done".into()));
    assert_eq!(pdf["progress"], serde_json::Value::Null);
    let dir = home.join("ocr/docs").join(pdf["id"].as_str().unwrap());
    for n in 1..=3 {
        assert!(dir.join(format!("pages/p000{n}.jpg")).is_file());
    }
    let json: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("document.json")).unwrap()).unwrap();
    assert_eq!(json["pages"].as_array().unwrap().len(), 3);
    assert_eq!(std::fs::read_to_string(dir.join("document.md")).unwrap().matches("\n\n---\n\n").count(), 2);
    let _ = std::fs::remove_dir_all(&home);
}
