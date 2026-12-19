//! `micrinf ocr` on a page, end to end, against the Markdown the pipeline crate expects of the original model's texts.
//! Runs with `MICRINF_OCR_MODEL=<PaddleOCR-VL folder>` and `MICRINF_OCR_LAYOUT=<PP-DocLayoutV4 folder>` (Mac, M5);
//! without them it prints `skipped: ...` and passes.
#![cfg(target_os = "macos")]

const EXPECTED: &str = "## Document Parsing on a Laptop\n\n\
Reliable inference on a laptop depends on memory bandwidth more than on raw compute. Each generated token has to read the whole set of active weights once, so a smaller format means faster answers. The cache of past keys and values grows with the length of the conversation and is kept in pages that can be moved to disk when memory runs short.\n\n\
| Model | Bits | Speed |\n| --- | --- | --- |\n| Small | 4 | 62 tok/s |\n| Large | 8 | 31 tok/s |\n| Mixed | 6 | 44 tok/s |\n\n\
$$ \\mathrm{E}=\\mathrm{mc}^{2}\\quad\\mathrm{a}_{\\mathrm{n}}=\\mathrm{a}_{\\mathrm{n}-1}+2 $$\n\n\
문서 인식 모델은 한 장의 이미지에서 글자와 표, 수식을 읽어 낸다.\n\n\
먼저 페이지의 영역을 나누고, 각 영역을 읽는 순서대로 하나씩 인식한다.\n\n\
마지막으로 결과를 모아 마크다운 문서로 만든다.";

#[test]
fn a_page_becomes_the_expected_markdown() {
    let (Some(model), Some(layout)) = (std::env::var_os("MICRINF_OCR_MODEL"), std::env::var_os("MICRINF_OCR_LAYOUT"))
    else {
        eprintln!("skipped: MICRINF_OCR_MODEL / MICRINF_OCR_LAYOUT not set");
        return;
    };
    let page = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../micrinf-ocr/tests/fixtures/page.png");
    // the saved document goes to a temporary home, never the user's
    let home = std::env::temp_dir().join(format!("micrinf-ocr-page-test-{}", std::process::id()));
    let out = std::process::Command::new(env!("CARGO_BIN_EXE_micrinf"))
        .env("MICRINF_HOME", &home)
        .args(["ocr", page.to_str().unwrap(), "--model"])
        .arg(&model)
        .arg("--layout")
        .arg(&layout)
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim_end(), EXPECTED);
    // the document was saved under the home: the Markdown of the folder is what was printed, its links resolve
    let docs = home.join("ocr/docs");
    let dirs: Vec<_> = std::fs::read_dir(&docs).unwrap().map(|e| e.unwrap().path()).collect();
    assert_eq!(dirs.len(), 1);
    assert_eq!(std::fs::read_to_string(dirs[0].join("document.md")).unwrap().trim_end(), EXPECTED);
    assert!(dirs[0].join("pages/p0001.jpg").is_file());
    let index = std::fs::read_to_string(home.join("ocr/index.json")).unwrap();
    assert!(index.contains("\"status\": \"done\""), "{index}");
    let _ = std::fs::remove_dir_all(&home);
}
