mod common;

use micrinf_ocr::document::{assemble, DocumentConfig, TableStyle};
use micrinf_ocr::image::decode_image;
use micrinf_ocr::page::{plan_page, PageConfig};
use micrinf_ocr::task::Task;

fn page_plan() -> (micrinf_ocr::page::PagePlan, Vec<Option<String>>) {
    let page = decode_image(&std::fs::read(common::fixture_path("page.png")).unwrap()).unwrap();
    let raw = common::layout_page();
    let plan = plan_page(&page, &raw.outputs(), &PageConfig::default()).unwrap();
    // the recognizer's texts, one per job in the order of the regions (title, text, table, formula, text)
    let t = common::json("texts.json");
    let t = &t["texts"];
    let get = |k: &str| t[k].as_str().unwrap().to_string();
    let texts = ["paragraph_title", "english", "table", "formula", "korean"].map(|k| Some(get(k))).to_vec();
    (plan, texts)
}

#[test]
fn page_to_regions_crops_and_prompts() {
    let (plan, _) = page_plan();
    let labels: Vec<_> = plan.regions.iter().map(|r| r.label).collect();
    assert_eq!(labels, ["paragraph_title", "text", "table", "display_formula", "text"]);
    assert_eq!(plan.jobs.len(), 5);
    let prompts: Vec<_> = plan.jobs.iter().map(|j| j.prompt()).collect();
    assert_eq!(prompts, ["OCR:", "OCR:", "Table Recognition:", "Formula Recognition:", "OCR:"]);
    assert_eq!(plan.jobs[2].task, Task::Table);
    // nothing on this page is split: every text box is a group of its own, the table is not mergeable
    assert_eq!(plan.groups, [Some(0), Some(1), None, Some(3), Some(4)]);
    assert!(plan.pictures.is_empty());
    assert!(plan.correction.is_none());
    for j in &plan.jobs {
        let (h, w) = j.target;
        assert!(h % 28 == 0 && w % 28 == 0 && h * w >= 112_896 && h * w <= 1_003_520, "{:?}", j.target);
    }
    // the text region: 1022 x 139 pixels -> both sides to a multiple of 28
    let j = &plan.jobs[1];
    assert_eq!((j.image.width, j.image.height), (1022, 139));
    assert_eq!(j.target, (140, 1008)); // 139 -> 140, 1022 / 28 = 36.5 -> 36 (ties to even)
                                       // the formula crop is trimmed to its ink, so it is smaller than its box
    let f = &plan.jobs[3];
    assert!(f.image.width < 600 - 71 && f.image.height < 775 - 717);
}

#[test]
fn page_to_the_expected_markdown_and_json() {
    let (plan, texts) = page_plan();
    let doc = assemble(&plan, &texts, &DocumentConfig::default());
    let formula = " $$ \\mathrm{E}=\\mathrm{mc}^{2}\\quad\\mathrm{a}_{\\mathrm{n}}=\\mathrm{a}_{\\mathrm{n}-1}+2 $$ ";
    assert_eq!(doc.blocks[3].content, formula);
    let md = doc.to_markdown();
    let expected = "## Document Parsing on a Laptop\n\n\
Reliable inference on a laptop depends on memory bandwidth more than on raw compute. Each generated token has to read the whole set of active weights once, so a smaller format means faster answers. The cache of past keys and values grows with the length of the conversation and is kept in pages that can be moved to disk when memory runs short.\n\n\
| Model | Bits | Speed |\n| --- | --- | --- |\n| Small | 4 | 62 tok/s |\n| Large | 8 | 31 tok/s |\n| Mixed | 6 | 44 tok/s |\n\n\
$$ \\mathrm{E}=\\mathrm{mc}^{2}\\quad\\mathrm{a}_{\\mathrm{n}}=\\mathrm{a}_{\\mathrm{n}-1}+2 $$\n\n\
문서 인식 모델은 한 장의 이미지에서 글자와 표, 수식을 읽어 낸다.\n\n\
먼저 페이지의 영역을 나누고, 각 영역을 읽는 순서대로 하나씩 인식한다.\n\n\
마지막으로 결과를 모아 마크다운 문서로 만든다.";
    assert_eq!(md, expected);

    // HTML tables, as upstream
    let cfg = DocumentConfig { table: TableStyle::Html, ..DocumentConfig::default() };
    let md2 = assemble(&plan, &texts, &cfg).to_markdown();
    let html = "<table><tr><td>Model</td><td>Bits</td><td>Speed</td></tr><tr><td>Small</td><td>4</td><td>62 tok/s</td></tr><tr><td>Large</td><td>8</td><td>31 tok/s</td></tr><tr><td>Mixed</td><td>6</td><td>44 tok/s</td></tr></table>";
    assert_eq!(md2, expected.replace(
        "| Model | Bits | Speed |\n| --- | --- | --- |\n| Small | 4 | 62 tok/s |\n| Large | 8 | 31 tok/s |\n| Mixed | 6 | 44 tok/s |",
        html
    ));
    // the JSON keeps the HTML of the table in both styles
    assert_eq!(doc.to_json()["regions"][2]["text"], html);

    let j = doc.to_json();
    let regions = j["regions"].as_array().unwrap();
    assert_eq!(regions.len(), 5);
    assert_eq!(regions[0]["label"], "paragraph_title");
    assert_eq!(regions[0]["class"], 17);
    assert_eq!(regions[0]["order"], 1);
    assert_eq!(regions[2]["order"], serde_json::Value::Null);
    assert_eq!(regions[3]["text"], formula);
    assert_eq!(regions[1]["quad"].as_array().unwrap().len(), 4);
    assert_eq!(regions[4]["bbox"], serde_json::json!([74, 882, 925, 1003]));
}

#[test]
fn a_missing_text_leaves_an_empty_block_and_ignored_labels_stay_out() {
    let (plan, mut texts) = page_plan();
    texts[1] = None;
    let md = assemble(&plan, &texts, &DocumentConfig::default()).to_markdown();
    // as upstream: the block stays, empty (an empty piece between two blank lines)
    assert!(md.starts_with("## Document Parsing on a Laptop\n\n\n\n| Model"), "{md}");
    assert!(!md.contains("Reliable"));
}

#[test]
fn texts_are_one_per_job_not_one_per_region() {
    // a region without a job (a picture) in front of the others: the texts still follow the jobs
    let (mut plan, texts) = page_plan();
    plan.jobs.remove(0);
    let md = assemble(&plan, &texts[1..], &DocumentConfig::default()).to_markdown();
    assert!(md.starts_with("Reliable inference"), "{md}");
    assert!(md.contains("| Model | Bits | Speed |") && md.contains("먼저 페이지의 영역을"), "{md}");
}
