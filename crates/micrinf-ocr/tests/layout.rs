mod common;

use micrinf_ocr::layout::{post_process, LayoutConfig, Threshold};

#[test]
fn page_gives_the_five_regions_of_the_upstream_post_processing() {
    let raw = common::layout_page();
    let regions = post_process(&raw.outputs(), raw.width, raw.height, &LayoutConfig::default()).unwrap();
    let expected = common::json("layout_page_regions.json");
    let expected = expected.as_array().unwrap();
    assert_eq!(regions.len(), 5, "{regions:?}");
    assert_eq!(regions.len(), expected.len());
    for (r, e) in regions.iter().zip(expected) {
        assert_eq!(r.label, e["label"].as_str().unwrap());
        let bbox: Vec<i32> = e["coordinate"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
        assert_eq!(r.bbox.to_vec(), bbox, "{}", r.label);
        assert_eq!(r.order.map(|o| o as u64), e["order"].as_u64(), "{}", r.label);
        assert!((r.score as f64 - e["score"].as_f64().unwrap()).abs() < 1e-3);
        for (p, ep) in r.quad.iter().zip(e["quad"].as_array().unwrap()) {
            for k in 0..2 {
                assert!((p[k] - ep[k].as_f64().unwrap()).abs() < 0.01, "{} {:?}", r.label, r.quad);
            }
        }
    }
}

#[test]
fn only_one_of_the_two_overlapping_formulas_stays() {
    let raw = common::layout_page();
    // the model's output holds two display_formula boxes (0.64 and 0.55); the larger one stays
    let regions = post_process(&raw.outputs(), raw.width, raw.height, &LayoutConfig::default()).unwrap();
    let formulas: Vec<_> = regions.iter().filter(|r| r.label == "display_formula").collect();
    assert_eq!(formulas.len(), 1);
    assert_eq!(formulas[0].bbox, [71, 717, 600, 775]);
    // without any clean-up both are there
    let cfg = LayoutConfig {
        nms: false,
        filter_overlap: false,
        merge_modes: [micrinf_ocr::classes::MergeMode::Union; 25],
        threshold: Threshold::All(0.5),
        ..LayoutConfig::default()
    };
    let all = post_process(&raw.outputs(), raw.width, raw.height, &cfg).unwrap();
    assert_eq!(all.iter().filter(|r| r.label == "display_formula").count(), 2);
    assert_eq!(all.len(), 6);
}

#[test]
fn a_high_threshold_keeps_fewer_regions_and_a_size_mismatch_is_an_error() {
    let raw = common::layout_page();
    let cfg = LayoutConfig { threshold: Threshold::All(0.95), ..LayoutConfig::default() };
    let regions = post_process(&raw.outputs(), raw.width, raw.height, &cfg).unwrap();
    assert_eq!(regions.iter().map(|r| r.label).collect::<Vec<_>>(), ["text", "table"]);
    let mut out = raw.outputs();
    out.num_queries = 299;
    assert!(post_process(&out, raw.width, raw.height, &LayoutConfig::default()).is_err());
}
