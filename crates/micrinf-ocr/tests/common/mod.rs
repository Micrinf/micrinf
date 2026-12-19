#![allow(dead_code)] // each test program uses part of it
//! Fixtures of the tests: a synthetic page (1240 x 1754) with the layout model's raw outputs for it, the regions
//! the upstream post-processing gives, and the recognizer's texts for them.
use micrinf_ocr::layout::LayoutOutputs;
use serde_json::Value;

pub fn fixture_path(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures").join(name)
}

pub fn json(name: &str) -> Value {
    serde_json::from_slice(&std::fs::read(fixture_path(name)).expect("fixture")).expect("json")
}

fn floats(v: &Value) -> Vec<f32> {
    v.as_array()
        .expect("array")
        .iter()
        .flat_map(|x| if x.is_array() { floats(x) } else { vec![x.as_f64().expect("number") as f32] })
        .collect()
}

/// The raw outputs, rebuilt to the model's full size: queries that are not in the fixture get a score of
/// about 2e-9 and "unrelated" order logits.
pub struct Raw {
    pub logits: Vec<f32>,
    pub boxes: Vec<f32>,
    pub relative: Vec<f32>,
    pub successor: Vec<f32>,
    pub warp: [f32; 5],
    pub width: usize,
    pub height: usize,
}

pub fn layout_page() -> Raw {
    let d = json("layout_page.json");
    let q = d["num_queries"].as_u64().unwrap() as usize;
    let kept: Vec<usize> = d["queries"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let (logits, boxes) = (floats(&d["logits"]), floats(&d["boxes"]));
    let (rel, suc) = (floats(&d["relative_order"]), floats(&d["successor_order"]));
    let mut raw = Raw {
        logits: vec![-20.0; q * 25],
        boxes: vec![0.0; q * 10],
        relative: vec![-1e4; q * q],
        successor: vec![-1e4; q * q],
        warp: floats(&d["warp_params"]).try_into().unwrap(),
        width: d["page"][0].as_u64().unwrap() as usize,
        height: d["page"][1].as_u64().unwrap() as usize,
    };
    let m = kept.len();
    for (a, &qa) in kept.iter().enumerate() {
        raw.logits[qa * 25..qa * 25 + 25].copy_from_slice(&logits[a * 25..a * 25 + 25]);
        raw.boxes[qa * 10..qa * 10 + 10].copy_from_slice(&boxes[a * 10..a * 10 + 10]);
        for (b, &qb) in kept.iter().enumerate() {
            raw.relative[qa * q + qb] = rel[a * m + b];
            raw.successor[qa * q + qb] = suc[a * m + b];
        }
    }
    raw
}

impl Raw {
    pub fn outputs(&self) -> LayoutOutputs<'_> {
        LayoutOutputs {
            num_queries: 300,
            logits: &self.logits,
            boxes: &self.boxes,
            relative_order: &self.relative,
            successor_order: &self.successor,
            warp_params: Some(self.warp),
        }
    }
}
