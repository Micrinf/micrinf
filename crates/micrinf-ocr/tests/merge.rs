//! `merge_blocks` on a synthetic two-column page, against the output of the upstream function (run on the same
//! boxes and pixels): a paragraph over two columns (boxes 1 and 2), a text that wraps a picture (3 and 5, the picture
//! is 4), two thin boxes that are not stitched (7 and 8: the result would be three times taller than wide), and
//! boxes that stand alone.
mod common;

use micrinf_ocr::crop::crop_box;
use micrinf_ocr::image::decode_image;
use micrinf_ocr::merge::{merge_blocks, Align, CropBlock};

fn load(name: &str) -> micrinf_ocr::image::Rgb {
    decode_image(&std::fs::read(common::fixture_path(name)).unwrap()).unwrap()
}

#[test]
fn split_boxes_are_stitched_as_upstream_does() {
    let page = load("merge_page.png");
    let spec = common::json("merge_blocks.json");
    let blocks: Vec<CropBlock> = spec["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let bx: Vec<i32> = b["box"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap() as i32).collect();
            let bbox = [bx[0], bx[1], bx[2], bx[3]];
            let f = |v: i32| v as f64;
            CropBlock {
                region: i,
                label: b["label"].as_str().unwrap().to_string(),
                bbox,
                quad: [
                    [f(bbox[0]), f(bbox[1])],
                    [f(bbox[2]), f(bbox[1])],
                    [f(bbox[2]), f(bbox[3])],
                    [f(bbox[0]), f(bbox[3])],
                ],
                image: Some(crop_box(&page, bbox, None)),
                group_id: None,
                merge_aligns: None,
            }
        })
        .collect();
    let merged = merge_blocks(&blocks, &["image", "header_image", "footer_image", "chart", "seal", "table"], None);
    let reference = common::json("merge_reference.json");
    let reference = reference.as_array().unwrap();
    assert_eq!(merged.len(), reference.len());
    for (m, r) in merged.iter().zip(reference) {
        assert_eq!(m.region as u64, r["src"].as_u64().unwrap());
        assert_eq!(m.label, r["label"].as_str().unwrap());
        assert_eq!(m.group_id.map(|g| g as u64), r["group_id"].as_u64(), "group of {}", m.region);
        assert_eq!(m.image.is_some(), r["has_image"].as_bool().unwrap(), "image of {}", m.region);
        let aligns: Option<Vec<&str>> =
            r["merge_aligns"].as_array().map(|a| a.iter().map(|v| v.as_str().unwrap()).collect());
        let got: Option<Vec<&str>> = m.merge_aligns.as_ref().map(|a| {
            a.iter()
                .map(|x| match x {
                    Align::Left => "left",
                    Align::Right => "right",
                    Align::Center => "center",
                })
                .collect()
        });
        assert_eq!(got, aligns, "aligns of {}", m.region);
        if let Some(png) = r["merged_png"].as_str() {
            assert_eq!(m.image.as_ref().unwrap(), &load(png), "stitched image of {}", m.region);
        }
    }
    // the stitched images are taller than the boxes of their first member, and the thin pair is untouched
    assert_eq!(merged[1].image.as_ref().unwrap().height, 180 + 110);
    assert_eq!(merged[3].image.as_ref().unwrap().width, 450);
}
