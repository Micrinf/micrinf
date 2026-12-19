mod common;

use micrinf_ocr::image::{decode_image, layout_input};

#[test]
fn layout_input_matches_the_reference_preprocessing() {
    let page = decode_image(&std::fs::read(common::fixture_path("page.png")).unwrap()).unwrap();
    assert_eq!((page.width, page.height), (1240, 1754));
    let reference = decode_image(&std::fs::read(common::fixture_path("layout_page_800.png")).unwrap()).unwrap();
    assert_eq!((reference.width, reference.height), (800, 800));
    let got = layout_input(&page, 800);
    let (mut differing, mut worst) = (0usize, 0f32);
    for c in 0..3 {
        for i in 0..800 * 800 {
            let want = reference.data[i * 3 + c] as f32 / 255.0;
            let d = (got[c * 800 * 800 + i] - want).abs() * 255.0;
            if d > 0.5 {
                differing += 1;
            }
            worst = worst.max(d);
        }
    }
    println!("values differing: {differing} of {}, worst {worst}", 3 * 800 * 800);
    assert!(worst <= 1.0 + 1e-3 && differing * 1000 < 3 * 800 * 800, "{differing} values differ, worst {worst}");
}
