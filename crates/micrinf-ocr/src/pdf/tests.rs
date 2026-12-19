use super::*;

#[test]
fn page_selections() {
    assert_eq!(parse_pages(None, 4).unwrap(), vec![1, 2, 3, 4]);
    assert_eq!(parse_pages(Some("3"), 10).unwrap(), vec![3]);
    assert_eq!(parse_pages(Some("3-7"), 10).unwrap(), vec![3, 4, 5, 6, 7]);
    assert_eq!(parse_pages(Some("3,5,9-12"), 12).unwrap(), vec![3, 5, 9, 10, 11, 12]);
    assert_eq!(parse_pages(Some("8-"), 10).unwrap(), vec![8, 9, 10]);
    // ascending and each once, whatever the order of the list
    assert_eq!(parse_pages(Some("5, 1-3,2"), 10).unwrap(), vec![1, 2, 3, 5]);
}

#[test]
fn bad_page_selections_say_what_is_wrong() {
    // "3-" on a 2-page file starts past the end
    for bad in ["", "0", "a", "3-", "7-3", "1,,2", "-4", "1-x"] {
        let e = parse_pages(Some(bad), 2).unwrap_err().to_string();
        assert!(e.contains("--pages"), "{bad}: {e}");
    }
    let e = parse_pages(Some("2-20"), 10).unwrap_err().to_string();
    assert!(e.contains("past the end") && e.contains("10"), "{e}");
}

#[test]
fn pdf_signature_and_page_size() {
    assert!(is_pdf(b"%PDF-1.7\n..."));
    assert!(is_pdf(b"junk\n%PDF-1.4"));
    assert!(!is_pdf(b"\x89PNG"));
    assert_eq!(pixel_size(612.0, 792.0, 200.0).unwrap(), (1700, 2200));
    assert!(pixel_size(0.0, 792.0, 200.0).is_err());
    // a page too large for an image is drawn at a lower resolution that fits
    let (w, h) = pixel_size(877.5, 8132.25, 200.0).unwrap();
    assert!(w * h <= crate::image::MAX_DECODED_PIXELS && w * h > 40_000_000, "{w} x {h}");
    assert!(fit_dpi(877.5, 8132.25, 200.0) < 200.0 && fit_dpi(612.0, 792.0, 200.0) == 200.0);
}

#[cfg(target_os = "macos")]
mod render {
    use super::*;

    fn fixture() -> Vec<u8> {
        std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pages.pdf")).unwrap()
    }

    fn dark(img: &Rgb) -> usize {
        img.data.chunks_exact(3).filter(|p| p[0] < 128).count()
    }

    #[test]
    fn the_page_count_and_the_sizes_at_200_dpi() {
        let pdf = Pdf::open(&fixture()).unwrap();
        assert_eq!(pdf.pages(), 4);
        // letter; a 400 x 200 pt box; letter turned by 90 degrees; the 300 x 100 pt crop box of a letter page
        assert_eq!(pdf.render(1, 200.0).unwrap().width, 1700);
        let sizes: Vec<_> = (1..=4).map(|n| pdf.page_size(n, 200.0).unwrap()).collect();
        assert_eq!(sizes, vec![(1700, 2200), (1111, 556), (2200, 1700), (833, 278)]);
        for (n, size) in sizes.iter().enumerate() {
            let img = pdf.render(n + 1, 200.0).unwrap();
            assert_eq!((img.width, img.height), *size, "page {}", n + 1);
            assert_eq!(img.data.len(), img.width * img.height * 3);
        }
        // the resolution scales the size
        assert_eq!(pdf.page_size(1, 100.0).unwrap(), (850, 1100));
        assert_eq!(pdf.effective_dpi(1, 200.0).unwrap(), 200.0);
    }

    #[test]
    fn pages_are_drawn_on_white_and_not_blank() {
        let pdf = Pdf::open(&fixture()).unwrap();
        for n in 1..=4 {
            let img = pdf.render(n, 200.0).unwrap();
            let d = dark(&img);
            assert!(d > 200, "page {n} is blank ({d} dark pixels)");
            assert!(d < img.width * img.height / 2, "page {n} is mostly dark");
            // the corner of every page is the white background
            assert_eq!(img.pixel(img.width - 1, 0), [255, 255, 255], "page {n}");
        }
    }

    #[test]
    fn the_square_is_where_the_rotation_puts_it() {
        let pdf = Pdf::open(&fixture()).unwrap();
        // page 1: the square is at the lower left (36..108 pt = 100..300 px from the left and the bottom)
        let p1 = pdf.render(1, 200.0).unwrap();
        assert_eq!(p1.pixel(200, 2200 - 200), [0, 0, 0]);
        assert_eq!(p1.pixel(200, 200), [255, 255, 255]);
        // page 3 is turned by 90 degrees clockwise: the lower left becomes the upper left
        let p3 = pdf.render(3, 200.0).unwrap();
        assert_eq!(p3.pixel(200, 200), [0, 0, 0]);
        assert_eq!(p3.pixel(200, 1700 - 200), [255, 255, 255]);
    }

    #[test]
    fn the_crop_box_is_what_is_shown() {
        let pdf = Pdf::open(&fixture()).unwrap();
        // page 4: the text lies inside the crop box, the picture has the crop box's size
        let p4 = pdf.render(4, 200.0).unwrap();
        assert_eq!((p4.width, p4.height), (833, 278));
        assert!(dark(&p4) > 200);
    }

    #[test]
    fn unreadable_files_and_missing_pages_are_errors() {
        let e = |r: Result<Pdf>| r.err().unwrap().to_string();
        assert!(e(Pdf::open(b"hello")).contains("not a PDF"));
        assert!(e(Pdf::open(b"%PDF-1.4\nnothing else")).contains("PDF"));
        let pdf = Pdf::open(&fixture()).unwrap();
        assert!(pdf.render(0, 200.0).is_err());
        assert!(pdf.render(5, 200.0).unwrap_err().to_string().contains("4 page"));
        assert!(pdf.render(1, 0.0).is_err());
    }

    #[test]
    fn a_file_without_pages_is_refused() {
        let mut text = String::from_utf8(fixture()).unwrap();
        text = text.replace("/Kids [5 0 R 7 0 R 9 0 R 11 0 R] /Count 4", "/Kids [] /Count 0");
        assert!(text.contains("/Count 0"));
        let e = Pdf::open(text.as_bytes()).err().unwrap().to_string();
        assert!(e.contains("no pages") || e.contains("cannot be read"), "{e}");
    }
}
