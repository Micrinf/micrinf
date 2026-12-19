//! Not in the upstream pipeline: text inside a picture is not read as text as well. The layout model often puts text
//! boxes (most often `figure_title`) on the labels, axes or lettering of an `image`, `chart` or `seal`; the recognizer
//! would read them and repeat them as text after the picture, which already shows them. A region that is not a
//! picture and of which at least [`MIN_INSIDE`] lies inside a picture region is dropped before it is read.
//!
//! Left alone: tables (a table in a figure is read as a table), the header and footer pictures, and every picture that
//! is most of the page ([`MAX_PAGE_SHARE`]): a scanned or photographed page can be labelled as one picture, and its
//! text is the point of the page. A caption outside the picture stays.
use crate::layout::Region;

/// The part of a region that must lie inside a picture for it to go.
pub const MIN_INSIDE: f64 = 0.9;
/// A picture of more than this part of the page is not looked at (the page itself is the picture).
pub const MAX_PAGE_SHARE: f64 = 0.7;
/// Labels of pictures that hold text which is not to be read separately (not the header and footer pictures).
const PICTURES: [&str; 3] = ["image", "chart", "seal"];
/// Labels that stay even inside a picture.
const KEEP: [&str; 3] = ["table", "header_image", "footer_image"];

fn area(b: [i32; 4]) -> f64 {
    f64::from((b[2] - b[0]).max(0)) * f64::from((b[3] - b[1]).max(0))
}

/// The part of `inner`'s area that lies inside `outer`.
fn inside(inner: [i32; 4], outer: [i32; 4]) -> f64 {
    let w = (inner[2].min(outer[2]) - inner[0].max(outer[0])).max(0);
    let h = (inner[3].min(outer[3]) - inner[1].max(outer[1])).max(0);
    let a = area(inner);
    if a == 0.0 {
        0.0
    } else {
        f64::from(w) * f64::from(h) / a
    }
}

/// Drops the regions that lie inside a picture of a `width` x `height` page; the reading numbers that are left are
/// numbered from 1 again. Returns how many went.
pub fn drop_inside_pictures(regions: &mut Vec<Region>, width: usize, height: usize) -> usize {
    let page = (width * height) as f64;
    let pictures: Vec<[i32; 4]> = regions
        .iter()
        .filter(|r| PICTURES.contains(&r.label) && area(r.bbox) <= MAX_PAGE_SHARE * page)
        .map(|r| r.bbox)
        .collect();
    let before = regions.len();
    regions.retain(|r| {
        PICTURES.contains(&r.label)
            || KEEP.contains(&r.label)
            || !pictures.iter().any(|p| *p != r.bbox && inside(r.bbox, *p) >= MIN_INSIDE)
    });
    let gone = before - regions.len();
    if gone > 0 {
        for (next, r) in (1..).zip(regions.iter_mut().filter(|r| r.order.is_some())) {
            r.order = Some(next);
        }
    }
    gone
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(label: &'static str, bbox: [i32; 4], order: Option<u32>) -> Region {
        let [x0, y0, x1, y1] = bbox.map(f64::from);
        Region { class: 0, label, score: 0.9, bbox, quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], order }
    }

    fn labels(r: &[Region]) -> Vec<&str> {
        r.iter().map(|r| r.label).collect()
    }

    #[test]
    fn text_inside_a_picture_goes_and_the_numbers_close_up() {
        let mut r = vec![
            region("text", [0, 0, 400, 100], Some(1)),
            region("chart", [0, 150, 400, 600], None),
            region("figure_title", [10, 560, 390, 590], None),
            region("text", [20, 200, 100, 220], Some(2)),
            region("text", [0, 700, 400, 800], Some(3)),
        ];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 2);
        assert_eq!(labels(&r), ["text", "chart", "text"]);
        assert_eq!(r.iter().map(|r| r.order).collect::<Vec<_>>(), [Some(1), None, Some(2)]);
    }

    #[test]
    fn nine_tenths_inside_goes_less_stays() {
        // 100 x 100 box with 10 % (10 columns) outside: stays at 0.9 only when exactly there
        let mut r = vec![region("image", [0, 0, 500, 500], None), region("text", [410, 100, 510, 200], Some(1))];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 1, "90 % inside");
        let mut r = vec![region("image", [0, 0, 500, 500], None), region("text", [420, 100, 520, 200], Some(1))];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 0, "80 % inside");
        assert_eq!(labels(&r), ["image", "text"]);
    }

    #[test]
    fn a_caption_outside_the_picture_stays() {
        let mut r = vec![region("image", [0, 0, 500, 500], None), region("figure_title", [0, 505, 500, 540], None)];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 0);
    }

    #[test]
    fn a_picture_that_is_most_of_the_page_keeps_its_text() {
        // a scanned page labelled as one picture: 80 % of the page
        let mut r = vec![region("image", [0, 0, 1000, 800], None), region("text", [100, 100, 900, 300], Some(1))];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 0);
        assert_eq!(labels(&r), ["image", "text"]);
        // just under the guard it counts as a picture again
        let mut r = vec![region("image", [0, 0, 1000, 690], None), region("text", [100, 100, 900, 300], Some(1))];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 1);
        // one big picture does not protect text inside a smaller one
        let mut r = vec![
            region("image", [0, 0, 1000, 800], None),
            region("chart", [100, 100, 500, 500], None),
            region("text", [150, 150, 300, 200], Some(1)),
        ];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 1);
    }

    #[test]
    fn tables_header_pictures_and_pictures_in_pictures_stay() {
        let mut r = vec![
            region("chart", [0, 0, 500, 500], None),
            region("table", [50, 50, 300, 300], None),
            region("header_image", [0, 0, 100, 30], None),
            region("image", [60, 60, 200, 200], None),
            region("seal", [300, 300, 400, 400], None),
        ];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 0);
        assert_eq!(r.len(), 5);
    }

    #[test]
    fn a_header_image_is_not_a_picture_that_swallows_text() {
        let mut r = vec![region("header_image", [0, 0, 500, 100], None), region("text", [10, 10, 200, 50], Some(1))];
        assert_eq!(drop_inside_pictures(&mut r, 1000, 1000), 0);
    }
}
