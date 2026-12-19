//! Not in the upstream pipeline: two text boxes of the layout model that overlap by a part of a line (an affiliation box
//! that starts inside the name line above it) make the recognizer read the cut letters of that line a second time, as
//! a garbled line. The top of the lower box moves down to the bottom of the upper one.
use crate::layout::Region;

/// Labels of boxes that hold lines of text.
const TEXT_LABELS: [&str; 8] =
    ["text", "abstract", "content", "reference_content", "paragraph_title", "doc_title", "figure_title", "footnote"];
/// An overlap is trimmed when it is at most this part of the height of the smaller box (a box of one line is a line)
/// and the boxes share at least [`MIN_COLUMN_SHARE`] of the width of the narrower one.
const MAX_OVERLAP: f64 = 0.6;
const MIN_COLUMN_SHARE: f64 = 0.5;

/// Moves the top of the lower box of every pair of overlapping text boxes down to the bottom of the upper box (the
/// top corners of its quad with it). Boxes that overlap by more than [`MAX_OVERLAP`] of the smaller one, or that are
/// side by side, stay as they are.
pub fn trim_overlaps(regions: &mut [Region]) {
    for i in 0..regions.len() {
        for j in 0..regions.len() {
            if i == j || !TEXT_LABELS.contains(&regions[i].label) || !TEXT_LABELS.contains(&regions[j].label) {
                continue;
            }
            let (a, b) = (regions[i].bbox, regions[j].bbox);
            // a is the upper box: it starts higher, and ends inside b
            if !(a[1] < b[1] && a[3] > b[1] && a[3] < b[3]) {
                continue;
            }
            let share = (a[2].min(b[2]) - a[0].max(b[0])) as f64;
            let narrow = (a[2] - a[0]).min(b[2] - b[0]).max(1) as f64;
            let overlap = (a[3] - b[1]) as f64;
            let small = (a[3] - a[1]).min(b[3] - b[1]).max(1) as f64;
            if share < MIN_COLUMN_SHARE * narrow || overlap > MAX_OVERLAP * small {
                continue;
            }
            let top = a[3];
            let r = &mut regions[j];
            r.bbox[1] = top;
            for p in r.quad.iter_mut().filter(|p| p[1] < f64::from(b[1] + b[3]) / 2.0) {
                p[1] = top as f64;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(label: &'static str, bbox: [i32; 4]) -> Region {
        let [x0, y0, x1, y1] = bbox.map(f64::from);
        Region { class: 0, label, score: 0.9, bbox, quad: [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], order: Some(1) }
    }

    #[test]
    fn a_box_that_starts_inside_the_line_above_it_starts_below_it() {
        // a name line 338..371 and the affiliation box 357..511
        let mut r = vec![region("text", [407, 338, 618, 371]), region("text", [214, 357, 801, 511])];
        trim_overlaps(&mut r);
        assert_eq!(r[0].bbox, [407, 338, 618, 371]);
        assert_eq!(r[1].bbox, [214, 371, 801, 511]);
        assert_eq!((r[1].quad[0][1], r[1].quad[1][1], r[1].quad[2][1]), (371.0, 371.0, 511.0));
    }

    #[test]
    fn the_order_in_the_list_does_not_matter() {
        let mut r = vec![region("text", [214, 357, 801, 511]), region("text", [407, 338, 618, 371])];
        trim_overlaps(&mut r);
        assert_eq!(r[0].bbox, [214, 371, 801, 511]);
        assert_eq!(r[1].bbox, [407, 338, 618, 371]);
    }

    #[test]
    fn a_deep_overlap_is_left_alone() {
        let mut r = vec![region("text", [100, 100, 500, 140]), region("text", [100, 110, 500, 300])];
        let before = r.clone();
        trim_overlaps(&mut r);
        assert_eq!(r, before);
    }

    #[test]
    fn boxes_side_by_side_and_other_labels_are_left_alone() {
        let mut side = vec![region("text", [100, 100, 300, 140]), region("text", [320, 130, 500, 300])];
        let mut other = vec![region("text", [100, 100, 500, 140]), region("chart", [100, 130, 500, 300])];
        let (s, o) = (side.clone(), other.clone());
        trim_overlaps(&mut side);
        trim_overlaps(&mut other);
        assert_eq!((side, other), (s, o));
    }
}
