//! Crops of regions: the axis-aligned box with the area outside the quad whitened, the same with the page
//! rectification (perspective warp), a quarter turn, and the white-margin trim used for formulas.
//!
//! Follow PaddleX `CropByBoxes` and `rectify_shape_crop` (`components/common/crop_image_regions.py`) and
//! `crop_margin` (`pipelines/paddleocr_vl/utils.py`), Apache-2.0. Upstream cuts the integer box out of the page and,
//! in the default `auto` shape mode, whitens what lies outside the quad (`cv2.fillPoly`, border included); with a
//! page correction every crop is warped by the one page matrix instead. Interpolation is bilinear with a white
//! border, like `cv2.warpPerspective(INTER_LINEAR)` (without OpenCV's fixed-point rounding of coordinates).

use crate::geometry::{contains, polygon_area, Point};
use crate::image::Rgb;
use crate::rectify::{apply, inverse, mul, Mat3, PageCorrection};

/// The pixels of the box `[x1, y1, x2, y2]` (clipped to the image), with everything outside `quad` set to white.
/// The corners are cut to integers first (`astype(int32)`) and taken relative to the box.
pub fn crop_box(img: &Rgb, bbox: [i32; 4], quad: Option<&[Point; 4]>) -> Rgb {
    let x1 = bbox[0].clamp(0, img.width as i32) as usize;
    let y1 = bbox[1].clamp(0, img.height as i32) as usize;
    let x2 = (bbox[2].clamp(0, img.width as i32) as usize).max(x1);
    let y2 = (bbox[3].clamp(0, img.height as i32) as usize).max(y1);
    let (w, h) = (x2 - x1, y2 - y1);
    let mut out = Rgb::new(w, h, 255);
    for y in 0..h {
        let src = ((y1 + y) * img.width + x1) * 3;
        out.data[y * w * 3..(y + 1) * w * 3].copy_from_slice(&img.data[src..src + w * 3]);
    }
    if let Some(q) = quad {
        let poly: Vec<Point> =
            q.iter().map(|p| [(p[0] as i32 - bbox[0]) as f64, (p[1] as i32 - bbox[1]) as f64]).collect();
        whiten_outside(&mut out, &poly, 0.0, 0.0);
    }
    out
}

fn whiten_outside(img: &mut Rgb, poly: &[Point], dx: f64, dy: f64) {
    for y in 0..img.height {
        for x in 0..img.width {
            if !contains(poly, [x as f64 + dx, y as f64 + dy]) {
                img.set(x, y, [255; 3]);
            }
        }
    }
}

/// `numpy.rot90(img, k)`: k quarter turns counter-clockwise.
pub fn rot90(img: &Rgb, k: u8) -> Rgb {
    let (w, h) = (img.width, img.height);
    match k % 4 {
        0 => img.clone(),
        2 => {
            let mut o = Rgb::new(w, h, 0);
            for y in 0..h {
                for x in 0..w {
                    o.set(w - 1 - x, h - 1 - y, img.pixel(x, y));
                }
            }
            o
        }
        1 => {
            // result[i][j] = img[j][w - 1 - i], size w rows x h columns
            let mut o = Rgb::new(h, w, 0);
            for i in 0..w {
                for j in 0..h {
                    o.set(j, i, img.pixel(w - 1 - i, j));
                }
            }
            o
        }
        _ => {
            // result[i][j] = img[h - 1 - j][i]
            let mut o = Rgb::new(h, w, 0);
            for i in 0..w {
                for j in 0..h {
                    o.set(j, i, img.pixel(i, h - 1 - j));
                }
            }
            o
        }
    }
}

/// `cv2.warpPerspective(img, m, (width, height), INTER_LINEAR, BORDER_CONSTANT, white)`: `m` maps source to
/// destination pixels.
pub fn warp_perspective(img: &Rgb, m: &Mat3, width: usize, height: usize) -> Option<Rgb> {
    let inv = inverse(m)?;
    let mut out = Rgb::new(width, height, 255);
    let fetch = |x: i64, y: i64, c: usize| -> f64 {
        if x < 0 || y < 0 || x >= img.width as i64 || y >= img.height as i64 {
            255.0
        } else {
            img.data[(y as usize * img.width + x as usize) * 3 + c] as f64
        }
    };
    for y in 0..height {
        for x in 0..width {
            let [sx, sy] = apply(&inv, [x as f64, y as f64]);
            if !sx.is_finite() || !sy.is_finite() {
                continue;
            }
            let (fx, fy) = (sx.floor(), sy.floor());
            let (tx, ty) = (sx - fx, sy - fy);
            let (ix, iy) = (fx as i64, fy as i64);
            for c in 0..3 {
                let top = fetch(ix, iy, c) * (1.0 - tx) + fetch(ix + 1, iy, c) * tx;
                let bottom = fetch(ix, iy + 1, c) * (1.0 - tx) + fetch(ix + 1, iy + 1, c) * tx;
                out.data[(y * width + x) * 3 + c] =
                    (top * (1.0 - ty) + bottom * ty).round_ties_even().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Some(out)
}

/// One region cut out of the page with its shape rectified by the page matrix (`rectify_shape_crop`): the shape is
/// mapped, its bounding box in the rectified frame becomes the crop, and the crop is scaled uniformly so that the
/// rectified shape has the area of the original (the side growth is capped at `max_scale`). Returns the crop and the
/// matrix from page pixels to crop pixels, or `None` when the region degenerates.
pub fn rectify_shape_crop(
    img: &Rgb,
    shape: &[Point],
    h: &Mat3,
    min_size: usize,
    max_scale: f64,
) -> Option<(Rgb, Mat3)> {
    let warped: Vec<Point> = shape.iter().map(|&p| apply(h, p)).collect();
    let (area_src, area_dst) = (polygon_area(shape), polygon_area(&warped));
    let mut scale = if area_src > 0.0 && area_dst > 0.0 { (area_src / area_dst).sqrt() } else { 1.0 };
    let extent = |pts: &[Point]| -> [f64; 2] {
        let b = crate::geometry::bounds(pts);
        [b[2] - b[0], b[3] - b[1]]
    };
    // sides sorted by length: after a quarter turn width and height trade places
    let mut in_sides = extent(shape).map(|v| v.max(1.0));
    in_sides.sort_by(f64::total_cmp);
    let mut out_sides = extent(&warped).map(|v| v * scale);
    out_sides.sort_by(f64::total_cmp);
    let grow = (out_sides[0] / in_sides[0]).max(out_sides[1] / in_sides[1]);
    if grow > max_scale {
        scale *= max_scale / grow;
    }
    let scaled: Vec<Point> = warped.iter().map(|p| [p[0] * scale, p[1] * scale]).collect();
    let b = crate::geometry::bounds(&scaled);
    let (width, height) = ((b[2] - b[0]).round_ties_even(), (b[3] - b[1]).round_ties_even());
    if width < min_size as f64 || height < min_size as f64 {
        return None;
    }
    let matrix = mul(&[[scale, 0.0, -b[0]], [0.0, scale, -b[1]], [0.0, 0.0, 1.0]], h);
    let mut crop = warp_perspective(img, &matrix, width as usize, height as usize)?;
    let polygon: Vec<Point> =
        shape.iter().map(|&p| apply(&matrix, p)).map(|p| [p[0].round_ties_even(), p[1].round_ties_even()]).collect();
    whiten_outside(&mut crop, &polygon, 0.0, 0.0);
    Some((crop, matrix))
}

/// The crop of a region under a page correction: the full homography when there is one, a bare quarter turn
/// otherwise; no correction is the plain [`crop_box`].
pub fn crop_region(img: &Rgb, bbox: [i32; 4], quad: &[Point; 4], correction: Option<&PageCorrection>) -> Rgb {
    match correction {
        Some(PageCorrection::Homography(h)) => {
            if let Some((crop, _)) = rectify_shape_crop(img, quad, h, 2, 4.0) {
                return crop;
            }
            crop_box(img, bbox, Some(quad))
        }
        Some(PageCorrection::Rot90(k)) => rot90(&crop_box(img, bbox, Some(quad)), *k),
        None => crop_box(img, bbox, Some(quad)),
    }
}

/// Trims the white margin of a crop (`crop_margin`): gray = 0.299 R + 0.587 G + 0.114 B, stretched to 0..255 by its
/// own minimum and maximum, every pixel up to 200 counts as ink, the crop becomes the bounding box of the ink.
/// A flat or ink-free crop is returned as it is.
pub fn crop_margin(img: &Rgb) -> Rgb {
    let gray: Vec<u8> = img
        .data
        .chunks_exact(3)
        .map(|p| ((299 * p[0] as u32 + 587 * p[1] as u32 + 114 * p[2] as u32 + 500) / 1000) as u8)
        .collect();
    let (min, max) = (gray.iter().copied().min().unwrap_or(0) as i32, gray.iter().copied().max().unwrap_or(0) as i32);
    if max == min {
        return img.clone();
    }
    let (mut x1, mut y1, mut x2, mut y2) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..img.height {
        for x in 0..img.width {
            let v = gray[y * img.width + x] as i32;
            let stretched = (v - min) * 255 / (max - min);
            if stretched <= 200 {
                x1 = x1.min(x);
                y1 = y1.min(y);
                x2 = x2.max(x);
                y2 = y2.max(y);
            }
        }
    }
    if x1 == usize::MAX {
        return img.clone();
    }
    crop_box(img, [x1 as i32, y1 as i32, x2 as i32 + 1, y2 as i32 + 1], None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(w: usize, h: usize) -> Rgb {
        let mut i = Rgb::new(w, h, 0);
        for y in 0..h {
            for x in 0..w {
                i.set(x, y, [(y * w + x) as u8, 0, 0]);
            }
        }
        i
    }

    #[test]
    fn quarter_turns_follow_numpy() {
        // np.rot90([[0,1,2],[3,4,5]]) = [[2,5],[1,4],[0,3]]
        let r = rot90(&numbered(3, 2), 1);
        assert_eq!((r.width, r.height), (2, 3));
        let v: Vec<u8> = (0..6).map(|i| r.pixel(i % 2, i / 2)[0]).collect();
        assert_eq!(v, vec![2, 5, 1, 4, 0, 3]);
        // k = 3 is the inverse of k = 1; k = 2 twice is the image
        assert_eq!(rot90(&rot90(&numbered(3, 2), 1), 3), numbered(3, 2));
        assert_eq!(rot90(&rot90(&numbered(3, 2), 2), 2), numbered(3, 2));
        let v: Vec<u8> = {
            let r = rot90(&numbered(3, 2), 3);
            (0..6).map(|i| r.pixel(i % 2, i / 2)[0]).collect()
        };
        assert_eq!(v, vec![3, 0, 4, 1, 5, 2]);
    }

    #[test]
    fn box_crop_whitens_outside_the_quad() {
        let img = Rgb::new(20, 20, 10);
        // a diamond inside the box [0, 0, 10, 10]
        let q = [[5.0, 0.0], [10.0, 5.0], [5.0, 10.0], [0.0, 5.0]];
        let c = crop_box(&img, [0, 0, 10, 10], Some(&q));
        assert_eq!((c.width, c.height), (10, 10));
        assert_eq!(c.pixel(5, 5), [10; 3]);
        assert_eq!(c.pixel(0, 0), [255; 3]);
        assert_eq!(c.pixel(9, 9), [255; 3]);
        // without a quad: the box as it is, clipped to the image
        assert_eq!(crop_box(&img, [15, 15, 30, 30], None).width, 5);
    }

    #[test]
    fn identity_warp_and_shifted_warp() {
        let img = numbered(8, 8);
        let same = warp_perspective(&img, &crate::rectify::IDENTITY, 8, 8).unwrap();
        assert_eq!(same, img);
        // shift by (+2, +1): destination (x, y) shows source (x - 2, y - 1); the border is white
        let shifted = warp_perspective(&img, &[[1.0, 0.0, 2.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]], 8, 8).unwrap();
        assert_eq!(shifted.pixel(3, 2), img.pixel(1, 1));
        assert_eq!(shifted.pixel(0, 0), [255; 3]);
    }

    #[test]
    fn rectifying_a_tilted_rectangle_gives_an_upright_crop() {
        // a 40 x 20 rectangle rotated by 10 degrees on a page; the homography that undoes it
        let a = 10f64.to_radians();
        let (c, s) = (a.cos(), a.sin());
        let mut img = Rgb::new(100, 100, 255);
        let rot =
            |p: Point| [50.0 + (p[0] - 50.0) * c - (p[1] - 50.0) * s, 50.0 + (p[0] - 50.0) * s + (p[1] - 50.0) * c];
        let rect = [[30.0, 40.0], [70.0, 40.0], [70.0, 60.0], [30.0, 60.0]];
        let quad: Vec<Point> = rect.iter().map(|&p| rot(p)).collect();
        for y in 0..100 {
            for x in 0..100 {
                if contains(&quad, [x as f64, y as f64]) {
                    img.set(x, y, [0; 3]);
                }
            }
        }
        let undo = [[c, s, 50.0 - 50.0 * c - 50.0 * s], [-s, c, 50.0 + 50.0 * s - 50.0 * c], [0.0, 0.0, 1.0]];
        let (crop, _) = rectify_shape_crop(&img, &quad, &undo, 2, 4.0).unwrap();
        assert!(
            (crop.width as i64 - 40).abs() <= 1 && (crop.height as i64 - 20).abs() <= 1,
            "{} x {}",
            crop.width,
            crop.height
        );
        let dark = crop.data.chunks_exact(3).filter(|p| p[0] < 128).count();
        assert!(dark * 100 > crop.width * crop.height * 90, "{dark} dark of {}", crop.width * crop.height);
    }

    #[test]
    fn margin_trim_finds_the_ink() {
        let mut img = Rgb::new(30, 20, 255);
        for y in 5..9 {
            for x in 10..22 {
                img.set(x, y, [0; 3]);
            }
        }
        let c = crop_margin(&img);
        assert_eq!((c.width, c.height), (12, 4));
        assert_eq!(crop_margin(&Rgb::new(5, 5, 255)).width, 5);
    }
}
