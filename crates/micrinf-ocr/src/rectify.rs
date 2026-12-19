//! Page rectification from the layout model's `warp_params` (roll, quadrant confidence, shear, kx, ky).
//!
//! Port of PaddleX `paddlex/inference/pipelines/components/common/page_rectify.py` (`build_page_homography`,
//! `plan_page_correction`, `split_roll`, `keystone_deg`; Apache-2.0). The four geometric values are defined on the
//! network input, the page squashed to a square, so the correction is
//! `H = S_out^-1 T(+c) U(shear) R(roll) P(kx, ky) T(-c) S_in`. It is off by default in the pipeline
//! ([`crate::page::PageConfig::rectify`]): on a page that is not deformed it only costs a resampling.

use crate::geometry::Point;

/// A 3 x 3 matrix, row-major.
pub type Mat3 = [[f64; 3]; 3];

pub const IDENTITY: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

pub fn mul(a: &Mat3, b: &Mat3) -> Mat3 {
    let mut m = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            m[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    m
}

pub fn inverse(m: &Mat3) -> Option<Mat3> {
    let c = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ];
    let det = m[0][0] * c[0][0] + m[0][1] * c[1][0] + m[0][2] * c[2][0];
    if det.abs() < 1e-18 {
        return None;
    }
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = c[i][j] / det;
        }
    }
    Some(r)
}

/// Maps a point by the homography (`cv2.perspectiveTransform`).
pub fn apply(m: &Mat3, p: Point) -> Point {
    let w = m[2][0] * p[0] + m[2][1] * p[1] + m[2][2];
    [(m[0][0] * p[0] + m[0][1] * p[1] + m[0][2]) / w, (m[1][0] * p[0] + m[1][1] * p[1] + m[1][2]) / w]
}

/// Defaults of the gates, in degrees (`DEFAULT_*` of page_rectify.py and the 1.8 pipeline configuration).
#[derive(Debug, Clone, Copy)]
pub struct RectifyConfig {
    pub conf_thresh: f64,
    pub min_roll: f64,
    pub min_shear: f64,
    pub min_keystone: f64,
}

impl Default for RectifyConfig {
    fn default() -> Self {
        Self { conf_thresh: 0.9, min_roll: 2.0, min_shear: 2.0, min_keystone: 2.0 }
    }
}

/// Smallest projective denominator allowed on the canvas (caps the local magnification near 6.7x).
const MIN_DENOM: f64 = 0.15;

/// What to do with every crop of one page: the full homography, or a bare quarter turn (`rot90_k` times 90 degrees
/// counter-clockwise, `numpy.rot90`).
#[derive(Debug, Clone, PartialEq)]
pub enum PageCorrection {
    Homography(Mat3),
    Rot90(u8),
}

fn projective(kx: f64, ky: f64, w: f64, h: f64) -> Mat3 {
    let half = 0.5 * (kx.abs() + ky.abs());
    let (mut kx, mut ky) = (kx, ky);
    if 1.0 - half < MIN_DENOM && half > 1e-12 {
        let s = (1.0 - MIN_DENOM) / half;
        kx *= s;
        ky *= s;
    }
    let mut m = IDENTITY;
    m[2][0] = kx / w;
    m[2][1] = ky / h;
    m
}

fn close_to_identity(m: &Mat3) -> bool {
    (0..3).all(|i| (0..3).all(|j| (m[i][j] - IDENTITY[i][j]).abs() <= 1e-8 + 1e-5 * IDENTITY[i][j].abs()))
}

/// The rectifying homography in the pixels of a `height` x `width` page, or `None` when every stage is below its
/// threshold. Stages: projective (kx, ky), roll, shear (applied right to left in that order).
pub fn build_page_homography(
    height: usize,
    width: usize,
    warp: [f64; 5],
    min_roll: f64,
    min_shear: f64,
    min_tilt: f64,
    max_tilt: f64,
) -> Option<Mat3> {
    let [roll, _conf, shear, kx, ky] = warp;
    let (h, w) = (height as f64, width as f64);
    let side = w.max(h);
    let mut m = IDENTITY;
    let tilt = kx.abs().max(ky.abs());
    if min_tilt <= tilt && tilt <= max_tilt {
        m = projective(kx, ky, side, side);
    }
    if roll.abs() >= min_roll {
        let a = roll.to_radians();
        let (c, s) = (a.cos(), a.sin());
        m = mul(&[[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], &m);
    }
    if shear.abs() >= min_shear {
        let t = shear.to_radians().tan();
        m = mul(&[[1.0, t, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], &m);
    }
    if close_to_identity(&m) {
        return None;
    }
    // after an odd number of quarter turns the upright page's width is the input's height
    let odd = (roll / 90.0).round_ties_even() as i64 % 2 != 0;
    let (out_w, out_h) = if odd { (h, w) } else { (w, h) };
    let sq_in = [[side / w, 0.0, 0.0], [0.0, side / h, 0.0], [0.0, 0.0, 1.0]];
    let sq_out = [[side / out_w, 0.0, 0.0], [0.0, side / out_h, 0.0], [0.0, 0.0, 1.0]];
    let ctr = [[1.0, 0.0, -side / 2.0], [0.0, 1.0, -side / 2.0], [0.0, 0.0, 1.0]];
    let inv = |x: &Mat3| inverse(x).expect("regular");
    let r = mul(&inv(&sq_out), &inv(&ctr));
    Some(mul(&mul(&mul(&r, &m), &ctr), &sq_in))
}

/// `roll = 90 * q + residual`, with `q` in 0..=3 and the residual in [-45, 45].
pub fn split_roll(roll: f64) -> (u8, f64) {
    let n = (roll / 90.0).round_ties_even() as i64;
    (n.rem_euclid(4) as u8, roll - 90.0 * n as f64)
}

/// How far correcting the keystone turns the page's border, in degrees (the larger of the two directions).
pub fn keystone_deg(height: usize, width: usize, kx: f64, ky: f64) -> f64 {
    let (h, w) = (height as f64, width as f64);
    (kx.abs() * h / (2.0 * w)).atan().max((ky.abs() * w / (2.0 * h)).atan()).to_degrees()
}

/// Decides how to correct one page (`plan_page_correction`): nothing when the quadrant confidence is below the
/// threshold or the values are not finite; the full homography when the residual roll, the shear or the keystone
/// is significant; otherwise a bare quarter turn when the page is turned; otherwise nothing.
pub fn plan_page_correction(
    height: usize,
    width: usize,
    warp: [f32; 5],
    cfg: &RectifyConfig,
) -> Option<PageCorrection> {
    let warp: [f64; 5] = warp.map(|v| v as f64);
    if !warp.iter().all(|v| v.is_finite()) {
        return None;
    }
    let [roll, conf, shear, kx, ky] = warp;
    if conf < cfg.conf_thresh {
        return None;
    }
    let (q, residual) = split_roll(roll);
    let significant = residual.abs() >= cfg.min_roll
        || shear.abs() >= cfg.min_shear
        || keystone_deg(height, width, kx, ky) >= cfg.min_keystone;
    if significant {
        if let Some(m) = build_page_homography(height, width, warp, 0.0, 0.0, 0.0, 1.5) {
            return Some(PageCorrection::Homography(m));
        }
    }
    if q != 0 {
        return Some(PageCorrection::Rot90((4 - q) % 4));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nothing_to_do_for_the_page_of_the_fixture() {
        // roll 0.18 deg, shear -0.09 deg, keystone ~0: below every gate
        let p = [0.17797852, 0.999992, -0.09445326, -0.00208943, -0.00685561];
        assert_eq!(plan_page_correction(1754, 1240, p, &RectifyConfig::default()), None);
    }

    #[test]
    fn quarter_turn_is_exact_and_confidence_gates() {
        let turn = [90.0, 0.99, 0.0, 0.0, 0.0];
        assert_eq!(plan_page_correction(100, 80, turn, &RectifyConfig::default()), Some(PageCorrection::Rot90(3)));
        assert_eq!(plan_page_correction(100, 80, [90.0, 0.5, 0.0, 0.0, 0.0], &RectifyConfig::default()), None);
        assert_eq!(plan_page_correction(100, 80, [f32::NAN, 1.0, 0.0, 0.0, 0.0], &RectifyConfig::default()), None);
        assert_eq!(split_roll(-90.0), (3, 0.0));
        assert_eq!(split_roll(92.0), (1, 2.0));
    }

    fn assert_close(got: &Mat3, want: &Mat3) {
        for i in 0..3 {
            for j in 0..3 {
                assert!((got[i][j] - want[i][j]).abs() < 1e-9, "{got:?} vs {want:?}");
            }
        }
    }

    #[test]
    fn homography_values_match_the_python_reference() {
        // values of the upstream build_page_homography (numpy), same arguments
        let m = build_page_homography(200, 100, [3.0, 1.0, 4.0, 0.1, -0.2], 0.0, 0.0, 0.0, 1.5).unwrap();
        assert_close(
            &m,
            &[
                [1.052289221324658, -0.041252488282462724, 1.510787762013372],
                [0.20467191248588767, 0.8986295347545739, -0.09654909975176906],
                [0.001, -0.001, 1.05],
            ],
        );
        // a quarter turn (odd quadrant) swaps the sides of the output page
        let m = build_page_homography(100, 80, [-90.0, 1.0, 1.5, 0.0, 0.0], 0.0, 0.0, 0.0, 1.5).unwrap();
        assert_close(
            &m,
            &[[-0.03273240196148358, 1.0, 1.3092960784593402], [-1.0, 4.898587196589413e-17, 80.0], [0.0, 0.0, 1.0]],
        );
        let inv = inverse(&m).unwrap();
        let back = apply(&inv, apply(&m, [10.0, 20.0]));
        assert!((back[0] - 10.0).abs() < 1e-9 && (back[1] - 20.0).abs() < 1e-9);
    }
}
