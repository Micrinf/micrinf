//! Points, quadrilaterals and the area of their overlap (the CPU stand-in for the shapely calls of the upstream
//! post-processing).

pub type Point = [f64; 2];
pub type Quad = [Point; 4];

/// Absolute area of a polygon (shoelace formula); `quad_area` of the upstream post-processing.
pub fn polygon_area(p: &[Point]) -> f64 {
    let n = p.len();
    let mut a = 0.0;
    for i in 0..n {
        let j = (i + 1) % n;
        a += p[i][0] * p[j][1] - p[j][0] * p[i][1];
    }
    a.abs() / 2.0
}

fn signed_area(p: &[Point]) -> f64 {
    let n = p.len();
    (0..n).map(|i| p[i][0] * p[(i + 1) % n][1] - p[(i + 1) % n][0] * p[i][1]).sum::<f64>() / 2.0
}

fn cross(o: Point, a: Point, b: Point) -> f64 {
    (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
}

/// True when all turns of the polygon have the same direction.
pub fn is_convex(p: &[Point]) -> bool {
    let n = p.len();
    let (mut pos, mut neg) = (false, false);
    for i in 0..n {
        let c = cross(p[i], p[(i + 1) % n], p[(i + 2) % n]);
        pos |= c > 1e-9;
        neg |= c < -1e-9;
    }
    !(pos && neg)
}

/// (min x, min y, max x, max y)
pub fn bounds(p: &[Point]) -> [f64; 4] {
    let mut b = [f64::MAX, f64::MAX, f64::MIN, f64::MIN];
    for q in p {
        b[0] = b[0].min(q[0]);
        b[1] = b[1].min(q[1]);
        b[2] = b[2].max(q[0]);
        b[3] = b[3].max(q[1]);
    }
    b
}

/// Sutherland-Hodgman: `subject` clipped by the convex polygon `clip`.
fn clip_convex(subject: &[Point], clip: &[Point]) -> Vec<Point> {
    let mut clip = clip.to_vec();
    if signed_area(&clip) < 0.0 {
        clip.reverse();
    }
    let mut out = subject.to_vec();
    for i in 0..clip.len() {
        if out.is_empty() {
            break;
        }
        let (a, b) = (clip[i], clip[(i + 1) % clip.len()]);
        let input = std::mem::take(&mut out);
        for k in 0..input.len() {
            let (p, q) = (input[k], input[(k + 1) % input.len()]);
            let (sp, sq) = (cross(a, b, p), cross(a, b, q));
            if sp >= 0.0 {
                out.push(p);
            }
            if (sp >= 0.0) != (sq >= 0.0) {
                let t = sp / (sp - sq);
                out.push([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])]);
            }
        }
    }
    out
}

fn box_poly(b: [f64; 4]) -> Vec<Point> {
    vec![[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]]
}

/// Area of the intersection of two quadrilaterals. Exact when one of them is convex (model quads nearly always
/// are); two non-convex quads fall back to their bounding boxes.
pub fn intersection_area(a: &[Point], b: &[Point]) -> f64 {
    let (ba, bb) = (bounds(a), bounds(b));
    if ba[2] <= bb[0] || bb[2] <= ba[0] || ba[3] <= bb[1] || bb[3] <= ba[1] {
        return 0.0;
    }
    let clipped = if is_convex(b) {
        clip_convex(a, b)
    } else if is_convex(a) {
        clip_convex(b, a)
    } else {
        clip_convex(&box_poly(ba), &box_poly(bb))
    };
    if clipped.len() < 3 {
        0.0
    } else {
        polygon_area(&clipped)
    }
}

/// Is `p` inside the polygon or on its border (even-odd rule, border within 1e-9)?
pub fn contains(poly: &[Point], p: Point) -> bool {
    let n = poly.len();
    let mut inside = false;
    for i in 0..n {
        let (a, b) = (poly[i], poly[(i + 1) % n]);
        let c = cross(a, b, p);
        if c.abs() < 1e-9
            && p[0] >= a[0].min(b[0]) - 1e-9
            && p[0] <= a[0].max(b[0]) + 1e-9
            && p[1] >= a[1].min(b[1]) - 1e-9
            && p[1] <= a[1].max(b[1]) + 1e-9
        {
            return true;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) {
            inside = !inside;
        }
    }
    inside
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlap_of_squares() {
        let a = [[0., 0.], [4., 0.], [4., 4.], [0., 4.]];
        let b = [[2., 2.], [6., 2.], [6., 6.], [2., 6.]];
        assert!((intersection_area(&a, &b) - 4.0).abs() < 1e-9);
        // clockwise order gives the same
        let c = [[2., 2.], [2., 6.], [6., 6.], [6., 2.]];
        assert!((intersection_area(&a, &c) - 4.0).abs() < 1e-9);
        assert_eq!(intersection_area(&a, &[[5., 5.], [6., 5.], [6., 6.], [5., 6.]]), 0.0);
    }

    #[test]
    fn rotated_quad() {
        let a = [[0., 0.], [4., 0.], [4., 4.], [0., 4.]];
        let d = [[2., -2.], [6., 2.], [2., 6.], [-2., 2.]]; // diamond of area 32 around (2,2)
        let i = intersection_area(&a, &d);
        assert!((i - 16.0).abs() < 1e-9, "{i}");
        assert!(is_convex(&d));
        assert!(contains(&a, [4., 2.]));
        assert!(!contains(&a, [4.1, 2.]));
    }
}
