//! The BCQ codes of Muse v3-C (see [`BcqKind`]): the CPU reference of the decode, one weight at a time.
use crate::muse::weights::BcqKind;

/// The levels of each format by level index z = c0 + 2 c1 + 4 f (h8: c0 + 2 f), as the ladder's generator lists them.
pub fn levels(kind: BcqKind) -> &'static [i32] {
    match kind {
        BcqKind::R16F1U => &[-126, -90, -54, -18, 18, 54, 90, 126],
        BcqKind::Bw16F1X1 => &[-108, -73, -43, -8, 7, 42, 72, 107],
        BcqKind::R16F2X1 => &[-102, -78, -42, -18, -62, -38, -2, 22, -22, 2, 38, 62, 18, 42, 78, 102],
        BcqKind::H8F3X1 => &[-124, -59, -98, -33, -72, -7, -46, 19, -20, 45, 6, 71, 32, 97, 58, 123],
    }
}

/// (core words, free planes) of a segment
pub fn layout(kind: BcqKind) -> (usize, usize) {
    match kind {
        BcqKind::R16F1U => (3, 1),
        BcqKind::Bw16F1X1 => (5, 1),
        BcqKind::R16F2X1 => (3, 2),
        BcqKind::H8F3X1 => (2, 3),
    }
}

/// Weight `i` of a segment `w`, one bit at a time.
pub fn weight(kind: BcqKind, w: &[u32], i: usize) -> i8 {
    let (b, c) = (i / 8, i % 8);
    let (k, second) = (b / 2, b % 2 == 1);
    // one bit per weight: weight m of output word group at bit 8 (m % 4) + (m / 4) % 8 of word m / 32
    let p1 = |w: &[u32], m: usize| (w[m / 32] >> (8 * (m % 4) + m / 4 % 8)) & 1;
    // [8,4,4]: information bits at 8 l + shift, the second four XOR their parity
    let hamming = |word: u32, shift: usize| {
        let bit = |l: usize| (word >> (8 * l + shift)) & 1;
        bit(c % 4) ^ if c < 4 { 0 } else { (0..4).fold(0, |p, l| p ^ bit(l)) }
    };
    let (cw, f) = layout(kind);
    let (c0, c1) = match kind {
        BcqKind::H8F3X1 => (hamming(w[b / 8], b % 8), 0),
        BcqKind::R16F1U | BcqKind::R16F2X1 => {
            let bit = |j: usize| (w[k / 4] >> (8 * (j % 4) + 2 * (k % 4) + j / 4)) & 1;
            let u = if c < 7 { bit(c) } else { (0..7).fold(0, |p, j| p ^ bit(j)) };
            let v = if second { hamming(w[2], k) } else { 0 };
            (bit(7), u ^ v)
        }
        BcqKind::Bw16F1X1 => {
            let raw = |m: usize| p1(w, 16 * k + m);
            let last = (0..15).fold(0, |p, m| p ^ raw(m));
            let c1 = if second && c == 7 { last } else { raw(8 * usize::from(second) + c) };
            (hamming(w[4], k) ^ if second { raw(15) } else { 0 }, c1)
        }
    };
    let free = &w[cw..];
    let (o, j) = (i / 4, i % 4);
    let two = |free: &[u32]| (free[o / 4] >> (8 * j + 2 * (o % 4))) & 3;
    let fv = match f {
        1 => p1(free, i),
        2 => two(free),
        _ => two(free) | (p1(&free[8..], i) << 2),
    };
    let z = if kind == BcqKind::H8F3X1 { c0 | (fv << 1) } else { c0 | (c1 << 1) | (fv << 2) };
    levels(kind)[z as usize] as i8
}
