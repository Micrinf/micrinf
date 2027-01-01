//! The TCQ codes of Muse v5 (see [`TcqKind`]): the CPU reference of the decode, one weight at a time from the bit layout
//! (no four-lane arithmetic), and the reordering of a pack's words into the LANE order of the kernels.
//!
//! A segment of 128 weights is the trellis words (NB = 32 NWT bits of a cyclic stream), then the free planes. Weight i is
//! coordinate j = i % 4 of state st = i / 4; the state is the 18 bits of the stream from bit (4 st + 4) NB / 128 - NB / 128.
//! T4 takes the code from the state alone; N3F and N3F2 add (2 r - (2^F - 1)) d, r the F free bits of the weight.
use crate::muse::weights::TcqKind;

const M0: u32 = 2654435761;
const A0: u32 = 0x7F4A_7C15;
const M1: u32 = 2246822519;
const A1: u32 = 0x1656_67B1;

/// The 18-bit state of weights 4 st .. 4 st + 3 of the `nwt` trellis words `w`.
fn state(w: &[u32], nwt: usize, st: usize) -> u32 {
    let nb = 32 * nwt;
    let p = (4 * st + 4) * nb / 128 - nb / 128;
    let bits = u64::from(w[p / 32]) | (u64::from(w[(p / 32 + 1) % nwt]) << 32);
    ((bits >> (p % 32)) & 0x3FFFF) as u32
}

/// Coordinate `j` of the code of state `s`: T4 adds two 7-bit fields and 1 (bias 128), the others three nibbles (bias 22).
fn code(s: u32, j: usize, t4: bool) -> i32 {
    let h0 = s.wrapping_mul(M0).wrapping_add(A0);
    let h1 = s.wrapping_mul(M1).wrapping_add(A1).rotate_left(16);
    let byte = |h: u32, shift: usize, mask: u32| ((h >> (8 * j + shift)) & mask) as i32;
    if t4 {
        byte(h0, 0, 0x7F) + byte(h1, 0, 0x7F) + 1 - 128
    } else {
        byte(h0, 0, 0xF) + byte(h0, 4, 0xF) + byte(h1, 0, 0xF) - 22
    }
}

/// The code of weight `i` of segment `w` (`kind.words()` words).
pub fn weight(kind: TcqKind, w: &[u32], i: usize) -> i8 {
    let (nwt, f, d) = kind.layout();
    let (st, j) = (i / 4, i % 4);
    let c = code(state(w, nwt, st), j, f == 0);
    let free = &w[nwt..];
    let v = match f {
        0 => c,
        1 => {
            let r = (free[st / 8] >> (8 * j + st % 8)) & 1;
            c + if r == 1 { d } else { -d }
        }
        _ => {
            let r = ((free[st / 4] >> (8 * j + 2 * (st % 4))) & 3) as i32;
            c + (2 * r - 3) * d
        }
    };
    v as i8
}

/// A pack's words `[rows][segs][nw]` (row-major) in the LANE order `[rows / 32][segs][rows % 32][nw]`: a 32-row slab at a time.
pub fn lane_order(rows_major: &[u32], segs: usize, nw: usize, slab: usize, to: &mut [u32]) {
    let row = segs * nw;
    for r in 0..32 {
        let src = &rows_major[(slab * 32 + r) * row..][..row];
        for g in 0..segs {
            to[(g * 32 + r) * nw..][..nw].copy_from_slice(&src[g * nw..][..nw]);
        }
    }
}
