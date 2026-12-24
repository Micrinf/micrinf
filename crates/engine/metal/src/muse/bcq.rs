//! The BCQ codes of Muse v3-C (see [`BcqKind`]): the CPU reference of the decode, one weight at a time, and the matrices
//! of an overlay shard read back for the CPU.
use std::path::Path;
use std::sync::OnceLock;

use micrinf_engine_common::format::safetensors::SafeTensors;
use micrinf_engine_common::{Error, Result};

use crate::muse::codes::{rotation_block, unrotate, SEG};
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
    levels(kind)[index(kind, w, i)] as i8
}

/// The level index z of weight `i` of a segment `w`: every bit of z is an XOR of bits of `w`.
pub fn index(kind: BcqKind, w: &[u32], i: usize) -> usize {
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
    z as usize
}

/// Bits of a segment's level indices, 4 per weight (z < 16): bit 4 i + q is bit q of z of weight i.
type Zbits = [u64; 8];

/// For each bit of a segment's words, the bits of the level indices whose XOR it is (from the decoder: `index` is linear
/// over GF(2), so the words follow from the level indices by a left inverse of its matrix, found once per format).
fn inverse(kind: BcqKind) -> &'static [Zbits] {
    static ALL: [OnceLock<Vec<Zbits>>; 4] = [OnceLock::new(), OnceLock::new(), OnceLock::new(), OnceLock::new()];
    let slot = BcqKind::ALL.iter().position(|&k| k == kind).expect("a BCQ format");
    ALL[slot].get_or_init(|| {
        let nb = 32 * kind as usize;
        // rows: one per bit of z; columns: the bits of the words (as u64 words), then which rows were added (Zbits)
        let mut rows: Vec<(Vec<u64>, Zbits)> = (0..512)
            .map(|c| {
                let mut z = [0u64; 8];
                z[c / 64] |= 1 << (c % 64);
                (vec![0u64; nb.div_ceil(64)], z)
            })
            .collect();
        let mut w = vec![0u32; kind as usize];
        for b in 0..nb {
            w.fill(0);
            w[b / 32] = 1 << (b % 32);
            for i in 0..128 {
                let z = index(kind, &w, i);
                for q in 0..4 {
                    if (z >> q) & 1 == 1 {
                        rows[4 * i + q].0[b / 64] |= 1 << (b % 64);
                    }
                }
            }
        }
        // Gauss-Jordan over the word bits: the pivot row of bit b ends with only b among the word bits
        let mut out = vec![[0u64; 8]; nb];
        let mut next = 0;
        for b in 0..nb {
            let has = |r: &(Vec<u64>, Zbits)| (r.0[b / 64] >> (b % 64)) & 1 == 1;
            let Some(p) = (next..rows.len()).find(|&r| has(&rows[r])) else { continue };
            rows.swap(next, p);
            let pivot = rows[next].clone();
            for (r, row) in rows.iter_mut().enumerate() {
                if r != next && has(row) {
                    row.0.iter_mut().zip(&pivot.0).for_each(|(a, b)| *a ^= b);
                    row.1.iter_mut().zip(&pivot.1).for_each(|(a, b)| *a ^= b);
                }
            }
            next += 1;
        }
        for row in &rows[..next] {
            let b = (0..nb).find(|&b| (row.0[b / 64] >> (b % 64)) & 1 == 1).expect("a pivot");
            out[b] = row.1;
        }
        out
    })
}

/// The words `out` (`kind as usize`) of a segment whose 128 level indices are `z`; false when `z` is no codeword of the
/// format (the words decode back to other indices).
pub fn pack(kind: BcqKind, z: &[u8], out: &mut [u32]) -> bool {
    let mut bits: Zbits = [0; 8];
    for (i, &v) in z.iter().enumerate() {
        bits[i / 16] |= u64::from(v & 15) << (4 * (i % 16));
    }
    out.fill(0);
    for (b, set) in inverse(kind).iter().enumerate() {
        let parity = set.iter().zip(&bits).fold(0, |p, (a, b)| p ^ (a & b).count_ones()) & 1;
        out[b / 32] |= parity << (b % 32);
    }
    z.iter().enumerate().all(|(i, &v)| index(kind, out, i) == usize::from(v))
}

/// A BCQ matrix of an overlay shard: `words` u32 in the LANE order `[rows / 32][segment][rows % 32][word]`, `scale` f32
/// `[rows]` (the rotated-domain value of a weight is `code * scale / 32`), `signs` i8 `[cols]` of the input rotation.
pub struct Matrix {
    pub kind: BcqKind,
    pub rows: usize,
    pub cols: usize,
    words: Vec<u32>,
    scale: Vec<f32>,
    signs: Vec<i8>,
}

/// The matrix `base` of the overlay shard `path` (`<base>.weight_bcq_<format>`, `.weight_tscale`, `.weight_tsigns`);
/// `None` when the shard has no BCQ matrix of that name.
pub fn read(path: &Path, base: &str) -> Result<Option<Matrix>> {
    use std::os::unix::fs::FileExt;
    let st = SafeTensors::open(path)?;
    let Some(kind) =
        BcqKind::ALL.into_iter().find(|k| st.tensors.contains_key(&format!("{base}.weight_bcq_{}", k.name())))
    else {
        return Ok(None);
    };
    let get = |suffix: &str| -> Result<(Vec<u8>, Vec<usize>)> {
        let t = st.info(&format!("{base}.{suffix}"))?;
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin)?;
        Ok((v, t.shape.clone()))
    };
    let (w, shape) = get(&format!("weight_bcq_{}", kind.name()))?;
    let (sc, _) = get("weight_tscale")?;
    let (sg, _) = get("weight_tsigns")?;
    let (rows, cols) = match shape[..] {
        [r32, segs, 32, nw] if nw == kind as usize => (r32 * 32, segs * SEG),
        _ => return Err(Error(format!("{base}: shape {shape:?} of {}", kind.name()))),
    };
    let f32s =
        |b: &[u8]| -> Vec<f32> { b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect() };
    Ok(Some(Matrix {
        kind,
        rows,
        cols,
        words: w.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        scale: f32s(&sc),
        signs: sg.into_iter().map(|b| b as i8).collect(),
    }))
}

impl Matrix {
    /// The rotated-domain values of row `r`: `code * scale[r] / 32` (what the kernels multiply with x').
    pub fn rotated_row(&self, r: usize) -> Vec<f32> {
        let (segs, nw) = (self.cols / SEG, self.kind as usize);
        let mut out = Vec::with_capacity(self.cols);
        for g in 0..segs {
            let at = ((r / 32 * segs + g) * 32 + r % 32) * nw;
            let w = &self.words[at..at + nw];
            out.extend((0..SEG).map(|i| f32::from(weight(self.kind, w, i)) * self.scale[r] / 32.0));
        }
        out
    }

    /// The weights of row `r` in the model's domain (f64).
    pub fn weight_row(&self, r: usize) -> Vec<f64> {
        unrotate(&self.rotated_row(r), rotation_block(self.cols), &self.signs)
    }
}
