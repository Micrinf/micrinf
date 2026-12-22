//! The trellis codes of the 2.5-bit Muse edition: the converter from the released files to the Mac layout, and the CPU
//! reference of the decode (what the kernels compute).
//!
//! Released file (one matrix, safetensors): `codes` u8 `[m, n * rate / 8]`, `scale` f16 `[m]`, `signs` i8 `[n]`, with the
//! metadata `codebook` (`3INST-C5` / `3INST-C8`), `rate`, `blk`, `shape`. A row is `n / 128` segments of 128 weights; a
//! segment is a tail-biting trellis path with `N = rate * 128` bits: the symbols `sym_0 | sym_1 | .. | sym_127` (`w_t` bits
//! each, most significant bit first, bytes filled from the top), `w_t = floor((t + 1) N / 128) - floor(t N / 128)`. The
//! 16-bit state `t` is `sym_t` on top of `sym_(t-1)`, `sym_(t-2)`, .. (cyclic in the segment).
//!
//! Mac layout: the segment as `N / 32` little-endian words, state `t` = the 16 bits from bit `p_t = floor((t + 1) N / 128) -
//! floor(N / 128)` (cyclic), the words of a matrix in the order `[row / 4][word][row % 4][segment]` (`rows4`, the matrix-vector
//! kernels) or `[row][segment][word]` (`rows1`, the embedding's row lookup). The codebook is `fp16(lo + hi)` of the two
//! halves of `((s * MULT + ADD) & MASK) ^ XOR`; the scale of a row is stored as `scale / rms / sqrt(blk)` (f32), so that
//! with the codebook's raw values the rotation can be the plain (unnormalized) Hadamard transform of each block of `blk`
//! columns: `W[r, :] = (blockwise H_blk (CB_raw[state] * scale_mac[r])) * signs`.
use std::path::Path;
use std::sync::OnceLock;

use micrinf_engine_common::format::safetensors::SafeTensors;
use micrinf_engine_common::{Error, Result};

pub const SEG: usize = 128;

/// The two codebooks of the edition (constants of the 3INST generator and the rms the released scale was normalized by).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Book {
    C5,
    C8,
}

impl Book {
    fn consts(self) -> (u32, u32, u32, u32) {
        match self {
            Book::C5 => (936265119, 888060807, 0x8FFF_9FFF, 0x30E5_2248),
            Book::C8 => (293839371, 3955853116, 0x9FFF_9FFF, 0x2085_234E),
        }
    }

    pub fn rms(self) -> f64 {
        match self {
            Book::C5 => 1.0734878778457642,
            Book::C8 => 0.8814995884895325,
        }
    }

    pub fn from_name(s: &str) -> Result<Book> {
        match s {
            "3INST-C5" => Ok(Book::C5),
            "3INST-C8" => Ok(Book::C8),
            other => Err(Error(format!("unknown codebook {other}"))),
        }
    }

    /// Verifies every codebook value fits signed INT8 after scaling by 32
    /// (the branchless `fma(q, 32.0h, 1536.0h)` conversion assumes `|q| * 32 < 127.5`).
    pub fn check_int8_range(self) -> Result<f32> {
        let max_abs = self.table().iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        check_int8_bound(self, max_abs)
    }

    /// `CB_raw[state]` for the 65536 states (the fp16 values as f32).
    pub fn table(self) -> &'static [f32] {
        static C5: OnceLock<Vec<f32>> = OnceLock::new();
        static C8: OnceLock<Vec<f32>> = OnceLock::new();
        let cell = if self == Book::C5 { &C5 } else { &C8 };
        cell.get_or_init(|| {
            let (mul, add, mask, xor) = self.consts();
            (0..65536u32)
                .map(|s| {
                    let m = (s.wrapping_mul(mul).wrapping_add(add) & mask) ^ xor;
                    let sum = f16_to_f64((m & 0xFFFF) as u16) + f16_to_f64((m >> 16) as u16);
                    f16_to_f64(f16_bits(sum)) as f32
                })
                .collect()
        })
    }
}

fn check_int8_bound(book: Book, max_abs: f32) -> Result<f32> {
    if max_abs.is_finite() && max_abs * 32.0 < 127.5 {
        Ok(max_abs)
    } else {
        Err(Error(format!("{book:?} codebook exceeds signed INT8 range after *32: max |q| = {max_abs}")))
    }
}

pub fn f16_to_f64(h: u16) -> f64 {
    let (s, e, m) = ((h >> 15) as i32, ((h >> 10) & 31) as i32, (h & 1023) as f64);
    let v = match e {
        0 => m * 2f64.powi(-24),
        31 => f64::INFINITY,
        _ => (1024.0 + m) * 2f64.powi(e - 25),
    };
    if s == 1 {
        -v
    } else {
        v
    }
}

/// The fp16 bits of `x`, rounded to nearest even (`x` is the exact sum of two fp16 values: no double rounding).
pub fn f16_bits(x: f64) -> u16 {
    let s = if x.is_sign_negative() { 0x8000u16 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return s;
    }
    let b = a.to_bits();
    let exp = ((b >> 52) & 0x7FF) as i32 - 1023;
    if exp < -14 {
        let v = a * 16777216.0;
        let f = v.floor();
        let d = v - f;
        let n = if d > 0.5 || (d == 0.5 && (f as u64) % 2 == 1) { f + 1.0 } else { f };
        return s | n as u16;
    }
    let mant = (b & ((1u64 << 52) - 1)) | (1u64 << 52);
    let (mut m, rem, half) = (mant >> 42, mant & ((1u64 << 42) - 1), 1u64 << 41);
    let mut e = exp;
    if rem > half || (rem == half && m & 1 == 1) {
        m += 1;
    }
    if m == 2048 {
        m = 1024;
        e += 1;
    }
    if e > 15 {
        return s | 0x7C00;
    }
    s | (((e + 15) as u16) << 10) | (m as u16 & 1023)
}

/// `x` rounded to bf16 (nearest even), as f32.
pub fn round_bf16(x: f32) -> f32 {
    let b = x.to_bits();
    f32::from_bits(((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16)
}

/// Bits of a segment: `N = rate * 128` for the rates of the edition.
pub fn nbits_of_rate(rate: f64) -> Result<usize> {
    let n = (rate * 128.0).round() as usize;
    if [192, 256, 320, 384, 448, 512, 640, 1024].contains(&n) && (n as f64 - rate * 128.0).abs() < 1e-6 {
        Ok(n)
    } else {
        Err(Error(format!("rate {rate} is not one of the edition's rates")))
    }
}

/// Bit offset of state `t` in the segment's stream.
pub fn state_offset(nbits: usize, t: usize) -> usize {
    (t + 1) * nbits / SEG - nbits / SEG
}

/// `w` bits (at most 8) at bit `off` of `bytes`, most significant bit first.
fn bits_be(bytes: &[u8], off: usize, w: usize) -> u32 {
    let b = off / 8;
    let two = (bytes[b] as u32) << 8 | bytes.get(b + 1).copied().unwrap_or(0) as u32;
    (two >> (16 - off % 8 - w)) & ((1 << w) - 1)
}

/// One segment from the released bit order (`nbits / 8` bytes) to its `nbits / 32` Mac words.
pub fn pack_segment(seg: &[u8], nbits: usize, out: &mut [u32]) {
    out.fill(0);
    let mut off = 0;
    for t in 0..SEG {
        let w = (t + 1) * nbits / SEG - t * nbits / SEG;
        let sym = bits_be(seg, off, w);
        off += w;
        // the symbol is the top `w` bits of state t: bits `p_t + 16 - w ..` of the stream
        let q = (state_offset(nbits, t) + 16 - w) % nbits;
        if q + w <= nbits {
            let v = (sym as u64) << (q % 32);
            out[q / 32] |= v as u32;
            if q % 32 + w > 32 {
                out[q / 32 + 1] |= (v >> 32) as u32;
            }
        } else {
            for i in 0..w {
                let pos = (q + i) % nbits;
                out[pos / 32] |= ((sym >> i) & 1) << (pos % 32);
            }
        }
    }
}

/// The 16-bit state `t` of a segment in the Mac layout (`words`: the segment's `nbits / 32` words, any stride).
pub fn segment_state(words: impl Fn(usize) -> u32, nbits: usize, t: usize) -> usize {
    let (nw, p) = (nbits / 32, state_offset(nbits, t));
    let (wi, sh) = (p / 32, p % 32);
    let w = (words(wi % nw) as u64) | (words((wi + 1) % nw) as u64) << 32;
    ((w >> sh) & 0xFFFF) as usize
}

/// How the words of a matrix are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// `[row / 4][word][row % 4][segment]`
    Rows4,
    /// `[row][segment][word]`
    Rows1,
}

/// A converted matrix (or several parts of one, rows one after the other).
pub struct Trellis {
    pub rows: usize,
    pub cols: usize,
    pub nbits: usize,
    pub book: Book,
    pub blk: usize,
    pub layout: Layout,
    pub words: Vec<u32>,
    /// `scale / rms / sqrt(blk)`
    pub scale: Vec<f32>,
    pub signs: Vec<i8>,
}

struct Part {
    rows: usize,
    nbits: usize,
    book: Book,
    blk: usize,
    words: Vec<u32>,
    scale: Vec<f32>,
    signs: Vec<i8>,
}

fn read_part(path: &Path) -> Result<(Part, usize)> {
    let st = SafeTensors::open(path)?;
    let meta =
        |k: &str| st.metadata.get(k).cloned().ok_or_else(|| Error(format!("{}: no metadata {k}", path.display())));
    let rate: f64 = meta("rate")?.parse().map_err(|_| Error("rate".into()))?;
    let nbits = nbits_of_rate(rate)?;
    let book = Book::from_name(&meta("codebook")?)?;
    let blk: usize = meta("blk")?.parse().map_err(|_| Error("blk".into()))?;
    if meta("tail_biting")? != "1" {
        return Err(Error(format!("{}: not tail-biting", path.display())));
    }
    let read = |name: &str| -> Result<Vec<u8>> {
        use std::os::unix::fs::FileExt;
        let t = st.info(name)?;
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin)?;
        Ok(v)
    };
    let (ci, si, gi) = (st.info("codes")?, st.info("scale")?, st.info("signs")?);
    if ci.dtype != "U8" || si.dtype != "F16" || gi.dtype != "I8" || ci.shape.len() != 2 {
        return Err(Error(format!("{}: unexpected tensor types", path.display())));
    }
    let (rows, rb) = (ci.shape[0], ci.shape[1]);
    let cols = gi.shape[0];
    if rb * 8 != cols * nbits / SEG || si.shape != [rows] || meta("shape")? != format!("[{rows}, {cols}]") {
        return Err(Error(format!("{}: shapes do not match the metadata", path.display())));
    }
    if !cols.is_multiple_of(blk) || !cols.is_multiple_of(SEG) {
        return Err(Error(format!("{}: {cols} columns", path.display())));
    }
    let codes = read("codes")?;
    let scale: Vec<f32> = read("scale")?
        .chunks_exact(2)
        .map(|c| (f16_to_f64(u16::from_le_bytes([c[0], c[1]])) / book.rms() / (blk as f64).sqrt()) as f32)
        .collect();
    let signs: Vec<i8> = read("signs")?.into_iter().map(|b| b as i8).collect();
    let (segs, nw, sb) = (cols / SEG, nbits / 32, nbits / 8);
    // rows1 order first: [row][segment][word]
    let mut words = vec![0u32; rows * segs * nw];
    for r in 0..rows {
        for g in 0..segs {
            let at = (r * segs + g) * nw;
            pack_segment(&codes[r * rb + g * sb..r * rb + (g + 1) * sb], nbits, &mut words[at..at + nw]);
        }
    }
    Ok((Part { rows, nbits, book, blk, words, scale, signs }, cols))
}

/// Reads the released files of one matrix (several parts: rows one after the other, the parts must agree in everything
/// but the number of rows; the rotation signs must be equal) and converts them to the Mac layout.
pub fn convert(parts: &[&Path], layout: Layout) -> Result<Trellis> {
    let mut all: Vec<Part> = vec![];
    let mut cols = 0;
    for p in parts {
        let (part, c) = read_part(p)?;
        if let Some(f) = all.first() {
            if (f.nbits, f.book, f.blk, f.signs.as_slice()) != (part.nbits, part.book, part.blk, part.signs.as_slice())
                || c != cols
            {
                return Err(Error(format!("{}: differs from the first part", p.display())));
            }
        }
        cols = c;
        all.push(part);
    }
    let first = all.first().ok_or_else(|| Error("no parts".into()))?;
    let (nbits, book, blk, signs) = (first.nbits, first.book, first.blk, first.signs.clone());
    let rows: usize = all.iter().map(|p| p.rows).sum();
    let (segs, nw) = (cols / SEG, nbits / 32);
    let mut words1 = Vec::with_capacity(rows * segs * nw);
    let mut scale = Vec::with_capacity(rows);
    for p in &all {
        words1.extend_from_slice(&p.words);
        scale.extend_from_slice(&p.scale);
    }
    drop(all);
    let words = match layout {
        Layout::Rows1 => words1,
        Layout::Rows4 => {
            if !rows.is_multiple_of(4) {
                return Err(Error(format!("{rows} rows are not a multiple of 4")));
            }
            let mut w = vec![0u32; words1.len()];
            for r in 0..rows {
                for g in 0..segs {
                    for i in 0..nw {
                        w[((r / 4 * nw + i) * 4 + r % 4) * segs + g] = words1[(r * segs + g) * nw + i];
                    }
                }
            }
            w
        }
    };
    Ok(Trellis { rows, cols, nbits, book, blk, layout, words, scale, signs })
}

impl Trellis {
    /// Index of word `i` of segment `g` of row `r`.
    fn at(&self, r: usize, g: usize, i: usize) -> usize {
        let (segs, nw) = (self.cols / SEG, self.nbits / 32);
        match self.layout {
            Layout::Rows1 => (r * segs + g) * nw + i,
            Layout::Rows4 => ((r / 4 * nw + i) * 4 + r % 4) * segs + g,
        }
    }

    /// The rotated-domain values of row `r`: `CB_raw[state] * scale_mac[r]` (f32; what the kernels multiply with x').
    pub fn rotated_row(&self, r: usize) -> Vec<f32> {
        let tab = self.book.table();
        let mut out = Vec::with_capacity(self.cols);
        for g in 0..self.cols / SEG {
            for t in 0..SEG {
                let s = segment_state(|i| self.words[self.at(r, g, i)], self.nbits, t);
                out.push(tab[s] * self.scale[r]);
            }
        }
        out
    }

    /// The weights of row `r` in the model's domain (f64): the blockwise Hadamard transform and the signs.
    pub fn weight_row(&self, r: usize) -> Vec<f64> {
        unrotate(&self.rotated_row(r), self.blk, &self.signs)
    }
}

/// The blocks of the rotation of a matrix of `cols` columns.
pub fn rotation_block(cols: usize) -> usize {
    if cols.is_multiple_of(512) {
        512
    } else {
        256
    }
}

/// A row in the model's domain from its rotated-domain values `q` (f64): the blockwise Hadamard transform, then the signs.
pub fn unrotate(q: &[f32], blk: usize, signs: &[i8]) -> Vec<f64> {
    let mut w = Vec::with_capacity(q.len());
    for b in q.chunks(blk) {
        let mut h: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
        let mut len = 1;
        while len < h.len() {
            for i in (0..h.len()).step_by(2 * len) {
                for j in i..i + len {
                    let (a, c) = (h[j], h[j + len]);
                    h[j] = a + c;
                    h[j + len] = a - c;
                }
            }
            len *= 2;
        }
        w.extend(h);
    }
    w.iter().zip(signs).map(|(v, &s)| v * s as f64).collect()
}

/// One tensor to write.
pub struct Out<'a> {
    pub name: String,
    pub dtype: &'static str,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

/// Writes a safetensors file (tensors in the given order; `meta` pairs as `__metadata__`).
pub fn write_safetensors(path: &Path, tensors: &[Out], meta: &[(&str, String)]) -> Result<()> {
    use std::io::Write;
    let mut hdr = String::from("{");
    if !meta.is_empty() {
        hdr += "\"__metadata__\":{";
        hdr += &meta.iter().map(|(k, v)| format!("\"{k}\":\"{v}\"")).collect::<Vec<_>>().join(",");
        hdr += "},";
    }
    let mut at = 0usize;
    let mut parts = vec![];
    for t in tensors {
        let shape = t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        parts.push(format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{shape}],\"data_offsets\":[{at},{}]}}",
            t.name,
            t.dtype,
            at + t.bytes.len()
        ));
        at += t.bytes.len();
    }
    hdr += &parts.join(",");
    hdr += "}";
    while !hdr.len().is_multiple_of(8) {
        hdr.push(' ');
    }
    let tmp = path.with_extension("partial");
    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
    f.write_all(&(hdr.len() as u64).to_le_bytes())?;
    f.write_all(hdr.as_bytes())?;
    for t in tensors {
        f.write_all(t.bytes)?;
    }
    f.flush()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Writes converted matrices to one file: for each `(base, matrix)` the tensors `<base>.weight_trellis` (u32),
/// `<base>.weight_tscale` (f32) and `<base>.weight_tsigns` (i8). The metadata `layout` and `blk` are those of the first.
pub fn write_matrices(path: &Path, set: &[(&str, &Trellis)]) -> Result<()> {
    let mut bufs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![];
    for (base, t) in set {
        let (segs, nw) = (t.cols / SEG, t.nbits / 32);
        let shape = match t.layout {
            Layout::Rows4 => vec![t.rows / 4, nw, 4, segs],
            Layout::Rows1 => vec![t.rows, segs, nw],
        };
        bufs.push((format!("{base}.weight_trellis"), "U32", shape, bytes_of(&t.words, |w| w.to_le_bytes().to_vec())));
        bufs.push((
            format!("{base}.weight_tscale"),
            "F32",
            vec![t.rows],
            bytes_of(&t.scale, |w| w.to_le_bytes().to_vec()),
        ));
        bufs.push((format!("{base}.weight_tsigns"), "I8", vec![t.cols], t.signs.iter().map(|&s| s as u8).collect()));
    }
    let outs: Vec<Out> =
        bufs.iter().map(|(n, d, s, b)| Out { name: n.clone(), dtype: d, shape: s.clone(), bytes: b }).collect();
    write_safetensors(path, &outs, &[("format", "muse-trellis-v1".to_string())])
}

/// Reads back the matrix `base` of a file written by [`write_matrices`] (the blocks of the rotation: 512).
pub fn read_converted(path: &Path, base: &str) -> Result<Trellis> {
    use std::os::unix::fs::FileExt;
    let st = SafeTensors::open(path)?;
    let get = |suffix: &str| -> Result<(Vec<u8>, Vec<usize>)> {
        let t = st.info(&format!("{base}.{suffix}"))?;
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin)?;
        Ok((v, t.shape.clone()))
    };
    let (w, shape) = get("weight_trellis")?;
    let (sc, _) = get("weight_tscale")?;
    let (sg, sgs) = get("weight_tsigns")?;
    let (layout, rows, segs, nw) = match shape[..] {
        [r4, nw, 4, segs] => (Layout::Rows4, r4 * 4, segs, nw),
        [rows, segs, nw] => (Layout::Rows1, rows, segs, nw),
        _ => return Err(Error(format!("{base}: shape {shape:?}"))),
    };
    let nbits = nw * 32;
    nbits_of_rate(nbits as f64 / 128.0)?;
    Ok(Trellis {
        rows,
        cols: segs * SEG,
        nbits,
        book: if nbits == 1024 { Book::C8 } else { Book::C5 },
        blk: rotation_block(sgs[0]),
        layout,
        words: w.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        scale: sc.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        signs: sg.into_iter().map(|b| b as i8).collect(),
    })
}

fn bytes_of<T: Copy>(v: &[T], f: impl Fn(T) -> Vec<u8>) -> Vec<u8> {
    v.iter().flat_map(|&x| f(x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tiny deterministic generator for the tests.
    fn lcg(seed: &mut u64) -> u64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *seed >> 33
    }

    #[test]
    fn fp16_rounding() {
        for h in [0u16, 1, 2, 0x3C00, 0x7BFF, 0x0400, 0x03FF, 0x8001, 0xBC00, 0x5555] {
            assert_eq!(f16_bits(f16_to_f64(h)), h, "{h:#x}");
        }
        // halfway between 1 and 1 + 2^-10: ties to even (1.0); just above it rounds up
        assert_eq!(f16_bits(1.0 + 2f64.powi(-11)), 0x3C00);
        assert_eq!(f16_bits(1.0 + 3.0 * 2f64.powi(-11)), 0x3C02);
        assert_eq!(f16_bits(1.0 + 2f64.powi(-11) + 2f64.powi(-30)), 0x3C01);
        assert_eq!(f16_bits(2f64.powi(-25)), 0);
        assert_eq!(f16_bits(2f64.powi(-25) * 1.5), 1);
        assert_eq!(f16_bits(65520.0), 0x7C00);
    }

    #[test]
    fn codebook_tables() {
        // state 0: m = ADD & MASK ^ XOR; the two halves added in fp16
        for (book, mul, add, mask, xor) in [
            (Book::C5, 936265119u32, 888060807u32, 0x8FFF_9FFFu32, 0x30E5_2248u32),
            (Book::C8, 293839371, 3955853116, 0x9FFF_9FFF, 0x2085_234E),
        ] {
            let t = book.table();
            assert_eq!(t.len(), 65536);
            for s in [0u32, 1, 77, 40000, 65535] {
                let m = (s.wrapping_mul(mul).wrapping_add(add) & mask) ^ xor;
                let want = f16_to_f64(f16_bits(f16_to_f64((m & 0xFFFF) as u16) + f16_to_f64((m >> 16) as u16)));
                assert_eq!(t[s as usize] as f64, want);
            }
            // the codebook is normalized by its rms
            let ms = t.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / 65536.0;
            assert!((ms.sqrt() - book.rms()).abs() < 2e-3, "{book:?}: rms {}", ms.sqrt());
            // every value must fit signed INT8 after multiplying by 32
            assert!(book.check_int8_range().is_ok(), "{book:?} exceeds INT8 range");
        }
        assert!(check_int8_bound(Book::C5, 127.4 / 32.0).is_ok());
        assert!(check_int8_bound(Book::C5, 127.5 / 32.0).is_err());
        assert!(check_int8_bound(Book::C8, f32::NAN).is_err());
        assert!(check_int8_bound(Book::C8, f32::INFINITY).is_err());
    }

    /// States of a segment by the released definition: `sym_t` on top, then `sym_(t-1)`, .. (cyclic).
    fn spec_states(seg: &[u8], nbits: usize) -> Vec<usize> {
        let w: Vec<usize> = (0..SEG).map(|t| (t + 1) * nbits / SEG - t * nbits / SEG).collect();
        let mut off = 0;
        let sym: Vec<usize> = w
            .iter()
            .map(|&wt| {
                let v = (0..wt).fold(0, |a, i| a << 1 | (seg[(off + i) / 8] >> (7 - (off + i) % 8) & 1) as usize);
                off += wt;
                v
            })
            .collect();
        (0..SEG)
            .map(|t| {
                let (mut pos, mut j, mut v) = (16usize, 0usize, 0usize);
                while pos > 0 {
                    let (wj, s) = (w[(t + SEG - j % SEG) % SEG], sym[(t + SEG - j % SEG) % SEG]);
                    let take = wj.min(pos);
                    v |= (s >> (wj - take)) << (pos - take);
                    pos -= take;
                    j += 1;
                }
                v
            })
            .collect()
    }

    #[test]
    fn packing_keeps_every_state() {
        let mut seed = 7;
        for nbits in [192, 256, 320, 384, 448, 512, 640, 1024] {
            for _ in 0..20 {
                let seg: Vec<u8> = (0..nbits / 8).map(|_| lcg(&mut seed) as u8).collect();
                let mut words = vec![0u32; nbits / 32];
                pack_segment(&seg, nbits, &mut words);
                let want = spec_states(&seg, nbits);
                for (t, &w) in want.iter().enumerate() {
                    assert_eq!(segment_state(|i| words[i], nbits, t), w, "nbits {nbits} state {t}");
                }
            }
        }
    }

    /// A random matrix in the Mac layout (random symbols, random signs, random row scales).
    fn random_matrix(rows: usize, cols: usize, nbits: usize, layout: Layout, seed: &mut u64) -> Trellis {
        let (segs, nw) = (cols / SEG, nbits / 32);
        let mut words = vec![0u32; rows * segs * nw];
        for r in 0..rows {
            for g in 0..segs {
                let seg: Vec<u8> = (0..nbits / 8).map(|_| lcg(seed) as u8).collect();
                let mut w = vec![0u32; nw];
                pack_segment(&seg, nbits, &mut w);
                for (i, &v) in w.iter().enumerate() {
                    let at = match layout {
                        Layout::Rows1 => (r * segs + g) * nw + i,
                        Layout::Rows4 => ((r / 4 * nw + i) * 4 + r % 4) * segs + g,
                    };
                    words[at] = v;
                }
            }
        }
        Trellis {
            rows,
            cols,
            nbits,
            book: Book::C5,
            blk: 512,
            layout,
            words,
            scale: (0..rows).map(|_| 0.01 + (lcg(seed) % 1000) as f32 * 1e-5).collect(),
            signs: (0..cols).map(|_| if lcg(seed).is_multiple_of(2) { 1 } else { -1 }).collect(),
        }
    }

    /// What the kernels compute (rotate the input once, then `scale * sum CB[state] x'`) is the product with the decoded weights.
    #[test]
    fn rotated_product_equals_dense_product() {
        let mut seed = 99;
        for (nbits, layout) in [(320, Layout::Rows4), (192, Layout::Rows4), (640, Layout::Rows1), (1024, Layout::Rows1)]
        {
            let t = random_matrix(8, 1024, nbits, layout, &mut seed);
            let x: Vec<f64> = (0..t.cols).map(|_| (lcg(&mut seed) % 2001) as f64 / 1000.0 - 1.0).collect();
            let mut xr: Vec<f64> = x.iter().zip(&t.signs).map(|(v, &s)| v * s as f64).collect();
            for b in xr.chunks_mut(512) {
                let mut len = 1;
                while len < 512 {
                    for i in (0..512).step_by(2 * len) {
                        for j in i..i + len {
                            let (a, c) = (b[j], b[j + len]);
                            b[j] = a + c;
                            b[j + len] = a - c;
                        }
                    }
                    len *= 2;
                }
            }
            for r in 0..t.rows {
                let dense: f64 = t.weight_row(r).iter().zip(&x).map(|(w, v)| w * v).sum();
                let kernel: f64 = t.rotated_row(r).iter().zip(&xr).map(|(w, v)| *w as f64 * v).sum();
                assert!(
                    (dense - kernel).abs() <= 1e-5 * dense.abs().max(1.0),
                    "{nbits} bits row {r}: {dense} vs {kernel}"
                );
            }
        }
    }

    /// The layouts hold the same states.
    #[test]
    fn rows4_and_rows1_hold_the_same_codes() {
        let (a, b) =
            (random_matrix(8, 512, 320, Layout::Rows4, &mut 5), random_matrix(8, 512, 320, Layout::Rows1, &mut 5));
        for r in 0..8 {
            assert_eq!(a.rotated_row(r).len(), 512);
            for (x, y) in a.rotated_row(r).iter().zip(b.rotated_row(r)) {
                assert_eq!(*x, y);
            }
        }
    }
}
