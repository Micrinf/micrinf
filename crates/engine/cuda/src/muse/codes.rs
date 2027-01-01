//! The weight formats of the Muse matrices on the host: their names in the kernels (kernels/muse/codes.cuh), the words a
//! segment of 128 weights takes, and the reorderings done at load: the word-major staging of the staged formats, the
//! fragment-major (FM) permutation of the v5 pack's T4 / N3F / N3F2 matrices, the packing of its *x1 level indices. No
//! re-encode anywhere: the same codes, in the order the kernels read them. The CPU decoders at the end are the references
//! of the tests.
use crate::util::{Error, Result};

/// A matrix format as the kernels know it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Format {
    /// BCQ *x1 with 9 (bw16_1_x1) or 11 (r16_2_x1) words per segment
    X1(usize),
    /// 3INST trellis, codebook C5, `bits` per segment (192 .. 640)
    Trellis(usize),
    /// 3INST trellis, codebook C8 (1024 bits per segment)
    C8,
    /// fragment-major T4-L18 with 7 .. 11 words per segment
    FmT4(usize),
    /// fragment-major N3F 3.0 (TF-L18: 8 trellis words and 4 plane words)
    FmN3f,
    /// fragment-major N3F2 4.0 (TFG-L18: 8 trellis words and 8 plane words)
    FmN3f2,
}

/// The 3INST widths the kernels are built for (the base model's).
pub const TRELLIS_BITS: [usize; 7] = [192, 256, 320, 384, 448, 512, 640];

impl Format {
    /// The name in the kernels' entry points (`muse_dense_..._<tag>`).
    pub fn tag(self) -> String {
        match self {
            Format::X1(nw) => format!("x1w{nw}"),
            Format::Trellis(b) => format!("tr{b}"),
            Format::C8 => "c8".into(),
            Format::FmT4(b) => format!("fm{b}"),
            Format::FmN3f => "fmn3f".into(),
            Format::FmN3f2 => "fmn3f2".into(),
        }
    }
    /// Words of one segment of one row.
    pub fn words(self) -> usize {
        match self {
            Format::X1(nw) => nw,
            Format::Trellis(b) => b / 32,
            Format::C8 => 32,
            Format::FmT4(b) => b,
            Format::FmN3f => 12,
            Format::FmN3f2 => 16,
        }
    }
    pub fn fm(self) -> bool {
        matches!(self, Format::FmT4(_) | Format::FmN3f | Format::FmN3f2)
    }
    /// T4 (the FM kernels' direct-window decode and their measured tables differ from the TF formats')
    pub fn t4(self) -> bool {
        matches!(self, Format::FmT4(_))
    }
    /// Whether the kernels are built for it.
    pub fn built(self) -> bool {
        match self {
            Format::X1(nw) => nw == 9 || nw == 11,
            Format::Trellis(b) => TRELLIS_BITS.contains(&b),
            Format::FmT4(b) => (7..=11).contains(&b),
            Format::C8 | Format::FmN3f | Format::FmN3f2 => true,
        }
    }
    /// The format of a v5 pack file's name (`<matrix>.<fmt>.safetensors`) and its words per segment.
    pub fn of_pack(fmt: &str, words: usize) -> Result<Format> {
        let f = match fmt {
            "n3f_3" => Format::FmN3f,
            "n3f2_4" => Format::FmN3f2,
            "bw16_1_x1" => Format::X1(9),
            "r16_2_x1" => Format::X1(11),
            t if t.starts_with("t4_") => {
                let bits: f64 = t[3..].parse().map_err(|_| Error(format!("pack format {t}: not a T4 width")))?;
                if (bits * 128.0).round() as usize != words * 32 {
                    return Err(Error(format!("pack format {t}: {words} words per segment")));
                }
                Format::FmT4(words)
            }
            _ => return Err(Error(format!("pack format {fmt}: not supported"))),
        };
        if !f.built() {
            return Err(Error(format!("pack format {fmt} ({} words): not supported by the CUDA kernels", f.words())));
        }
        if !matches!(f, Format::X1(_)) && f.words() != words {
            return Err(Error(format!("pack format {fmt}: {words} words per segment, expected {}", f.words())));
        }
        Ok(f)
    }
    /// The plane words per 4 states of the TF formats (0 for T4).
    fn planes(self) -> usize {
        match self {
            Format::FmN3f => 1,
            Format::FmN3f2 => 2,
            _ => 0,
        }
    }
    /// Trellis words of the FM formats.
    fn trellis_words(self) -> usize {
        match self {
            Format::FmT4(b) => b,
            _ => 8,
        }
    }
}

/// Runs `f(first, chunk)` over `out` cut into chunks of whole `unit`s, on the machine's threads.
fn par_chunks(out: &mut [u32], unit: usize, f: impl Fn(usize, &mut [u32]) + Sync) {
    let units = out.len() / unit;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(units.max(1));
    let per = units.div_ceil(threads.max(1)).max(1) * unit;
    std::thread::scope(|s| {
        for (i, chunk) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || f(i * per / unit, chunk));
        }
    });
}

/// Row-major words `[n][segs][nw]` (the v5 pack) in the staged order `[n / 32][segs][nw][32]`.
pub fn stage_rows(w: &[u32], n: usize, segs: usize, nw: usize) -> Vec<u32> {
    let mut out = vec![0u32; n * segs * nw];
    par_chunks(&mut out, segs * nw * 32, |rg0, chunk| {
        for (ri, blk) in chunk.chunks_mut(segs * nw * 32).enumerate() {
            let rg = rg0 + ri;
            for s in 0..segs {
                for i in 0..nw {
                    for l in 0..32 {
                        blk[(s * nw + i) * 32 + l] = w[((rg * 32 + l) * segs + s) * nw + i];
                    }
                }
            }
        }
    });
    out
}

/// The base model's trellis words `[n / 4][nw][4][segs]` in the staged order `[n / 32][segs][nw][32]`.
pub fn stage_trellis(w: &[u32], n: usize, segs: usize, nw: usize) -> Vec<u32> {
    let mut out = vec![0u32; n * segs * nw];
    par_chunks(&mut out, segs * nw * 32, |rg0, chunk| {
        for (ri, blk) in chunk.chunks_mut(segs * nw * 32).enumerate() {
            for l in 0..32 {
                let r = (rg0 + ri) * 32 + l;
                for s in 0..segs {
                    for i in 0..nw {
                        blk[(s * nw + i) * 32 + l] = w[(((r / 4) * nw + i) * 4 + r % 4) * segs + s];
                    }
                }
            }
        }
    });
    out
}

/// `len` (<= 32) bits of the cyclic bit stream `row` (`nbits` long) from bit `pos`.
fn bits_at(row: &[u32], nbits: usize, pos: usize, len: usize) -> u32 {
    let mut v = 0u32;
    let mut got = 0;
    while got < len {
        let q = (pos + got) % nbits;
        let (wi, sh) = (q >> 5, q & 31);
        let take = (32 - sh).min(len - got).min(nbits - q);
        let bits = ((row[wi] as u64 >> sh) & ((1u64 << take) - 1)) as u32;
        v |= bits << got;
        got += take;
    }
    v
}

fn put_bits(lane: &mut [u32], pos: usize, v: u32, len: usize) {
    let mut got = 0;
    while got < len {
        let q = pos + got;
        let (wi, sh) = (q >> 5, q & 31);
        let take = (32 - sh).min(len - got);
        lane[wi] |= ((((v as u64) >> got) & ((1u64 << take) - 1)) as u32) << sh;
        got += take;
    }
}

/// The pack's words of an FM format, row-major `[n][segs][NW]`, in the fragment-major order `[n / 32][segs][32 NW]`
/// (kernels/muse/fm.cuh: per lane the heads and bodies of its 4 rows' state runs, then the TF plane slabs).
pub fn fm_permute(w: &[u32], n: usize, segs: usize, f: Format) -> Vec<u32> {
    let (b, nf, nw) = (f.trellis_words(), f.planes(), f.words());
    let (c, e, nbits, q4, r4) = (b - b / 4, 18 - b, 32 * b, b / 4, b % 4);
    let body = 8 * b - e;
    let mut out = vec![0u32; n * segs * nw];
    par_chunks(&mut out, segs * 32 * nw, |rg0, chunk| {
        for (ri, rgblk) in chunk.chunks_mut(segs * 32 * nw).enumerate() {
            let rg = rg0 + ri;
            for s in 0..segs {
                let blk = &mut rgblk[s * 32 * nw..(s + 1) * 32 * nw];
                for lane in 0..32 {
                    let (gq, tig) = (lane >> 2, lane & 3);
                    let mut lw = [0u32; 16];
                    for rs in 0..4 {
                        let at = ((rg * 32 + gq + 8 * rs) * segs + s) * nw;
                        let row = &w[at..at + nw];
                        for h in 0..nf {
                            blk[32 * b + 128 * h + 4 * lane + rs] = row[b + if nf == 1 { tig } else { 2 * tig + h }];
                        }
                        let start = 8 * b * tig + c;
                        put_bits(&mut lw, e * rs, bits_at(row, nbits, start, e), e);
                        let mut o = 0;
                        while o < body {
                            let len = 32.min(body - o);
                            put_bits(&mut lw, 4 * e + rs * body + o, bits_at(row, nbits, start + e + o, len), len);
                            o += 32;
                        }
                    }
                    for i in 0..4 * q4 {
                        blk[128 * (i / 4) + 4 * lane + (i & 3)] = lw[i];
                    }
                    if r4 & 2 != 0 {
                        blk[128 * q4 + 2 * lane] = lw[4 * q4];
                        blk[128 * q4 + 2 * lane + 1] = lw[4 * q4 + 1];
                    }
                    if r4 & 1 != 0 {
                        blk[128 * q4 + 64 * (r4 >> 1) + lane] = lw[4 * q4 + (r4 & 2)];
                    }
                }
            }
        }
    });
    out
}

/// The BCQ words of one segment from its 128 level indices `z` (the v5 pack's *x1 matrices store the indices): r16_2_x1
/// (11 words) or bw16_1_x1 (9 words).
pub fn pack_x1(nw: usize, z: &[u8]) -> [u32; 11] {
    let mut w = [0u32; 11];
    let c0 = |i: usize| (z[i] & 1) as u32;
    let c1 = |i: usize| ((z[i] >> 1) & 1) as u32;
    let f = |i: usize| (z[i] >> 2) as u32;
    let mut put = |wi: usize, sh: usize, b: u32| w[wi] |= b << sh;
    if nw == 11 {
        for k in 0..8 {
            for cc in 0..8 {
                put(k >> 2, 8 * (cc & 3) + 2 * (k & 3) + (cc >> 2), if cc < 7 { c1(16 * k + cc) } else { c0(16 * k) });
            }
        }
        for k in 0..8 {
            for l in 0..4 {
                put(2, 8 * l + k, c1(16 * k + 8 + l) ^ c1(16 * k + l));
            }
        }
        for i in 0..128 {
            put(3 + (i >> 4), 8 * (i & 3) + 2 * ((i >> 2) & 3), f(i) & 3);
        }
    } else {
        for k in 0..8 {
            for m in 0..16 {
                let o = 4 * k + (m >> 2);
                put(k >> 1, 8 * (m & 3) + (o & 7), if m < 15 { c1(16 * k + m) } else { c0(16 * k + 8) ^ c0(16 * k) });
            }
        }
        for k in 0..8 {
            for l in 0..4 {
                put(4, 8 * l + k, c0(16 * k + l));
            }
        }
        for i in 0..128 {
            put(5 + (i >> 5), 8 * (i & 3) + ((i >> 2) & 7), f(i) & 1);
        }
    }
    w
}

/// The *x1 level indices `z` `[n][k]` as staged words `[n / 32][segs][nw][32]`.
pub fn stage_x1(z: &[u8], n: usize, k: usize, nw: usize) -> Vec<u32> {
    let segs = k / 128;
    let mut out = vec![0u32; n * segs * nw];
    par_chunks(&mut out, segs * nw * 32, |rg0, chunk| {
        for (ri, blk) in chunk.chunks_mut(segs * nw * 32).enumerate() {
            for l in 0..32 {
                let r = (rg0 + ri) * 32 + l;
                for s in 0..segs {
                    let w = pack_x1(nw, &z[r * k + s * 128..r * k + s * 128 + 128]);
                    for i in 0..nw {
                        blk[(s * nw + i) * 32 + l] = w[i];
                    }
                }
            }
        }
    });
    out
}

// ------------------------------------------------------------------------------------------------ CPU references
const TM0: u32 = 2654435761;
const TM1: u32 = 2246822519;
const TA0: u32 = 0x7F4A7C15;
const TA1: u32 = 0x165667B1;

fn l18_window(w: &[u32], nwt: usize, st: usize) -> u32 {
    let nb = nwt * 32;
    let t = 4 * st + 3;
    let p = (t + 1) * nb / 128 - nb / 128;
    let (wi, sh) = (p >> 5, p & 31);
    let s = if sh == 0 { w[wi] } else { (w[wi] >> sh) | (w[if wi + 1 < nwt { wi + 1 } else { 0 }] << (32 - sh)) };
    s & ((1 << 18) - 1)
}

/// The four codes (bytes) of state `st` of one row's segment in the pack's own order (T4 with `nwt` words, or the TF
/// formats: `planes` 1 = N3F 3.0, 2 = N3F2 4.0), byte by byte as the reference decoder computes them.
pub fn pack_codes(w: &[u32], f: Format, st: usize) -> [i8; 4] {
    let nwt = f.trellis_words();
    let s = l18_window(w, nwt, st);
    let h0 = s.wrapping_mul(TM0).wrapping_add(TA0);
    let h1 = s.wrapping_mul(TM1).wrapping_add(TA1).rotate_left(16);
    let mut out = [0i8; 4];
    for (j, o) in out.iter_mut().enumerate() {
        let (a, b) = ((h0 >> (8 * j)) & 0xFF, (h1 >> (8 * j)) & 0xFF);
        let v: i32 = match f {
            Format::FmT4(_) => (a & 0x7F) as i32 + (b & 0x7F) as i32 + 1 - 128,
            Format::FmN3f => {
                let r = (w[nwt + st / 8] >> (8 * j + st % 8)) & 1;
                (a & 15) as i32 + (a >> 4) as i32 + (b & 15) as i32 - 22 + if r == 1 { 4 } else { -4 }
            }
            Format::FmN3f2 => {
                let r = (w[nwt + st / 4] >> (8 * j + 2 * (st % 4))) & 3;
                (a & 15) as i32 + (a >> 4) as i32 + (b & 15) as i32 - 22 + (2 * r as i32 - 3) * 2
            }
            _ => unreachable!("pack_codes: T4 and TF formats only"),
        };
        *o = v as i8;
    }
    out
}

/// The code of weight `t` of one row's 3INST segment (`bits` per segment; C8 at 1024), as the kernels compute it in fp16.
pub fn trellis_code(w: &[u32], bits: usize, t: usize) -> i8 {
    let nw = bits / 32;
    let p = (t + 1) * bits / 128 - bits / 128;
    let (wi, sh) = (p >> 5, p & 31);
    let s = if sh <= 16 { w[wi] >> sh } else { (w[wi] >> sh) | (w[if wi + 1 < nw { wi + 1 } else { 0 }] << (32 - sh)) };
    let (mul, add, mask, xor) = if bits == 1024 {
        (293839371u32, 3955853116u32, 0x9FFF9FFFu32, 0x2085234Eu32)
    } else {
        (936265119, 888060807, 0x8FFF9FFF, 0x30E52248)
    };
    let m = ((s & 0xFFFF).wrapping_mul(mul).wrapping_add(add) & mask) ^ xor;
    let h = |x: u32| crate::util::f16_to_f32(x as u16);
    // fp16(lo + hi) * 32 + 1536 is whole: its low byte is the code
    let sum = crate::util::f32_to_f16(h(m & 0xFFFF) + h(m >> 16));
    let v = crate::util::f16_to_f32(sum) * 32.0 + 1536.0;
    (crate::util::f32_to_f16(v) & 0xFF) as u8 as i8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_and_names() {
        assert_eq!(Format::of_pack("t4_2.5", 10).unwrap(), Format::FmT4(10));
        assert_eq!(Format::of_pack("t4_1.75", 7).unwrap(), Format::FmT4(7));
        assert!(Format::of_pack("t4_3", 12).is_err(), "T4 of 12 words: no kernels");
        assert!(Format::of_pack("t4_2.5", 9).is_err());
        assert_eq!(Format::of_pack("n3f_3", 12).unwrap().tag(), "fmn3f");
        assert_eq!(Format::of_pack("r16_2_x1", 0).unwrap(), Format::X1(11));
        assert!(Format::of_pack("h8_3_x1", 0).is_err());
        assert_eq!(Format::Trellis(320).tag(), "tr320");
        assert!(!Format::Trellis(576).built());
    }

    /// Every code of a random FM block read back through the layout of fm.cuh equals the pack-order code.
    #[test]
    fn fm_permutation_keeps_every_run() {
        let mut seed = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed as u32
        };
        for f in [Format::FmT4(7), Format::FmT4(8), Format::FmT4(10), Format::FmT4(11), Format::FmN3f, Format::FmN3f2] {
            let (n, segs, nw) = (32, 2, f.words());
            let w: Vec<u32> = (0..n * segs * nw).map(|_| next()).collect();
            let fm = fm_permute(&w, n, segs, f);
            let (b, e) = (f.trellis_words(), 18 - f.trellis_words());
            let body = 8 * b - e;
            // lane L's words back from the slabs, then the run of states 8 tig .. of row gq + 8 rs from head and body
            for s in 0..segs {
                let blk = &fm[s * 32 * nw..(s + 1) * 32 * nw];
                let lane_words = |lane: usize| -> Vec<u32> {
                    let mut lw = vec![0u32; b];
                    for (i, x) in lw.iter_mut().enumerate().take(4 * (b / 4)) {
                        *x = blk[128 * (i / 4) + 4 * lane + (i & 3)];
                    }
                    let (q4, r4) = (b / 4, b % 4);
                    if r4 & 2 != 0 {
                        lw[4 * q4] = blk[128 * q4 + 2 * lane];
                        lw[4 * q4 + 1] = blk[128 * q4 + 2 * lane + 1];
                    }
                    if r4 & 1 != 0 {
                        lw[4 * q4 + (r4 & 2)] = blk[128 * q4 + 64 * (r4 >> 1) + lane];
                    }
                    lw
                };
                for lane in 0..32 {
                    let (gq, tig) = (lane >> 2, lane & 3);
                    let lw = lane_words(lane);
                    for rs in 0..4 {
                        let r = gq + 8 * rs;
                        let row = &w[(r * segs + s) * nw..(r * segs + s + 1) * nw];
                        let head = bits_at(&lw, 32 * b, e * rs, e);
                        let want = bits_at(row, 32 * b, 8 * b * tig + b - b / 4, e);
                        assert_eq!(head, want, "{f:?} head of row {r} lane {lane}");
                        let first = bits_at(&lw, 32 * b, 4 * e + rs * body, 16.min(body));
                        assert_eq!(first, bits_at(row, 32 * b, 8 * b * tig + b - b / 4 + e, 16.min(body)));
                        for h in 0..f.planes() {
                            let pw = blk[32 * b + 128 * h + 4 * lane + rs];
                            assert_eq!(pw, row[b + if f.planes() == 1 { tig } else { 2 * tig + h }]);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn staging_orders() {
        let (n, segs, nw) = (64, 3, 5);
        let w: Vec<u32> = (0..(n * segs * nw) as u32).collect();
        let st = stage_rows(&w, n, segs, nw);
        for r in [0, 31, 33, 63] {
            for s in 0..segs {
                for i in 0..nw {
                    assert_eq!(st[(((r / 32) * segs + s) * nw + i) * 32 + r % 32], w[(r * segs + s) * nw + i]);
                }
            }
        }
        let tr = stage_trellis(&w, n, segs, nw);
        assert_eq!(tr[((segs + 1) * nw + 2) * 32 + 7], w[((39 / 4 * nw + 2) * 4 + 39 % 4) * segs + 1]);
    }

    #[test]
    fn t4_codes_stay_in_range() {
        let w: Vec<u32> = (0..10u32).map(|i| i.wrapping_mul(0x9E3779B9)).collect();
        for st in 0..32 {
            for c in pack_codes(&w, Format::FmT4(10), st) {
                assert!(c != -128, "T4 codes are -127..127");
            }
        }
    }
}
