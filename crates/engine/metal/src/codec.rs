//! Trellis part codecs: how one matrix ("part") of an expert record turns its code words into weights, and the CPU
//! reference decode the kernels are checked against.
//!
//! A part's rows are split into 128-value segments; each segment is a bit stream of `nw` little-endian u32 words
//! (stream bit i = bit i % 32 of word i / 32). One rule covers every trellis record format of the store
//! (store::FORMATS):
//!
//! ```text
//! p_t     = floor((t + 1) nb / 128) - floor(nb / 128)                      t = 0..127
//! state_t = the 16 stream bits from p_t on, LSB first, words read cyclically (word w is word w mod nw)
//! weight  = codebook(state_t) * row scale
//! ```
//!
//! * free-first-state streams (formats 2, 3, 5, 6): `nb = 128 k`, so p_t = k t (a 16-bit first state, then 127 k-bit
//!   steps), `nw = ceil((127 k + 16) / 32)`; the windows never reach word nw (the cyclic read is never used);
//! * tail-biting streams (fmt2, formats 64..127, their 3INST variant 192..255 and the extended ids 256..443): `nb = n`
//!   bits per segment for the rate code c (n = [`RATE_BITS`]`[c]`, 1 .. 8 bits per weight), `nw = n / 32`, the last
//!   windows wrap around to word 0; for the fractional rates (1.25, 1.5, 2.5, 3.5 bits) the steps p_t - p_(t-1)
//!   alternate floor and ceil of n / 128 (1.25 bits: 1, 1, 1, 2). The rate codes are not ordered by their bits: 10 and
//!   11 (1 and 1.25 bits) are the lowest rates.
//!
//! Codebooks ([`Codebook`], [`Codec::value`]): mul1 (the original trellis codebook, an fp16 hash of the state) and
//! 3INST (an affine hash of the state with four constants, read as two fp16 values, summed). A record format's family
//! and the store's 3INST table (store.json `inst3`: the highest 3INST rate code and the constants per rate code,
//! [`Inst3Table`]) decide the codebook of each of its parts by the part's rate ([`Inst3Table::codebook`]).
//!
//! The kernels get a codec as compile-time constants (store::metal_header, `TrellisCodec<NB, NW, CB, MULT, ADD, MASK,
//! XOR>`) and walk a
//! segment in groups of whole words: `nb` is a multiple of 32 for every codec, so a group of [`Codec::group_blocks`]
//! blocks of 8 values (the whole segment at 1.25 bits) starts on a word boundary and the window offsets inside a group
//! are constants.
use crate::npy::{f16_to_f32, f32_to_f16};

/// Stream bits per 128-value segment of the tail-biting rate codes 0..11 (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 1, 1.25
/// bits / weight). Codes 0..7 appear in the record ids 64..255, all twelve in the extended ids 256..443.
pub const RATE_BITS: [usize; 12] = [192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 128, 160];

/// The lengths of the `rate_bits` list a store's `store.json` may carry: the codes 0..7, 0..9 or 0..11 (each a prefix
/// of [`RATE_BITS`]).
pub const RATE_LISTS: [usize; 3] = [FMT2_CODES, 10, RATE_BITS.len()];

/// Rate codes of the record ids 64..255 (3 bits each in the id): 0..7.
pub const FMT2_CODES: usize = 8;

/// Highest tail-biting rate code whose parts use 3INST in the 3INST record ids 192..255 when the store does not say
/// (store.json `inst3.max_rate_code`): 1.5 .. 3.5 bits; parts of 4 bits and above stay mul1.
pub const INST3_MAX_CODE: usize = 4;

/// The constants of the 3INST state -> value rule: m = ((s * mult + add) mod 2^32 & mask) ^ xor, read as two fp16
/// (lo, hi), value = fp16(lo + hi). A store may carry one set per rate code (store.json `inst3.consts`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Inst3Consts {
    pub mult: u32,
    pub add: u32,
    pub mask: u32,
    pub xor: u32,
}

impl Inst3Consts {
    /// QTIP's constants: every 3INST part of a store without a constant table
    pub const QTIP: Inst3Consts =
        Inst3Consts { mult: 89_226_354, add: 64_248_484, mask: 0x8FFF_8FFF, xor: 0x3B60_3B60 };
    /// "C5": the final constants of the rate codes 0..7
    pub const C5: Inst3Consts =
        Inst3Consts { mult: 936_265_119, add: 888_060_807, mask: 0x8FFF_9FFF, xor: 0x30E5_2248 };
    /// "C8": the 7- and 8-bit rate codes (8, 9) and the 8-bit dense tensors
    pub const C8: Inst3Consts =
        Inst3Consts { mult: 293_839_371, add: 3_955_853_116, mask: 0x9FFF_9FFF, xor: 0x2085_234E };

    /// m of state `s`
    pub const fn m(self, s: u32) -> u32 {
        (s.wrapping_mul(self.mult).wrapping_add(self.add) & self.mask) ^ self.xor
    }
}

/// fp16 a + b with one rounding (to nearest even), as a GPU half add: the exact sum (two fp16 are multiples of
/// 2^-24 below 2^16, an exact i64 numerator), rounded once to 11 significant bits.
pub fn half_add(a: u16, b: u16) -> u16 {
    let (fa, fb) = (f16_to_f32(a), f16_to_f32(b));
    if !fa.is_finite() || !fb.is_finite() {
        return f32_to_f16(fa + fb);
    }
    // numerators of value * 2^24 (exact: |value| <= 65504 = 2047 * 2^5, spacing >= 2^-24)
    let num = |x: f32| (x as f64 * (1u64 << 24) as f64) as i64;
    let n = num(fa) + num(fb);
    if n == 0 {
        // +0 unless both are -0 (round to nearest: x + (-x) = +0)
        return if a & b & 0x8000 != 0 { 0x8000 } else { 0 };
    }
    let (neg, mut r) = (n < 0, n.unsigned_abs());
    let mut shift = 0u32;
    let bits = 64 - r.leading_zeros();
    if bits > 11 {
        shift = bits - 11;
        let rem = r & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        r >>= shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
    }
    // r * 2^(shift - 24) is exact in f32 and an fp16 value (or at least 2^16: rounds to infinity, as the sum does)
    let v = r as f32 * f32::powi(2.0, shift as i32 - 24);
    f32_to_f16(if neg { -v } else { v })
}

/// The state -> value rule of a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codebook {
    /// fp16((1024 + bytesum(s * 0x83DCD12D)) * h(0x1EEE) + h(0xC931)), one rounding
    Mul1,
    /// 3INST with constants k: m = ((s * mult + add) & mask) ^ xor (mod 2^32) as two fp16 (lo, hi): fp16(lo + hi),
    /// one rounding
    Inst3(Inst3Consts),
}

impl Codebook {
    /// 3INST with QTIP's constants
    pub const QTIP: Codebook = Codebook::Inst3(Inst3Consts::QTIP);

    pub const fn is_inst3(self) -> bool {
        matches!(self, Codebook::Inst3(_))
    }
}

/// The codebook family of a range of trellis record ids (store::FORMATS): how a part's codebook follows from its rate
/// code and the store's [`Inst3Table`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Family {
    /// ids 64..127: every part mul1
    Mul1,
    /// ids 192..255: 3INST up to the table's max rate code (default [`INST3_MAX_CODE`]), mul1 above
    Inst3,
    /// extended ids 256..443 (rate codes 0..11): 3INST up to the table's max rate code (default 11), mul1 above
    Ext,
}

/// A store's 3INST rule (store.json `inst3`): the highest rate code read with 3INST and the constants per rate code
/// (QTIP's where the table has no entry). The default (no `inst3` in store.json) is the rule of the first 3INST
/// stores.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Inst3Table {
    /// store.json `inst3.max_rate_code` (None: the family's default)
    pub max_rate_code: Option<usize>,
    /// store.json `inst3.consts[str(c)]`
    pub consts: [Option<Inst3Consts>; RATE_BITS.len()],
}

impl Inst3Table {
    /// The table of a store without `inst3`.
    pub const DEFAULT: Inst3Table = Inst3Table { max_rate_code: None, consts: [None; RATE_BITS.len()] };

    /// One constant set for every rate code, `max_rate_code` 11.
    pub const fn uniform(k: Inst3Consts) -> Inst3Table {
        Inst3Table { max_rate_code: Some(RATE_BITS.len() - 1), consts: [Some(k); RATE_BITS.len()] }
    }

    /// The constants of rate code `c`.
    pub const fn consts_of(&self, c: usize) -> Inst3Consts {
        match self.consts[c] {
            Some(k) => k,
            None => Inst3Consts::QTIP,
        }
    }

    /// The codebook of a part of rate code `c` in a record of family `f`.
    pub const fn codebook(&self, f: Family, c: usize) -> Codebook {
        let max = match (f, self.max_rate_code) {
            (Family::Mul1, _) => return Codebook::Mul1,
            (_, Some(m)) => m,
            (Family::Inst3, None) => INST3_MAX_CODE,
            (Family::Ext, None) => RATE_BITS.len() - 1,
        };
        if c <= max {
            Codebook::Inst3(self.consts_of(c))
        } else {
            Codebook::Mul1
        }
    }
}

/// How one part of a record is coded: its stream layout and codebook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Codec {
    /// stream bits per segment period: state t at bit p_t = floor((t + 1) nb / 128) - floor(nb / 128)
    pub nb: usize,
    /// u32 words per segment (the stream is read cyclically modulo nw words)
    pub nw: usize,
    pub cb: Codebook,
}

impl Codec {
    /// Free-first-state stream of `k` bits per step, mul1 (formats 2, 3, 5, 6).
    pub const fn free(k: usize) -> Codec {
        Codec { nb: 128 * k, nw: (127 * k + 16).div_ceil(32), cb: Codebook::Mul1 }
    }

    /// Tail-biting stream of rate code `c` (0..11) with codebook `cb`.
    pub const fn tail(c: usize, cb: Codebook) -> Codec {
        Codec { nb: RATE_BITS[c], nw: RATE_BITS[c] / 32, cb }
    }

    /// The codec's kind: stream layout and codebook rule without the 3INST constants. Within one store a kind has one
    /// set of constants (they follow from the rate code), so the kind indexes the kernels' codec switch
    /// (store::codec_index).
    pub const fn kind(self) -> (usize, usize, bool) {
        (self.nb, self.nw, self.cb.is_inst3())
    }

    /// Bit offset p_t of state `t` in the segment's stream.
    pub const fn offset(self, t: usize) -> usize {
        (t + 1) * self.nb / 128 - self.nb / 128
    }

    /// Blocks of 8 values per word-aligned group of the kernels' segment walk (GB n / 16 bits, a multiple of 32; 16 at
    /// 1.25 bits: the whole segment, 5 words).
    pub const fn group_blocks(self) -> usize {
        let mut gb = 1;
        while !(gb * self.nb).is_multiple_of(512) {
            gb *= 2;
        }
        gb
    }

    /// State `t` of a segment whose word `w` is `word(w)` (w < nw).
    pub fn state(self, word: impl Fn(usize) -> u32, t: usize) -> u32 {
        let p = self.offset(t);
        let (w, sh) = (p / 32, p % 32);
        let lo = word(w % self.nw) as u64;
        let hi = word((w + 1) % self.nw) as u64;
        (((hi << 32) | lo) >> sh) as u32 & 0xFFFF
    }

    /// The 128 states of the segment `words` (nw words).
    pub fn states(self, words: &[u32]) -> [u32; 128] {
        assert_eq!(words.len(), self.nw, "segment words");
        std::array::from_fn(|t| self.state(|w| words[w], t))
    }

    /// Codebook value of `state` (fp16 bits, [`Codebook`]).
    pub fn value(self, state: u32) -> u16 {
        match self.cb {
            Codebook::Mul1 => {
                let x = state.wrapping_mul(0x83DC_D12D);
                let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
                // the sum is exact in f32 (a multiple of 2^-18 below 2^4): one fp16 rounding, as the kernels' half fma
                f32_to_f16((1024.0 + bsum as f32) * f16_to_f32(0x1EEE) + f16_to_f32(0xC931))
            }
            Codebook::Inst3(k) => {
                let m = k.m(state);
                half_add(m as u16, (m >> 16) as u16)
            }
        }
    }

    /// The Metal type of the codec (store::metal_header): TrellisCodec<NB, NW, CB, MULT, ADD, MASK, XOR> (CB 0:
    /// mul1, 1: 3INST with the constants; mul1 codecs carry zeros).
    pub fn metal_type(self) -> String {
        let (cb, k) = match self.cb {
            Codebook::Mul1 => (0, Inst3Consts { mult: 0, add: 0, mask: 0, xor: 0 }),
            Codebook::Inst3(k) => (1, k),
        };
        format!(
            "TrellisCodec<{}, {}, {cb}, {:#x}u, {:#x}u, {:#x}u, {:#x}u>",
            self.nb, self.nw, k.mult, k.add, k.mask, k.xor
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_and_groups() {
        // integer rates: p_t = k t; fractional: alternating floor / ceil steps (1.5: 2, 1, 2, ...; wrap step 1)
        let c = Codec::tail(0, Codebook::Mul1);
        assert_eq!((0..6).map(|t| c.offset(t)).collect::<Vec<_>>(), [0, 2, 3, 5, 6, 8]);
        assert_eq!(c.nb - c.offset(127), 1);
        assert_eq!((0..4).map(|t| Codec::tail(2, Codebook::Mul1).offset(t)).collect::<Vec<_>>(), [0, 3, 5, 8]);
        for k in [2, 3, 4, 6] {
            let f = Codec::free(k);
            assert!((0..128).all(|t| f.offset(t) == k * t));
            // the kernels' walk reads words 0 ..= nb / 32: a free stream never wraps
            assert!(f.nb / 32 < f.nw);
        }
        let gb: Vec<usize> = (0..RATE_BITS.len()).map(|c| Codec::tail(c, Codebook::Mul1).group_blocks()).collect();
        assert_eq!(gb, [8, 2, 8, 4, 8, 1, 4, 2, 4, 1, 4, 16]);
        assert_eq!([4, 6, 3, 2].map(|k| Codec::free(k).group_blocks()), [1, 2, 4, 2]);
    }

    #[test]
    fn inst3_values() {
        // the rule by rate: 3INST ids up to 3.5 bits by default, mul1 from 4 bits on; a table's max rate code and
        // constants (QTIP's where it has none); the extended ids up to 8 bits by default; mul1 ids always mul1
        let t = Inst3Table::DEFAULT;
        let cbs: Vec<Codebook> = (0..8).map(|c| t.codebook(Family::Inst3, c)).collect();
        assert_eq!(cbs, [[Codebook::QTIP; 5].as_slice(), &[Codebook::Mul1; 3]].concat());
        assert!((0..12).all(|c| t.codebook(Family::Ext, c) == Codebook::QTIP));
        let mut t5 = Inst3Table { max_rate_code: Some(7), ..Inst3Table::DEFAULT };
        t5.consts[..6].fill(Some(Inst3Consts::C5));
        let cbs: Vec<Codebook> = (0..12).map(|c| t5.codebook(Family::Ext, c)).collect();
        let c5 = Codebook::Inst3(Inst3Consts::C5);
        assert_eq!(cbs, [[c5; 6].as_slice(), &[Codebook::QTIP; 2], &[Codebook::Mul1; 4]].concat());
        assert!((0..12).all(|c| t5.codebook(Family::Mul1, c) == Codebook::Mul1));
        // the 65,536 values (fp16 bits, little endian) as the reference encoder's numpy code gives them: FNV-1a 64
        for (k, want) in [
            (Inst3Consts::QTIP, 0xfad4_31e7_e926_6898u64),
            (Inst3Consts::C5, 0x9dfc_6e33_cc0e_0c73),
            (Inst3Consts::C8, 0x9105_ce1c_3f7e_5792),
        ] {
            let c = Codec::tail(1, Codebook::Inst3(k));
            let mut h = 0xcbf2_9ce4_8422_2325u64;
            for b in (0..1u32 << 16).flat_map(|s| c.value(s).to_le_bytes()) {
                h = (h ^ b as u64).wrapping_mul(0x100_0000_01b3);
            }
            assert_eq!(h, want, "{k:?}");
        }
    }

    #[test]
    fn half_add_rounding() {
        let h = |x: f32| f32_to_f16(x);
        // exact, tie to even (1 + 2^-11 -> 1; 1 + 3 * 2^-11 -> 1 + 2^-9), subnormals, overflow, signed zeros
        assert_eq!(half_add(h(1.0), h(2.0)), h(3.0));
        assert_eq!(half_add(h(1.0), h(2f32.powi(-11))), h(1.0));
        assert_eq!(half_add(h(1.0), h(3.0 * 2f32.powi(-11))), h(1.0 + 2f32.powi(-9)));
        assert_eq!(half_add(1, 1), 2);
        assert_eq!(half_add(0x8001, 1), 0);
        assert_eq!(half_add(0x8000, 0x8000), 0x8000);
        assert_eq!(half_add(h(65504.0), h(16.0)), 0x7C00);
        assert_eq!(half_add(h(65504.0), h(15.0)), h(65504.0));
        assert_eq!(half_add(h(-2048.0), h(-1.0)), h(-2048.0));
        assert_eq!(half_add(h(2048.0), h(3.0)), h(2052.0));
        // a far smaller addend (2^-24 + 2^15: f32 alone would round twice) and infinities
        assert_eq!(half_add(1, h(32768.0)), h(32768.0));
        assert_eq!(half_add(0x7C00, h(1.0)), 0x7C00);
    }
}
