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
//! * free-first-state streams (formats 2, 3, 5, 6, 7): `nb = 128 k`, so p_t = k t (a 16-bit first state, then 127 k-bit
//!   steps), `nw = ceil((127 k + 16) / 32)`; the windows never reach word nw (the cyclic read is never used);
//! * tail-biting streams (fmt2, formats 64..191): `nb = n` bits per segment for the rate code c (n = [`RATE_BITS`]`[c]`,
//!   1.5 .. 6 bits per weight), `nw = n / 32`, the last windows wrap around to word 0; for the fractional rates (1.5,
//!   2.5, 3.5 bits) the steps p_t - p_(t-1) alternate floor and ceil of n / 128.
//!
//! Codebooks: [`Codebook::Mul1`] (fp16 hash of the state, the original trellis codebook) and [`Codebook::Lut`] (a 1024
//! entry fp16 table indexed by the top 10 bits of the same 32-bit hash product).
//!
//! The kernels get a codec as compile-time constants (store::metal_header, `TrellisCodec<NB, NW, LUT>`) and walk a
//! segment in groups of whole words: `nb` is a multiple of 64 for every codec, so a group of [`Codec::group_blocks`]
//! blocks of 8 values starts on a word boundary and the window offsets inside a group are constants.
use crate::npy::{f16_to_f32, f32_to_f16};

/// Stream bits per 128-value segment of the tail-biting rate codes 0..7 (1.5, 2, 2.5, 3, 3.5, 4, 5, 6 bits / weight).
pub const RATE_BITS: [usize; 8] = [192, 256, 320, 384, 448, 512, 640, 768];

/// Highest tail-biting rate code that uses the LUT codebook in the LUT record formats (128..191): 1.5 .. 4 bits; the
/// 5- and 6-bit parts of those formats stay mul1.
pub const LUT_MAX_CODE: usize = 5;

/// The LUT codebook: 1024 little-endian fp16 values (lut-q10.f16, sha256 3d6d3839...33a0f5).
pub const LUT_BYTES: &[u8; 2048] = include_bytes!("../kernels/lut-q10.f16");

/// LUT entry `i` (fp16 bits).
pub fn lut(i: usize) -> u16 {
    u16::from_le_bytes([LUT_BYTES[2 * i], LUT_BYTES[2 * i + 1]])
}

/// The state -> value rule of a part.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Codebook {
    /// fp16((1024 + bytesum(s * 0x83DCD12D)) * h(0x1EEE) + h(0xC931)), one rounding
    Mul1,
    /// LUT[(s * 0x83DCD12D mod 2^32) >> 22]
    Lut,
}

/// How one part of a record is coded: stream layout and codebook.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Codec {
    /// stream bits per segment period: state t at bit p_t = floor((t + 1) nb / 128) - floor(nb / 128)
    pub nb: usize,
    /// u32 words per segment (the stream is read cyclically modulo nw words)
    pub nw: usize,
    pub cb: Codebook,
}

impl Codec {
    /// Free-first-state stream of `k` bits per step (formats 2, 3, 5, 6, 7).
    pub const fn free(k: usize, cb: Codebook) -> Codec {
        Codec { nb: 128 * k, nw: (127 * k + 16).div_ceil(32), cb }
    }

    /// Tail-biting stream of rate code `c` (fmt2).
    pub const fn tail(c: usize, cb: Codebook) -> Codec {
        Codec { nb: RATE_BITS[c], nw: RATE_BITS[c] / 32, cb }
    }

    /// Bit offset p_t of state `t` in the segment's stream.
    pub const fn offset(self, t: usize) -> usize {
        (t + 1) * self.nb / 128 - self.nb / 128
    }

    /// Blocks of 8 values per word-aligned group of the kernels' segment walk (GB n / 16 bits, a multiple of 32).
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

    /// Codebook value of `state` (fp16 bits).
    pub fn value(self, state: u32) -> u16 {
        let x = state.wrapping_mul(0x83DC_D12D);
        match self.cb {
            Codebook::Mul1 => {
                let bsum = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
                // the sum is exact in f32 (a multiple of 2^-18 below 2^4): one fp16 rounding, as the kernels' half fma
                f32_to_f16((1024.0 + bsum as f32) * f16_to_f32(0x1EEE) + f16_to_f32(0xC931))
            }
            Codebook::Lut => lut((x >> 22) as usize),
        }
    }

    /// The Metal type of the codec (store::metal_header).
    pub fn metal_type(self) -> String {
        format!("TrellisCodec<{}, {}, {}>", self.nb, self.nw, u32::from(self.cb == Codebook::Lut))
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
            let f = Codec::free(k, Codebook::Mul1);
            assert!((0..128).all(|t| f.offset(t) == k * t));
            // the kernels' walk reads words 0 ..= nb / 32: a free stream never wraps
            assert!(f.nb / 32 < f.nw);
        }
        let gb: Vec<usize> =
            RATE_BITS.iter().map(|&n| Codec { nb: n, nw: n / 32, cb: Codebook::Mul1 }.group_blocks()).collect();
        assert_eq!(gb, [8, 2, 8, 4, 8, 1, 4, 2]);
        assert_eq!([4, 6, 3, 2].map(|k| Codec::free(k, Codebook::Mul1).group_blocks()), [1, 2, 4, 2]);
    }
}
