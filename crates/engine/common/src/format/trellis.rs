// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Trellis-coded files of a model folder: the 3INST constants, the expert store's `index.npy` and the n-gram table's
//! record layout and resident-row index.
use crate::format::npy;
use crate::{Error, Result};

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

    /// The four constants as [MULT, ADD, MASK, XOR].
    pub const fn as_array(self) -> [u32; 4] {
        [self.mult, self.add, self.mask, self.xor]
    }

    /// m of state `s`
    pub const fn m(self, s: u32) -> u32 {
        (s.wrapping_mul(self.mult).wrapping_add(self.add) & self.mask) ^ self.xor
    }
}

/// Stream bits per 128-value segment of the tail-biting rate codes 0..11 (1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 1, 1.25
/// bits / weight). Codes 0..7 appear in the record ids 192..255, all twelve in the extended ids 256..443.
pub const RATE_BITS: [usize; 12] = [192, 256, 320, 384, 448, 512, 640, 768, 896, 1024, 128, 160];

/// One record of the expert store: `index.npy` rows (layer, expert, format, pad, offset, size).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexEntry {
    pub layer: i32,
    pub expert: i32,
    pub format: i32,
    pub offset: u64,
    pub size: u64,
}

/// The records of the bytes of an `index.npy` file.
pub fn parse_index(bytes: &[u8]) -> Result<Vec<IndexEntry>> {
    let (hdr, data) = npy::split(bytes)?;
    let want =
        "[('layer', '<i4'), ('expert', '<i4'), ('format', '<i4'), ('pad', '<i4'), ('offset', '<i8'), ('size', '<i8')]";
    if hdr.descr != want {
        return Err(Error(format!("index.npy: unexpected dtype {}", hdr.descr)));
    }
    let n: usize = hdr.shape.iter().product();
    if data.len() != n * 32 {
        return Err(Error("index.npy: size mismatch".into()));
    }
    let i32_at = |b: &[u8], o: usize| i32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    let u64_at = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    Ok(data
        .as_chunks::<32>()
        .0
        .iter()
        .map(|r| IndexEntry {
            layer: i32_at(r, 0),
            expert: i32_at(r, 4),
            format: i32_at(r, 8),
            offset: u64_at(r, 16),
            size: u64_at(r, 24),
        })
        .collect())
}

/// Bytes of an 8-bit n-gram record (words, fp16 scale, 2 zero bytes).
pub const C8_RECORD: usize = 132;
/// Format id of the C8 n-gram table (ngram-c8b/format.json `format`).
pub const C8_FORMAT: &str = "fmt2-ngram-c8-block-v1";

/// Resident row of a table row id in O(1): one 64-byte block per 448 table rows (the rank of the block's first row
/// in word 0, 448 membership bits in words 1..8); rank = block rank + popcounts of the preceding bits.
pub struct ResIndex {
    blocks: Vec<IdxBlock>,
}

#[derive(Clone, Copy, Default)]
#[repr(C, align(64))]
struct IdxBlock([u64; 8]);

impl ResIndex {
    const BITS: usize = 448;

    /// Index of the strictly increasing row ids `ids` (all < `total`): resident row i = ids[i].
    pub fn build(ids: &[i32], total: usize) -> Result<ResIndex> {
        let mut blocks = vec![IdxBlock::default(); total.div_ceil(Self::BITS)];
        let mut prev = -1i64;
        for &r in ids {
            if (r as i64) <= prev || r as usize >= total {
                return Err(Error("resident-ids.npy: row ids not strictly increasing / out of range".into()));
            }
            prev = r as i64;
            let (b, bit) = (r as usize / Self::BITS, r as usize % Self::BITS);
            blocks[b].0[1 + bit / 64] |= 1u64 << (bit % 64);
        }
        let mut rank = 0u64;
        for b in blocks.iter_mut() {
            b.0[0] = rank;
            rank += b.0[1..].iter().map(|w| w.count_ones() as u64).sum::<u64>();
        }
        Ok(ResIndex { blocks })
    }

    #[inline]
    pub fn get(&self, r: usize) -> Option<usize> {
        let b = self.blocks.get(r / Self::BITS)?;
        let bit = r % Self::BITS;
        let (wi, m) = (1 + bit / 64, 1u64 << (bit % 64));
        if b.0[wi] & m == 0 {
            return None;
        }
        let mut rank = b.0[0] + (b.0[wi] & (m - 1)).count_ones() as u64;
        for w in &b.0[1..wi] {
            rank += w.count_ones() as u64;
        }
        Some(rank as usize)
    }

    /// The start of the index memory (for locking it in RAM; [`ResIndex::bytes`] long).
    pub fn as_ptr(&self) -> *const u8 {
        self.blocks.as_ptr() as *const u8
    }

    pub fn bytes(&self) -> usize {
        self.blocks.len() * 64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn res_index_matches_binary_search() {
        let total = 100_000usize;
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut ids: Vec<i32> = Vec::new();
        for r in 0..total {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            // dense and sparse stretches, block boundaries included
            let keep = if (r / 3000) % 2 == 0 { s.is_multiple_of(3) } else { s.is_multiple_of(97) };
            if keep || r == 447 || r == 448 || r == total - 1 {
                ids.push(r as i32);
            }
        }
        let ix = ResIndex::build(&ids, total).unwrap();
        for r in 0..total + 1000 {
            assert_eq!(ix.get(r), ids.binary_search(&(r as i32)).ok(), "row {r}");
        }
        assert!(ResIndex::build(&[3, 3], 10).is_err());
        assert!(ResIndex::build(&[3, 10], 10).is_err());
    }
}
