//! The 4-bit copy of lm_head (lm4: MLX `quantize(dequantize(lm_head 8-bit), 128, 4)`, the first stage of the two-stage
//! decode lm_head) as a file shipped with the model: `lm_head-q4.bin` in the model directory. Used when its header
//! matches the model's INT8 lm_head; otherwise lm4 comes from the cache (`cache_dir`) or is built on the GPU.
//!
//! Layout (little endian): a 4096-byte header, then the payload = weights u32 [rows, cols / 8], scales fp16
//! [rows, cols / 128], biases fp16 [rows, cols / 128] (the engine's three lm4 buffers back to back).
//!
//! | offset | field                                                                       |
//! |--------|-----------------------------------------------------------------------------|
//! | 0      | magic `MICRLM4\0`                                                           |
//! | 8      | u32 version (1), u32 header bytes (4096)                                    |
//! | 16     | u64 rows (vocabulary A), u64 cols (hidden)                                  |
//! | 32     | u32 group size (128), u32 bits (4)                                          |
//! | 40     | u64 bytes of weights, scales, biases                                        |
//! | 64     | u64 [`crate::loader::hash64`] of the INT8 lm_head (weight, scales, biases)  |
//! | 72     | u64 bytes of the INT8 lm_head                                               |
use std::io::Write;
use std::path::Path;

use crate::gpu::{Error, Result};

/// File name in the model directory.
pub const FILE: &str = "lm_head-q4.bin";
pub const HEADER: usize = 4096;
const MAGIC: &[u8; 8] = b"MICRLM4\0";
const VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub rows: u64,
    pub cols: u64,
    /// bytes of the three payload sections
    pub sizes: [u64; 3],
    /// hash and size of the INT8 lm_head it was derived from
    pub src_hash: u64,
    pub src_bytes: u64,
}

impl Header {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = vec![0u8; HEADER];
        b[..8].copy_from_slice(MAGIC);
        b[8..12].copy_from_slice(&VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(HEADER as u32).to_le_bytes());
        b[16..24].copy_from_slice(&self.rows.to_le_bytes());
        b[24..32].copy_from_slice(&self.cols.to_le_bytes());
        b[32..36].copy_from_slice(&128u32.to_le_bytes());
        b[36..40].copy_from_slice(&4u32.to_le_bytes());
        for (k, s) in self.sizes.iter().enumerate() {
            b[40 + 8 * k..48 + 8 * k].copy_from_slice(&s.to_le_bytes());
        }
        b[64..72].copy_from_slice(&self.src_hash.to_le_bytes());
        b[72..80].copy_from_slice(&self.src_bytes.to_le_bytes());
        b
    }

    /// Parses a header; None when the magic, version, quantization or file size do not fit.
    pub fn parse(b: &[u8], file_len: u64) -> Option<Header> {
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        if b.len() < HEADER || &b[..8] != MAGIC || u32_at(8) != VERSION || u32_at(12) as usize != HEADER {
            return None;
        }
        if u32_at(32) != 128 || u32_at(36) != 4 {
            return None;
        }
        let h = Header {
            rows: u64_at(16),
            cols: u64_at(24),
            sizes: [u64_at(40), u64_at(48), u64_at(56)],
            src_hash: u64_at(64),
            src_bytes: u64_at(72),
        };
        (HEADER as u64 + h.sizes.iter().sum::<u64>() == file_len).then_some(h)
    }

    /// Reads the header of `path`; None when absent or not a valid lm4 file.
    pub fn read(path: &Path) -> Option<Header> {
        use std::os::unix::fs::FileExt;
        let f = std::fs::File::open(path).ok()?;
        let len = f.metadata().ok()?.len();
        let mut b = vec![0u8; HEADER];
        f.read_exact_at(&mut b, 0).ok()?;
        Header::parse(&b, len)
    }
}

/// Writes header + `sections` to `path` (temp file + rename).
pub fn write(path: &Path, h: &Header, sections: &[&[u8]]) -> Result<()> {
    if sections.len() != 3 || sections.iter().zip(h.sizes).any(|(s, n)| s.len() as u64 != n) {
        return Err(Error("lm4 file: section sizes do not match the header".into()));
    }
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&h.to_bytes())?;
    for s in sections {
        f.write_all(s)?;
    }
    f.sync_all()?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn header_round_trip() {
        let h = Header {
            rows: 148000,
            cols: 2048,
            sizes: [151552000, 4736000, 4736000],
            src_hash: 0x1234_5678_9abc_def0,
            src_bytes: 312_576_000,
        };
        let b = h.to_bytes();
        let len = HEADER as u64 + h.sizes.iter().sum::<u64>();
        assert_eq!(Header::parse(&b, len), Some(h));
        assert_eq!(Header::parse(&b, len - 1), None);
        let mut bad = b.clone();
        bad[0] ^= 1;
        assert_eq!(Header::parse(&bad, len), None);
    }
}
