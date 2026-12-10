// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! `lm_head-q4.bin` of the model directory (the 4-bit lm_head copy; format and content hash as micrinf-engine's
//! engine/lm4.rs and loader::hash64, copied): used only when its header names the INT8 lm_head it was derived from.
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

pub const FILE: &str = "lm_head-q4.bin";
pub const HEADER: usize = 4096;
const MAGIC: &[u8; 8] = b"MICRLM4\0";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub rows: u64,
    pub cols: u64,
    pub sizes: [u64; 3],
    pub src_hash: u64,
    pub src_bytes: u64,
}

impl Header {
    pub fn read(path: &Path) -> Option<Header> {
        let f = std::fs::File::open(path).ok()?;
        let len = f.metadata().ok()?.len();
        let mut b = vec![0u8; HEADER];
        f.read_exact_at(&mut b, 0).ok()?;
        let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
        if &b[..8] != MAGIC || u32_at(8) != 1 || u32_at(12) as usize != HEADER || u32_at(32) != 128 || u32_at(36) != 4 {
            return None;
        }
        let h = Header {
            rows: u64_at(16),
            cols: u64_at(24),
            sizes: [u64_at(40), u64_at(48), u64_at(56)],
            src_hash: u64_at(64),
            src_bytes: u64_at(72),
        };
        (HEADER as u64 + h.sizes.iter().sum::<u64>() == len).then_some(h)
    }
}

/// 64-bit content hash of the concatenation of `parts` over 1 MiB blocks (micrinf-engine loader::hash64).
pub fn hash64(parts: &[&[u8]]) -> u64 {
    const BLOCK: usize = 1 << 20;
    const THREADS: usize = 8;
    let mut h = 0x6d69_6372_696e_6601u64 ^ parts.len() as u64;
    for part in parts {
        let nb = part.len().div_ceil(BLOCK);
        let mut blocks = vec![0u64; nb];
        let next = AtomicUsize::new(0);
        let chunk = 16;
        let out = std::sync::Mutex::new(&mut blocks);
        std::thread::scope(|s| {
            for _ in 0..THREADS.min(nb.div_ceil(chunk)).max(1) {
                s.spawn(|| loop {
                    let c = next.fetch_add(1, Ordering::Relaxed) * chunk;
                    if c >= nb {
                        return;
                    }
                    let local: Vec<u64> = (c..(c + chunk).min(nb))
                        .map(|b| hash_block(&part[b * BLOCK..((b + 1) * BLOCK).min(part.len())]))
                        .collect();
                    out.lock().unwrap()[c..c + local.len()].copy_from_slice(&local);
                });
            }
        });
        h = fmix(h ^ part.len() as u64);
        for b in blocks {
            h = fmix(h.rotate_left(23) ^ b);
        }
    }
    h
}

const P1: u64 = 0x9E37_79B9_7F4A_7C15;
const P2: u64 = 0xC2B2_AE3D_27D4_EB4F;

fn fmix(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xff51_afd7_ed55_8ccd);
    x ^= x >> 33;
    x = x.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    x ^ (x >> 33)
}

fn hash_block(d: &[u8]) -> u64 {
    let mut l = [P1, P2, P1 ^ P2, P1.wrapping_add(P2)];
    let mut it = d.chunks_exact(32);
    for c in &mut it {
        for (k, lk) in l.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[8 * k..8 * k + 8].try_into().unwrap());
            *lk = (*lk ^ w).wrapping_mul(P1).rotate_left(29);
        }
    }
    let mut tail = [0u8; 32];
    tail[..it.remainder().len()].copy_from_slice(it.remainder());
    for (k, lk) in l.iter_mut().enumerate() {
        let w = u64::from_le_bytes(tail[8 * k..8 * k + 8].try_into().unwrap());
        *lk = (*lk ^ w).wrapping_mul(P1).rotate_left(29);
    }
    fmix(l[0] ^ l[1].rotate_left(16) ^ l[2].rotate_left(32) ^ l[3].rotate_left(48) ^ (d.len() as u64).wrapping_mul(P2))
}

/// Writes header + the three payload sections to `path` (temp file + rename).
pub fn write(path: &Path, h: &Header, sections: &[Vec<u8>]) -> std::io::Result<()> {
    use std::io::Write;
    let mut b = vec![0u8; HEADER];
    b[..8].copy_from_slice(MAGIC);
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[12..16].copy_from_slice(&(HEADER as u32).to_le_bytes());
    b[16..24].copy_from_slice(&h.rows.to_le_bytes());
    b[24..32].copy_from_slice(&h.cols.to_le_bytes());
    b[32..36].copy_from_slice(&128u32.to_le_bytes());
    b[36..40].copy_from_slice(&4u32.to_le_bytes());
    for (k, sz) in h.sizes.iter().enumerate() {
        b[40 + 8 * k..48 + 8 * k].copy_from_slice(&sz.to_le_bytes());
    }
    b[64..72].copy_from_slice(&h.src_hash.to_le_bytes());
    b[72..80].copy_from_slice(&h.src_bytes.to_le_bytes());
    let tmp = path.with_extension("tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&b)?;
    for s in sections {
        f.write_all(s)?;
    }
    f.sync_all()?;
    std::fs::rename(&tmp, path)
}
