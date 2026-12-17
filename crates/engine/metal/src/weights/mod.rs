// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Reading the model: the weight loader, the expert store, the trellis codecs and dense tensors, the dense file with
//! the per-layer weight views, the n-gram table and the `.npz` reader.
pub mod codec;
pub mod dense;
pub mod loader;
pub mod ngram;
pub mod store;
pub mod trellis;

/// `.npz` reading (the test vectors) on top of the `.npy` reader of the common crate.
pub mod npy {
    use crate::device::gpu::{Error, Pod, Result};
    pub use micrinf_engine_common::format::npy::*;

    /// The arrays of an uncompressed `.npz` (`numpy.savez`: a zip of `.npy` members, stored, zip64 local headers).
    pub struct Npz {
        members: Vec<(String, Vec<u8>)>,
    }

    impl Npz {
        pub fn open(path: &std::path::Path) -> Result<Npz> {
            let b = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
            let bad = |m: &str| Error(format!("{}: npz: {m}", path.display()));
            let (u16_at, u32_at) = (
                |o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as usize,
                |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64,
            );
            let mut members = Vec::new();
            let mut o = 0;
            while o + 30 <= b.len() && b[o..o + 4] == *b"PK\x03\x04" {
                if u16_at(o + 8) != 0 || u16_at(o + 6) & 8 != 0 {
                    return Err(bad("compressed member or data descriptor (numpy.savez_compressed is not supported)"));
                }
                let (nlen, xlen) = (u16_at(o + 26), u16_at(o + 28));
                let name = std::str::from_utf8(&b[o + 30..o + 30 + nlen]).map_err(|_| bad("name"))?.to_string();
                let mut size = u32_at(o + 18);
                if size == 0xFFFF_FFFF {
                    // zip64 extra field (id 1): uncompressed size, then compressed size
                    let mut x = o + 30 + nlen;
                    let end = x + xlen;
                    size = loop {
                        if x + 4 > end {
                            return Err(bad("zip64 size missing"));
                        }
                        let (id, len) = (u16_at(x), u16_at(x + 2));
                        if id == 1 {
                            break u64::from_le_bytes(b[x + 12..x + 20].try_into().unwrap());
                        }
                        x += 4 + len;
                    };
                }
                let start = o + 30 + nlen + xlen;
                let data = b.get(start..start + size as usize).ok_or_else(|| bad("truncated"))?;
                members.push((name.trim_end_matches(".npy").to_string(), data.to_vec()));
                o = start + size as usize;
            }
            Ok(Npz { members })
        }

        /// Array names.
        pub fn names(&self) -> impl Iterator<Item = &str> {
            self.members.iter().map(|(n, _)| n.as_str())
        }

        /// Array `name` (descr must equal `descr`, e.g. `'<u4'`): (shape, values).
        pub fn get<T: Pod + Default>(&self, name: &str, descr: &str) -> Result<(Vec<usize>, Vec<T>)> {
            let (_, b) =
                self.members.iter().find(|(n, _)| n == name).ok_or_else(|| Error(format!("npz: no {name}")))?;
            let (h, data) = split(b)?;
            if h.descr != descr {
                return Err(Error(format!("npz {name}: dtype {} != {descr}", h.descr)));
            }
            let n: usize = h.shape.iter().product();
            if data.len() != n * std::mem::size_of::<T>() {
                return Err(Error(format!("npz {name}: size mismatch")));
            }
            let mut v = vec![T::default(); n];
            crate::device::gpu::bytes_of_mut(&mut v).copy_from_slice(data);
            Ok((h.shape, v))
        }
    }
}
