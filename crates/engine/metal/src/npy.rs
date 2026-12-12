//! Minimal `.npy` reader (C order, little endian): enough for index.npy and test references.
use crate::gpu::{Error, Pod, Result};

#[derive(Debug, Clone)]
pub struct Header {
    /// `descr` value as written by numpy, e.g. `'<f4'` or a structured-dtype list
    pub descr: String,
    pub shape: Vec<usize>,
}

/// Splits a .npy file into header and raw data bytes.
pub fn split(b: &[u8]) -> Result<(Header, &[u8])> {
    let bad = |m: &str| Error(format!("npy: {m}"));
    if b.len() < 10 || &b[..6] != b"\x93NUMPY" {
        return Err(bad("bad magic"));
    }
    let (hlen, start) = match b[6] {
        1 => (u16::from_le_bytes([b[8], b[9]]) as usize, 10),
        2 | 3 => (u32::from_le_bytes(b[8..12].try_into().unwrap()) as usize, 12),
        v => return Err(bad(&format!("version {v}"))),
    };
    let h = std::str::from_utf8(&b[start..start + hlen]).map_err(|_| bad("header utf8"))?;
    if !h.contains("'fortran_order': False") {
        return Err(bad("fortran order"));
    }
    let d0 = h.find("'descr': ").ok_or_else(|| bad("no descr"))? + "'descr': ".len();
    let d1 = h[d0..].find(", 'fortran_order'").ok_or_else(|| bad("descr end"))? + d0;
    let s0 = h.find("'shape': (").ok_or_else(|| bad("no shape"))? + "'shape': (".len();
    let s1 = h[s0..].find(')').ok_or_else(|| bad("shape end"))? + s0;
    let shape = h[s0..s1]
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| bad("shape value")))
        .collect::<Result<Vec<usize>>>()?;
    Ok((Header { descr: h[d0..d1].to_string(), shape }, &b[start + hlen..]))
}

/// Reads a plain array whose descr must equal `descr` (e.g. `'<f4'`, `'<f2'` read as u16).
pub fn read<T: Pod>(path: &std::path::Path, descr: &str) -> Result<(Vec<usize>, Vec<T>)> {
    let bytes = std::fs::read(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
    let (h, data) = split(&bytes)?;
    if h.descr != descr {
        return Err(Error(format!("{}: dtype {} != {descr}", path.display(), h.descr)));
    }
    let n: usize = h.shape.iter().product();
    let sz = std::mem::size_of::<T>();
    if data.len() != n * sz {
        return Err(Error(format!("{}: size mismatch", path.display())));
    }
    let mut v = Vec::<T>::with_capacity(n);
    // SAFETY: T is Pod, capacity n, copy n * sz bytes
    unsafe {
        std::ptr::copy_nonoverlapping(data.as_ptr(), v.as_mut_ptr() as *mut u8, n * sz);
        v.set_len(n);
    }
    Ok((h.shape, v))
}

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
        let (_, b) = self.members.iter().find(|(n, _)| n == name).ok_or_else(|| Error(format!("npz: no {name}")))?;
        let (h, data) = split(b)?;
        if h.descr != descr {
            return Err(Error(format!("npz {name}: dtype {} != {descr}", h.descr)));
        }
        let n: usize = h.shape.iter().product();
        if data.len() != n * std::mem::size_of::<T>() {
            return Err(Error(format!("npz {name}: size mismatch")));
        }
        let mut v = vec![T::default(); n];
        crate::gpu::bytes_of_mut(&mut v).copy_from_slice(data);
        Ok((h.shape, v))
    }
}

/// IEEE half bits -> f32 (exact).
pub fn f16_to_f32(h: u16) -> f32 {
    let s = ((h as u32) & 0x8000) << 16;
    let e = ((h >> 10) & 0x1F) as u32;
    let m = (h & 0x3FF) as u32;
    let bits = match e {
        0 if m == 0 => s,
        0 => {
            // subnormal m * 2^-24: top set bit p gives 2^(p - 24) * (1 + frac)
            let p = 31 - m.leading_zeros();
            s | ((p + 103) << 23) | (((m << (10 - p)) & 0x3FF) << 13)
        }
        31 => s | 0x7F80_0000 | (m << 13),
        _ => s | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(bits)
}

/// f32 -> IEEE half bits, round to nearest even (overflow to inf, NaN kept quiet).
pub fn f32_to_f16(v: f32) -> u16 {
    let x = v.to_bits();
    let sign = ((x >> 16) & 0x8000) as u16;
    let e = ((x >> 23) & 0xFF) as i32;
    let m = x & 0x7F_FFFF;
    if e == 0xFF {
        return sign | 0x7C00 | if m != 0 { 0x200 } else { 0 };
    }
    let e16 = e - 127 + 15;
    if e16 >= 0x1F {
        return sign | 0x7C00;
    }
    if e16 <= 0 {
        if e16 < -10 {
            return sign;
        }
        // subnormal: shift the full mantissa (with the implicit 1) right
        let mm = m | 0x80_0000;
        let shift = (14 - e16) as u32;
        let half = 1u32 << (shift - 1);
        let rem = mm & ((1 << shift) - 1);
        let mut r = mm >> shift;
        if rem > half || (rem == half && r & 1 == 1) {
            r += 1;
        }
        return sign | r as u16;
    }
    let rem = m & 0x1FFF;
    let mut r = ((e16 as u32) << 10) | (m >> 13);
    if rem > 0x1000 || (rem == 0x1000 && r & 1 == 1) {
        r += 1; // may carry into the exponent (and to inf), which is the correct rounding
    }
    sign | r as u16
}

#[cfg(test)]
mod tests {
    #[test]
    fn f16_conversion() {
        use super::f16_to_f32;
        assert_eq!(f16_to_f32(0x3C00), 1.0);
        assert_eq!(f16_to_f32(0xC000), -2.0);
        assert_eq!(f16_to_f32(0x7BFF), 65504.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x0200), 2f32.powi(-15));
        assert_eq!(f16_to_f32(0x03FF), 1023.0 * 2f32.powi(-24));
        assert!(f16_to_f32(0x7C00).is_infinite());
    }

    #[test]
    fn f16_round_trip() {
        use super::{f16_to_f32, f32_to_f16};
        for h in 0..=0xFFFFu16 {
            let v = f16_to_f32(h);
            if v.is_nan() {
                continue;
            }
            assert_eq!(f32_to_f16(v), h, "{h:#06x}");
        }
        assert_eq!(f32_to_f16(1.0 + 2f32.powi(-11)), 0x3C00); // tie -> even
        assert_eq!(f32_to_f16(1.0 + 3.0 * 2f32.powi(-11)), 0x3C02); // tie -> even (up)
        assert_eq!(f32_to_f16(65520.0), 0x7C00);
        assert_eq!(f32_to_f16(-1.0), 0xBC00);
    }
}
