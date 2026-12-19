//! Reads `.npy` files of little-endian f32 / i64 arrays (version 1 or 2, C order).
use std::path::Path;

pub struct Npy {
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

pub fn read(path: &Path) -> Npy {
    let b = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert_eq!(&b[..6], b"\x93NUMPY");
    let (hl, off) = if b[6] == 1 {
        (u16::from_le_bytes([b[8], b[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([b[8], b[9], b[10], b[11]]) as usize, 12)
    };
    let head = std::str::from_utf8(&b[off..off + hl]).unwrap();
    let s = head.split("'shape': (").nth(1).unwrap().split(')').next().unwrap();
    let shape = s.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    Npy { shape, data: b[off + hl..].to_vec() }
}

impl Npy {
    pub fn f32s(&self) -> Vec<f32> {
        self.data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }
    #[allow(dead_code)]
    pub fn i64s(&self) -> Vec<i64> {
        self.data.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()
    }
}
