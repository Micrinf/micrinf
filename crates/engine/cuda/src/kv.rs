//! KV cache format of the full-attention layers and of the MTP layer: fp16, or INT8 (the default).
//!
//! INT8 rows (one token, one KV head, K or V): the HD = 256 values as symmetric INT8 with one fp16 scale per group of
//! [`KV8_GROUP`] values, scales after the values (HD + 2 HD / group bytes; 272 instead of 512). A row is quantized
//! when it is appended (s = fp16(absmax / 127), q = clamp(rint(x / s), -127, 127), round to nearest even); every
//! attention kernel reads the fp16 values fp16(q * s) and computes as with an fp16 cache (kernel template parameter
//! `KQ`: 0 for fp16, else the group size; helpers in src/kernels/engine_header.metal). The indexer keys stay fp16.
use std::fmt;
use std::str::FromStr;

/// Values per fp16 scale of an INT8 cache row (`MICRINF_KV_GROUP=64` selects 64, for measurements).
pub const KV8_GROUP: usize = 32;

/// Full-attention layers, KV heads, head dim, indexer key dim of the model the engine is specialized for.
const ATTN_LAYERS: usize = 10;
const NKV: usize = 2;
const HD: usize = 256;
const ID: usize = 128;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum KvCache {
    /// fp16 K / V (bit-identical to the reference)
    F16,
    /// INT8 K / V with an fp16 scale per group of [`KV8_GROUP`] values
    #[default]
    Int8,
}

fn group() -> usize {
    static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *G.get_or_init(|| match std::env::var("MICRINF_KV_GROUP").ok().and_then(|v| v.parse().ok()) {
        Some(64) => 64,
        _ => KV8_GROUP,
    })
}

impl KvCache {
    /// Kernel template value `KQ`: 0 (fp16) or the INT8 group size.
    pub fn kq(self) -> usize {
        match self {
            KvCache::F16 => 0,
            KvCache::Int8 => group(),
        }
    }

    /// Bytes of one cache row: one token, one KV head, K or V.
    pub fn row_bytes(self) -> usize {
        match self.kq() {
            0 => 2 * HD,
            g => HD + 2 * (HD / g),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            KvCache::F16 => "f16",
            KvCache::Int8 => "int8",
        }
    }
}

impl FromStr for KvCache {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "int8" | "i8" | "q8" => Ok(KvCache::Int8),
            "f16" | "fp16" => Ok(KvCache::F16),
            _ => Err(format!("unknown KV cache format {s:?} (int8 or f16)")),
        }
    }
}

impl fmt::Display for KvCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Engine memory per token of context capacity for the attention state, preallocated at load: K + V of the 10
/// full-attention layers (2 KV heads), the indexer keys (fp16, 128) and pooled group keys (one per 4 tokens), and with
/// `mtp` the MTP layer's K + V. f16: 23,680 bytes (25,728 with MTP); int8 (group 32): 14,080 (15,168 with MTP).
/// Other buffers that grow with the capacity, not counted here: the indexer scores (4 bytes per 4 tokens per decode /
/// verify row) and the prefill chunk's long-context score matrix (rows x capacity / 4 x 4 bytes, i.e. 2 KiB per token
/// of capacity at 2048-row chunks).
pub fn kv_bytes_per_token(kv: KvCache, mtp: bool) -> usize {
    let kvrow = 2 * NKV * kv.row_bytes();
    let indexer = ID * 2 + ID * 2 / 4;
    ATTN_LAYERS * (kvrow + indexer) + if mtp { kvrow } else { 0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_token() {
        assert_eq!(KvCache::F16.row_bytes(), 512);
        assert_eq!(KvCache::default(), KvCache::Int8);
        assert_eq!(kv_bytes_per_token(KvCache::F16, false), 23_680);
        assert_eq!(kv_bytes_per_token(KvCache::F16, true), 25_728);
        if KvCache::Int8.kq() == 32 {
            assert_eq!(KvCache::Int8.row_bytes(), 272);
            assert_eq!(kv_bytes_per_token(KvCache::Int8, false), 14_080);
            assert_eq!(kv_bytes_per_token(KvCache::Int8, true), 15_168);
        }
        assert_eq!("int8".parse::<KvCache>(), Ok(KvCache::Int8));
        assert_eq!("F16".parse::<KvCache>(), Ok(KvCache::F16));
        assert!("fp8".parse::<KvCache>().is_err());
    }
}
