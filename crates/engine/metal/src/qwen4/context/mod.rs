// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The contexts of the engine: KV page size (the KV cache format itself is the common crate's, re-exported here),
//! the sequences with their paged pool and live resizing, contexts beyond RAM on the SSD, and swap.
pub mod longseq;
pub mod seq;
pub mod swap;
pub mod tiered;

pub use micrinf_engine_common::kv::*;

/// log2 of the KV page size in tokens (the paged pool, context/seq.rs; kernels: template parameter `LP`).
/// `MICRINF_KV_PAGE` = 16 | 32 | 64 | 128 | 256 tokens (default 16, the SSD tier's I/O unit).
pub fn page_log() -> usize {
    static LP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *LP.get_or_init(|| {
        let p = std::env::var("MICRINF_KV_PAGE").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(16);
        match p {
            16 | 32 | 64 | 128 | 256 => p.trailing_zeros() as usize,
            _ => 4,
        }
    })
}

/// KV page size in tokens (`1 << page_log()`).
pub fn page_tokens() -> usize {
    1 << page_log()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The kernels' ring mask matches IK_RING.
    #[test]
    fn ik_ring_mask_in_kernels() {
        assert!(IK_RING.is_power_of_two());
        let mask = format!("& {})", IK_RING - 1);
        let n = |src: &str| src.matches(&mask).count();
        // decode and verify (attention_prep, attention_indexer_group_key), their tree forms (attention_prep_tree,
        // attention_indexer_group_key_tree)
        assert_eq!(n(include_str!("../../../kernels/attention.metal")), 4);
        assert_eq!(n(include_str!("../../../kernels/attention_prefill.metal")), 2);
    }
}
