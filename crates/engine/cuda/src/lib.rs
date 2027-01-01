// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Micrinf CUDA engine: Qwen4-35B-A3B on NVIDIA GPUs through the CUDA driver API (Jetson Thor: every expert resident;
//! RTX 30xx and later: the Offload strategy), and Muse Glimmer 1.5 30B (`muse`: its own kernels, resident on a 10 GB GPU). Same model directory and the same layer order / numerics plan as the
//! Metal engine (crates/engine/metal); CUDA kernels in kernels/. Layout as in the Metal engine: `device`, `weights`,
//! `ops`, `run`, `context`, `offload`, `draft`, `backend`, `params` (the structs shared with the kernels).
//!
//! Linux only: on other targets (the macOS build of the workspace) the crate is empty.
#![cfg(target_os = "linux")]
pub mod backend;
pub use micrinf_engine_common::model as config;
/// The sequences of the engine: the paged KV pool and the KV cache format, light and full checkpoints, live
/// resizing, swap to the SSD.
pub mod context {
    pub mod ckpt;
    pub mod pages;
    pub mod resize;
    pub mod seq;
    pub mod swap;
}
/// The GPU and the machine: the driver API, cuBLAS, the fatbin, memory pinning and what the GPU can do.
pub mod device {
    pub mod cublas;
    pub mod cuda;
    pub mod hw;
    pub mod kernels;
    pub mod mlock;
}
/// The draft of speculative decoding: the MTP head and its cycle.
pub mod draft {
    pub mod mtp;
}
/// The Offload strategy: VRAM slots for the experts, the pinned host store, the CPU experts and the memory policy.
pub mod offload {
    pub mod cpu_experts;
    #[allow(clippy::module_inception)]
    pub mod offload;
    pub mod policy;
}
/// The encoding of single operations of the model (`impl Engine` by operation).
mod ops {
    pub(crate) mod attention;
    pub(crate) mod deltanet;
    pub(crate) mod dense;
    pub(crate) mod experts;
    pub(crate) mod head;
}
/// Muse Glimmer 1.5 30B: the second model of the engine (its own kernels, weights, forward pass and draft).
pub mod muse;
pub use micrinf_engine_common::format::npy;
pub mod params;
pub mod run;
pub use micrinf_engine_common::format::safetensors;
pub use micrinf_engine_common::stats;
/// Error type, plain-old-data marker and fp16 helpers shared by the crate (the common crate's, under the names this
/// crate uses).
pub mod util {
    pub use micrinf_engine_common::format::npy::{f16_to_f32, f32_to_f16};
    pub use micrinf_engine_common::{bytes_of as as_bytes, bytes_of_mut as as_bytes_mut, Error, Pod, Result};
}
/// Reading the model: the expert store and its loader, the trellis codecs, the dense weights and the n-gram table.
pub mod weights {
    pub mod c8;
    pub mod dense;
    pub mod ngram;
    pub mod store;
}

// Paths the tests, the server and the CLI use for what has moved (the server's are kept as they are).
pub use device::{cublas, cuda, hw, kernels, mlock};
pub use draft::mtp as spec;
pub use offload::{cpu_experts, policy};
pub use weights::{c8, ngram, store};
pub mod kv {
    pub use crate::context::pages::*;
}
pub mod engine {
    pub use crate::context::{pages, seq, swap};
    pub use crate::draft::mtp;
    pub use crate::run::*;
    pub mod batch {
        pub use crate::run::batch::*;
        pub use crate::run::merged as multi;
    }
}

/// Device queries used by the server's memory check.
pub mod gpu {
    /// Memory the engine may use, None without a GPU: on Jetson the unified memory; on a discrete GPU the device
    /// memory plus the host RAM (the Offload strategy keeps the expert store in pinned host memory).
    pub fn recommended_working_set() -> Option<u64> {
        let c = crate::device::cuda::Cuda::new().ok()?;
        let vram = c.mem_info().ok().map(|(_, t)| t as u64)?;
        if c.integrated {
            return Some(vram);
        }
        let host = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| {
                m.lines()
                    .find(|l| l.starts_with("MemTotal:"))
                    .and_then(|l| l.split_whitespace().nth(1))
                    .and_then(|v| v.parse::<u64>().ok())
            })
            .map(|kb| kb * 1024)
            .unwrap_or(0);
        Some(vram + host)
    }
}
