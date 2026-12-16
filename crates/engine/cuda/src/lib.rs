// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Micrinf CUDA engine: Qwen4-35B-A3B on NVIDIA GPUs through the CUDA driver API (Jetson Thor: every expert resident;
//! RTX 30xx and later: the Offload strategy). Same model directory and the same layer order / numerics plan as the
//! Metal engine (crates/engine/metal); CUDA kernels in kernels/ (module `kernels`). Module names follow the Metal engine
//! (`engine`, `kv`, `backend`, `gpu`) so the server uses either engine through the same paths.
//!
//! Linux only: on other targets (the macOS build of the workspace) the crate is empty.
#![cfg(target_os = "linux")]
pub mod backend;
pub mod c8;
pub mod config;
pub mod cpu_experts;
pub mod cublas;
pub mod cuda;
pub mod engine;
pub mod hw;
pub mod kernels;
pub mod kv;
pub mod lm4;
pub mod loader;
pub mod mlock;
pub mod ngram;
pub mod npy;
pub mod offload;
pub mod params;
pub mod policy;
pub mod safetensors;
pub mod spec;
/// Opt-in usage statistics, the Metal engine's module as is (the server reads them; the CUDA engine does not record
/// n-gram lookups or expert routing yet, so the counters stay empty).
#[path = "../../metal/src/stats.rs"]
pub mod stats;
pub mod store;
pub mod util;

/// Device queries used by the server's memory check.
pub mod gpu {
    /// Memory the engine may use, None without a GPU: on Jetson the unified memory; on a discrete GPU the device
    /// memory plus the host RAM (the Offload strategy keeps the expert store in pinned host memory).
    pub fn recommended_working_set() -> Option<u64> {
        let c = crate::cuda::Cuda::new().ok()?;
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
