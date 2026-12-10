// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! micrinf-cuda-gen: development driver of the CUDA engine (gen.rs). Linux only; elsewhere a stub that exits.
#[cfg(target_os = "linux")]
mod gen;
#[cfg(target_os = "linux")]
mod merged;

#[cfg(target_os = "linux")]
fn main() {
    gen::main()
}

#[cfg(not(target_os = "linux"))]
fn main() {
    eprintln!("micrinf-cuda-gen runs the CUDA engine: Linux with an NVIDIA GPU only");
    std::process::exit(2);
}
