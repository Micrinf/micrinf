// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Builds the CPU expert kernels (csrc/: trellis and INT8 / INT4 dots, AVX2 on x86_64) for the Offload strategy.
//! Linux only (the crate is empty on other targets).
fn main() {
    println!("cargo:rerun-if-changed=csrc/trellis_cpu.cpp");
    println!("cargo:rerun-if-changed=csrc/trellis_cpu.h");
    println!("cargo:rerun-if-changed=csrc/cpu_dots.cpp");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    cc::Build::new()
        .cpp(true)
        .file("csrc/trellis_cpu.cpp")
        .file("csrc/cpu_dots.cpp")
        .flag_if_supported("-std=c++17")
        .opt_level(3)
        .warnings(false)
        .compile("micrinf_trellis_cpu");
}
