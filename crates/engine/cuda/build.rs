// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Linux only (on other targets, the macOS build of the workspace, nothing is compiled and the crate is empty):
//! - the CUDA kernels: kernels/kernels.cu (Qwen4) and kernels/muse/muse.cu (Muse Glimmer) compiled with nvcc, in parallel,
//!   into two fatbins embedded by src/device/kernels.rs, plus `kernels_meta.rs` (the architectures and the toolkit
//!   version, for the engine's start-up checks);
//! - the CPU expert kernels (csrc/: trellis, AVX2 on x86_64) for the Offload strategy.
//!
//! Only kernels/, csrc/ and the variables below rerun this script (Rust edits do not rerun nvcc).
//! Environment: NVCC (path of nvcc; default $CUDA_HOME/bin/nvcc, /usr/local/cuda/bin/nvcc, then nvcc on PATH),
//! MICRINF_CUDA_ARCHS (comma list: `86` or `110a` = SASS for that SM, `compute_120` = PTX that the driver compiles for
//! that SM and newer ones; default by the target: aarch64 `110a` (Jetson Thor), x86_64 `86,89,120,compute_120`
//! (RTX 30xx / 40xx / 50xx, PTX for later GPUs)), MICRINF_CUDA_SKIP=1 (no nvcc: empty fatbin, the engine then fails at
//! start-up).
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    kernels();
    println!("cargo:rerun-if-changed=csrc/trellis_cpu.cpp");
    println!("cargo:rerun-if-changed=csrc/trellis_cpu.h");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    // optimized, this one file takes minutes: not where only the checks run (MICRINF_CUDA_SKIP=1)
    cc::Build::new()
        .cpp(true)
        .file("csrc/trellis_cpu.cpp")
        .flag_if_supported("-std=c++17")
        .opt_level(if skip() { 0 } else { 3 })
        .warnings(false)
        .compile("micrinf_trellis_cpu");
}

/// MICRINF_CUDA_SKIP=1: a build for checks on a machine without nvcc.
fn skip() -> bool {
    std::env::var("MICRINF_CUDA_SKIP").is_ok_and(|v| v == "1")
}

/// The CUDA kernels (the fatbins + kernels_meta.rs in OUT_DIR); empty fatbins off Linux or with MICRINF_CUDA_SKIP=1.
fn kernels() {
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // (translation unit, fatbin): Qwen4's kernels and Muse Glimmer's, each loaded only for its model
    let units = [("kernels/kernels.cu", out.join("kernels.fatbin")), ("kernels/muse/muse.cu", out.join("muse.fatbin"))];
    let meta = out.join("kernels_meta.rs");
    println!("cargo:rerun-if-changed=kernels");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=MICRINF_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=MICRINF_CUDA_SKIP");
    let write_meta = |archs: &[String], version: (u32, u32)| {
        let list = archs.iter().map(|a| format!("{a:?}")).collect::<Vec<_>>().join(", ");
        std::fs::write(
            &meta,
            format!(
                "/// Architectures of the fatbin (`86` = SASS for sm_86, `compute_120` = PTX)\npub const ARCHS: &[&str] = &[{list}];\n\
                 /// CUDA toolkit version (major, minor) the kernels were compiled with ((0, 0): none)\n\
                 pub const CUDA_VERSION: (u32, u32) = ({}, {});\n",
                version.0, version.1
            ),
        )
        .unwrap();
    };
    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" || skip() {
        for (_, fatbin) in &units {
            std::fs::write(fatbin, []).unwrap();
        }
        write_meta(&[], (0, 0));
        return;
    }
    let nvcc = find_nvcc().unwrap_or_else(|| {
        panic!("nvcc not found: set NVCC or CUDA_HOME, or build inside a CUDA toolkit container (MICRINF_CUDA_SKIP=1 skips the kernels)")
    });
    let default = if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64") {
        "110a"
    } else {
        "86,89,120,compute_120"
    };
    let archs: Vec<String> = std::env::var("MICRINF_CUDA_ARCHS")
        .ok()
        .filter(|a| !a.trim().is_empty())
        .unwrap_or_else(|| default.into())
        .split([',', ' '])
        .map(str::trim)
        .filter(|a| !a.is_empty())
        .map(|a| a.trim_start_matches("sm_").to_string())
        .collect();
    let nvcc_of = |src: &str, fatbin: &Path| {
        let mut cmd = Command::new(&nvcc);
        cmd.args([
            "-fatbin",
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "--expt-relaxed-constexpr",
            "-Xptxas=-v",
            "--threads",
            "0",
        ]);
        for a in &archs {
            match a.strip_prefix("compute_") {
                Some(p) => cmd.arg(format!("-gencode=arch=compute_{p},code=compute_{p}")),
                None => cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}")),
            };
        }
        cmd.arg("-o").arg(fatbin).arg(Path::new(src));
        cmd
    };
    // both units at once (each nvcc also runs its architectures in parallel: --threads 0); the output of each goes to its
    // log file (ptxas -v writes much: a pipe read only after the other unit would stall it)
    let running: Vec<_> = units
        .iter()
        .map(|(src, fatbin)| {
            let log = fatbin.with_extension("log");
            let file = std::fs::File::create(&log).unwrap();
            let child = nvcc_of(src, fatbin)
                .stdout(file.try_clone().unwrap())
                .stderr(file)
                .spawn()
                .unwrap_or_else(|e| panic!("running {}: {e}", nvcc.display()));
            (*src, log, child)
        })
        .collect();
    // (every unit is waited for before a failure is reported: no nvcc is left running)
    let done: Vec<_> = running
        .into_iter()
        .map(|(src, log, mut child)| {
            (src, log, child.wait().unwrap_or_else(|e| panic!("running {}: {e}", nvcc.display())))
        })
        .collect();
    for (src, log, status) in done {
        if !status.success() {
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            let errors: Vec<&str> = text.lines().filter(|l| !l.starts_with("ptxas info")).collect();
            panic!("nvcc failed on {src} (log: {}):\n{}", log.display(), errors.join("\n"));
        }
    }
    write_meta(&archs, nvcc_version(&nvcc));
}

/// (major, minor) of `nvcc --version` ("Cuda compilation tools, release 13.2, V13.2.51").
fn nvcc_version(nvcc: &Path) -> (u32, u32) {
    let o = Command::new(nvcc).arg("--version").output().map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
    o.ok()
        .and_then(|s| {
            let v = s.split("release ").nth(1)?.split(',').next()?.trim().to_string();
            let mut it = v.split('.').map(|x| x.parse::<u32>().ok());
            Some((it.next()??, it.next()??))
        })
        .unwrap_or((0, 0))
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("NVCC") {
        return Some(PathBuf::from(p));
    }
    let mut c = Vec::new();
    if let Ok(h) = std::env::var("CUDA_HOME") {
        c.push(PathBuf::from(h).join("bin/nvcc"));
    }
    c.push(PathBuf::from("/usr/local/cuda/bin/nvcc"));
    if let Some(p) = c.into_iter().find(|p| p.exists()) {
        return Some(p);
    }
    std::env::var_os("PATH")
        .and_then(|paths| std::env::split_paths(&paths).map(|d| d.join("nvcc")).find(|p| p.exists()))
}
