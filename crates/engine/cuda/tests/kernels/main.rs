// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The CUDA kernels on random or synthetic data against a CPU reference in f32 / f64 (the reference follows the op
//! definitions of the model, rounding only where the kernel's contract says fp16); no model. Skipped without a CUDA
//! device. Run: cargo test --release -p micrinf-engine-cuda --test kernels -- --test-threads 1
#![cfg(target_os = "linux")]
mod attention;
#[path = "../common/mod.rs"]
mod common;
mod deltanet;
mod dense;
mod dense_tr;
mod experts;
mod head;
mod mul1_vectors;
mod pages;

use common::cuda;
use micrinf_engine_cuda::cuda::{launch, Cuda, DevBuf};
use micrinf_engine_cuda::params::*;
use micrinf_engine_cuda::util::{f16_to_f32, f32_to_f16};

// ------------------------------------------------------------------------------------------------- helpers
// ------------------------------------------------------------------------------------------------- helpers
struct Rng(u64);

impl Rng {
    fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        ((self.u() >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    fn n(&mut self) -> f32 {
        // approx normal
        (0..4).map(|_| self.f()).sum::<f32>() - 2.0
    }
    fn vec(&mut self, n: usize, s: f32) -> Vec<f32> {
        (0..n).map(|_| self.n() * s).collect()
    }
}

fn h(v: &[f32]) -> Vec<u16> {
    v.iter().map(|&x| f32_to_f16(x)).collect()
}

fn r16(x: f32) -> f32 {
    f16_to_f32(f32_to_f16(x))
}

fn hv(v: &[f32]) -> Vec<f32> {
    v.iter().map(|&x| r16(x)).collect()
}

fn dev16(v: &[f32]) -> DevBuf {
    DevBuf::from_slice(&h(v)).unwrap()
}

fn get16(b: &DevBuf, n: usize) -> Vec<f32> {
    let v: Vec<u16> = b.to_vec().unwrap();
    v[..n].iter().map(|&x| f16_to_f32(x)).collect()
}

fn getf(b: &DevBuf, n: usize) -> Vec<f32> {
    let v: Vec<f32> = b.to_vec().unwrap();
    v[..n].to_vec()
}

fn run<T: Copy>(c: &Cuda, name: &'static str, grid: [u32; 3], block: [u32; 3], smem: u32, p: &T) {
    launch(c.func(name).unwrap(), grid, block, smem, &c.stream, p).unwrap();
    c.stream.sync().unwrap();
}

/// max |a - b| / max |b|
fn err(a: &[f32], b: &[f32]) -> f32 {
    let m = b.iter().fold(0f32, |m, x| m.max(x.abs())).max(1e-12);
    a.iter().zip(b).fold(0f32, |e, (x, y)| e.max((x - y).abs())) / m
}

fn check(what: &str, a: &[f32], b: &[f32], tol: f32) {
    let e = err(a, b);
    eprintln!("{what}: max rel err {e:.2e}");
    assert!(a.iter().all(|x| x.is_finite()), "{what}: non-finite output");
    assert!(e <= tol, "{what}: error {e} > {tol}; got {:?} want {:?}", &a[..4.min(a.len())], &b[..4.min(b.len())]);
}

/// MLX-style affine INT8 g128 weights: (u8 [n][k], s, b fp16 [n][k/128]) and the dequantized f32 matrix.
#[allow(dead_code)] // n, k: for debugging
struct Q8 {
    q: Vec<u8>,
    s: Vec<f32>,
    b: Vec<f32>,
    w: Vec<f32>,
    n: usize,
    k: usize,
}

fn q8(r: &mut Rng, n: usize, k: usize, sc: f32) -> Q8 {
    let g = k / 128;
    let q: Vec<u8> = (0..n * k).map(|_| (r.u() & 255) as u8).collect();
    let s: Vec<f32> = (0..n * g).map(|_| r16(sc * (0.5 + r.f()) / 128.0)).collect();
    let b: Vec<f32> = (0..n * g).map(|i| r16(-128.0 * s[i] + sc * 0.1 * r.n())).collect();
    let w = (0..n * k).map(|i| s[i / 128] * q[i] as f32 + b[i / 128]).collect();
    Q8 { q, s, b, w, n, k }
}

struct Q8Dev {
    q: DevBuf,
    s: DevBuf,
    b: DevBuf,
}

fn q8dev(w: &Q8) -> Q8Dev {
    Q8Dev { q: DevBuf::from_slice(&w.q).unwrap(), s: dev16(&w.s), b: dev16(&w.b) }
}

fn matvec(w: &[f32], x: &[f32], n: usize, k: usize) -> Vec<f32> {
    (0..n).map(|r| (0..k).map(|i| w[r * k + i] as f64 * x[i] as f64).sum::<f64>() as f32).collect()
}

fn sig(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn silu(x: f32) -> f32 {
    x * sig(x)
}

fn rmsw(x: &[f32], w: &[f32]) -> Vec<f32> {
    let ss = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + 1e-6).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * (1.0 + b)).collect()
}
