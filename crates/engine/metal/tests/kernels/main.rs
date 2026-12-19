//! The Metal kernels on random or synthetic data; no model.

mod attention_select;
#[path = "../common/mod.rs"]
mod common;
mod compile;
mod dense;
mod experts;
mod kv_paged;
mod kv_quantized;
mod layout;
mod ocr;
mod ocr_q8;
mod penalty;
mod prefill;
mod vision;
mod vision_q8;

use micrinf_engine_metal::device::gpu::{Arg, Buffer, Gpu, Pipeline};

/// The whole buffer as a kernel argument.
fn a(buf: &Buffer) -> Arg<'_> {
    Arg::from(buf)
}

/// One dispatch of `p` with threadgroups of 256.
fn run(gpu: &Gpu, p: &Pipeline, args: &[Arg], grid: [usize; 3]) {
    gpu.run(|enc| enc.dispatch(p, args, grid, [256, 1, 1])).unwrap();
}

/// fp16 bits equal as values (+0 == -0)
fn same(a: u16, b: u16) -> bool {
    a == b || (a | b) & 0x7FFF == 0
}

/// `n` random signs (+1 / -1), one random word each.
fn signs(r: &mut common::Rng, n: usize) -> Vec<i8> {
    (0..n).map(|_| if r.next() & 1 == 0 { 1 } else { -1 }).collect()
}
