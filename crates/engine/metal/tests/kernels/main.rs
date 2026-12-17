//! The Metal kernels on random or synthetic data; no model.

mod attention_select;
#[path = "../common/mod.rs"]
mod common;
mod compile;
mod dense;
mod experts;
mod kv_paged;
mod kv_quantized;
mod penalty;
mod prefill;
