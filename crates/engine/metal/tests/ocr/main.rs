//! The OCR models on Metal against reference values made by the original implementation (tools/ocr/golden_*.py).
//!
//! * `MICRINF_OCR_DIR=<PaddleOCR-VL folder>` (the original `model.safetensors` and tokenizer files)
//! * `MICRINF_OCR_GOLDEN=<folder>` with one folder per test image (`formula`, `english`, ...) holding the reference
//!   files of golden_vl.py
//!
//! A test without them prints `skipped: ...` and passes.
mod attention_pv8;
mod attention_q8;
#[path = "../common/mod.rs"]
mod common;
mod lm;
mod npy;
mod q8;
mod tower;
mod tower_int8;
