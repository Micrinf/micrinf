//! Muse Glimmer's image tower on Metal against the CPU reference (tools/muse/vision_ref.py, float32).
//!
//! * `MICRINF_MUSE_VISION_DIR=<folder with vision-codes.safetensors (`muse_convert vision`) and `vision/` (tools/muse/vision_extract.py)>`;
//!   `MICRINF_MUSE_VISION_FP16` runs the fp16 form
//! * `MICRINF_MUSE_VISION_REF=<dump folder>` (vision_ref.py --out), `MICRINF_MUSE_VISION_IMAGE=<same picture as PPM>`
//!
//! A test without them prints `skipped: ...` and passes.
#[path = "../common/mod.rs"]
mod common;
mod joins;
#[allow(dead_code)]
#[path = "../ocr/npy.rs"]
mod npy;
mod original;
mod questions;
mod tower;
