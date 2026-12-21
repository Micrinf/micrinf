// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The host side of image input, for both engines and the server: what happens to an image before the vision tower
//! (`image`: size, number of pads, resize, normalise, cut into patches), the tables the tower reads (`tables`:
//! interpolated position embedding, 2-D rotary), and the 3-D positions of a prompt's tokens and sequence (`prompt`).
//!
//! `tests/vision.rs` checks them against numbers of the original model's reference implementation, made outside this
//! repository (see the header of `tests/fixtures/vision.txt`).
pub mod image;
pub mod muse_image;
pub mod muse_tables;
pub mod prompt;
pub mod tables;

pub use image::{
    normalise, patchify, prepare_image, resize_rgb, smart_resize, Grid, ImageLimits, ImageSource, Patches,
    MAX_IMAGE_PIXELS, MIN_IMAGE_PIXELS,
};
pub use prompt::{
    chunk_end, decode_position, keep_stops, mrope_angles, plan_chunks, prompt_positions, rows_in, segment_positions,
    ImageSpan, ImageSpans, PromptPositions, Segment,
};
pub use tables::{patch_positions, position_taps, vision_inv_freq, vision_rope, PositionTaps, VisionRope};

/// The folder of a model directory that holds the vision tower (fp16): its `config.json` (the sizes) and one
/// `vision.safetensors`. Models without it take no images.
pub const DIR: &str = "vision";
pub const CONFIG_FILE: &str = "config.json";
pub const WEIGHTS_FILE: &str = "vision.safetensors";

/// Muse Glimmer's image part is one file, no config beside it (the 4-bit codes of the tower).
pub const MUSE_FILE: &str = "vision-codes.safetensors";

fn qwen_part(d: &std::path::Path) -> bool {
    d.join(CONFIG_FILE).is_file() && d.join(WEIGHTS_FILE).is_file()
}

fn muse_part(d: &std::path::Path) -> bool {
    d.join(MUSE_FILE).is_file()
}

/// The vision folder of the model in `dir`, if it has one (both files present).
pub fn vision_in(dir: &std::path::Path) -> Option<std::path::PathBuf> {
    let d = dir.join(DIR);
    (qwen_part(&d) || muse_part(&d)).then_some(d)
}
