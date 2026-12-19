//! Document OCR on Metal: PaddleOCR-VL's recognizer (image tower and projector in `vision`, the language model in
//! `lm`, run together by `recognizer`) and the page layout model PP-DocLayoutV4 (`layout`). Weights are read
//! from the original safetensors (`hf`) or from a converted file (`converted`).
mod converted;
mod hf;
pub mod layout;
pub mod lm;
mod lm_q8;
pub mod q8;
mod recognizer;
mod tower_q8;
mod trace;
pub mod vision;

pub use converted::{convert, is_converted};
pub use hf::{quantize_int8, set_weight_cache};
pub use lm::{DecodeRow, Lm, LmWeights};
pub use recognizer::{propose, Answer, DecodeStats, Job, Recognizer, Stats, DRAFT, MAX_PROMPT};
pub use vision::{VisionTower, OUT_H};
