//! CPU side of the document OCR pipeline (PaddleOCR-VL style): layout post-processing, region tasks and crops, and
//! the recognizer's texts assembled into Markdown and JSON. No GPU code and no dependency on an engine crate: the
//! engine parts plug in through the small input and output types of this crate.

pub mod alt;
pub mod classes;
pub mod crop;
pub mod document;
pub mod geometry;
pub mod image;
pub mod inside;
pub mod layout;
pub mod merge;
pub mod order;
pub mod otsl;
pub mod overlap;
pub mod page;
pub mod pdf;
pub mod rectify;
pub mod store;
pub mod strips;
pub mod task;
pub mod text;
pub mod trim;
