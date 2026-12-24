//! Muse Glimmer: the INT8 KV rows against a CPU reference (no model), and the checks on the real model
//! (`MICRINF_TEST_MUSE_MODEL`, see model.rs), merged passes of several sequences (merged.rs), and a pack folder's matrices
//! against the pack (pack.rs, with `MICRINF_BCQ_OVERLAY_DIR`).
mod kv_int8;
mod merged;
mod model;
mod pack;
