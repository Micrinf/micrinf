// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! What the Metal and the CUDA engine have in common: the error type, file formats (`format`), the model's sizes and
//! configuration (`model`), the KV cache layout (`kv`), usage statistics (`stats`) and the response state of the
//! penalties (`repeat`, `script`), and the host side of image input (`vision`). No GPU code and no dependencies: the
//! crate builds on macOS and Linux.
use std::fmt;

pub mod format;
pub mod kv;
pub mod model;
pub mod ocr;
pub mod repeat;
pub mod script;
pub mod stats;
pub mod vision;

#[derive(Debug, Clone)]
pub struct Error(pub String);

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, Error>;

/// Plain-old-data element types that may be viewed as bytes.
///
/// # Safety
/// Every bit pattern must be a valid value and the type must have no padding.
pub unsafe trait Pod: Copy + 'static {}
macro_rules! pod {
    ($($t:ty),*) => {$(
        // SAFETY: a primitive integer / float: no padding, and every bit pattern is a valid value (NaNs included)
        unsafe impl Pod for $t {}
    )*};
}
pod!(u8, i8, u16, i16, u32, i32, u64, i64, f32, f64);

/// The bytes of a [`Pod`] slice.
pub fn bytes_of<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: `Pod` has no padding, so every byte of the slice is initialized; u8 needs no alignment; the length is the
    // slice's size in bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The bytes of a [`Pod`] slice, writable (e.g. the target of a file read).
pub fn bytes_of_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: as in `bytes_of`; and every bit pattern is a valid `Pod` value, so any bytes written leave valid
    // values; the exclusive borrow of `v` is moved into the result
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
