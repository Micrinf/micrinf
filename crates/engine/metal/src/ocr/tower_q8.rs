//! The OCR tower's weights for INT8 x INT8 products: each matrix rotated along K as `vision_rotate_quant` rotates the
//! activations (signs by [`vision_sign`], a Hadamard transform in blocks of 128, divided by sqrt 128), so that (x R)(W R)^T
//! = x W^T, then one int8 scale per output row (largest |value| / 127). Quantized at load, kept by the weight cache.
use std::cell::RefCell;

use super::hf::Hf;
use crate::device::gpu::{Buffer, Result};

/// The sign (+1 or -1) of column `i`: the hash of kernels/vision.metal `vision_rotate_quant`.
pub(crate) fn vision_sign(i: usize) -> f32 {
    let mut h = (i as u32).wrapping_mul(0x9E37_79B1);
    h ^= h >> 15;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    if (h >> 7) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// `row` (a multiple of 128 values) rotated in place.
pub(crate) fn rotate_row(row: &mut [f32]) {
    for (i, x) in row.iter_mut().enumerate() {
        *x *= vision_sign(i);
    }
    for blk in row.chunks_mut(128) {
        let mut h = 1;
        while h < 128 {
            for i in (0..128).step_by(2 * h) {
                for j in i..i + h {
                    let (a, b) = (blk[j], blk[j + h]);
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
            }
            h *= 2;
        }
        for x in blk.iter_mut() {
            *x *= 0.088_388_35;
        }
    }
}

/// The matrix `v` (`rows` x `cols`, zero padded to `pad_rows` x `pad_cols`, a multiple of 128 wide) rotated and quantized:
/// int8 [pad_rows][pad_cols] and the f32 scale of each row (1 for a zero row).
pub(crate) fn rotate_quantize(
    v: &[f32],
    rows: usize,
    cols: usize,
    pad_rows: usize,
    pad_cols: usize,
) -> (Vec<i8>, Vec<f32>) {
    assert_eq!(pad_cols % 128, 0);
    let mut q = vec![0i8; pad_rows * pad_cols];
    let mut sc = vec![1.0f32; pad_rows];
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
    let per = rows.div_ceil(parts);
    std::thread::scope(|t| {
        for (i, (q, sc)) in q[..rows * pad_cols].chunks_mut(per * pad_cols).zip(sc.chunks_mut(per)).enumerate() {
            t.spawn(move || {
                let mut row = vec![0f32; pad_cols];
                for (j, (qr, s)) in q.chunks_mut(pad_cols).zip(sc.iter_mut()).enumerate() {
                    let r = i * per + j;
                    row.fill(0.0);
                    row[..cols].copy_from_slice(&v[r * cols..][..cols]);
                    rotate_row(&mut row);
                    let m = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                    if m > 0.0 {
                        *s = m / 127.0;
                        for (d, x) in qr.iter_mut().zip(&row) {
                            *d = (x / *s).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            });
        }
    });
    (q, sc)
}

/// The weight `key` as int8 and scales; `src` reads the f32 values when the cache has no copy.
pub(crate) fn q8_matrix(
    hf: &Hf,
    key: &str,
    shape: [usize; 4],
    src: impl FnOnce() -> Result<Vec<f32>>,
) -> Result<[Buffer; 2]> {
    let [rows, cols, pad_rows, pad_cols] = shape;
    let made: RefCell<Option<(Vec<i8>, Vec<f32>)>> = RefCell::new(None);
    let src = RefCell::new(Some(src));
    let part = |name: &str, bytes: usize, pick: fn(&(Vec<i8>, Vec<f32>)) -> Vec<u8>| -> Result<Buffer> {
        hf.cached(&format!("{key} q8rot1 {name} {rows}x{cols} {pad_rows}x{pad_cols}"), || {
            if made.borrow().is_none() {
                let v = (src.borrow_mut().take().expect("read once"))()?;
                *made.borrow_mut() = Some(rotate_quantize(&v, rows, cols, pad_rows, pad_cols));
            }
            let buf = hf.gpu.buffer(bytes)?;
            // SAFETY: a fresh buffer: no other view, never submitted to the GPU
            unsafe { buf.as_mut_slice::<u8>() }.copy_from_slice(&pick(made.borrow().as_ref().unwrap()));
            Ok(buf)
        })
    };
    let q = part("q", pad_rows * pad_cols, |m| m.0.iter().map(|&v| v as u8).collect())?;
    let s = part("s", pad_rows * 4, |m| m.1.iter().flat_map(|v| v.to_le_bytes()).collect())?;
    Ok([q, s])
}
