//! The language model's 8-bit x 8-bit products (`--lm-int8x8`): the rotation both factors of a product go through and the
//! weight quantizer. A product y = x W^T is computed as (x R)(W R)^T with R an orthogonal matrix of blocks of 128: random
//! signs, then the Hadamard transform (the activations' large values spread over the block, which is what lets one int8
//! scale per row hold them). The weights are rotated and quantized here, once (one scale per output channel); the
//! activations on the GPU at run time (`ocr_lm_rotate_quant`, one scale per row).

/// The sign of position `k` of a row: `ocr_lm_rotate_quant` computes the same hash.
pub fn sign(k: usize) -> f32 {
    let mut h = (k as u32).wrapping_mul(2654435761);
    h ^= h >> 15;
    h = h.wrapping_mul(2246822519);
    if h & 0x2000 != 0 {
        -1.0
    } else {
        1.0
    }
}

/// `row` (a multiple of 128 values) rotated: each block of 128 times the signs, then the Hadamard transform, scaled by
/// 1/sqrt(128) so that the rotation is orthogonal.
pub fn rotate_row(row: &mut [f32]) {
    assert_eq!(row.len() % 128, 0);
    for (b, blk) in row.chunks_exact_mut(128).enumerate() {
        for (i, v) in blk.iter_mut().enumerate() {
            *v *= sign(b * 128 + i);
        }
        let mut h = 1;
        while h < 128 {
            for i in (0..128).step_by(2 * h) {
                for j in i..i + h {
                    let (a, c) = (blk[j], blk[j + h]);
                    blk[j] = a + c;
                    blk[j + h] = a - c;
                }
            }
            h *= 2;
        }
        for v in blk.iter_mut() {
            *v *= 0.088_388_35;
        }
    }
}

/// The int8 weights of `v` (`rows` x `cols`, `cols` a multiple of 128): every row rotated, then quantized with one scale
/// (largest value / 127, round to nearest). Returns the bytes of the int8 values and the scales (f32 bytes).
pub fn quantize_rotated(v: &[f32], rows: usize, cols: usize) -> [Vec<u8>; 2] {
    assert_eq!(v.len(), rows * cols);
    let mut q = vec![0u8; rows * cols];
    let mut sc = vec![0u8; rows * 4];
    let parts = std::thread::available_parallelism().map_or(1, |n| n.get()).min(rows.max(1));
    let per = rows.div_ceil(parts);
    std::thread::scope(|t| {
        for (i, (q, sc)) in q.chunks_mut(per * cols).zip(sc.chunks_mut(per * 4)).enumerate() {
            t.spawn(move || {
                let mut row = vec![0f32; cols];
                for r in 0..q.len() / cols {
                    row.copy_from_slice(&v[(i * per + r) * cols..][..cols]);
                    rotate_row(&mut row);
                    let top = row.iter().fold(0f32, |m, x| m.max(x.abs()));
                    let s = top / 127.0;
                    sc[r * 4..][..4].copy_from_slice(&s.to_le_bytes());
                    for (d, x) in q[r * cols..][..cols].iter_mut().zip(&row) {
                        *d = if s > 0.0 { (x / s).round_ties_even().clamp(-127.0, 127.0) as i8 as u8 } else { 0 };
                    }
                }
            });
        }
    });
    [q, sc]
}
