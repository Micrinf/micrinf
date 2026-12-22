//! Independent scalar decoder: extract one coordinate at a time, including parity and coset bits.
use super::*;
use crate::muse::codes::round_bf16;
use crate::muse::kernels::{ANE_SRC, TRELLIS_SRC};
use crate::muse::linear::PIECE;
use crate::muse::weights::Weights;

fn weight(kind: BcqKind, w: &[u32], i: usize) -> i8 {
    let (b, c) = (i / 8, i % 8);
    let free = (w[i / 16] >> (8 * (i % 4) + 2 * (i / 4 % 4))) & 3;
    let hamming = |word: u32, shift: usize| {
        let bit = |j: usize| (word >> (8 * j + shift)) & 1;
        let parity = (0..4).fold(0, |p, j| p ^ bit(j));
        bit(c % 4) ^ if c < 4 { 0 } else { parity }
    };
    match kind {
        BcqKind::H8u => {
            let z = hamming(w[8 + b / 8], b % 8) | (free << 1);
            (18 * (2 * z as i32 - 7)) as i8
        }
        BcqKind::R16u => {
            let k = b / 2;
            let bit = |j: usize| (w[8 + k / 4] >> (8 * (j % 4) + 2 * (k % 4) + j / 4)) & 1;
            let u = if c < 7 { bit(c) } else { (0..7).fold(0, |p, j| p ^ bit(j)) };
            let v = if b % 2 == 1 { hamming(w[10], k) } else { 0 };
            let z = bit(7) | ((u ^ v) << 1) | (free << 2);
            (8 * (2 * z as i32 - 15)) as i8
        }
    }
}

// The base metadata deliberately disagrees with the overlay. Test both directory arrangements.
fn overlay_linear(gpu: &Gpu, kind: BcqKind, k: usize, packed: &[u32], scales: &[f32]) -> Result<Linear> {
    use serde_json::json;
    use std::io::Write;
    let dir = tempfile::tempdir()?;
    let external = tempfile::tempdir()?;
    let overlay = (kind == BcqKind::R16u).then_some(external.path());
    let n = scales.len();
    let meta = json!({
        "w.weight_tscale": {"dtype":"F32", "shape":[n], "data_offsets":[0,n*4]},
        "w.weight_tsigns": {"dtype":"I8", "shape":[k], "data_offsets":[n*4,n*4+k]},
    });
    let write = |path, header: &serde_json::Value, data: &[u8]| -> Result<()> {
        let mut file = std::fs::File::create(path)?;
        let text = header.to_string();
        file.write_all(&(text.len() as u64).to_le_bytes())?;
        file.write_all(text.as_bytes())?;
        file.write_all(data)?;
        Ok(())
    };
    write(dir.path().join("model-1.safetensors"), &meta, &vec![0; n * 4 + k])?;
    let mut data: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
    data.resize(n * 4 + k, 1);
    data.extend(packed.iter().flat_map(|x| x.to_le_bytes()));
    let mut header = meta;
    header[format!("w.weight_bcq_{}", kind.name())] = json!({
        "dtype":"U32", "shape":[n/32,k/128,32,kind as usize], "data_offsets":[n*4+k,data.len()]
    });
    write(overlay.unwrap_or(dir.path()).join("bcq_L0.safetensors"), &header, &data)?;
    let weights = Weights::open_with_overlay(dir.path(), overlay)?;
    let linear = weights.linear(gpu, "w", n, k)?;
    assert_eq!(linear.bytes(), data.len());
    assert_eq!(weights.total_bytes(), data.len());
    assert_eq!(linear.quantized()?.2.buf.to_vec::<i8>(), vec![1; k]);
    Ok(linear)
}

#[test]
fn bcq_products_and_int8_match_cpu_bit_for_bit() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    let mut pipes = crate::muse::kernels::Pipes::new(&gpu)?;
    pipes.enable_trellis(&gpu, &[])?;
    let lib = gpu.compile(&format!("#define ROWS 2048\n#define ANE_XW 0\n{TRELLIS_SRC}\n{ANE_SRC}"))?;
    let mut seed = 42u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let n = 64;
    for kind in BcqKind::ALL {
        let nw = kind as usize;
        let decode =
            std::collections::HashMap::from([(nw, gpu.pipeline(&lib, &format!("muse_bcq_decode_{}", kind.name()))?)]);
        for k in [PIECE, PIECE + 512] {
            let segs = k / 128;
            let packed: Vec<_> = (0..n * segs * nw).map(|_| next()).collect();
            let cpu: Vec<_> = (0..n * k)
                .map(|i| {
                    let (r, g) = (i / k, i % k / 128);
                    let off = ((r / 32 * segs + g) * 32 + r % 32) * nw;
                    weight(kind, &packed[off..off + nw], i % 128)
                })
                .collect();
            let scales: Vec<_> = (1..=n).map(|r| r as f32 / 731.).collect();
            let linear = overlay_linear(&gpu, kind, k, &packed, &scales)?;
            let dst = gpu.buffer(n * k)?;
            let dims = gpu.buffer_from(&[0u32, 0, segs as u32, segs as u32, n as u32])?;
            gpu.run(|enc| linear.decode_int8(enc, &decode, (&dst).into(), (&dims).into(), n, segs))?;
            let decoded = dst.to_vec::<i8>();
            for (i, &code) in cpu.iter().enumerate() {
                assert_eq!(decoded[i], code, "{kind:?} k={k} weight {i}");
            }
            for m in [16, 32, 33] {
                let mut params = Params::new(&gpu)?;
                params.enable_rotation(&gpu, m, k)?;
                let (codes, steps) = params.rotation()?;
                let x: Vec<_> = (0..m * k).map(|_| ((next() % 255) as i32 - 127) as i8).collect();
                let st: Vec<_> = (1..=m * k.div_ceil(PIECE)).map(|i| i as f32 / 239.).collect();
                // SAFETY: fresh rotation buffers, sized for padded rows, before submission.
                unsafe {
                    codes.as_mut_slice::<i8>()[..x.len()].copy_from_slice(&x);
                    steps.as_mut_slice::<f32>()[..st.len()].copy_from_slice(&st);
                }
                let bf = gpu.buffer(m * n * 2)?;
                let fp = gpu.buffer(m * n * 4)?;
                gpu.run(|enc| {
                    linear.apply_rotated(enc, &pipes, &params, (&bf).into(), m, false)?;
                    enc.barrier();
                    linear.apply_rotated(enc, &pipes, &params, (&fp).into(), m, true)
                })?;
                let bf = bf.to_vec::<u16>();
                let fp = fp.to_vec::<u32>();
                for i in 0..m * n {
                    let (row, r) = (i / n, i % n);
                    let mut acc = 0.;
                    for (p, chunk) in cpu[r * k..][..k].chunks(PIECE).enumerate() {
                        let input = &x[row * k + p * PIECE..];
                        let sum: i32 = chunk.iter().zip(input).map(|(&w, &a)| i32::from(w) * i32::from(a)).sum();
                        acc = (sum as f32).mul_add(st[p * m + row], acc);
                    }
                    let want = acc * scales[r] / 32.;
                    assert_eq!(fp[i], want.to_bits(), "{kind:?} k={k} m={m} output {i}");
                    assert_eq!(bf[i], (round_bf16(want).to_bits() >> 16) as u16, "{kind:?} k={k} m={m} output {i}");
                }
            }
        }
    }
    Ok(())
}
