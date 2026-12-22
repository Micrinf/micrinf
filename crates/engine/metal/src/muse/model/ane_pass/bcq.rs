//! The BCQ formats of Muse v3-C against two CPU decoders: an independent scalar one (one coordinate at a time, parity
//! and coset bits included, the level from a table), anchored to the ladder's verified reference by hashes, and a
//! transliteration of the four-lane decoder of `muse_trellis.metal`. Then the GPU's products and INT8 rows against them.
use super::*;
use crate::muse::codes::round_bf16;
use crate::muse::kernels::{ANE_SRC, TRELLIS_SRC};
use crate::muse::linear::PIECE;
use crate::muse::weights::Weights;

/// The levels of each format by level index z = c0 + 2 c1 + 4 f (h8: c0 + 2 f), as the ladder's generator lists them.
fn levels(kind: BcqKind) -> &'static [i32] {
    match kind {
        BcqKind::R16F1U => &[-126, -90, -54, -18, 18, 54, 90, 126],
        BcqKind::Bw16F1X1 => &[-108, -73, -43, -8, 7, 42, 72, 107],
        BcqKind::R16F2X1 => &[-102, -78, -42, -18, -62, -38, -2, 22, -22, 2, 38, 62, 18, 42, 78, 102],
        BcqKind::H8F3X1 => &[-124, -59, -98, -33, -72, -7, -46, 19, -20, 45, 6, 71, 32, 97, 58, 123],
    }
}

/// (core words, free planes) of a segment
fn layout(kind: BcqKind) -> (usize, usize) {
    match kind {
        BcqKind::R16F1U => (3, 1),
        BcqKind::Bw16F1X1 => (5, 1),
        BcqKind::R16F2X1 => (3, 2),
        BcqKind::H8F3X1 => (2, 3),
    }
}

/// Weight `i` of a segment `w`, one bit at a time.
fn weight(kind: BcqKind, w: &[u32], i: usize) -> i8 {
    let (b, c) = (i / 8, i % 8);
    let (k, second) = (b / 2, b % 2 == 1);
    // one bit per weight: weight m of output word group at bit 8 (m % 4) + (m / 4) % 8 of word m / 32
    let p1 = |w: &[u32], m: usize| (w[m / 32] >> (8 * (m % 4) + m / 4 % 8)) & 1;
    // [8,4,4]: information bits at 8 l + shift, the second four XOR their parity
    let hamming = |word: u32, shift: usize| {
        let bit = |l: usize| (word >> (8 * l + shift)) & 1;
        bit(c % 4) ^ if c < 4 { 0 } else { (0..4).fold(0, |p, l| p ^ bit(l)) }
    };
    let (cw, f) = layout(kind);
    let (c0, c1) = match kind {
        BcqKind::H8F3X1 => (hamming(w[b / 8], b % 8), 0),
        BcqKind::R16F1U | BcqKind::R16F2X1 => {
            let bit = |j: usize| (w[k / 4] >> (8 * (j % 4) + 2 * (k % 4) + j / 4)) & 1;
            let u = if c < 7 { bit(c) } else { (0..7).fold(0, |p, j| p ^ bit(j)) };
            let v = if second { hamming(w[2], k) } else { 0 };
            (bit(7), u ^ v)
        }
        BcqKind::Bw16F1X1 => {
            let raw = |m: usize| p1(w, 16 * k + m);
            let last = (0..15).fold(0, |p, m| p ^ raw(m));
            let c1 = if second && c == 7 { last } else { raw(8 * usize::from(second) + c) };
            (hamming(w[4], k) ^ if second { raw(15) } else { 0 }, c1)
        }
    };
    let free = &w[cw..];
    let (o, j) = (i / 4, i % 4);
    let two = |free: &[u32]| (free[o / 4] >> (8 * j + 2 * (o % 4))) & 3;
    let fv = match f {
        1 => p1(free, i),
        2 => two(free),
        _ => two(free) | (p1(&free[8..], i) << 2),
    };
    let z = if kind == BcqKind::H8F3X1 { c0 | (fv << 1) } else { c0 | (c1 << 1) | (fv << 2) };
    levels(kind)[z as usize] as i8
}

/// The four codes of weights t..t + 3 exactly as `bcq_codes` of muse_trellis.metal computes them.
fn swar(kind: BcqKind, w: &[u32], t: usize) -> u32 {
    const ONES: u32 = 0x0101_0101;
    let parity4 = |x: u32| (x.wrapping_mul(ONES) >> 24) & 1;
    let hamming = |info: u32, second: bool| if second { info ^ (parity4(info) * ONES) } else { info };
    let (b, second) = (t / 8, t & 4 != 0);
    let k = b / 2;
    let (c0, c1) = match kind {
        BcqKind::H8F3X1 => (hamming((w[b / 8] >> (b & 7)) & ONES, second), 0),
        BcqKind::R16F1U | BcqKind::R16F2X1 => {
            let raw = w[k / 4] >> (2 * (k & 3));
            let (a, low) = (raw & ONES, (raw >> 1) & 0x0001_0101);
            let u = if second { low | (parity4(a ^ low) << 24) } else { a };
            let v = if b & 1 == 1 { hamming((w[2] >> k) & ONES, second) } else { 0 };
            (((raw >> 25) & 1) * ONES, u ^ v)
        }
        BcqKind::Bw16F1X1 => {
            let raw = w[k / 2] >> (4 * (k & 1));
            let (r0a, r0b, r1a, r1b) = (raw & ONES, (raw >> 1) & ONES, (raw >> 2) & ONES, (raw >> 3) & ONES);
            let (low, info) = (r1b & 0x00FF_FFFF, hamming((w[4] >> k) & ONES, second));
            match (b & 1 == 1, second) {
                (true, true) => (info ^ ((r1b >> 24) * ONES), low | (parity4(r0a ^ r0b ^ r1a ^ low) << 24)),
                (true, false) => (info ^ ((r1b >> 24) * ONES), r1a),
                (false, true) => (info, r0b),
                (false, false) => (info, r0a),
            }
        }
    };
    let (cw, f) = layout(kind);
    let (fw, o) = (&w[cw..], t / 4);
    let free = match f {
        1 => (fw[o / 8] >> (o & 7)) & ONES,
        2 => (fw[o / 4] >> (2 * (o & 3))) & 0x0303_0303,
        _ => ((fw[o / 4] >> (2 * (o & 3))) & 0x0303_0303) | (((fw[8 + o / 8] >> (o & 7)) & ONES) << 2),
    };
    let (kk, w0, w1, wf) = match kind {
        BcqKind::R16F1U => (2, 36, 72, 144),
        BcqKind::Bw16F1X1 => (20, 35, 65, 115),
        BcqKind::R16F2X1 => (26, 24, 60, 40),
        BcqKind::H8F3X1 => (4, 65, 0, 26),
    };
    (kk * ONES + c0 * w0 + c1 * w1 + free * wf) ^ 0x8080_8080
}

struct Lcg(u32);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        self.0
    }
}

/// The scalar decoder gives the bytes of the ladder's reference (`ref2.h` with the tables of `gen_ladder.py`) for the
/// same random segments, and the four-lane decoder gives the scalar decoder's: 0 differences, every level, never -128.
#[test]
fn bcq_cpu_decoders_match_the_ladder_reference() {
    let golden = [0x5aaa_068b_fad0_6905u64, 0x3698_88bf_a65a_edcd, 0x2c6f_f872_9d2a_4ac5, 0x6268_60f5_d8bd_5d43];
    for (kind, golden) in BcqKind::ALL.into_iter().zip(golden) {
        let (nw, mut rng, mut hash) = (kind as usize, Lcg(42), 0xcbf2_9ce4_8422_2325u64);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..256 {
            let w: Vec<_> = (0..nw).map(|_| rng.next()).collect();
            for t in (0..128).step_by(4) {
                let lanes = swar(kind, &w, t).to_le_bytes();
                for (j, &lane) in lanes.iter().enumerate() {
                    let v = weight(kind, &w, t + j);
                    assert_eq!(lane as i8, v, "{kind:?} weight {}", t + j);
                    assert_ne!(v, -128, "{kind:?}");
                    seen.insert(v);
                    hash = (hash ^ u64::from(v as u8)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        assert_eq!(hash, golden, "{kind:?}: not the ladder reference's bytes");
        assert_eq!(seen.len(), levels(kind).len(), "{kind:?}: levels reached");
        assert_eq!(BcqKind::from_name(kind.name()), Some(kind));
    }
}

/// A shard of `w`'s base (with signs and scales that disagree with the overlay) and its overlay `bcq_L0.safetensors`
/// holding `w.weight_bcq_<tag>` in `overlay` or, when `None`, beside the base.
fn write_overlay(
    dir: &std::path::Path,
    overlay: Option<&std::path::Path>,
    tag: &str,
    nw: usize,
    k: usize,
    packed: &[u32],
    scales: &[f32],
) {
    use serde_json::json;
    use std::io::Write;
    let n = scales.len();
    let meta = json!({
        "w.weight_tscale": {"dtype":"F32", "shape":[n], "data_offsets":[0,n*4]},
        "w.weight_tsigns": {"dtype":"I8", "shape":[k], "data_offsets":[n*4,n*4+k]},
    });
    let write = |path: std::path::PathBuf, header: &serde_json::Value, data: &[u8]| {
        let mut file = std::fs::File::create(path).unwrap();
        let text = header.to_string();
        file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
        file.write_all(text.as_bytes()).unwrap();
        file.write_all(data).unwrap();
    };
    write(dir.join("model-1.safetensors"), &meta, &vec![0; n * 4 + k]);
    let mut data: Vec<u8> = scales.iter().flat_map(|x| x.to_le_bytes()).collect();
    data.resize(n * 4 + k, 1);
    data.extend(packed.iter().flat_map(|x| x.to_le_bytes()));
    let mut header = meta;
    header["__metadata__"] = json!({"format": "muse-bcq-overlay-v3c"});
    header[format!("w.weight_bcq_{tag}")] = json!({
        "dtype":"U32", "shape":[n/32,k/128,32,nw], "data_offsets":[n*4+k,data.len()]
    });
    write(overlay.unwrap_or(dir).join("bcq_L0.safetensors"), &header, &data);
}

/// An overlay of the first generation (`h8u`, `r16u`: another bit layout) or of an unknown format is refused at open.
#[test]
fn bcq_overlays_of_unknown_formats_are_refused() -> Result<()> {
    for (tag, nw) in [("h8u", 10), ("r16u", 11), ("r16_2_w2", 11)] {
        let dir = tempfile::tempdir()?;
        write_overlay(dir.path(), None, tag, nw, 512, &vec![0; 32 * 4 * nw], &[1.0; 32]);
        let err = Weights::open_with_overlay(dir.path(), None).err().expect("an unknown BCQ format must not open");
        assert!(err.0.contains("unknown BCQ format"), "{tag}: {}", err.0);
    }
    Ok(())
}

// The base metadata deliberately disagrees with the overlay. Test both directory arrangements.
fn overlay_linear(
    gpu: &Gpu,
    kind: BcqKind,
    external: bool,
    k: usize,
    packed: &[u32],
    scales: &[f32],
) -> Result<Linear> {
    let dir = tempfile::tempdir()?;
    let other = tempfile::tempdir()?;
    let overlay = external.then_some(other.path());
    let n = scales.len();
    write_overlay(dir.path(), overlay, kind.name(), kind as usize, k, packed, scales);
    let weights = Weights::open_with_overlay(dir.path(), overlay)?;
    let linear = weights.linear(gpu, "w", n, k)?;
    let bytes = n * 4 + k + packed.len() * 4;
    assert_eq!(linear.bytes(), bytes);
    assert_eq!(weights.total_bytes(), bytes);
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
    let mut rng = Lcg(42);
    let n = 64;
    for (index, kind) in BcqKind::ALL.into_iter().enumerate() {
        let nw = kind as usize;
        let decode = std::collections::HashMap::from([(nw, gpu.pipeline(&lib, &format!("muse_ane_decode_{nw}"))?)]);
        // one piece; a piece and a short one (the rotation's start depends on the piece's length)
        for k in [PIECE, PIECE + 512] {
            let segs = k / 128;
            let packed: Vec<_> = (0..n * segs * nw).map(|_| rng.next()).collect();
            let cpu: Vec<_> = (0..n * k)
                .map(|i| {
                    let (r, g) = (i / k, i % k / 128);
                    let off = ((r / 32 * segs + g) * 32 + r % 32) * nw;
                    weight(kind, &packed[off..off + nw], i % 128)
                })
                .collect();
            let scales: Vec<_> = (1..=n).map(|r| r as f32 / 731.).collect();
            let linear = overlay_linear(&gpu, kind, index % 2 == 1, k, &packed, &scales)?;
            let dst = gpu.buffer(n * k)?;
            let dims = gpu.buffer_from(&[0u32, 0, segs as u32, segs as u32, n as u32])?;
            gpu.run(|enc| linear.decode_int8(enc, &decode, (&dst).into(), (&dims).into(), n, segs))?;
            let decoded = dst.to_vec::<i8>();
            assert!(!decoded.contains(&-128), "{kind:?} k={k}: -128 in the INT8 rows");
            for (i, &code) in cpu.iter().enumerate() {
                assert_eq!(decoded[i], code, "{kind:?} k={k} weight {i}");
            }
            for m in [1, 16, 32, 33] {
                let mut params = Params::new(&gpu)?;
                params.enable_rotation(&gpu, m, k)?;
                let (codes, steps) = params.rotation()?;
                let x: Vec<_> = (0..m * k).map(|_| ((rng.next() % 255) as i32 - 127) as i8).collect();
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
