//! The decode of N3F2 4.0 tower matrices (`vision_muse_decode` with key 48) against the CPU: the codes of `muse::tcq`, times the
//! row's scale, the unnormalized blockwise Hadamard in the kernel's order (float32), the signs, fp16: the same bits.
use super::*;
use crate::muse::tcq;
use crate::muse::weights::TcqKind;

#[test]
fn n3f2_tower_rows_decode_as_the_cpu_reference() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    let (rows, cols, nw) = (64usize, 1536usize, 16usize);
    let segs = cols / 128;
    let mut seed = 0x1234_5678u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for blk in [512usize, 256] {
        let words: Vec<u32> = (0..rows * segs * nw).map(|_| next()).collect();
        let scale: Vec<f32> = (0..rows).map(|r| (1 + r % 7) as f32 / (311.0 + r as f32)).collect();
        let signs: Vec<i8> = (0..cols).map(|_| if next() & 1 == 1 { 1 } else { -1 }).collect();
        let pipe = build(&gpu, &[VISION_MUSE_DECODE.instance(&[48, blk as i64])])?.remove(0);
        let (w, s, g) = (gpu.buffer_from(&words)?, gpu.buffer_from(&scale)?, gpu.buffer_from(&signs)?);
        let prm = gpu.buffer_from(&[segs as i32])?;
        let out = gpu.buffer(rows * cols * 2)?;
        gpu.run(|enc| {
            enc.dispatch(&pipe, &[a(&w), a(&s), a(&g), a(&prm), a(&out)], [128 * cols / blk, rows, 1], [128, 1, 1])
                .map_err(|e| crate::device::gpu::Error(e.0))
        })?;
        let got = out.to_vec::<u16>();
        let mut diffs = 0;
        for r in 0..rows {
            for b in 0..cols / blk {
                let mut v: Vec<f32> = (0..blk)
                    .map(|i| {
                        let (seg, t) = ((b * blk + i) / 128, (b * blk + i) % 128);
                        let at = (r * segs + seg) * nw;
                        f32::from(tcq::weight(TcqKind::N3f2At400, &words[at..at + nw], t)) * scale[r]
                    })
                    .collect();
                let mut len = 1;
                while len < blk {
                    for k in 0..blk / 2 {
                        let i = (k / len) * 2 * len + k % len;
                        let (x, y) = (v[i], v[i + len]);
                        v[i] = x + y;
                        v[i + len] = x - y;
                    }
                    len *= 2;
                }
                for (i, x) in v.iter().enumerate() {
                    let c = b * blk + i;
                    diffs += usize::from(got[r * cols + c] != f16_bits(x * f32::from(signs[c])));
                }
            }
        }
        assert_eq!(diffs, 0, "blocks of {blk}: {diffs} of {} weights differ", rows * cols);
    }
    Ok(())
}

/// The N3F2 4.0 matrices of a real converted file (`MICRINF_MUSE_VISION_TCQ_DIR`: a folder with a `vision-codes.safetensors`
/// of format v2) through the tower's own decode pipelines, against the CPU, a few rows of each kind of matrix.
#[test]
fn n3f2_matrices_of_a_tower_file_decode_as_the_cpu_reference() -> Result<()> {
    let Some(dir) = std::env::var_os("MICRINF_MUSE_VISION_TCQ_DIR").map(std::path::PathBuf::from) else {
        eprintln!("skipped: MICRINF_MUSE_VISION_TCQ_DIR not set");
        return Ok(());
    };
    let gpu = Gpu::new()?;
    let tower = Tower::open(&gpu, &dir, Precision::Codes)?;
    let mats: Vec<(&str, &Mat, usize)> = vec![
        ("b0.qkv", &tower.w.blocks[0].qkv.w, WIDTH),
        ("b0.proj", &tower.w.blocks[0].proj.w, WIDTH),
        ("b0.fc1", &tower.w.blocks[0].fc1.w, WIDTH),
        ("b0.fc2", &tower.w.blocks[0].fc2.w, MLP),
        ("b49.proj", &tower.w.blocks[DEPTH - 1].proj.w, WIDTH),
    ];
    for (name, m, cols) in mats {
        let Mat::Code(c) = m else { panic!("{name}: not codes") };
        assert_eq!(c.key, 48, "{name}: not read as N3F2 4.0");
        let which = DECODES.iter().position(|&d| d == (c.key, c.blk)).unwrap();
        let segs = cols / 128;
        let seg = SEGS.iter().position(|&s| s == segs).unwrap();
        let rows = 32;
        let out = gpu.buffer(rows * cols * 2)?;
        let prm = Arg { buf: &tower.segs, offset: seg * 256 };
        gpu.run(|enc| {
            enc.dispatch(
                &tower.p.decode[which],
                &[a(&c.words), a(&c.scale), a(&c.signs), prm, a(&out)],
                [128 * cols / c.blk, rows, 1],
                [128, 1, 1],
            )
            .map_err(|e| crate::device::gpu::Error(e.0))
        })?;
        let got = out.to_vec::<u16>();
        let (words, scale, signs) = (c.words.to_vec::<u32>(), c.scale.to_vec::<f32>(), c.signs.to_vec::<i8>());
        let mut diffs = 0;
        for r in 0..rows {
            for b in 0..cols / c.blk {
                let mut v: Vec<f32> = (0..c.blk)
                    .map(|i| {
                        let (g, t) = ((b * c.blk + i) / 128, (b * c.blk + i) % 128);
                        let at = (r * segs + g) * 16;
                        f32::from(tcq::weight(TcqKind::N3f2At400, &words[at..at + 16], t)) * scale[r]
                    })
                    .collect();
                let mut len = 1;
                while len < c.blk {
                    for k in 0..c.blk / 2 {
                        let i = (k / len) * 2 * len + k % len;
                        let (x, y) = (v[i], v[i + len]);
                        v[i] = x + y;
                        v[i + len] = x - y;
                    }
                    len *= 2;
                }
                for (i, x) in v.iter().enumerate() {
                    let col = b * c.blk + i;
                    diffs += usize::from(got[r * cols + col] != f16_bits(x * f32::from(signs[col])));
                }
            }
        }
        eprintln!("{name}: blocks of {}, {diffs} of {} weights differ", c.blk, rows * cols);
        assert_eq!(diffs, 0, "{name}");
    }
    Ok(())
}

/// Every coded matrix of two tower files (`MICRINF_MUSE_VISION_TCQ_DIR`, `MICRINF_MUSE_VISION_OLD_DIR`),
/// decoded by the tower, compared matrix by matrix (cosine and norm ratio).
#[test]
fn tower_files_decode_to_close_matrices() -> Result<()> {
    let get = |k: &str| std::env::var_os(k).map(std::path::PathBuf::from);
    let (Some(new), Some(old)) = (get("MICRINF_MUSE_VISION_TCQ_DIR"), get("MICRINF_MUSE_VISION_OLD_DIR")) else {
        eprintln!("skipped: MICRINF_MUSE_VISION_TCQ_DIR / _OLD_DIR not set");
        return Ok(());
    };
    let gpu = Gpu::new()?;
    let (tn, to) = (Tower::open(&gpu, &new, Precision::Codes)?, Tower::open(&gpu, &old, Precision::Codes)?);
    let decode = |t: &Tower, m: &Mat, rows: usize, cols: usize| -> Result<Vec<f32>> {
        let Mat::Code(c) = m else { panic!("not codes") };
        let which = DECODES.iter().position(|&d| d == (c.key, c.blk)).unwrap();
        let seg = SEGS.iter().position(|&s| s == cols / 128).unwrap();
        let out = gpu.buffer(rows * cols * 2)?;
        let prm = Arg { buf: &t.segs, offset: seg * 256 };
        gpu.run(|enc| {
            enc.dispatch(
                &t.p.decode[which],
                &[a(&c.words), a(&c.scale), a(&c.signs), prm, a(&out)],
                [128 * cols / c.blk, rows, 1],
                [128, 1, 1],
            )
            .map_err(|e| crate::device::gpu::Error(e.0))
        })?;
        Ok(out.to_vec::<u16>().iter().map(|&h| crate::weights::npy::f16_to_f32(h)).collect())
    };
    let mut worst = (1.0f64, String::new());
    for i in 0..DEPTH {
        let (bn, bo) = (&tn.w.blocks[i], &to.w.blocks[i]);
        for (name, mn, mo, rows, cols) in [
            ("qkv", &bn.qkv.w, &bo.qkv.w, QKV_OUT, WIDTH),
            ("proj", &bn.proj.w, &bo.proj.w, WIDTH, WIDTH),
            ("fc1", &bn.fc1.w, &bo.fc1.w, MLP, WIDTH),
            ("fc2", &bn.fc2.w, &bo.fc2.w, WIDTH, MLP),
        ] {
            let (x, y) = (decode(&tn, mn, rows, cols)?, decode(&to, mo, rows, cols)?);
            let (mut d, mut nx, mut ny) = (0f64, 0f64, 0f64);
            for (p, q) in x.iter().zip(&y) {
                d += f64::from(*p) * f64::from(*q);
                nx += f64::from(*p) * f64::from(*p);
                ny += f64::from(*q) * f64::from(*q);
            }
            let cos = d / (nx.sqrt() * ny.sqrt());
            if cos < 0.99 || !(0.97..1.03).contains(&(nx / ny).sqrt()) {
                eprintln!("b{i}.{name}: cos {cos:.4} norm new/old {:.4}", (nx / ny).sqrt());
            }
            if cos < worst.0 {
                worst = (cos, format!("b{i}.{name}"));
            }
        }
    }
    eprintln!("worst matrix: {} cos {:.4}", worst.1, worst.0);
    Ok(())
}
