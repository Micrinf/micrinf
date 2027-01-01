//! The TCQ formats of Muse v5 (T4, N3F, N3F2) against two CPU decoders: the independent per-weight one of `muse::tcq`,
//! anchored to the ladder's verified reference (`ref2.h`) by hashes, and a transliteration of the four-lane decoder of
//! `muse_trellis.metal`. Then the GPU's products and INT8 rows against them, and the loader of a pack folder.
use super::bcq::{gpu_matches_cpu, Lcg};
use super::*;
use crate::muse::kernels::{ANE_SRC, TRELLIS_SRC};
use crate::muse::linear::PIECE;
use crate::muse::tcq::weight;
use crate::muse::weights::{Format, Slice, Weights};

const ONES: u32 = 0x0101_0101;

/// The four codes of weights t..t + 3 that `tcq_codes` of muse_trellis.metal computes: the same bytes. This is the form
/// of SW = false; the kernel's T4 form of SW = true (a subtract and a swap of halves) gives the same bytes.
fn swar(kind: TcqKind, w: &[u32], t: usize) -> u32 {
    let (nwt, f, _) = kind.layout();
    let dsh: u32 = match kind {
        TcqKind::N3f | TcqKind::N3f2At350 => 3,
        TcqKind::N3f2At400 => 2,
        _ => 0,
    };
    let nb = 32 * nwt;
    let p = (t + 4) * nb / 128 - nb / 128;
    let (wi, sh) = (p >> 5, p & 31);
    let next = w[if wi + 1 < nwt { wi + 1 } else { 0 }];
    let s = if sh == 0 { w[wi] } else { (w[wi] >> sh) | (next << (32 - sh)) } & 0x3FFFF;
    let h0 = s.wrapping_mul(2654435761).wrapping_add(0x7F4A_7C15);
    let h1 = s.wrapping_mul(2246822519).wrapping_add(0x1656_67B1).rotate_left(16);
    if f == 0 {
        return ((h0 & 0x7F7F_7F7F) + (h1 & 0x7F7F_7F7F) + ONES) ^ 0x8080_8080;
    }
    let x = (h0 & 0x0F0F_0F0F) + ((h0 >> 4) & 0x0F0F_0F0F) + (h1 & 0x0F0F_0F0F);
    let o = t / 4;
    let r = if f == 1 {
        let (sh, rw) = ((o & 7) as u32, w[nwt + o / 8]);
        (if sh <= dsh { rw << (dsh - sh) } else { rw >> (sh - dsh) }) & (ONES << dsh)
    } else {
        let (at, rw) = (2 * (o & 3) as u32, w[nwt + o / 4]);
        (if dsh >= at { rw << (dsh - at) } else { rw >> (at - dsh) }) & (0x0303_0303 << dsh)
    };
    let c = 128 - 22 - ((1 << f) - 1) * (1 << (dsh - 1));
    (x + r + c * ONES) ^ 0x8080_8080
}

/// The per-weight decoder gives the bytes of the ladder's reference (`ref2.h`, `ref_weight`) for the same random
/// segments, and the four-lane decoder gives the per-weight decoder's: 0 differences, never -128.
#[test]
fn tcq_cpu_decoders_match_the_ladder_reference() {
    // (FNV-1a over ref2.h's bytes of 256 LCG(42) segments per format, and the number of different codes among them)
    let golden = [
        (0x4b41_244f_5575_589du64, 254),
        (0xc50c_5bce_4bf4_a9bd, 255),
        (0x5d1f_8b58_cf25_2f29, 254),
        (0xc8d2_ce9f_865e_7fb5, 255),
        (0xaa6f_13f8_94bc_7332, 254),
        (0x62dd_8996_6f6a_419e, 254),
        (0x4acf_b577_2f75_9caa, 54),
        (0x4861_3fa4_0bcc_6041, 70),
        (0xc12d_6438_8481_d5b1, 58),
    ];
    for (kind, (golden, levels)) in TcqKind::ALL.into_iter().zip(golden) {
        let (mut rng, mut hash) = (Lcg(42), 0xcbf2_9ce4_8422_2325u64);
        let mut seen = std::collections::BTreeSet::new();
        for _ in 0..256 {
            let w: Vec<_> = (0..kind.words()).map(|_| rng.next()).collect();
            for t in (0..128).step_by(4) {
                for (j, &lane) in swar(kind, &w, t).to_le_bytes().iter().enumerate() {
                    let v = weight(kind, &w, t + j);
                    assert_eq!(lane as i8, v, "{kind:?} weight {}", t + j);
                    assert_ne!(v, -128, "{kind:?}");
                    seen.insert(v);
                    hash = (hash ^ u64::from(v as u8)).wrapping_mul(0x100_0000_01b3);
                }
            }
        }
        assert_eq!(hash, golden, "{kind:?}: not the ladder reference's bytes");
        assert_eq!(seen.len(), levels, "{kind:?}: codes reached");
        assert_eq!(TcqKind::from_name(kind.name()), Some(kind));
        assert_eq!(TcqKind::from_key(kind as usize), Some(kind));
    }
}

#[test]
fn tcq_products_and_int8_match_cpu_bit_for_bit() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let gpu = Gpu::new()?;
    let mut pipes = crate::muse::kernels::Pipes::new(&gpu)?;
    pipes.enable_trellis(&gpu, &[])?;
    let lib = gpu.compile(&format!("#define ROWS 2048\n#define ANE_XW 0\n{TRELLIS_SRC}\n{ANE_SRC}"))?;
    let mut rng = Lcg(7);
    let n = 64;
    let slice = |buf: crate::device::gpu::Buffer| Slice { len: buf.len(), buf, off: 0 };
    for kind in TcqKind::ALL {
        let nw = kind.words();
        let pipe = gpu.pipeline(&lib, &format!("muse_ane_decode_{}", kind.label()))?;
        let decode = std::collections::HashMap::from([(kind as usize, pipe)]);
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
            let scales: Vec<_> = (1..=n).map(|r| r as f32 / 517.).collect();
            let fmt = Format::Tcq {
                words: slice(gpu.buffer_from(&packed)?),
                scale: slice(gpu.buffer_from(&scales)?),
                signs: slice(gpu.buffer_from(&vec![1i8; k])?),
                kind,
            };
            let linear = Linear { fmt, n, k };
            gpu_matches_cpu(&gpu, &pipes, &decode, &linear, &cpu, &scales, &mut rng, &format!("{kind:?} k={k}"))?;
        }
    }
    Ok(())
}

/// Writes a safetensors file of `tensors` (name, dtype, shape, bytes) with string metadata `meta`.
fn write_file(path: &std::path::Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)], meta: &[(&str, String)]) {
    use std::io::Write;
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let at = data.len();
        data.extend_from_slice(bytes);
        header.insert(
            name.to_string(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, data.len()]}),
        );
    }
    let meta: serde_json::Map<_, _> = meta.iter().map(|(k, v)| (k.to_string(), serde_json::json!(v))).collect();
    header.insert("__metadata__".into(), serde_json::Value::Object(meta));
    let text = serde_json::Value::Object(header).to_string();
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    file.write_all(&data).unwrap();
}

/// A pack folder (a T4 matrix with row-major words, a BCQ exception with level indices) over a base shard: the loader
/// puts both in the LANE order, keeps the base's signs, makes the kernels' scales, and the GPU decodes what the files
/// hold; a level index that is no codeword is refused.
#[test]
fn pack_folders_load_as_the_files_say() -> Result<()> {
    if std::env::var("MICRINF_GPU_TESTS").as_deref() == Ok("0") {
        eprintln!("skipped: MICRINF_GPU_TESTS=0");
        return Ok(());
    }
    let (n, k) = (64usize, 1024usize);
    let segs = k / 128;
    let (base, pack) = (tempfile::tempdir()?, tempfile::tempdir()?);
    let (q, gate) = ("model.language_model.layers.3.self_attn.q_proj", "model.language_model.layers.3.mlp.gate_proj");
    let signs: Vec<u8> = (0..k).map(|i| if i % 3 == 0 { 0xFF } else { 1 }).collect();
    let mut base_tensors = vec![];
    for m in [q, gate] {
        base_tensors.push((format!("{m}.weight_tsigns"), signs.clone()));
    }
    let base_list: Vec<_> = base_tensors.iter().map(|(n, b)| (n.as_str(), "I8", vec![k], b.clone())).collect();
    write_file(&base.path().join("L03.safetensors"), &base_list, &[]);
    std::fs::create_dir(pack.path().join("L03"))?;
    let mut rng = Lcg(11);
    let kind = TcqKind::T4At225;
    let nw = kind.words();
    let words: Vec<u32> = (0..n * segs * nw).map(|_| rng.next()).collect();
    let rscale: Vec<f32> = (0..n).map(|r| 0.5 + r as f32 / 97.).collect();
    let bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let floats = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let step = 0.020597005262970924f64;
    write_file(
        &pack.path().join("L03/q_proj.t4_2.25.safetensors"),
        &[("words", "U32", vec![n, segs, nw], bytes(&words)), ("rscale", "F32", vec![n], floats(&rscale))],
        &[("fmt", kind.name().into()), ("step", format!("{step}"))],
    );
    // level indices of random codewords of bw16_1_x1 (decoded from random words)
    let bk = BcqKind::Bw16F1X1;
    let z: Vec<u8> = (0..n * segs)
        .flat_map(|_| {
            let w: Vec<u32> = (0..bk as usize).map(|_| rng.next()).collect();
            (0..128).map(move |i| crate::muse::bcq::index(bk, &w, i) as u8)
        })
        .collect();
    // (z above is [row * segs + g][128]: the file's [row][col] is the same bytes)
    let cal_s = 0.017333725960143532f64;
    let x1 = |z: &[u8]| {
        write_file(
            &pack.path().join("L03/gate_proj.bw16_1_x1.safetensors"),
            &[("z", "U8", vec![n, k], z.to_vec()), ("rscale", "F32", vec![n], floats(&rscale))],
            &[
                ("fmt", bk.name().into()),
                ("cal_s", format!("{cal_s}")),
                ("table", "[-108, -73, -43, -8, 7, 42, 72, 107]".into()),
            ],
        )
    };
    x1(&z);
    let weights = Weights::open_with_overlay(base.path(), Some(pack.path()))?;
    let gpu = Gpu::new()?;
    let lib = gpu.compile(&format!("#define ROWS 2048\n#define ANE_XW 0\n{TRELLIS_SRC}\n{ANE_SRC}"))?;
    let decode = std::collections::HashMap::from([
        (kind as usize, gpu.pipeline(&lib, &format!("muse_ane_decode_{}", kind.label()))?),
        (bk as usize, gpu.pipeline(&lib, &format!("muse_ane_decode_{}", bk as usize))?),
    ]);
    let int8 = |linear: &Linear| -> Result<Vec<i8>> {
        let dst = gpu.buffer(n * k)?;
        let dims = gpu.buffer_from(&[0u32, 0, segs as u32, segs as u32, n as u32])?;
        gpu.run(|enc| linear.decode_int8(enc, &decode, (&dst).into(), (&dims).into(), n, segs))?;
        Ok(dst.to_vec::<i8>())
    };
    let unit = 32. / 512f64.sqrt();
    for (name, want_scale) in [(q, step * unit), (gate, cal_s * unit)] {
        let linear = weights.linear(&gpu, name, n, k)?;
        let (_, scale, sg, key) = linear.quantized()?;
        assert_eq!(sg.buf.to_vec::<i8>()[..k], signs.iter().map(|&b| b as i8).collect::<Vec<_>>()[..], "{name}: signs");
        let scale = scale.buf.to_vec::<f32>();
        for r in 0..n {
            assert_eq!(scale[r], (want_scale * f64::from(rscale[r])) as f32, "{name}: scale of row {r}");
        }
        let got = int8(&linear)?;
        for (i, &v) in got.iter().enumerate() {
            let (r, c) = (i / k, i % k);
            let want = if key == kind as usize {
                weight(kind, &words[(r * segs + c / 128) * nw..][..nw], c % 128)
            } else {
                crate::muse::bcq::levels(bk)[usize::from(z[i])] as i8
            };
            assert_eq!(v, want, "{name}: weight {r}, {c}");
        }
    }
    // a level index that breaks the code: refused at load
    let mut bad = z.clone();
    bad[5] ^= 2;
    x1(&bad);
    let weights = Weights::open_with_overlay(base.path(), Some(pack.path()))?;
    let err = weights.linear(&gpu, gate, n, k).err().expect("no codeword must not load");
    assert!(err.0.contains("codeword"), "{}", err.0);
    Ok(())
}
