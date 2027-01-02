//! A Muse v5 pack folder (`MICRINF_BCQ_OVERLAY_DIR` naming one, else the model folder's own, `pack/` or `cuda/`;
//! `L<ll>/<matrix>.<format>.safetensors`) on the real model: every matrix it replaces, as the engine loads it and the GPU decodes it to INT8 rows, against the pack's files:
//! the CPU reference decoders (`muse::tcq`, and the levels of `muse::bcq` for the exceptions' level indices) and, where
//! the encoder recorded it (`q_sha1`), the SHA-1 of the encoder's own codes. Without a model or a pack folder the check
//! prints `skipped: ...` and passes.
use std::path::PathBuf;

use micrinf_engine_metal::device::gpu::Gpu;
use micrinf_engine_metal::muse::kernels::{segment_name, ANE_SRC, TRELLIS_SRC};
use micrinf_engine_metal::muse::weights::{draft_pack_dir, pack_dir, BcqKind, Format, TcqKind, Weights};

use crate::model::{lock, model_dir};

/// SHA-1 of `data` (hex).
fn sha1(data: &[u8]) -> String {
    let mut h: [u32; 5] = [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0];
    let mut msg = data.to_vec();
    let bits = (data.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bits.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = h;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | (!b & d), 0x5A82_7999),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let t = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(wi);
            (e, d, c, b, a) = (d, c, b.rotate_left(30), a, t);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e]) {
            *x = x.wrapping_add(y);
        }
    }
    h.iter().map(|x| format!("{x:08x}")).collect()
}

/// `f(row)` for every row of `rows`, on all cores; the number of rows where it is false.
fn count_rows(rows: usize, f: impl Fn(usize) -> bool + Sync) -> usize {
    let threads = std::thread::available_parallelism().map_or(4, |c| c.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut bad = 0;
                    loop {
                        let r = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if r >= rows {
                            return bad;
                        }
                        bad += usize::from(!f(r));
                    }
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).sum()
    })
}

#[test]
fn pack_matrices_decode_to_the_encoders_codes() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let pack = std::env::var_os("MICRINF_BCQ_OVERLAY_DIR").map(PathBuf::from).or_else(|| pack_dir(&dir));
    let Some(pack) = pack.filter(|p| p.join("L00").is_dir()) else {
        println!("skipped: MICRINF_BCQ_OVERLAY_DIR names no pack folder (L00/ ...) and the model folder has none");
        return;
    };
    let gpu = Gpu::new().unwrap();
    check_pack(&gpu, &Weights::open_with_overlay(&dir, Some(&pack)).unwrap(), &pack);
}

/// The same for the draft model's pack folder (`MICRINF_DRAFT_OVERLAY_DIR`, `D<l>/` and `top/`, else the re-encodes of
/// the model folder's pack) over `dflash2/`.
#[test]
fn draft_pack_matrices_decode_to_the_encoders_codes() {
    let (_lock, Some(dir)) = (lock(), model_dir()) else { return };
    let env = std::env::var_os("MICRINF_DRAFT_OVERLAY_DIR").map(PathBuf::from).filter(|p| p.join("D0").is_dir());
    let Some(pack) = env.or_else(|| draft_pack_dir(&dir.join("dflash2")).unwrap()) else {
        println!(
            "skipped: MICRINF_DRAFT_OVERLAY_DIR names no draft pack folder (D0/ ...) and the model folder has none"
        );
        return;
    };
    let gpu = Gpu::new().unwrap();
    check_pack(&gpu, &Weights::open_with_overlay(&dir.join("dflash2"), Some(&pack)).unwrap(), &pack);
}

/// Every matrix of the pack folder `pack` that `weights` loads, decoded on the GPU, against the pack's files.
fn check_pack(gpu: &Gpu, weights: &Weights, pack: &std::path::Path) {
    let names = weights.pack_matrices();
    assert!(!names.is_empty(), "{}: no matrices", pack.display());
    let lib = gpu.compile(&format!("#define ROWS 2048\n#define ANE_XW 0\n{TRELLIS_SRC}\n{ANE_SRC}")).unwrap();
    let (mut rows_bad, mut minus128, mut sha_ok, mut formats) = (0, 0, 0, std::collections::BTreeMap::new());
    let t0 = std::time::Instant::now();
    for name in &names {
        let meta = weights.pack_metadata(name).unwrap();
        let fmt = meta["fmt"].as_str();
        let (n, k) = match TcqKind::from_name(fmt) {
            Some(_) => {
                let sh = weights.shape(&format!("{name}.pack_words")).unwrap();
                (sh[0], sh[1] * 128)
            }
            None => {
                let sh = weights.shape(&format!("{name}.pack_z")).unwrap();
                (sh[0], sh[1])
            }
        };
        let linear = weights.linear(gpu, name, n, k).unwrap();
        let (words, key) = match &linear.fmt {
            Format::Tcq { words, kind, .. } => (words, *kind as usize),
            Format::Bcq { words, kind, .. } => (words, *kind as usize),
            _ => panic!("{name}: the pack's matrix loaded as another format"),
        };
        let pipe = gpu.pipeline(&lib, &format!("muse_ane_decode_{}", segment_name(key).1)).unwrap();
        let segs = k / 128;
        let dst = gpu.buffer(n * k).unwrap();
        let dims = gpu.buffer_from(&[0u32, 0, segs as u32, segs as u32, n as u32]).unwrap();
        gpu.run(|enc| enc.dispatch(&pipe, &[words.arg(), (&dst).into(), (&dims).into()], [n, segs, 1], [32, 4, 1]))
            .unwrap();
        let got = dst.to_vec::<i8>();
        minus128 += got.iter().filter(|&&v| v == -128).count();
        let bad = match TcqKind::from_name(fmt) {
            Some(kind) => {
                let (bytes, nw) = (weights.bytes(&format!("{name}.pack_words")).unwrap(), kind.words());
                count_rows(n, |r| {
                    let mut w = vec![0u32; nw];
                    (0..segs).all(|g| {
                        let at = (r * segs + g) * nw * 4;
                        for (i, x) in w.iter_mut().enumerate() {
                            let b = &bytes[at + 4 * i..at + 4 * i + 4];
                            *x = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                        (0..128)
                            .all(|i| got[r * k + g * 128 + i] == micrinf_engine_metal::muse::tcq::weight(kind, &w, i))
                    })
                })
            }
            None => {
                let kind = BcqKind::from_name(fmt).unwrap();
                let (z, levels) =
                    (weights.bytes(&format!("{name}.pack_z")).unwrap(), micrinf_engine_metal::muse::bcq::levels(kind));
                count_rows(n, |r| (0..k).all(|c| i32::from(got[r * k + c]) == levels[usize::from(z[r * k + c])]))
            }
        };
        if bad > 0 {
            println!("{name} ({fmt}): {bad} of {n} rows differ from the pack");
        }
        rows_bad += bad;
        if let Some(want) = meta.get("q_sha1") {
            let bytes: Vec<u8> = got.iter().map(|&v| v as u8).collect();
            let sha = sha1(&bytes);
            assert_eq!(&sha, want, "{name} ({fmt}): the decoded codes are not the encoder's");
            sha_ok += 1;
        }
        *formats.entry(fmt.to_string()).or_insert(0) += 1;
    }
    println!(
        "{}: {} matrices {formats:?}; rows that differ from the CPU decoders {rows_bad}, bytes of -128 {minus128}, \
         encoder SHA-1 equal {sha_ok} of {sha_ok} recorded ({:.0} s)",
        pack.display(),
        names.len(),
        t0.elapsed().as_secs_f64()
    );
    assert_eq!((rows_bad, minus128), (0, 0));
}

#[test]
fn sha1_is_sha1() {
    assert_eq!(sha1(b"abc"), "a9993e364706816aba3e25717850c26c9cd0d89d");
    assert_eq!(sha1(&[0u8; 100]), "ed4a77d1b56a118938788fc53037759b6c501e3d");
}
