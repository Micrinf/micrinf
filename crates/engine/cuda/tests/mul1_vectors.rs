// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! CPU checks of the mul1 codebook for fmt2 stores against the reference vectors of the format's reference
//! implementation (fmt2-mul1-testvectors.npz), exported raw to a directory: set MICRINF_TEST_MUL1_DIR (skipped
//! otherwise). The mul1 codebook, the trellis tensors (rows4 and rows1, C8 1024 / C5 768 / C8 896 bits), the n-gram
//! rows (132-byte records) and the SSD embedding rows are decoded by the engine's own code and compared with the
//! reference (fp16 rounding of the reference values, tolerance of one fp16 ulp).
use micrinf_engine_cuda::c8::{codebook_of, decode_row, Coded, SsdRows};
use micrinf_engine_cuda::npy::f32_to_f16;
use micrinf_engine_cuda::store::Inst3;

fn dir() -> Option<std::path::PathBuf> {
    let d = std::env::var("MICRINF_TEST_MUL1_DIR").ok().map(Into::into);
    if d.is_none() {
        eprintln!("MICRINF_TEST_MUL1_DIR not set: skipped");
    }
    d
}
fn raw(d: &std::path::Path, name: &str) -> Vec<u8> {
    std::fs::read(d.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
}
fn f32s(b: Vec<u8>) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn u32s(b: Vec<u8>) -> Vec<u32> {
    b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
}
fn u16s(b: Vec<u8>) -> Vec<u16> {
    b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
}
/// |got - want| within one fp16 ulp of want (the engine's FP16 output vs the reference's f32 value)
fn close(got: f32, want: f32) -> bool {
    let g = f32_to_f16(got);
    let w = f32_to_f16(want);
    (g as i32 - w as i32).abs() <= 1 || (got - want).abs() <= 1e-6 * want.abs().max(1e-6)
}

#[test]
fn mul1_codebook_is_reference() {
    let Some(d) = dir() else { return };
    let want = u16s(raw(&d, "m_cb_raw.f16"));
    assert_eq!(want.len(), 65536);
    let cb = codebook_of(Coded { n: 1024, rows4: false, consts: [0; 4], mul1: true });
    for (s, (&g, &w)) in cb.iter().zip(&want).enumerate() {
        assert_eq!(f32_to_f16(g), w, "mul1 state {s}");
    }
}

#[test]
fn mul1_trellis_tensors_match_reference() {
    let Some(d) = dir() else { return };
    let cb = codebook_of(Coded { n: 1024, rows4: false, consts: [0; 4], mul1: true });
    for (tag, n) in [("t8", 1024usize), ("t5", 768), ("t7", 896)] {
        let (rows, cols) = (8usize, 256usize);
        let scales = f32s(raw(&d, &format!("m_{tag}_scales.f32")));
        let signs: Vec<i8> = raw(&d, &format!("m_{tag}_signs.i8")).into_iter().map(|b| b as i8).collect();
        let w_ref = f32s(raw(&d, &format!("m_{tag}_W.f32")));
        let row5_ref = f32s(raw(&d, &format!("m_{tag}_row5.f32")));
        for (layout, rows4) in [("rows4", true), ("rows1", false)] {
            let words = u32s(raw(&d, &format!("m_{tag}_words_{layout}.u32")));
            let c = Coded { n, rows4, consts: [0; 4], mul1: true };
            let mut out = vec![0f32; cols];
            for r in 0..rows {
                decode_row(&words, scales[r], &signs, r, c, &cb, &mut out);
                for j in 0..cols {
                    assert!(
                        close(out[j], w_ref[r * cols + j]),
                        "{tag} {layout} row {r} col {j}: {} vs {}",
                        out[j],
                        w_ref[r * cols + j]
                    );
                }
            }
            // the row lookup (rows1 row 5) is the same decode
            decode_row(&words, scales[5], &signs, 5, c, &cb, &mut out);
            for j in 0..cols {
                assert!(close(out[j], row5_ref[j]), "{tag} {layout} row5 col {j}");
            }
        }
    }
}

#[test]
fn mul1_ngram_rows_match_reference() {
    let Some(d) = dir() else { return };
    let cb = codebook_of(Coded { n: 1024, rows4: false, consts: [0; 4], mul1: true });
    let recs = raw(&d, "m_ng_records.u8");
    let signs: Vec<i8> = raw(&d, "m_ng_signs.i8").into_iter().map(|b| b as i8).collect();
    let want = f32s(raw(&d, "m_ng_rows.f32"));
    let c = Coded { n: 1024, rows4: false, consts: [0; 4], mul1: true };
    for i in 0..recs.len() / 132 {
        let rec = &recs[i * 132..(i + 1) * 132];
        let words = u32s(rec[..128].to_vec());
        let scale = micrinf_engine_cuda::util::f16_to_f32(u16::from_le_bytes([rec[128], rec[129]]));
        let mut out = vec![0f32; 128];
        decode_row(&words, scale, &signs, 0, c, &cb, &mut out);
        for j in 0..128 {
            assert!(close(out[j], want[i * 128 + j]), "ngram row {i} col {j}");
        }
    }
}

#[test]
fn mul1_ssd_embed_rows_match_reference() {
    let Some(d) = dir() else { return };
    let scales = f32s(raw(&d, "m_es_scales.f32"));
    let signs: Vec<i8> = raw(&d, "m_es_signs.i8").into_iter().map(|b| b as i8).collect();
    let want = f32s(raw(&d, "m_es_rows.f32"));
    let path = d.join("m_es_file.u8");
    let c = Coded { n: 1024, rows4: false, consts: [0; 4], mul1: true };
    let rows = SsdRows::from_parts(&path, 4096, 2048, scales, signs, c).unwrap();
    let mut out = vec![0u16; 2048];
    for t in 0..rows.rows() {
        rows.row(t, &mut out).unwrap();
        for j in 0..2048 {
            let w = f32_to_f16(want[t * 2048 + j]);
            assert!((out[j] as i32 - w as i32).abs() <= 1, "embed row {t} col {j}");
        }
    }
}

/// fmt2_c8 version 4: mul1 entries carry no constants; a 3INST entry still needs its constants; the top-level codebook.
#[test]
fn fmt2_c8_v4_table() {
    use micrinf_engine_cuda::c8::Table;
    use micrinf_engine_cuda::safetensors::SafeTensors;
    let dir = std::env::temp_dir().join(format!("mul1-table-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let write = |name: &str, meta: &str| -> std::path::PathBuf {
        let p = dir.join(name);
        let hdr = format!("{{\"__metadata__\": {{\"fmt2_c8\": {}}}}}", serde_json::to_string(meta).unwrap());
        let mut b = hdr.into_bytes();
        while b.len() % 8 != 0 {
            b.push(b' ');
        }
        let mut f = (b.len() as u64).to_le_bytes().to_vec();
        f.extend(b);
        std::fs::write(&p, f).unwrap();
        p
    };
    let ok = write(
        "ok.safetensors",
        r#"{"version":4,"codebook":"mul1","segment":128,"tail_biting":true,"tensors":{
            "a.c8":{"rate_bits":1024,"layout":"rows4"},"b.c8":{"rate_bits":896,"layout":"rows4"},
            "c.c5":{"rate_bits":768,"layout":"rows4"},"lm.s1":{"rate_bits":512,"layout":"rows4"},
            "e.c8":{"rate_bits":1024,"layout":"rows1","codebook":"3inst","consts":[293839371,3955853116,2684329983,545596238]}}}"#,
    );
    let t = Table::of(&SafeTensors::open(&ok).unwrap()).unwrap();
    assert!(t.get("a", "c8").unwrap().mul1 && t.get("b", "c8").unwrap().n == 896);
    assert!(t.get("c", "c5").unwrap().mul1 && t.get("c", "c5").unwrap().n == 768);
    assert!(t.get("lm", "s1").unwrap().mul1);
    assert!(!t.get("e", "c8").unwrap().mul1, "per-entry 3inst override");
    // mul1 entries with constants, or a 3INST entry without them, are refused
    let bad1 = write(
        "bad1.safetensors",
        r#"{"version":4,"codebook":"mul1","segment":128,"tail_biting":true,"tensors":{"a.c8":{"rate_bits":1024,"layout":"rows4","consts":[293839371,3955853116,2684329983,545596238]}}}"#,
    );
    assert!(Table::of(&SafeTensors::open(&bad1).unwrap()).is_err());
    let bad2 = write(
        "bad2.safetensors",
        r#"{"version":4,"segment":128,"tail_biting":true,"tensors":{"a.c8":{"rate_bits":1024,"layout":"rows4","codebook":"mul1","consts":[1,2,3,4]}}}"#,
    );
    assert!(Table::of(&SafeTensors::open(&bad2).unwrap()).is_err());
    let bad3 = write(
        "bad3.safetensors",
        r#"{"version":4,"segment":128,"tail_biting":true,"tensors":{"a.c8":{"rate_bits":768,"layout":"rows4","codebook":"mul1"}}}"#,
    );
    assert!(Table::of(&SafeTensors::open(&bad3).unwrap()).is_err(), "768 bits is not a c8 kind");
    let bad4 =
        write("bad4.safetensors", r#"{"version":4,"codebook":"lut","segment":128,"tail_biting":true,"tensors":{}}"#);
    assert!(Table::of(&SafeTensors::open(&bad4).unwrap()).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

/// max_rate_code -1 (all parts mul1) parses and is the default for no 3INST parts
#[test]
fn inst3_max_rate_code_minus_one() {
    let j: serde_json::Value = serde_json::from_str(r#"{"inst3": {"max_rate_code": -1}}"#).unwrap();
    assert_eq!(Inst3::of_json(&j).unwrap().max_code, -1);
    let j: serde_json::Value = serde_json::from_str(r#"{"inst3": {"max_rate_code": -2}}"#).unwrap();
    assert!(Inst3::of_json(&j).is_err());
}
