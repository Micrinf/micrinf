//! The CPU reference decode of the trellis part codecs and records (src/codec.rs, store::TrellisMat::decode) and the
//! INT8 embedding rows against the remote team's fmt2 test vectors (fmt2_ref.py, bit-exact numpy). No GPU.
//!
//! * always: tests/data/fmt2_vectors_small.npz, the vectors' small arrays copied unchanged (in C order) from
//!   fmt2_testvectors.npz: `seg_*` (random segments of all eight tail-biting rates with their states, mul1 and 3INST
//!   values), `inst_*` (3INST edge states: inexact sums, round-half-even ties, extremes), `embed_*` (INT8 embedding
//!   rows);
//! * with MICRINF_FMT2_VECTORS=<path of fmt2_testvectors.npz> (9.4 MB, not in the repository) also the whole mul1
//!   and 3INST codebooks (`cb_raw`, `cb_3inst`) and the whole records (`rec_<id>`, read as the mul1 id and as the
//!   3INST id + 128 where the vectors list its rows; `rec7` read as format 6 in older vectors): every listed row bit
//!   for bit.
//!
//! The INT8 embedding (dense-remote.safetensors `model.embed_tokens` as U32 + F16 scales / biases): the vectors' 8 rows
//! dequantized bit for bit (f32), and looked up through engine::weights::EmbedTable from a safetensors file holding
//! them (the fp16 rows the engine feeds = the f32 rows rounded to fp16), next to an F16 table.
//!
//! Run:  cargo test -p micrinf-engine-metal --test fmt2_vectors -- --nocapture
use std::path::Path;

use micrinf_engine_metal::{
    codec::{Codebook, Codec, RATE_BITS},
    engine::weights::{dequant_int8_row, EmbedTable},
    npy::{f16_to_f32, f32_to_f16, Npz},
    safetensors::SafeTensors,
    store::Format,
};

fn small() -> Npz {
    Npz::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fmt2_vectors_small.npz")).unwrap()
}

#[test]
fn segments_all_rates() {
    let z = small();
    for (c, &n) in RATE_BITS.iter().enumerate() {
        let (shape, words) = z.get::<u32>(&format!("seg_words_c{c}"), "'<u4'").unwrap();
        assert_eq!(shape, [4, n / 32]);
        let (_, states) = z.get::<u16>(&format!("seg_states_c{c}"), "'<u2'").unwrap();
        let (_, mul1) = z.get::<u16>(&format!("seg_values_c{c}"), "'<f2'").unwrap();
        let (_, inst3) = z.get::<u16>(&format!("seg_3inst_values_c{c}"), "'<f2'").unwrap();
        let codec = Codec::tail(c, Codebook::Mul1);
        // the 3INST value rule at every rate (the formats use it up to 3.5 bits only)
        let codec3 = Codec { cb: Codebook::Inst3, ..codec };
        for (si, seg) in words.chunks(n / 32).enumerate() {
            let st = codec.states(seg);
            for t in 0..128 {
                assert_eq!(st[t], states[si * 128 + t] as u32, "rate {c} segment {si} state {t}");
                assert_eq!(codec.value(st[t]), mul1[si * 128 + t], "rate {c} segment {si} value {t}");
                assert_eq!(codec3.value(st[t]), inst3[si * 128 + t], "rate {c} segment {si} 3INST value {t}");
            }
        }
    }
    let (_, s) = z.get::<u16>("inst_states", "'<u2'").unwrap();
    let (_, want) = z.get::<u16>("inst_values", "'<f2'").unwrap();
    let codec3 = Codec::tail(1, Codebook::Inst3);
    assert_eq!(s.iter().map(|&s| codec3.value(s as u32)).collect::<Vec<_>>(), want, "3INST edge states");
}

/// Rows `rows` of a decoded matrix as the reference computes them: f32(codebook value) * f32 row scale.
fn rows_f32(w: &[u16], scale: &[f32], cols: usize, rows: &[usize]) -> Vec<u32> {
    rows.iter().flat_map(|&r| (0..cols).map(move |c| (f16_to_f32(w[r * cols + c]) * scale[r]).to_bits())).collect()
}

const GU_ROWS: [usize; 7] = [0, 1, 2, 3, 511, 512, 1023];
const DN_ROWS: [usize; 5] = [0, 1, 2, 3, 2047];

/// Decodes `rec` as format `id` and compares the reference rows `<name>_gate_up_rows` / `<name>_down_rows`.
fn check_record(z: &Npz, rec: &[u8], id: i32, name: &str) {
    let f = Format::of(id).unwrap();
    assert_eq!(rec.len(), f.bytes(), "{name}: record size of format {id}");
    let (gu, dn) = f.layout().unwrap();
    let (gw, gs) = gu.decode(rec);
    let (dw, ds) = dn.decode(rec);
    let (_, want) = z.get::<u32>(&format!("{name}_gate_up_rows"), "'<f4'").unwrap();
    assert_eq!(rows_f32(&gw, &gs, 2048, &GU_ROWS), want, "{name} (format {id}) gate_up rows");
    if z.names().any(|n| n == format!("{name}_down_rows")) {
        let (_, want) = z.get::<u32>(&format!("{name}_down_rows"), "'<f4'").unwrap();
        assert_eq!(rows_f32(&dw, &ds, 512, &DN_ROWS), want, "{name} (format {id}) down rows");
    }
}

#[test]
fn full_vectors() {
    let Ok(path) = std::env::var("MICRINF_FMT2_VECTORS") else {
        eprintln!("skipped: MICRINF_FMT2_VECTORS (path of fmt2_testvectors.npz) not set");
        return;
    };
    let z = Npz::open(Path::new(&path)).unwrap();
    for (name, cb) in [("cb_raw", Codebook::Mul1), ("cb_3inst", Codebook::Inst3)] {
        let (_, want) = z.get::<u16>(name, "'<f2'").unwrap();
        let codec = Codec::tail(1, cb);
        assert!((0..1u32 << 16).all(|s| codec.value(s) == want[s as usize]), "{name}");
    }
    let mut ids = Vec::new();
    let names: Vec<String> = z.names().map(String::from).collect();
    for n in names.iter().filter(|n| n.starts_with("rec_") && n.matches('_').count() == 1) {
        let id: i32 = n[4..].parse().unwrap();
        let (_, rec) = z.get::<u8>(n, "'|u1'").unwrap();
        check_record(&z, &rec, id, n);
        ids.push(id);
        // the same bytes as the 3INST id (rows `rec_<id + 128>_*`)
        let f = id + 128;
        if names.iter().any(|m| *m == format!("rec_{f}_gate_up_rows")) {
            check_record(&z, &rec, f, &format!("rec_{f}"));
            ids.push(f);
        }
    }
    if names.iter().any(|n| n == "rec7") {
        let (_, rec7) = z.get::<u8>("rec7", "'|u1'").unwrap();
        check_record(&z, &rec7, 6, "rec7_as6");
        ids.push(6);
    }
    ids.sort();
    eprintln!("records bit-exact: formats {ids:?}");
    assert!(ids.len() >= 6, "expected the six fmt2 test records");
}

/// A safetensors file of `tensors` (name, dtype, shape, bytes).
fn write_safetensors(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
    let (mut hdr, mut data) = (Vec::new(), Vec::new());
    for (n, d, shape, b) in tensors {
        let sh: Vec<String> = shape.iter().map(|v| v.to_string()).collect();
        hdr.push(format!(
            r#""{n}":{{"dtype":"{d}","shape":[{}],"data_offsets":[{},{}]}}"#,
            sh.join(","),
            data.len(),
            data.len() + b.len()
        ));
        data.extend_from_slice(b);
    }
    let hdr = format!("{{{}}}", hdr.join(","));
    let mut f = (hdr.len() as u64).to_le_bytes().to_vec();
    f.extend_from_slice(hdr.as_bytes());
    f.extend_from_slice(&data);
    std::fs::write(path, f).unwrap();
}

#[test]
fn embed_int8_rows() {
    let z = small();
    let (shape, q) = z.get::<u8>("embed_q", "'|u1'").unwrap();
    let (_, s) = z.get::<u16>("embed_s", "'<f2'").unwrap();
    let (_, b) = z.get::<u16>("embed_b", "'<f2'").unwrap();
    let (_, deq) = z.get::<u32>("embed_deq", "'<f4'").unwrap();
    let (v, h) = (shape[0], shape[1]);
    assert_eq!((v, h), (8, 2048));
    for r in 0..v {
        let row = dequant_int8_row(&q[r * h..(r + 1) * h], &s[r * 16..(r + 1) * 16], &b[r * 16..(r + 1) * 16]);
        assert_eq!(row.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), deq[r * h..(r + 1) * h], "row {r}");
    }
    let bytes16 = |v: &[u16]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let dir = std::env::temp_dir().join(format!("micrinf-embed8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let want: Vec<u16> = deq.iter().map(|&x| f32_to_f16(f32::from_bits(x))).collect();
    // the INT8 table, and an F16 table of the same rows
    let int8 = [
        ("model.embed_tokens.weight", "U32", vec![v, h / 4], q.clone()),
        ("model.embed_tokens.scales", "F16", vec![v, h / 128], bytes16(&s)),
        ("model.embed_tokens.biases", "F16", vec![v, h / 128], bytes16(&b)),
    ];
    let f16 = [("model.embed_tokens.weight", "F16", vec![v, h], bytes16(&want))];
    for (name, t) in [("int8", &int8[..]), ("f16", &f16[..])] {
        let path = dir.join(format!("{name}.safetensors"));
        write_safetensors(&path, t);
        let st = SafeTensors::open(&path).unwrap();
        let table = EmbedTable::locate(&st, h).unwrap();
        assert_eq!((table.vocab, table.hidden), (v, h));
        for r in (0..v).rev() {
            let mut out = vec![0u16; h];
            table.read_row(&st.file, r, &mut out).unwrap();
            assert_eq!(out, want[r * h..(r + 1) * h], "{name} row {r}");
        }
        assert!(table.read_row(&st.file, v, &mut vec![0u16; h]).is_err(), "{name}: token out of range");
        assert!(table.read_row(&st.file, 0, &mut vec![0u16; h - 1]).is_err(), "{name}: short output");
        assert!(EmbedTable::locate(&st, 1024).is_err(), "{name}: wrong width");
    }
    // scales of the wrong shape are refused
    let path = dir.join("bad.safetensors");
    write_safetensors(
        &path,
        &[int8[0].clone(), int8[1].clone(), ("model.embed_tokens.biases", "F16", vec![v, 8], bytes16(&b[..v * 8]))],
    );
    assert!(EmbedTable::locate(&SafeTensors::open(&path).unwrap(), h).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
