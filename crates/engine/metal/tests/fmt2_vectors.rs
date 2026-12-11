//! The CPU reference decode of the trellis part codecs and records (src/codec.rs, store::TrellisMat::decode)
//! against the remote team's fmt2 test vectors (fmt2_ref.py, bit-exact numpy). No GPU.
//!
//! * always: tests/data/fmt2_vectors_small.npz, the vectors' small arrays copied unchanged (in C order) from
//!   fmt2_testvectors.npz: `seg_*` (random segments of all eight tail-biting rates with their states, mul1 and LUT
//!   values), `lut`, `embed_*` (INT8 embedding rows);
//! * with MICRINF_FMT2_VECTORS=<path of fmt2_testvectors.npz> (8.6 MB, not in the repository) also the whole
//!   codebooks (`cb_raw`, `cb_lut`) and the whole records (`rec_<id>`, read as the mul1 id and as the LUT id + 64, and
//!   `rec7`, also read as format 6): every listed row bit for bit.
//!
//! Run:  cargo test -p micrinf-engine-metal --test fmt2_vectors -- --nocapture
use std::path::Path;

use micrinf_engine_metal::{
    codec::{lut, Codebook, Codec, RATE_BITS},
    npy::{f16_to_f32, Npz},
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
        let (_, lutv) = z.get::<u16>(&format!("seg_lut_values_c{c}"), "'<f2'").unwrap();
        for (si, seg) in words.chunks(n / 32).enumerate() {
            for (cb, want) in [(Codebook::Mul1, &mul1), (Codebook::Lut, &lutv)] {
                let codec = Codec::tail(c, cb);
                let st = codec.states(seg);
                for t in 0..128 {
                    assert_eq!(st[t], states[si * 128 + t] as u32, "rate {c} segment {si} state {t}");
                    assert_eq!(codec.value(st[t]), want[si * 128 + t], "rate {c} {cb:?} segment {si} value {t}");
                }
            }
        }
    }
    let (_, l) = z.get::<u16>("lut", "'<f2'").unwrap();
    assert_eq!(l, (0..1024).map(lut).collect::<Vec<_>>(), "embedded LUT");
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
    for (name, cb) in [("cb_raw", Codebook::Mul1), ("cb_lut", Codebook::Lut)] {
        let (_, want) = z.get::<u16>(name, "'<f2'").unwrap();
        let codec = Codec::tail(5, cb);
        assert!((0..1u32 << 16).all(|s| codec.value(s) == want[s as usize]), "{name}");
    }
    let mut ids = Vec::new();
    for n in z.names().filter(|n| n.starts_with("rec_") && n.matches('_').count() == 1) {
        let id: i32 = n[4..].parse().unwrap();
        let (_, rec) = z.get::<u8>(n, "'|u1'").unwrap();
        for f in [id, id + 64] {
            check_record(&z, &rec, f, &format!("rec_{f}"));
            ids.push(f);
        }
    }
    let (_, rec7) = z.get::<u8>("rec7", "'|u1'").unwrap();
    check_record(&z, &rec7, 7, "rec7");
    check_record(&z, &rec7, 6, "rec7_as6");
    ids.sort();
    eprintln!("records bit-exact: formats {ids:?}, 7, 6 (rec7)");
    assert!(ids.len() >= 12, "expected the six fmt2 test records");
}
