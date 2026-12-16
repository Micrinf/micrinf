//! The CPU reference decode of the trellis part codecs and records (src/codec.rs, store::TrellisMat::decode) and the
//! INT8 embedding rows against the reference encoder's fmt2 test vectors (fmt2_ref.py, bit-exact numpy). No GPU.
//!
//! * always: tests/data/fmt2_vectors_small.npz, the vectors' small arrays copied unchanged (in C order) from
//!   fmt2_testvectors.npz and its extended draft: `seg_*` (random segments of the ten tail-biting rates 0..9 with their
//!   states; mul1, QTIP and C5 values at the rates 0..7, C8 values at 8 and 9), `inst_*` / `c5_*` (3INST edge states:
//!   inexact sums, round-half-even ties, extremes), the constant tables, `embed_*` (INT8 embedding rows), `t8_*` (a
//!   small C8 tensor, tests/c8_tensors.rs);
//! * with MICRINF_FMT2_VECTORS=<path of fmt2_testvectors.npz or the extended draft> (not in the repository) also the
//!   whole codebooks (`cb_raw`, `cb_3inst`, `cb_c5`, `cb_c8`) and the whole records (`rec_<id>`, read as the mul1 id
//!   and as the 3INST id + 128 with the default rule, all-3INST and all-C5 where the vectors list its rows; the
//!   extended records `rec_ext_<id>` with the extended table; `rec7` read as format 6 in older vectors): every listed
//!   row bit for bit.
//!
//! The rate codes 10 and 11 (1 and 1.25 bits per weight; N = 128 and 160 stream bits per segment): always
//! tests/data/fmt2_rates_10_11/ (raw little-endian arrays of the reference decoder: 8 random segments of each code, their states,
//! the C5 values, the twelve constant sets); with MICRINF_FMT2_RATES_10_11=<folder of the reference's vectors> also whole
//! records of the extended ids that use them (`rec_<id>.bin` with the rows `rec_<id>.rows.gu.f32` / `.dn.f32`, the ids
//! in `list.txt`), bit for bit.
//!
//! The INT8 embedding (dense-remote.safetensors `model.embed_tokens` as U32 + F16 scales / biases): the vectors' 8 rows
//! dequantized bit for bit (f32), and looked up through engine::weights::EmbedTable from a safetensors file holding
//! them (the fp16 rows the engine feeds = the f32 rows rounded to fp16), next to an F16 table.
//!
//! Run:  cargo test -p micrinf-engine-metal --test fmt2_vectors -- --nocapture
use std::path::Path;

use micrinf_engine_metal::{
    codec::{Codebook, Codec, Inst3Consts, Inst3Table, FMT2_CODES, RATE_BITS},
    engine::weights::{dequant_int8_row, EmbedTable},
    npy::{f16_to_f32, f32_to_f16, Npz},
    safetensors::SafeTensors,
    store::Format,
};

fn small() -> Npz {
    Npz::open(&Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fmt2_vectors_small.npz")).unwrap()
}

/// The constant table `name` ([codes][4] u32) of the vectors.
fn table(z: &Npz, name: &str) -> Vec<Inst3Consts> {
    let (shape, t) = z.get::<u32>(name, "'<u4'").unwrap();
    assert_eq!(shape[1], 4);
    t.chunks(4).map(|k| Inst3Consts { mult: k[0], add: k[1], mask: k[2], xor: k[3] }).collect()
}

#[test]
fn segments_all_rates() {
    let z = small();
    let (c5, c8) = (Codebook::Inst3(Inst3Consts::C5), Codebook::Inst3(Inst3Consts::C8));
    for (c, &n) in RATE_BITS.iter().enumerate().take(10) {
        let (shape, words) = z.get::<u32>(&format!("seg_words_c{c}"), "'<u4'").unwrap();
        assert_eq!(shape, [4, n / 32]);
        let (_, states) = z.get::<u16>(&format!("seg_states_c{c}"), "'<u2'").unwrap();
        // values per codebook: mul1, QTIP and C5 at the rates 0..7, C8 at the rates 8 and 9
        let mut cbs: Vec<(&str, Codebook)> = vec![];
        if c < FMT2_CODES {
            cbs.extend([("seg_values", Codebook::Mul1), ("seg_3inst_values", Codebook::QTIP), ("seg_c5_values", c5)]);
        } else {
            cbs.push(("seg_c8_values", c8));
        }
        for (name, cb) in cbs {
            let (_, want) = z.get::<u16>(&format!("{name}_c{c}"), "'<f2'").unwrap();
            let codec = Codec::tail(c, cb);
            for (si, seg) in words.chunks(n / 32).enumerate() {
                let st = codec.states(seg);
                for t in 0..128 {
                    assert_eq!(st[t], states[si * 128 + t] as u32, "rate {c} segment {si} state {t}");
                    assert_eq!(codec.value(st[t]), want[si * 128 + t], "rate {c} segment {si} {name} {t}");
                }
            }
        }
    }
    for (prefix, k) in [("inst", Inst3Consts::QTIP), ("c5", Inst3Consts::C5)] {
        let (_, s) = z.get::<u16>(&format!("{prefix}_states"), "'<u2'").unwrap();
        let (_, m) = z.get::<u32>(&format!("{prefix}_m"), "'<u4'").unwrap();
        let (_, want) = z.get::<u16>(&format!("{prefix}_values"), "'<f2'").unwrap();
        let codec = Codec::tail(1, Codebook::Inst3(k));
        assert_eq!(s.iter().map(|&s| k.m(s as u32)).collect::<Vec<_>>(), m, "{prefix} m");
        assert_eq!(s.iter().map(|&s| codec.value(s as u32)).collect::<Vec<_>>(), want, "{prefix} edge states");
    }
    // the constant tables: C5 at the codes 0..7, C8 at 8 and 9
    assert_eq!(table(&z, "inst3_table_c5"), [Inst3Consts::C5; 8]);
    assert_eq!(table(&z, "inst3_table_ext"), [[Inst3Consts::C5; 8].as_slice(), &[Inst3Consts::C8; 2]].concat());
}

fn raw<T: Copy>(path: &Path, from: impl Fn(&[u8]) -> T, size: usize) -> Vec<T> {
    std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())).chunks_exact(size).map(from).collect()
}
fn raw_u32(path: &Path) -> Vec<u32> {
    raw(path, |b| u32::from_le_bytes(b.try_into().unwrap()), 4)
}
fn raw_u16(path: &Path) -> Vec<u16> {
    raw(path, |b| u16::from_le_bytes(b.try_into().unwrap()), 2)
}

/// The rate codes 10 (N = 128) and 11 (N = 160): the segments' states and C5 values, bit for bit, and the constant
/// table (all twelve codes C5).
#[test]
fn segments_rate_codes_10_11() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/fmt2_rates_10_11");
    let c5 = Codebook::Inst3(Inst3Consts::C5);
    assert_eq!([RATE_BITS[10], RATE_BITS[11]], [128, 160]);
    for c in [10, 11] {
        let n = RATE_BITS[c];
        let words = raw_u32(&dir.join(format!("seg_c{c}.u32")));
        let states = raw_u16(&dir.join(format!("seg_c{c}.u16")));
        let want = raw_u16(&dir.join(format!("seg_c5_c{c}.f16")));
        assert_eq!((words.len(), states.len(), want.len()), (8 * n / 32, 8 * 128, 8 * 128));
        let codec = Codec::tail(c, c5);
        assert_eq!((codec.nb, codec.nw), (n, n / 32));
        for (si, seg) in words.chunks(n / 32).enumerate() {
            let st = codec.states(seg);
            for t in 0..128 {
                assert_eq!(st[t], states[si * 128 + t] as u32, "rate {c} segment {si} state {t}");
                assert_eq!(codec.value(st[t]), want[si * 128 + t], "rate {c} segment {si} value {t}");
            }
        }
    }
    // the steps: N = 128 reads one bit further each state; N = 160 steps 1, 1, 1, 2 (the wrap step at 127 is 1)
    let (a, b) = (Codec::tail(10, c5), Codec::tail(11, c5));
    assert!((0..128).all(|t| a.offset(t) == t));
    assert_eq!((0..8).map(|t| b.offset(t)).collect::<Vec<_>>(), [0, 1, 2, 4, 5, 6, 7, 9]);
    assert_eq!((b.offset(127), b.nb - b.offset(127)), (159, 1));
    // the table: twelve sets, all C5
    let t = raw_u32(&dir.join("inst3_c5_table.u32"));
    assert_eq!(t.len(), 12 * 4);
    assert!(t
        .chunks(4)
        .all(|k| k == [Inst3Consts::C5.mult, Inst3Consts::C5.add, Inst3Consts::C5.mask, Inst3Consts::C5.xor]));
}

/// Whole records of the extended ids with the rate codes 10 / 11 (and mixed with other codes) against the reference
/// decoder's rows (MICRINF_FMT2_RATES_10_11: the reference's vectors folder; not in the repository).
#[test]
fn records_rate_codes_10_11() {
    let Ok(dir) = std::env::var("MICRINF_FMT2_RATES_10_11") else {
        eprintln!("skipped: MICRINF_FMT2_RATES_10_11 (folder of the rate code 10 / 11 vectors) not set");
        return;
    };
    let dir = Path::new(&dir);
    let mut t = Inst3Table::uniform(Inst3Consts::C5);
    t.max_rate_code = Some(11);
    let ids: Vec<i32> =
        std::fs::read_to_string(dir.join("list.txt")).unwrap().split_whitespace().map(|v| v.parse().unwrap()).collect();
    assert!(ids.len() >= 8);
    for id in ids {
        let rec = std::fs::read(dir.join(format!("rec_{id}.bin"))).unwrap();
        let f = Format::of_table(id, &t).unwrap();
        assert_eq!(rec.len(), f.bytes(), "record size of format {id}");
        let (gu, dn) = f.layout().unwrap();
        let (gw, gs) = gu.decode(&rec);
        let (dw, ds) = dn.decode(&rec);
        let bits = |p: String| -> Vec<u32> { raw_u32(&dir.join(p)) };
        assert_eq!(
            rows_f32(&gw, &gs, 2048, &GU_ROWS),
            bits(format!("rec_{id}.rows.gu.f32")),
            "format {id} gate_up rows"
        );
        assert_eq!(rows_f32(&dw, &ds, 512, &DN_ROWS), bits(format!("rec_{id}.rows.dn.f32")), "format {id} down rows");
        eprintln!("format {id}: {} bytes, rows bit-exact", rec.len());
    }
}

/// Rows `rows` of a decoded matrix as the reference computes them: f32(codebook value) * f32 row scale.
fn rows_f32(w: &[u16], scale: &[f32], cols: usize, rows: &[usize]) -> Vec<u32> {
    rows.iter().flat_map(|&r| (0..cols).map(move |c| (f16_to_f32(w[r * cols + c]) * scale[r]).to_bits())).collect()
}

const GU_ROWS: [usize; 7] = [0, 1, 2, 3, 511, 512, 1023];
const DN_ROWS: [usize; 5] = [0, 1, 2, 3, 2047];

/// Decodes `rec` as format `id` of a store with the 3INST table `t` and compares the reference rows
/// `<name>_gate_up_rows` / `<name>_down_rows`.
fn check_record(z: &Npz, rec: &[u8], id: i32, t: &Inst3Table, name: &str) {
    let f = Format::of_table(id, t).unwrap();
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

/// A store table: `max_rate_code` and the constants of the vectors' table `name`.
fn store_table(z: &Npz, name: &str, max: usize) -> Inst3Table {
    let mut t = Inst3Table { max_rate_code: Some(max), ..Inst3Table::DEFAULT };
    for (c, k) in table(z, name).into_iter().enumerate() {
        t.consts[c] = Some(k);
    }
    t
}

#[test]
fn full_vectors() {
    let Ok(path) = std::env::var("MICRINF_FMT2_VECTORS") else {
        eprintln!("skipped: MICRINF_FMT2_VECTORS (path of fmt2_testvectors.npz) not set");
        return;
    };
    let z = Npz::open(Path::new(&path)).unwrap();
    let names: Vec<String> = z.names().map(String::from).collect();
    let has = |n: &str| names.iter().any(|m| m == n);
    for (name, cb) in [
        ("cb_raw", Codebook::Mul1),
        ("cb_3inst", Codebook::QTIP),
        ("cb_c5", Codebook::Inst3(Inst3Consts::C5)),
        ("cb_c8", Codebook::Inst3(Inst3Consts::C8)),
    ] {
        if !has(name) {
            continue;
        }
        let (_, want) = z.get::<u16>(name, "'<f2'").unwrap();
        let codec = Codec::tail(1, cb);
        assert!((0..1u32 << 16).all(|s| codec.value(s) == want[s as usize]), "{name}");
    }
    let mut ids = Vec::new();
    let default = Inst3Table::DEFAULT;
    let all3i = Inst3Table { max_rate_code: Some(7), ..default };
    let c5 = has("inst3_table_c5").then(|| store_table(&z, "inst3_table_c5", 7));
    for n in names.iter().filter(|n| n.starts_with("rec_") && n.matches('_').count() == 1) {
        let id: i32 = n[4..].parse().unwrap();
        let (_, rec) = z.get::<u8>(n, "'|u1'").unwrap();
        check_record(&z, &rec, id, &default, n);
        ids.push(id);
        // the same bytes as the 3INST id (rows `rec_<id + 128>_*`): default rule, all 3INST, all C5
        let f = id + 128;
        let readings = [("", Some(default)), ("_all3i", Some(all3i)), ("_c5", c5)];
        for (suffix, t) in readings {
            let name = format!("rec_{f}{suffix}");
            if let (Some(t), true) = (t, has(&format!("{name}_gate_up_rows"))) {
                check_record(&z, &rec, f, &t, &name);
                ids.push(f);
            }
        }
    }
    // extended ids (rate codes 8 / 9) with the extended table (C5, C8) and max rate code 9
    if has("inst3_table_ext") {
        let t = store_table(&z, "inst3_table_ext", 9);
        for n in names.iter().filter(|n| n.starts_with("rec_ext_") && n.matches('_').count() == 2) {
            let id: i32 = n[8..].parse().unwrap();
            let (_, rec) = z.get::<u8>(n, "'|u1'").unwrap();
            check_record(&z, &rec, id, &t, n);
            ids.push(id);
        }
    }
    if has("rec7") {
        let (_, rec7) = z.get::<u8>("rec7", "'|u1'").unwrap();
        check_record(&z, &rec7, 6, &default, "rec7_as6");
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

/// The C8 tensor vectors (`t8_*`): one 8 x 256 tensor in both layouts read through c8::C8Table from a safetensors file
/// with the `fmt2_c8` table: the decoded weights W = (CB * scale) H diag(signs) (f64 here; the reference's f32 W
/// rounding is matched to 1 ulp), the rotated mat-vec y = scale * CB x' (x' = H (signs * x)) and the embedding row
/// lookup (rows1) of row 5; the table's checks (version, rate, constants, layout, listing).
#[test]
fn c8_tensor_vectors() {
    use micrinf_engine_metal::c8::{self, C8Table, Layout, Tag};
    let z = small();
    let (s4, w4) = z.get::<u32>("t8_words_rows4", "'<u4'").unwrap();
    let (s1, w1) = z.get::<u32>("t8_words_rows1", "'<u4'").unwrap();
    let (_, sc) = z.get::<u32>("t8_scales", "'<f4'").unwrap();
    let (_, sg) = z.get::<u8>("t8_signs", "'|i1'").unwrap();
    let (_, x) = z.get::<u32>("t8_x", "'<f4'").unwrap();
    let (_, wref) = z.get::<u32>("t8_W", "'<f4'").unwrap();
    let (_, yref) = z.get::<u32>("t8_y", "'<f4'").unwrap();
    let (_, r5) = z.get::<u32>("t8_row5", "'<f4'").unwrap();
    let (rows, cols) = (8, 256);
    assert_eq!((&s4[..], &s1[..]), (&[2, 32, 4, 2][..], &[8, 2, 32][..]));
    let f = |v: &[u32]| v.iter().map(|&b| f32::from_bits(b)).collect::<Vec<f32>>();
    let (sc, x, wref, yref, r5) = (f(&sc), f(&x), f(&wref), f(&yref), f(&r5));
    let signs: Vec<i8> = sg.iter().map(|&b| b as i8).collect();
    let u32b = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let f32b = |v: &[f32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    let dir = std::env::temp_dir().join(format!("micrinf-c8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let c8 = "[293839371, 3955853116, 2684329983, 545596238]";
    let write = |name: &str, meta: Option<String>, extra: bool| {
        let path = dir.join(name);
        let mut t: Vec<(&str, &str, Vec<usize>, Vec<u8>)> = vec![
            ("a.c8_words", "U32", s4.clone(), u32b(&w4)),
            ("a.c8_scales", "F32", vec![rows], f32b(&sc)),
            ("a.c8_signs", "I8", vec![cols], sg.clone()),
            ("b.c8_words", "U32", s1.clone(), u32b(&w1)),
            ("b.c8_scales", "F32", vec![rows], f32b(&sc)),
            ("b.c8_signs", "I8", vec![cols], sg.clone()),
        ];
        if extra {
            t.push(("c.c8_words", "U32", s1.clone(), u32b(&w1)));
        }
        write_safetensors_meta(&path, &t, meta.as_deref());
        SafeTensors::open(&path).unwrap()
    };
    let meta = |version: u32, rate: u32, consts: &str, la: &str| {
        let t = format!(
            r#"{{"version": {version}, "consts": {consts}, "segment": 128, "tail_biting": true, "tensors": {{"a.c8": {{"rate_bits": {rate}, "layout": "{la}"}}, "b.c8": {{"rate_bits": 1024, "layout": "rows1"}}}}}}"#
        );
        Some(t)
    };
    let st = write("ok.safetensors", meta(2, 1024, c8, "rows4"), false);
    let table = C8Table::parse(&st).unwrap().unwrap();
    let (ta, tb) = (table.get("a", Tag::C8).unwrap(), table.get("b", Tag::C8).unwrap());
    assert_eq!((ta.layout, tb.layout, ta.rows, ta.cols), (Layout::Rows4, Layout::Rows1, rows, cols));
    // decoded weights: (value * scale) H diag(signs), in f64 against the reference's f32 W
    let mut ys = Vec::new();
    for (t, words) in [(ta, &w4), (tb, &w1)] {
        let mut y = vec![0f64; rows];
        for r in 0..rows {
            let v = t.row_values(words, r);
            let q: Vec<f64> = v.iter().map(|&h| f16_to_f32(h) as f64 * sc[r] as f64).collect();
            for c in 0..cols {
                let wv: f64 =
                    (0..cols).map(|k| if (k & c).count_ones() % 2 == 0 { q[k] } else { -q[k] } * signs[c] as f64).sum();
                assert_eq!(wv as f32, wref[r * cols + c], "{:?} W[{r}][{c}]", t.layout);
            }
            // the engine order: x' = H (signs * x) (here f64 of the f32 x), then scale * sum value * x'
            let mut xr: Vec<f64> = x.iter().zip(&signs).map(|(&v, &s)| v as f64 * s as f64).collect();
            let mut len = 1;
            while len < cols {
                for i in (0..cols).step_by(2 * len) {
                    for j in i..i + len {
                        let (a, b) = (xr[j], xr[j + len]);
                        (xr[j], xr[j + len]) = (a + b, a - b);
                    }
                }
                len *= 2;
            }
            y[r] = sc[r] as f64 * v.iter().zip(&xr).map(|(&h, &x)| f16_to_f32(h) as f64 * x).sum::<f64>();
        }
        ys.push(y);
    }
    assert_eq!(ys[0], ys[1], "both layouts decode the same tensor");
    for r in 0..rows {
        assert!((ys[0][r] - yref[r] as f64).abs() <= 1e-6 * yref[r].abs() as f64, "y[{r}] {} vs {}", ys[0][r], yref[r]);
    }
    // the engine's f32 rotation of the fp16-rounded input (c8::rotate) stays within fp16 rounding of x
    let xr = c8::rotate(&x.iter().map(|&v| f32_to_f16(v)).collect::<Vec<_>>(), &signs);
    let mut x64 = x.iter().zip(&signs).map(|(&v, &s)| v * s as f32).collect::<Vec<f32>>();
    c8::fwht(&mut x64);
    assert!(xr.iter().zip(&x64).all(|(a, b)| (a - b).abs() <= 1e-3 * 16.0), "rotation");
    // embedding row 5 (rows1): signs * H (value * scale), f32 then fp16
    let mut e = vec![0u16; cols];
    let wr5 = &w1[5 * 2 * 32..6 * 2 * 32];
    c8::embed_row(&tb.row_values(wr5, 0), sc[5], &signs, &mut e);
    for c in 0..cols {
        assert_eq!(e[c], f32_to_f16(r5[c]), "row 5 col {c}");
    }
    // refused tables: other version, rate, constants, layout; a tensor not listed; no table
    let c5 = "[936265119, 888060807, 2415894527, 820322888]";
    for (name, m, what) in [
        ("v4", meta(4, 1024, c8, "rows4"), "version 4"),
        ("r896", meta(2, 896, c8, "rows4"), "896 bits"),
        ("c5", meta(2, 1024, c5, "rows4"), "constants"),
        ("lay", meta(2, 1024, c8, "rows2"), "layout"),
    ] {
        let e = C8Table::parse(&write(&format!("{name}.safetensors"), m, false)).unwrap_err().0;
        assert!(e.contains(what), "{name}: {e}");
    }
    let e = C8Table::parse(&write("extra.safetensors", meta(2, 1024, c8, "rows4"), true)).unwrap_err().0;
    assert!(e.contains("c.c8_words is not listed"), "{e}");
    let e = C8Table::parse(&write("none.safetensors", None, false)).unwrap_err().0;
    assert!(e.contains("without the fmt2_c8 table"), "{e}");
    let _ = std::fs::remove_dir_all(&dir);
}

/// [`write_safetensors`] with a `__metadata__` entry `fmt2_c8` = `meta` (a JSON string).
fn write_safetensors_meta(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)], meta: Option<&str>) {
    let (mut hdr, mut data) = (Vec::new(), Vec::new());
    if let Some(m) = meta {
        hdr.push(format!(r#""__metadata__":{{"fmt2_c8":"{}"}}"#, m.replace('"', "\\\"")));
    }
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

/// The version 3 table of the dense file with the 3-bit pairs (c5 at 384 bits: the hyper-connection down projections;
/// s1 at 384: the stage-1 heads): every pair of the table parses to its codec, the others are refused.
#[test]
fn dense_table_384() {
    use micrinf_engine_metal::c8::{C8Table, Tag};
    let dir = std::env::temp_dir().join(format!("micrinf-t384-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("dense.safetensors");
    let c5 = "[936265119,888060807,2415894527,820322888]";
    let c8 = "[293839371,3955853116,2684329983,545596238]";
    let try_parse = |tag: &str, rate: usize, consts: &str| {
        // 8 rows x 256 columns (2 segments), rows4: words [2, NW, 4, 2]
        let nw = rate / 32;
        let meta = format!(
            r#"{{"version":3,"segment":128,"tail_biting":true,"tensors":{{"a.{tag}":{{"rate_bits":{rate},"layout":"rows4","consts":{consts}}}}}}}"#
        );
        write_safetensors_meta(
            &path,
            &[
                (&format!("a.{tag}_words"), "U32", vec![2, nw, 4, 2], vec![0; 2 * nw * 4 * 2 * 4]),
                (&format!("a.{tag}_scales"), "F32", vec![8], vec![0; 32]),
                (&format!("a.{tag}_signs"), "I8", vec![256], vec![1; 256]),
            ],
            Some(&meta),
        );
        C8Table::parse(&SafeTensors::open(&path).unwrap()).map(|t| {
            t.unwrap()
                .get(
                    "a",
                    match tag {
                        "c8" => Tag::C8,
                        "c5" => Tag::C5,
                        _ => Tag::S1,
                    },
                )
                .unwrap()
                .codec
        })
    };
    let c5cb = Codebook::Inst3(Inst3Consts::C5);
    for (tag, rate, code) in
        [("c5", 384, 3), ("c5", 512, 5), ("c5", 640, 6), ("c5", 768, 7), ("s1", 384, 3), ("s1", 512, 5)]
    {
        assert_eq!(try_parse(tag, rate, c5).unwrap(), Codec::tail(code, c5cb), "{tag} {rate}");
    }
    assert_eq!(try_parse("c8", 896, c8).unwrap(), Codec::tail(8, Codebook::Inst3(Inst3Consts::C8)));
    assert_eq!(try_parse("c8", 1024, c8).unwrap(), Codec::tail(9, Codebook::Inst3(Inst3Consts::C8)));
    // outside the table: other rates, other constants
    for (tag, rate, consts) in [("c5", 448, c5), ("c5", 256, c5), ("s1", 640, c5), ("s1", 768, c5), ("c5", 384, c8)] {
        let e = try_parse(tag, rate, consts).unwrap_err().0;
        assert!(e.contains("this engine reads"), "{tag} {rate}: {e}");
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The n-gram C8 records of the extended draft vectors (spec 8.2 Part C; MICRINF_FMT2_VECTORS = the extended draft
/// with `ng_records`): engine decode (engine::ngram RowFmt::C8, f32) vs `ng_rows` (fmt2_ref.ngram_row), rel RMS 1e-6.
#[test]
fn ngram_c8_vectors() {
    use micrinf_engine_metal::engine::ngram::RowFmt;
    let Ok(path) = std::env::var("MICRINF_FMT2_VECTORS") else {
        eprintln!("skipped: MICRINF_FMT2_VECTORS not set");
        return;
    };
    let z = Npz::open(Path::new(&path)).unwrap();
    if !z.names().any(|n| n == "ng_records") {
        eprintln!("skipped: no ng_records in {path}");
        return;
    }
    let (sh, rec) = z.get::<u8>("ng_records", "'|u1'").unwrap();
    let (_, sg) = z.get::<u8>("ng_signs", "'|i1'").unwrap();
    let (_, rows) = z.get::<u32>("ng_rows", "'<f4'").unwrap();
    let (_, offs) = z.get::<u64>("ng_offsets", "'<i8'").unwrap();
    let signs: [i8; 128] = std::array::from_fn(|i| sg[i] as i8);
    let fmt = RowFmt::c8(&signs);
    for (i, r) in rec.chunks(sh[1]).enumerate() {
        let mut out = vec![0f32; 128];
        fmt.decode(r, &mut out);
        let (mut e2, mut n2) = (0f64, 0f64);
        for (j, &o) in out.iter().enumerate() {
            let w = f32::from_bits(rows[i * 128 + j]) as f64;
            e2 += (o as f64 - w).powi(2);
            n2 += w * w;
        }
        // f32 FWHT vs the f64 reference: relative RMS error of the row
        assert!(e2 <= 1e-12 * n2, "record {i}: rel RMS err {}", (e2 / n2).sqrt());
    }
    let want: Vec<u64> =
        [0u64, 1, 30, 31, 61, 62, 1_250_027].iter().map(|&r| 4096 + (r / 31) * 4096 + (r % 31) * 132).collect();
    assert_eq!(offs, want);
}

/// Mixed-rate dense projections and an external embedding, from the v3 reference archive.
#[test]
fn mixed_dense_vectors() {
    use micrinf_engine_metal::c8::C8Table;
    let Ok(path) = std::env::var("MICRINF_FMT2_VECTORS") else { return };
    let z = Npz::open(Path::new(&path)).unwrap();
    if !z.names().any(|n| n == "es_file") {
        return;
    }
    let dir = std::env::temp_dir().join(format!("micrinf-mixed-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("embed-c8b")).unwrap();
    let path = dir.join("dense.safetensors");
    let c8 = "[293839371,3955853116,2684329983,545596238]";
    let c5 = "[936265119,888060807,2415894527,820322888]";
    let bytes = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
    for (prefix, tag, rate, constants) in [("t5", "c5", 768, c5), ("t7", "c8", 896, c8)] {
        let (_, sc) = z.get::<u32>(&format!("{prefix}_scales"), "'<f4'").unwrap();
        let (_, sg) = z.get::<u8>(&format!("{prefix}_signs"), "'|i1'").unwrap();
        let (_, gold) = z.get::<u32>(&format!("{prefix}_W"), "'<f4'").unwrap();
        for layout in ["rows1", "rows4"] {
            let (shape, words) = z.get::<u32>(&format!("{prefix}_words_{layout}"), "'<u4'").unwrap();
            let meta = format!(
                r#"{{"version":3,"segment":128,"tail_biting":true,"tensors":{{"a.{tag}":{{"rate_bits":{rate},"layout":"{layout}","consts":{constants}}}}}}}"#
            );
            write_safetensors_meta(
                &path,
                &[
                    (&format!("a.{tag}_words"), "U32", shape, bytes(&words)),
                    (&format!("a.{tag}_scales"), "F32", vec![8], bytes(&sc)),
                    (&format!("a.{tag}_signs"), "I8", vec![256], sg.clone()),
                ],
                Some(&meta),
            );
            let table = C8Table::parse(&SafeTensors::open(&path).unwrap()).unwrap().unwrap();
            let t = table.projection("a").unwrap();
            let signs = sg.iter().map(|&v| v as i8).collect::<Vec<_>>();
            for (r, &scale) in sc.iter().enumerate() {
                // The reference constructs W in f64 and stores f32. Compare every bit before fp16 rounding.
                let values = t.row_values(&words, r);
                for (j, &sign) in signs.iter().enumerate() {
                    let sum: f64 = values
                        .iter()
                        .enumerate()
                        .map(|(k, &h)| {
                            let value = f16_to_f32(h) as f64 * f32::from_bits(scale) as f64;
                            if (j & k).count_ones() % 2 == 0 {
                                value
                            } else {
                                -value
                            }
                        })
                        .sum();
                    assert_eq!(
                        ((sum * sign as f64) as f32).to_bits(),
                        gold[r * 256 + j],
                        "{prefix} {layout} row {r} col {j}"
                    );
                }
            }
        }
    }
    let (_, data) = z.get::<u8>("es_file", "'|u1'").unwrap();
    let (_, sc) = z.get::<u32>("es_scales", "'<f4'").unwrap();
    let (_, sg) = z.get::<u8>("es_signs", "'|i1'").unwrap();
    let (_, gold) = z.get::<u32>("es_rows", "'<f4'").unwrap();
    let meta = format!(
        r#"{{"version":3,"segment":128,"tail_biting":true,"tensors":{{"model.embed_tokens.c8":{{"rate_bits":1024,"layout":"rows1","consts":{c8},"storage":"ssd","file":"embed-c8b/embed-c8b.bin","data_offset":4096,"row_bytes":256}}}}}}"#
    );
    write_safetensors_meta(
        &path,
        &[
            ("model.embed_tokens.c8_scales", "F32", vec![4], bytes(&sc)),
            ("model.embed_tokens.c8_signs", "I8", vec![256], sg),
        ],
        Some(&meta),
    );
    let file = dir.join("embed-c8b/embed-c8b.bin");
    std::fs::write(&file, &data).unwrap();
    let st = SafeTensors::open(&path).unwrap();
    let table = EmbedTable::locate(&st, 256).unwrap();
    for r in 0..4 {
        let mut out = [0; 256];
        table.read_row(&st.file, r, &mut out).unwrap();
        for (j, &v) in out.iter().enumerate() {
            assert_eq!(v, f32_to_f16(f32::from_bits(gold[r * 256 + j])));
        }
    }
    std::fs::write(&file, &data[..data.len() - 1]).unwrap();
    assert!(EmbedTable::locate(&st, 256).is_err());
    std::fs::remove_dir_all(dir).unwrap();
}
