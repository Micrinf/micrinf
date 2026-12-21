//! The files of the model folder against the reader, without a GPU and without loading the model:
//! * the expert store: `store.json` accepted ([`check_store_json`]), every record of the index of its format's size,
//!   4096-aligned, in order, inside `experts.bin`, and every format a trellis format of the table;
//! * the dense file: the trellis table parses (the tensors by tag and rate), every layer has the shared expert's pair;
//! * with `real_store_sample/` in `MICRINF_TEST_DATA` (`list.txt` with "<layer> <expert> <format>" per line,
//!   `<layer>_<expert>.gu.f32` rows 0, 1, 2, 3, 511, 512, 1023 of gate_up and `.dn.f32` rows 0, 1, 2, 3, 2047 of down,
//!   as the reference decoder gives them): those records decode bit for bit.
//!
use std::os::unix::fs::FileExt;

use micrinf_engine_common::format::safetensors::SafeTensors;
use micrinf_engine_metal::{
    qwen4::weights::store::{check_store_json, codecs_of, read_index, Format},
    qwen4::weights::trellis::C8Table,
    weights::npy::f16_to_f32,
};

/// The model folder; the lock of `common::model` is not needed (the files are only read).
fn model() -> Option<std::path::PathBuf> {
    let d = crate::common::model_dir();
    if d.is_none() {
        eprintln!("skipped: MICRINF_TEST_MODEL not set");
    }
    d
}

#[test]
fn expert_store_layout() {
    let Some(dir) = model() else { return };
    let st = dir.join("d4p-rows4");
    let index = read_index(&st.join("index.npy")).unwrap();
    let table = check_store_json(&std::fs::read(st.join("store.json")).unwrap(), &index).unwrap();
    let len = std::fs::metadata(st.join("experts.bin")).unwrap().len();
    let mut recs: Vec<_> = index.iter().collect();
    recs.sort_by_key(|e| (e.layer, e.expert));
    let mut end = 0u64;
    let mut kinds = std::collections::BTreeMap::new();
    for e in recs {
        let f = Format::of_table(e.format, &table).unwrap_or_else(|| panic!("format {}", e.format));
        assert_eq!(e.size as usize, f.bytes(), "L{} E{} format {}", e.layer, e.expert, e.format);
        assert!(e.offset % 4096 == 0 && e.offset >= end, "L{} E{}: offset", e.layer, e.expert);
        end = e.offset + e.size;
        *kinds.entry(f.codecs().map(|(g, d)| (g.nb, d.nb))).or_insert(0usize) += 1;
    }
    assert!(end <= len, "records beyond the end of experts.bin");
    eprintln!(
        "{} records, {} codec sets, last record ends at {end} of {len} bytes",
        index.len(),
        codecs_of(&index, &table).len()
    );
    eprintln!("(gate_up bits, down bits) -> records: {kinds:?}");
}

#[test]
fn dense_table() {
    let Some(dir) = model() else { return };
    let st = SafeTensors::open(&dir.join("dense-remote.safetensors")).unwrap();
    let t = C8Table::parse(&st).unwrap().unwrap();
    let mut by = std::collections::BTreeMap::new();
    for x in t.tensors.values() {
        *by.entry((x.tag.name(), x.codec.nb)).or_insert(0usize) += 1;
        // the words, scales and signs tensors of the table exist with the table's sizes (C8Table::parse), and a tensor's
        // rows are a multiple of 4 in the rows4 layout
        assert!(x.cols.is_power_of_two() && x.cols >= 128);
    }
    eprintln!("trellis tensors (tag, bits per segment) -> count: {by:?}");
    // the shared expert's gate_proj / up_proj, which the engine fuses into one projection, exist in every layer (their
    // rates differ from model to model)
    let mut rates = std::collections::BTreeSet::new();
    for l in 0..40 {
        let m = format!("model.layers.{l}.mlp.shared_expert");
        let of = |n: &str| t.projection(&format!("{m}.{n}")).unwrap_or_else(|| panic!("layer {l}: no {n}"));
        let (g, u) = (of("gate_proj"), of("up_proj"));
        assert_eq!((g.tag, g.cols), (u.tag, u.cols), "layer {l}");
        rates.insert((g.codec.nb, u.codec.nb));
    }
    eprintln!("shared expert (gate_proj, up_proj) bits per segment: {rates:?}");
}

#[test]
fn sampled_records_against_the_reference() {
    let Some(dir) = model() else { return };
    let Some(sample) = crate::common::data("real_store_sample") else { return };
    let st = dir.join("d4p-rows4");
    let index = read_index(&st.join("index.npy")).unwrap();
    let table = check_store_json(&std::fs::read(st.join("store.json")).unwrap(), &index).unwrap();
    let bin = std::fs::File::open(st.join("experts.bin")).unwrap();
    let sample = sample.as_path();
    let bits = |p: String| -> Vec<u32> {
        std::fs::read(sample.join(p))
            .unwrap()
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    };
    let rows = |w: &[u16], s: &[f32], cols: usize, r: &[usize]| -> Vec<u32> {
        r.iter().flat_map(|&r| (0..cols).map(move |c| (f16_to_f32(w[r * cols + c]) * s[r]).to_bits())).collect()
    };
    let mut n = 0;
    for line in std::fs::read_to_string(sample.join("list.txt")).unwrap().lines() {
        let v: Vec<i32> = line.split_whitespace().map(|x| x.parse().unwrap()).collect();
        let e = index.iter().find(|e| (e.layer, e.expert, e.format) == (v[0], v[1], v[2])).unwrap();
        let mut rec = vec![0u8; e.size as usize];
        bin.read_exact_at(&mut rec, e.offset).unwrap();
        let (gu, dn) = Format::of_table(e.format, &table).unwrap().layout().unwrap();
        let (gw, gs) = gu.decode(&rec);
        let (dw, ds) = dn.decode(&rec);
        let name = format!("{}_{}", v[0], v[1]);
        assert_eq!(
            rows(&gw, &gs, 2048, &[0, 1, 2, 3, 511, 512, 1023]),
            bits(format!("{name}.gu.f32")),
            "L{} E{} format {}",
            v[0],
            v[1],
            v[2]
        );
        assert_eq!(
            rows(&dw, &ds, 512, &[0, 1, 2, 3, 2047]),
            bits(format!("{name}.dn.f32")),
            "L{} E{} format {} down",
            v[0],
            v[1],
            v[2]
        );
        n += 1;
    }
    eprintln!("{n} sampled records bit-exact with the reference decoder");
}
