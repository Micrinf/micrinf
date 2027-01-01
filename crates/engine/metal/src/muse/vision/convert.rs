//! The converter of the released 4-bit edition of the image part (`codes/`: one file per matrix, `bf16_tensors.safetensors`) to the
//! one file the tower reads (`vision-codes.safetensors`): the matrices in the engine's layout of `muse::codes` (rows one after the
//! other, `[row][segment][word]`), and the small tensors fp16 under the engine's names.
//!
//! Differences from the released tensors:
//!  * q, k and v of a block are one matrix (they share a rotation): `b<i>.qkv`, the rows of q, then k, then v;
//!  * the patch embedding [1536, 1176] (two time frames of 588 values) has its frames added up and zeros appended up to 640
//!    columns: an image is shown to the tower as two identical frames, and the matrix kernel wants multiples of 128;
//!  * the last block's proj and fc2 are divided by `LAST_SCALE` (the row scales of the codes and the biases), which the tower
//!    undoes in the residual add: the block's products reach 1e5, past fp16.
//!
//! A matrix `<base>` is the tensors `<base>.words` (u32 `[rows, segments, words]`), `<base>.scale` (f32 `[rows]`, the scale of
//! `muse::codes`) and `<base>.signs` (i8 `[cols]`) and the metadata `<base>.blk`.
use std::{os::unix::fs::FileExt, path::Path};

use micrinf_engine_common::format::safetensors::SafeTensors;

use super::{ADAPTER, DEPTH, LAST_SCALE, MERGE_IN, MLP, OUT_H, PATCH_K, WIDTH};
use crate::{
    device::gpu::{Error, Result},
    muse::codes::{convert, f16_bits, write_safetensors, Layout, Out, Trellis},
};

/// The layout version of the converted file.
pub const FORMAT: &str = "micrinf-muse-vision-codes-v1";
/// The same with matrices of other formats than 3INST (each says its format in the metadata `<base>.format`): older engines
/// refuse it instead of reading N3F2 words as 3INST ones.
pub const FORMAT_TCQ: &str = "micrinf-muse-vision-codes-v2";
pub const FILE: &str = "vision-codes.safetensors";
const BF16_FILE: &str = "bf16_tensors.safetensors";
const PREFIX: &str = "model.vision_tower.";

/// One converted matrix or small tensor, ready to write.
enum Item {
    Matrix(String, Trellis),
    Small(String, Vec<usize>, Vec<u16>),
}

fn bf16_tensor(st: &SafeTensors, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
    let t = st.info(name)?;
    if t.dtype != "BF16" || t.shape != shape {
        return Err(Error(format!("{name}: expected BF16 {shape:?}, found {} {:?}", t.dtype, t.shape)));
    }
    let mut b = vec![0u8; (t.end - t.begin) as usize];
    st.file.read_exact_at(&mut b, t.begin)?;
    Ok(b.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect())
}

fn to_f16(name: &str, v: &[f32], divide: f32) -> Result<Vec<u16>> {
    v.iter()
        .map(|&x| {
            let y = x / divide;
            if y.abs() > 65000.0 {
                return Err(Error(format!("{name}: {x} does not fit fp16")));
            }
            Ok(f16_bits(y as f64))
        })
        .collect()
}

/// Reads the released edition in `dir` and writes `out`. `check(file)` is called before a released file is read.
pub fn convert_folder(dir: &Path, out: &Path, check: &dyn Fn(&Path) -> Result<()>) -> Result<()> {
    let bf = dir.join(BF16_FILE);
    check(&bf)?;
    let st = SafeTensors::open(&bf)?;
    let mut items: Vec<Item> = vec![];
    let small = |items: &mut Vec<Item>, name: &str, src: &str, shape: &[usize], divide: f32| -> Result<()> {
        let v = bf16_tensor(&st, &format!("{PREFIX}{src}"), shape)?;
        items.push(Item::Small(name.to_string(), shape.to_vec(), to_f16(name, &v, divide)?));
        Ok(())
    };
    // the patch product
    let w = bf16_tensor(&st, &format!("{PREFIX}patch_embedder.patch_embedding.weight"), &[WIDTH, 2 * 588])?;
    let mut folded = vec![0u16; WIDTH * PATCH_K];
    for r in 0..WIDTH {
        for c in 0..588 {
            folded[r * PATCH_K + c] = f16_bits((w[r * 1176 + c] + w[r * 1176 + 588 + c]) as f64);
        }
    }
    items.push(Item::Small("patch.w".into(), vec![WIDTH, PATCH_K], folded));
    small(&mut items, "pos", "patch_embedder.position_embedding_table.weight", &[1024, WIDTH], 1.0)?;
    for (n, k) in [("ln_pre", "ln_pre"), ("ln_post", "ln_post")] {
        small(&mut items, &format!("{n}.w"), &format!("{k}.weight"), &[WIDTH], 1.0)?;
        small(&mut items, &format!("{n}.b"), &format!("{k}.bias"), &[WIDTH], 1.0)?;
    }
    let mat = |files: &[std::path::PathBuf], last: bool| -> Result<Trellis> {
        for f in files {
            check(f)?;
        }
        let refs: Vec<&Path> = files.iter().map(|p| p.as_path()).collect();
        let mut t = convert(&refs, Layout::Rows1)?;
        if last {
            t.scale.iter_mut().for_each(|s| *s /= LAST_SCALE as f32);
        }
        Ok(t)
    };
    for i in 0..DEPTH {
        let p = format!("layers.{i}.");
        let last = i == DEPTH - 1;
        for (n, k) in [("ln1", "norm1"), ("ln2", "norm2")] {
            small(&mut items, &format!("b{i}.{n}.w"), &format!("{p}{k}.weight"), &[WIDTH], 1.0)?;
            small(&mut items, &format!("b{i}.{n}.b"), &format!("{p}{k}.bias"), &[WIDTH], 1.0)?;
        }
        let mut qkv = vec![];
        for n in ["q", "k", "v"] {
            qkv.extend(bf16_tensor(&st, &format!("{PREFIX}{p}attn.{n}_proj.bias"), &[WIDTH])?);
        }
        items.push(Item::Small(format!("b{i}.qkv.b"), vec![3 * WIDTH], to_f16("qkv.b", &qkv, 1.0)?));
        let d = if last { LAST_SCALE as f32 } else { 1.0 };
        small(&mut items, &format!("b{i}.proj.b"), &format!("{p}attn.proj.bias"), &[WIDTH], d)?;
        small(&mut items, &format!("b{i}.fc1.b"), &format!("{p}mlp.fc1.bias"), &[MLP], 1.0)?;
        small(&mut items, &format!("b{i}.fc2.b"), &format!("{p}mlp.fc2.bias"), &[WIDTH], d)?;
        let l = dir.join(format!("tower/L{i}"));
        let f = |n: &str| l.join(format!("{n}.safetensors"));
        items.push(Item::Matrix(format!("b{i}.qkv"), mat(&[f("q_proj"), f("k_proj"), f("v_proj")], false)?));
        items.push(Item::Matrix(format!("b{i}.proj"), mat(&[f("proj")], last)?));
        items.push(Item::Matrix(format!("b{i}.fc1"), mat(&[f("fc1")], false)?));
        items.push(Item::Matrix(format!("b{i}.fc2"), mat(&[f("fc2")], last)?));
        eprintln!("block {i} done");
    }
    items.push(Item::Matrix("adapter1".into(), mat(&[dir.join("adapter/fc1.safetensors")], false)?));
    items.push(Item::Matrix("adapter2".into(), mat(&[dir.join("adapter/fc2.safetensors")], false)?));
    items.push(Item::Matrix("out".into(), mat(&[dir.join("projection.safetensors")], false)?));
    let shapes = [("qkv", 3 * WIDTH, WIDTH), ("proj", WIDTH, WIDTH), ("fc1", MLP, WIDTH), ("fc2", WIDTH, MLP)];
    for it in &items {
        if let Item::Matrix(n, t) = it {
            let want = match n.as_str() {
                "adapter1" => (ADAPTER, MERGE_IN),
                "adapter2" => (ADAPTER, ADAPTER),
                "out" => (OUT_H, ADAPTER),
                _ => shapes.iter().find(|s| n.ends_with(s.0)).map(|s| (s.1, s.2)).unwrap_or((0, 0)),
            };
            if (t.rows, t.cols) != want {
                return Err(Error(format!("{n}: {} x {}, expected {want:?}", t.rows, t.cols)));
            }
        }
    }
    // the bytes of every tensor
    let mut bufs: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = vec![];
    let mut meta: Vec<(String, String)> = vec![("format".into(), FORMAT.into())];
    meta.push(("last_block_products_divided_by".into(), LAST_SCALE.to_string()));
    for it in items {
        match it {
            Item::Small(n, shape, v) => bufs.push((n, "F16", shape, v.iter().flat_map(|x| x.to_le_bytes()).collect())),
            Item::Matrix(n, t) => {
                let (segs, nw) = (t.cols / 128, t.nbits / 32);
                meta.push((format!("{n}.blk"), t.blk.to_string()));
                bufs.push((
                    format!("{n}.words"),
                    "U32",
                    vec![t.rows, segs, nw],
                    t.words.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ));
                bufs.push((
                    format!("{n}.scale"),
                    "F32",
                    vec![t.rows],
                    t.scale.iter().flat_map(|x| x.to_le_bytes()).collect(),
                ));
                bufs.push((format!("{n}.signs"), "I8", vec![t.cols], t.signs.iter().map(|&s| s as u8).collect()));
            }
        }
    }
    let outs: Vec<Out> =
        bufs.iter().map(|(n, d, s, b)| Out { name: n.clone(), dtype: d, shape: s.clone(), bytes: b }).collect();
    let meta: Vec<(&str, String)> = meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    write_safetensors(out, &outs, &meta)
}

/// The tower's matrices of a pack folder of the image part (`L<i>/<q_proj|k_proj|v_proj|proj|fc1|fc2>.n3f2_4.safetensors`: words
/// u32 `[rows, segments, 16]`, row scales `rscale`, the metadata `step` and `blk`) put into the converted file `codes`, written to
/// `out`. Every other tensor and metadata entry is copied as it is, and so are the signs of the replaced matrices (the pack was
/// encoded with them). A replaced matrix's scale is `step * rscale / sqrt(blk)` (the code is its integer value), divided by
/// `LAST_SCALE` for the last block's proj and fc2 as in `convert_folder`. Returns the number of matrices replaced.
pub fn replace_from_pack(codes: &Path, pack: &Path, out: &Path) -> Result<usize> {
    use std::collections::BTreeMap;
    let st = SafeTensors::open(codes)?;
    let read = |name: &str| -> Result<Vec<u8>> {
        let t = st.info(name)?;
        let mut b = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut b, t.begin)?;
        Ok(b)
    };
    // the replaced matrices: base -> (words, scale)
    let mut new: BTreeMap<String, (Vec<u8>, Vec<u8>)> = BTreeMap::new();
    for i in 0..DEPTH {
        let parts: [(&str, &[&str]); 4] =
            [("qkv", &["q_proj", "k_proj", "v_proj"]), ("proj", &["proj"]), ("fc1", &["fc1"]), ("fc2", &["fc2"])];
        for (m, files) in parts {
            let paths: Vec<_> = files.iter().map(|f| pack.join(format!("L{i}/{f}.n3f2_4.safetensors"))).collect();
            if !paths.iter().any(|p| p.is_file()) {
                continue;
            }
            let base = format!("b{i}.{m}");
            let blk: f64 = st
                .metadata
                .get(&format!("{base}.blk"))
                .and_then(|b| b.parse().ok())
                .ok_or_else(|| Error(format!("{base}: no block size in {}", codes.display())))?;
            let want = st.info(&format!("{base}.words"))?.shape.clone();
            let (mut words, mut scale) = (vec![], vec![]);
            for path in &paths {
                let p = SafeTensors::open(path)?;
                let meta =
                    |k: &str| p.metadata.get(k).cloned().ok_or_else(|| Error(format!("{}: no {k}", path.display())));
                if meta("fmt")? != "n3f2_4" || meta("blk")?.parse::<f64>().ok() != Some(blk) {
                    return Err(Error(format!("{}: not N3F2 4.0 in blocks of {blk}", path.display())));
                }
                let step: f64 = meta("step")?.parse().map_err(|_| Error(format!("{}: step", path.display())))?;
                let (w, r) = (p.info("words")?, p.info("rscale")?);
                if w.dtype != "U32" || w.shape[1..] != [want[1], 16] || r.shape != [w.shape[0]] {
                    return Err(Error(format!("{}: words {:?} for {base} {want:?}", path.display(), w.shape)));
                }
                let mut b = vec![0u8; (w.end - w.begin) as usize];
                p.file.read_exact_at(&mut b, w.begin)?;
                words.extend(b);
                let mut b = vec![0u8; (r.end - r.begin) as usize];
                p.file.read_exact_at(&mut b, r.begin)?;
                // (only proj and fc2 of the last block are divided, as in `convert_folder`)
                let last = if i == DEPTH - 1 && matches!(m, "proj" | "fc2") { LAST_SCALE as f64 } else { 1.0 };
                for c in b.chunks_exact(4) {
                    let rs = f64::from(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                    scale.extend(((step * rs / blk.sqrt() / last) as f32).to_le_bytes());
                }
            }
            if words.len() != want.iter().product::<usize>() * 4 {
                return Err(Error(format!("{base}: the pack's rows are not the {want:?} of {}", codes.display())));
            }
            new.insert(base, (words, scale));
        }
    }
    let mut bufs: Vec<(String, String, Vec<usize>, Vec<u8>)> = vec![];
    for (name, t) in &st.tensors {
        let bytes = match name.rsplit_once('.') {
            Some((base, "words")) if new.contains_key(base) => new[base].0.clone(),
            Some((base, "scale")) if new.contains_key(base) => new[base].1.clone(),
            _ => read(name)?,
        };
        let shape = match name.rsplit_once('.') {
            Some((base, "words")) if new.contains_key(base) => vec![t.shape[0], t.shape[1], 16],
            _ => t.shape.clone(),
        };
        bufs.push((name.clone(), t.dtype.clone(), shape, bytes));
    }
    let mut meta: BTreeMap<String, String> = st.metadata.clone();
    meta.insert("format".into(), FORMAT_TCQ.into());
    for base in new.keys() {
        meta.insert(format!("{base}.format"), "n3f2_4".into());
    }
    let dtypes: BTreeMap<&str, &'static str> = [("F16", "F16"), ("F32", "F32"), ("I8", "I8"), ("U32", "U32")].into();
    let outs: Vec<Out> = bufs
        .iter()
        .map(|(n, d, sh, b)| Out {
            name: n.clone(),
            dtype: dtypes.get(d.as_str()).copied().unwrap_or("F16"),
            shape: sh.clone(),
            bytes: b,
        })
        .collect();
    let meta: Vec<(&str, String)> = meta.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
    write_safetensors(out, &outs, &meta)?;
    Ok(new.len())
}
