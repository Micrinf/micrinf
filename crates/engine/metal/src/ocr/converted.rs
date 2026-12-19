//! The converted recognizer: one standard safetensors file that holds the weights as the engine uses them (the matrix
//! products as rotated INT8 with one F32 scale per row, the rest as FP16), so that nothing is converted at load and no
//! weight cache is written. [`convert`] makes it from the original folder; `Hf` reads it like the weight cache, by key.
//!
//! The tensors whose size is a multiple of the 16 KB page come first and the header is padded to a page, so the large
//! matrices are handed to the GPU straight from the mapped file; the small ones are copied.
use std::{
    collections::BTreeMap,
    fs::File,
    io::{BufWriter, Write},
    os::unix::{fs::FileExt, io::AsRawFd},
    path::Path,
    ptr::NonNull,
};

use micrinf_engine_common::format::safetensors::SafeTensors;

use micrinf_engine_common::model::VIS_H;

use super::hf::{read_cache, set_weight_cache, PAGE_BYTES};
use crate::device::gpu::{Buffer, Error, Gpu, Result};

/// `__metadata__` of a converted file: `micrinf_format` is [`FORMAT`].
const KEY: &str = "micrinf_format";
pub const FORMAT: &str = "paddleocr-vl-int8x8-1";
/// The parts of the weight cache the file holds (the tags of `Hf::open_cached`).
pub const TAGS: [&str; 2] = ["tower-int8-2", "lm-q8x8"];

/// A tensor of the converted file: its name, its type and its shape.
type Tensor = (String, &'static str, Vec<usize>);

/// The tensor that holds the weight cache's buffer `key`. A key is the original name(s), for a converted matrix what
/// part of it this is, and the shapes, of which the last is the buffer's own.
fn tensor_of(key: &str) -> Option<Tensor> {
    let words: Vec<&str> = key.split(' ').collect();
    let dims = |w: &str| w.split('x').map(|d| d.parse().ok()).collect::<Option<Vec<usize>>>();
    let shape = match dims(words.last()?) {
        Some(s) => s,
        // (the biases of q, k and v in one buffer: the only key without a shape)
        None if key.ends_with(".self_attn.qkv_proj.bias") => vec![3 * VIS_H],
        None => return None,
    };
    let names: Vec<&str> = words.iter().copied().filter(|w| w.contains('.')).collect();
    let name = match names[..] {
        [one] => one.to_string(),
        [gate, _up] => gate.replace("gate_proj", "gate_up_proj"),
        _ => return None,
    };
    let base = name.strip_suffix(".weight").unwrap_or(&name);
    let scale = words.contains(&"scale") || words.contains(&"s");
    Some(match (words.iter().any(|w| w.starts_with("q8")), scale) {
        (true, true) => (format!("{base}.weight_scale"), "F32", vec![shape[0]]),
        (true, false) => (format!("{base}.weight_int8"), "I8", shape),
        _ => (name, "F16", shape),
    })
}

fn bytes_of(t: &Tensor) -> usize {
    t.2.iter().product::<usize>() * if t.1 == "I8" { 1 } else { 2 * (1 + usize::from(t.1 == "F32")) }
}

/// Whether the `model.safetensors` in `dir` is a converted one.
pub fn is_converted(dir: &Path) -> bool {
    SafeTensors::open(&dir.join("model.safetensors")).is_ok_and(|st| st.metadata.contains_key(KEY))
}

/// A converted file, mapped.
pub(super) struct Converted {
    base: usize,
}

impl Converted {
    /// `None` when `st` is an original file; an error when it was made for another version or does not have `tag`.
    pub fn open(st: &SafeTensors, tag: &str) -> Result<Option<Converted>> {
        let Some(format) = st.metadata.get(KEY) else { return Ok(None) };
        if format != FORMAT {
            return Err(Error(format!(
                "the OCR model is in the format {format}; this version of Micrinf reads {FORMAT}"
            )));
        }
        if !TAGS.contains(&tag) {
            return Err(Error(
                "this OCR model holds the INT8 weights only; FP16 needs the folder of the original PaddleOCR-VL-1.8"
                    .into(),
            ));
        }
        let size = st.file.metadata()?.len();
        if st.tensors.values().any(|t| t.end > size) {
            return Err(Error("the OCR model file is incomplete; download it again".into()));
        }
        // SAFETY: a private read-only mapping of a file that is not written while it is a model; it is never unmapped
        // (the buffers made from it live as long as the process)
        let p = unsafe {
            libc::mmap(std::ptr::null_mut(), size as usize, libc::PROT_READ, libc::MAP_PRIVATE, st.file.as_raw_fd(), 0)
        };
        if p == libc::MAP_FAILED {
            return Err(Error("the OCR model file cannot be mapped".into()));
        }
        Ok(Some(Converted { base: p as usize }))
    }

    /// The buffer of the weight cache's `key`.
    pub fn buffer(&self, gpu: &Gpu, st: &SafeTensors, key: &str) -> Result<Buffer> {
        let want = tensor_of(key).ok_or_else(|| Error(format!("no tensor name for {key}")))?;
        let t = st.info(&want.0)?;
        let len = (t.end - t.begin) as usize;
        if t.dtype != want.1 || t.shape != want.2 || len != bytes_of(&want) {
            return Err(Error(format!("{}: {} {:?}, expected {} {:?}", want.0, t.dtype, t.shape, want.1, want.2)));
        }
        if (t.begin as usize).is_multiple_of(PAGE_BYTES) && len.is_multiple_of(PAGE_BYTES) {
            // SAFETY: page aligned, inside the mapping (the size was checked when it was made), never unmapped or written
            return unsafe {
                gpu.buffer_no_copy(NonNull::new((self.base + t.begin as usize) as *mut u8).unwrap(), len)
            };
        }
        let b = gpu.buffer(len)?;
        // SAFETY: a fresh buffer: no other view, never submitted to the GPU
        st.file.read_exact_at(&mut unsafe { b.as_mut_slice::<u8>() }[..len], t.begin)?;
        Ok(b)
    }
}

/// Writes the converted file `out` of the original recognizer in `dir`, with `about` added to its metadata. `work` is an
/// empty folder for the weight cache the conversion goes through (as large as the result).
pub fn convert(gpu: &Gpu, dir: &Path, out: &Path, work: &Path, about: &[(&str, &str)]) -> Result<()> {
    if is_converted(dir) {
        return Err(Error(format!("{} is converted already", dir.display())));
    }
    set_weight_cache(Some(work.to_path_buf()));
    drop(super::Recognizer::open_mode(gpu, dir, 1, 128, 64, super::LmWeights::Int8x8, true)?);
    set_weight_cache(None);
    // (tensor, the cache file it is in, its offset there)
    let mut all: Vec<(Tensor, usize, u64)> = Vec::new();
    let mut files = Vec::new();
    for (i, tag) in TAGS.iter().enumerate() {
        let base = work.join(tag);
        files.push(File::open(base.with_extension("bin"))?);
        for (key, (offset, len)) in read_cache(&base).ok_or_else(|| Error(format!("{tag}: not converted")))? {
            let t = tensor_of(&key).ok_or_else(|| Error(format!("no tensor name for {key}")))?;
            if bytes_of(&t).next_multiple_of(PAGE_BYTES) as u64 != len {
                return Err(Error(format!("{key}: {len} bytes, expected {}", bytes_of(&t))));
            }
            all.push((t, i, offset));
        }
    }
    // (whole pages first)
    let part = |t: &Tensor| !bytes_of(t).is_multiple_of(PAGE_BYTES);
    all.sort_by(|a, b| (part(&a.0), &a.0 .0).cmp(&(part(&b.0), &b.0 .0)));
    let header = header(all.iter().map(|a| &a.0), about)?;
    let mut w = BufWriter::new(File::create(out)?);
    w.write_all(&(header.len() as u64).to_le_bytes())?;
    w.write_all(header.as_bytes())?;
    let mut buf = Vec::new();
    for (t, file, offset) in &all {
        buf.resize(bytes_of(t), 0);
        files[*file].read_exact_at(&mut buf, *offset)?;
        w.write_all(&buf)?;
    }
    w.flush()?;
    Ok(())
}

/// The JSON header of a file that holds `tensors` one after the other, padded with spaces so that the data starts at a page.
fn header<'a>(tensors: impl Iterator<Item = &'a Tensor>, about: &[(&str, &str)]) -> Result<String> {
    let mut meta: BTreeMap<&str, &str> = about.iter().copied().collect();
    meta.insert(KEY, FORMAT);
    if meta
        .iter()
        .any(|(k, v)| format!("{k}{v}").contains(['"', '\\']) || format!("{k}{v}").chars().any(char::is_control))
    {
        return Err(Error("metadata: quotes, backslashes and control characters are not supported".into()));
    }
    let meta: Vec<String> = meta.iter().map(|(k, v)| format!("\"{k}\":\"{v}\"")).collect();
    let mut s = format!("{{\"__metadata__\":{{{}}}", meta.join(","));
    let (mut at, mut seen) = (0, std::collections::BTreeSet::new());
    for t in tensors {
        if !seen.insert(&t.0) {
            return Err(Error(format!("{}: twice", t.0)));
        }
        let end = at + bytes_of(t);
        s.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":{:?},\"data_offsets\":[{at},{end}]}}",
            t.0, t.1, t.2
        ));
        at = end;
    }
    s.push('}');
    let pad = (8 + s.len()).next_multiple_of(PAGE_BYTES) - 8 - s.len();
    s.push_str(&" ".repeat(pad));
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_kind_of_key_has_its_tensor() {
        let t = |k: &str| tensor_of(k).unwrap();
        let l = "model.layers.3.mlp";
        assert_eq!(
            t(&format!("{l}.gate_proj.weight {l}.up_proj.weight q8x8 6144x1024")),
            (format!("{l}.gate_up_proj.weight_int8"), "I8", vec![6144, 1024])
        );
        assert_eq!(
            t(&format!("{l}.gate_proj.weight {l}.up_proj.weight q8x8 scale 6144x1024")),
            (format!("{l}.gate_up_proj.weight_scale"), "F32", vec![6144])
        );
        let v = "visual.vision_model.encoder.layers.0";
        assert_eq!(t(&format!("{v}.fc1 q8rot1 q 4304x1152 4352x1152")).2, [4352, 1152]);
        assert_eq!(
            t(&format!("{v}.fc1 q8rot1 s 4304x1152 4352x1152")),
            (format!("{v}.fc1.weight_scale"), "F32", vec![4352])
        );
        assert_eq!(t(&format!("{v}.mlp.fc1.bias 4304 4352")), (format!("{v}.mlp.fc1.bias"), "F16", vec![4352]));
        assert_eq!(t(&format!("{v}.self_attn.qkv_proj.bias")).2, [3456]);
        assert_eq!(t("model.embed_tokens.weight 103424x1024 103424x1024").1, "F16");
        assert!(tensor_of("something else").is_none());
    }

    #[test]
    fn the_header_is_a_page_and_names_the_tensors() {
        let ts = [tensor_of("a.weight q8x8 128x128").unwrap(), tensor_of("a.bias 4 8").unwrap()];
        let h = header(ts.iter(), &[("source", "x/y")]).unwrap();
        assert_eq!((h.len() + 8) % PAGE_BYTES, 0);
        let path = std::env::temp_dir().join(format!("micrinf-converted-{}.safetensors", std::process::id()));
        let mut f = (h.len() as u64).to_le_bytes().to_vec();
        f.extend(h.as_bytes());
        f.extend(vec![0u8; 128 * 128 + 16]);
        std::fs::write(&path, f).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!((st.metadata[KEY].as_str(), st.metadata["source"].as_str()), (FORMAT, "x/y"));
        let (a, b) = (st.info("a.weight_int8").unwrap(), st.info("a.bias").unwrap());
        assert_eq!((a.begin % PAGE_BYTES as u64, a.end - a.begin, b.end - b.begin), (0, 16384, 16));
        // the parts it has are read; FP16 is not in it
        assert!(Converted::open(&st, "lm-q8x8").unwrap().is_some());
        assert!(Converted::open(&st, "lm").err().unwrap().0.contains("original"));
        assert!(header(ts.iter().chain(&ts), &[]).is_err(), "a name twice");
        // a file that ends early is refused before it is mapped
        std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(20_000).unwrap();
        assert!(Converted::open(&SafeTensors::open(&path).unwrap(), "lm-q8x8").err().unwrap().0.contains("incomplete"));
        let _ = std::fs::remove_file(&path);
    }
}
