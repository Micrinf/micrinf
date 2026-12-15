//! Dense weights (`dense-remote.safetensors`) in one GPU arena. The file's tensors start at unaligned offsets
//! (= 14 mod 16), so they cannot be mapped in place: every tensor is read (through a [`Plan`]) into the arena at a
//! 256-byte aligned offset. Projections the MLX reference fuses at load (qkv + z, b + a, k + v, shared gate + up) are
//! placed back to back, which is exactly their row concatenation.
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

use super::blockio::{self, BlockBuf};
use crate::loader::Plan;

use crate::gpu::{Buffer, Error, Gpu, Result};
use crate::safetensors::{SafeTensors, TensorInfo};

pub struct Arena {
    pub buf: Buffer,
    /// tensor name -> (byte offset in the arena, byte length, shape)
    pub map: HashMap<String, (usize, usize, Vec<usize>)>,
}

/// A group of tensors placed contiguously (in order) in the arena.
pub struct Group {
    pub names: Vec<String>,
}

const ALIGN: usize = 256;

impl Arena {
    /// Places `groups` (each contiguous, group starts 256-aligned) in a new arena and adds the reads of their
    /// tensors (from file `file` of `plan`, the open dense file) to `plan`.
    pub fn plan(gpu: &Gpu, st: &SafeTensors, groups: &[Group], plan: &mut Plan, file: usize) -> Result<Arena> {
        let mut map = HashMap::new();
        let mut off = 0usize;
        let mut jobs: Vec<(u64, usize, usize)> = Vec::new(); // (file offset, arena offset, len)
        for g in groups {
            off = off.div_ceil(ALIGN) * ALIGN;
            for n in &g.names {
                let t: &TensorInfo = st.info(n)?;
                let len = (t.end - t.begin) as usize;
                map.insert(n.clone(), (off, len, t.shape.clone()));
                jobs.push((t.begin, off, len));
                off += len;
            }
        }
        let buf = gpu.buffer(off.div_ceil(ALIGN) * ALIGN)?;
        for (fo, ao, len) in jobs {
            // SAFETY: disjoint ranges of a fresh buffer the GPU does not use before the plan ran
            unsafe { plan.add(file, fo, buf.raw_ptr().add(ao), len)? };
        }
        Ok(Arena { buf, map })
    }

    pub fn off(&self, name: &str) -> Result<usize> {
        self.map.get(name).map(|e| e.0).ok_or_else(|| Error(format!("weight {name} not loaded")))
    }
    pub fn shape(&self, name: &str) -> Result<&[usize]> {
        self.map.get(name).map(|e| e.2.as_slice()).ok_or_else(|| Error(format!("weight {name} not loaded")))
    }
}

/// Every tensor of the dense file except the embedding table (read per token) and vocab_map, grouped so that the
/// fused projections are contiguous.
pub fn dense_groups(st: &SafeTensors, layers: usize) -> Vec<Group> {
    let mut used = std::collections::HashSet::new();
    let mut groups = Vec::new();
    let fuse =
        |parts: &[String], suffixes: &[&str], groups: &mut Vec<Group>, used: &mut std::collections::HashSet<String>| {
            for suf in suffixes {
                let names: Vec<String> = parts.iter().map(|p| format!("{p}.{suf}")).collect();
                if names.iter().all(|n| st.tensors.contains_key(n)) {
                    for n in &names {
                        used.insert(n.clone());
                    }
                    groups.push(Group { names });
                }
            }
        };
    for i in 0..layers {
        let p = format!("model.layers.{i}.");
        // INT8 (weight, scales, biases) or trellis (words, scales, signs) pairs
        let q =
            ["weight", "scales", "biases", "c8_words", "c8_scales", "c8_signs", "c5_words", "c5_scales", "c5_signs"];
        fuse(&[format!("{p}linear_attn.in_proj_qkv"), format!("{p}linear_attn.in_proj_z")], &q, &mut groups, &mut used);
        fuse(
            &[format!("{p}linear_attn.in_proj_b"), format!("{p}linear_attn.in_proj_a")],
            &["weight"],
            &mut groups,
            &mut used,
        );
        fuse(&[format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")], &["weight"], &mut groups, &mut used);
        fuse(
            &[format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")],
            &q,
            &mut groups,
            &mut used,
        );
    }
    for name in st.tensors.keys() {
        // (the embedding table stays in the file: rows are read per token, EmbedTable)
        if used.contains(name) || name.starts_with("model.embed_tokens.") || name == "vocab_map" {
            continue;
        }
        groups.push(Group { names: vec![name.clone()] });
    }
    groups
}

/// The embedding table `model.embed_tokens` of dense-remote.safetensors, read per looked-up row from the file:
/// * F16: `.weight` F16 [vocab, hidden];
/// * INT8 (the lm_head INT8 convention, MLX affine 8-bit, group 128): `.weight` U32 [vocab, hidden / 4] (uint8 values,
///   4 per u32 little endian = the row's bytes in order), `.scales` and `.biases` F16 [vocab, hidden / 128]; a row is
///   dequantized as w = scale q + bias per 128 columns (f32, as fmt2_ref.decode_embed_int8), then rounded to fp16.
/// * trellis (`model.embed_tokens.c8_*`, rows1, src/c8.rs): a row's words and scale are read and decoded, e = signs *
///   H (value * scale) in f32 (one FWHT per token), then rounded to fp16.
#[derive(Clone, Debug)]
pub struct EmbedTable {
    ssd: Option<std::sync::Arc<std::fs::File>>,
    pub vocab: usize,
    pub hidden: usize,
    /// file offset of row 0 of the values
    w: u64,
    /// INT8: file offsets of row 0 of the scales and of the biases
    q8: Option<(u64, u64)>,
    /// trellis: the tensor, the row scales (4 bytes per token kept in RAM: they lie far from the words, one more read
    /// per row), the signs
    c8: Option<(crate::c8::TTensor, std::sync::Arc<[f32]>, Vec<i8>)>,
}

impl EmbedTable {
    /// The table of `st` for rows of `hidden` values (dtype and shapes checked).
    pub fn locate(st: &SafeTensors, hidden: usize) -> Result<EmbedTable> {
        let table = crate::c8::C8Table::parse(st)?.unwrap_or_default();
        if let Some(t) = table.get("model.embed_tokens", crate::c8::Tag::C8).cloned() {
            if t.layout != crate::c8::Layout::Rows1 || t.cols != hidden {
                return Err(Error(format!("model.embed_tokens.c8: expected rows1 [vocab, {hidden}]")));
            }
            let (s, g) = (st.info(&t.key("scales"))?, st.info(&t.key("signs"))?);
            let (ssd, w) = if table.ssd_embed {
                use crate::safetensors::{parse_json, Json};
                let f = std::fs::File::open(st.dir.join("embed-c8b/embed-c8b.bin"))?;
                let mut header = [0; 4096];
                f.read_exact_at(&mut header, 0)?;
                let j = parse_json(header.split(|&b| b == 0).next().unwrap(), "SSD embedding")?;
                if !matches!(j.get("format"),Some(Json::Str(v)) if v=="fmt2-embed-c8-v1")
                    || !matches!(j.get("layout"),Some(Json::Str(v)) if v=="rows1")
                    || !matches!(j.get("tail_biting"), Some(Json::Bool(true)))
                    || !j
                        .get("consts")
                        .is_some_and(|v| crate::store::inst3_consts(v).ok() == Some(crate::codec::Inst3Consts::C8))
                    || [
                        ("rows", t.rows),
                        ("cols", hidden),
                        ("data_offset", 4096),
                        ("row_bytes", hidden),
                        ("segment", 128),
                        ("rate_bits", 1024),
                    ]
                    .iter()
                    .any(|(key, value)| !matches!(j.get(key),Some(Json::Num(n)) if *n as usize==*value))
                    || f.metadata()?.len() != 4096 + t.word_bytes() as u64
                {
                    return Err(Error("invalid SSD embedding header or file size".into()));
                }
                (Some(std::sync::Arc::new(f)), 4096)
            } else {
                (None, st.info(&t.key("words"))?.begin)
            };
            let mut signs = vec![0u8; hidden];
            st.file.read_exact_at(&mut signs, g.begin)?;
            let signs = signs.into_iter().map(|b| b as i8).collect();
            if s.dtype != "F32" || s.end - s.begin != t.rows as u64 * 4 {
                return Err(Error(format!("model.embed_tokens.c8: scales must be F32 [{}]", t.rows)));
            }
            let mut scales = vec![0f32; t.rows];
            st.file.read_exact_at(crate::gpu::bytes_of_mut(&mut scales), s.begin)?;
            let s = scales.into();
            return Ok(EmbedTable { ssd, vocab: t.rows, hidden, w, q8: None, c8: Some((t, s, signs)) });
        }
        let t = st.info("model.embed_tokens.weight")?;
        let bad = |m: String| Err(Error(format!("model.embed_tokens: {m}")));
        let vocab = t.shape.first().copied().unwrap_or(0);
        let fits = |t: &TensorInfo, cols: usize, el: u64| {
            t.shape == [vocab, cols] && t.end - t.begin == (vocab * cols) as u64 * el
        };
        match t.dtype.as_str() {
            "F16" if fits(t, hidden, 2) => Ok(EmbedTable { ssd: None, vocab, hidden, w: t.begin, q8: None, c8: None }),
            "U32" if hidden.is_multiple_of(128) && fits(t, hidden / 4, 4) => {
                let (s, b) = (st.info("model.embed_tokens.scales")?, st.info("model.embed_tokens.biases")?);
                if !(s.dtype == "F16" && b.dtype == "F16" && fits(s, hidden / 128, 2) && fits(b, hidden / 128, 2)) {
                    return bad(format!("INT8 scales / biases must be F16 [{vocab}, {}]", hidden / 128));
                }
                Ok(EmbedTable { ssd: None, vocab, hidden, w: t.begin, q8: Some((s.begin, b.begin)), c8: None })
            }
            d => {
                bad(format!("weight {d} {:?}: expected F16 [vocab, {hidden}] or U32 [vocab, {}]", t.shape, hidden / 4))
            }
        }
    }

    /// Row `token` (fp16 bits) into `out[..hidden]`, read from `file` (the safetensors file of [`Self::locate`]).
    pub fn read_row(&self, file: &std::fs::File, token: usize, out: &mut [u16]) -> Result<()> {
        self.read_row_with(file, token, &mut BlockBuf::default(), out)
    }

    fn read_row_with(&self, file: &std::fs::File, token: usize, buf: &mut BlockBuf, out: &mut [u16]) -> Result<()> {
        let h = self.hidden;
        if token >= self.vocab {
            return Err(Error(format!("token {token} out of the embedding table")));
        }
        // (the row's length is checked: an output shorter than `hidden` was written past its end before)
        let n = out.len();
        let out = out.get_mut(..h).ok_or_else(|| Error(format!("embedding row: output of {n} < {h}")))?;
        if let Some((t, scales, signs)) = &self.c8 {
            let row = t.word_bytes() / t.rows;
            let mut w = vec![0u32; row / 4];
            let f = self.ssd.as_deref().unwrap_or(file);
            crate::gpu::bytes_of_mut(&mut w).copy_from_slice(buf.read(f, self.w + (token * row) as u64, row)?);
            crate::c8::embed_row(&t.row_values(&w, 0), scales[token], signs, out);
            return Ok(());
        }
        match self.q8 {
            None => {
                crate::gpu::bytes_of_mut(out).copy_from_slice(buf.read(file, self.w + (token * h * 2) as u64, h * 2)?)
            }
            Some((so, bo)) => {
                let (mut q, mut s, mut b) = (vec![0u8; h], vec![0u16; h / 128], vec![0u16; h / 128]);
                q.copy_from_slice(buf.read(file, self.w + (token * h) as u64, h)?);
                for (v, o) in [(&mut s, so), (&mut b, bo)] {
                    let at = o + (token * h / 128 * 2) as u64;
                    crate::gpu::bytes_of_mut(v).copy_from_slice(buf.read(file, at, h / 128 * 2)?);
                }
                for (j, v) in dequant_int8_row(&q, &s, &b).into_iter().enumerate() {
                    out[j] = crate::npy::f32_to_f16(v);
                }
            }
        }
        Ok(())
    }
}

/// One INT8 row: w = scale q + bias per 128 values (f32: the product is exact, one rounding in the sum, as
/// fmt2_ref.decode_embed_int8); `s`, `b`: fp16 bits, one per 128 values.
pub fn dequant_int8_row(q: &[u8], s: &[u16], b: &[u16]) -> Vec<f32> {
    use crate::npy::f16_to_f32;
    q.iter().enumerate().map(|(j, &v)| v as f32 * f16_to_f32(s[j / 128]) + f16_to_f32(b[j / 128])).collect()
}

/// The embedding table of `st` for rows of `hidden` values, located once per file (another width: located again).
fn with_table<R>(st: &SafeTensors, hidden: usize, f: impl FnOnce(&EmbedTable) -> Result<R>) -> Result<R> {
    match st.embed.get_or_init(|| EmbedTable::locate(st, hidden).map_err(|e| e.0)) {
        Ok(t) if t.hidden == hidden => f(t),
        Ok(_) => f(&EmbedTable::locate(st, hidden)?),
        Err(e) => Err(Error(e.clone())),
    }
}

/// The embedding table of `st` (a handle: the row scales are shared).
pub fn embed_table(st: &SafeTensors, hidden: usize) -> Result<EmbedTable> {
    with_table(st, hidden, |t| Ok(t.clone()))
}

/// One row of the embedding table (fp16 bits), read from the file ([`EmbedTable`], located once per file and width).
pub fn read_embedding(st: &SafeTensors, token: usize, hidden: usize, out: &mut [u16]) -> Result<()> {
    with_table(st, hidden, |t| t.read_row(&st.file, token, out))
}

/// Embedding rows of `tokens` into `out` ([n][hidden] fp16 bits) from table `t` of `file`: every different token's row is
/// read once (a 2,048-token chunk of real text has 200-700 of them), with up to 32 reads in flight (~75 us each,
/// latency-bound; an INT8 row is 3 of them), and copied to its repeats.
pub fn read_rows(t: &EmbedTable, file: &std::fs::File, tokens: &[u32], out: &mut [u16]) -> Result<()> {
    let h = t.hidden;
    if out.len() < tokens.len() * h {
        return Err(Error(format!("embedding rows: output of {} < {} rows", out.len(), tokens.len())));
    }
    let d = blockio::distinct(tokens.iter().copied().enumerate());
    let mut rows: Vec<Option<&mut [u16]>> = out.chunks_mut(h).map(Some).collect();
    let reads = d.first.iter().map(|&(j, tok)| (tok as usize, rows[j].take().expect("one read per row"))).collect();
    blockio::each(reads, 32, |(tok, o), b| t.read_row_with(file, tok, b, o))?;
    for (j, src) in d.again {
        out.copy_within(src * h..(src + 1) * h, j * h);
    }
    Ok(())
}

/// [`read_rows`] from the table of `st` (located once, as [`read_embedding`]: locating a trellis table parses the
/// file's C8 metadata and reads its signs: ~10 ms per tree pass of the 3.8-bit trellis model when done per call).
pub fn read_embeddings(st: &SafeTensors, tokens: &[u32], hidden: usize, out: &mut [u16]) -> Result<()> {
    with_table(st, hidden, |t| read_rows(t, &st.file, tokens, out))
}

/// Embedding rows by token kept in memory (fp16, 4 KB each at hidden 2048; cleared when full), so the rows of recent
/// tokens (verify inputs, drafts, a stream's next token) are read from the SSD once.
#[derive(Default)]
pub struct EmbCache(std::sync::RwLock<std::collections::HashMap<u32, Box<[u16]>>>);

impl EmbCache {
    /// Rows kept (32 MB at hidden 2048).
    pub const ROWS: usize = 8192;

    /// Rows of `ids` (`hidden` values each) into `out`: cached ones copied, the others read in one call
    /// `read(missing ids, their rows)` and kept.
    pub fn rows(
        &self,
        ids: &[u32],
        hidden: usize,
        out: &mut [u16],
        read: impl FnOnce(&[u32], &mut [u16]) -> Result<()>,
    ) -> Result<()> {
        if out.len() < ids.len() * hidden {
            return Err(Error(format!("embedding rows: output of {} < {} rows", out.len(), ids.len())));
        }
        let mut miss = Vec::new();
        {
            let c = self.0.read().unwrap();
            for (j, t) in ids.iter().enumerate() {
                match c.get(t) {
                    Some(r) => out[j * hidden..(j + 1) * hidden].copy_from_slice(r),
                    None => miss.push(j),
                }
            }
        }
        if miss.is_empty() {
            return Ok(());
        }
        let mid: Vec<u32> = miss.iter().map(|&j| ids[j]).collect();
        let mut rows = vec![0u16; mid.len() * hidden];
        read(&mid, &mut rows)?;
        let mut c = self.0.write().unwrap();
        if c.len() + mid.len() > Self::ROWS {
            c.clear();
        }
        for (k, &j) in miss.iter().enumerate() {
            let r = &rows[k * hidden..(k + 1) * hidden];
            out[j * hidden..(j + 1) * hidden].copy_from_slice(r);
            c.insert(ids[j], r.to_vec().into_boxed_slice());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An output shorter than the row is refused (it was written past its end)
    #[test]
    fn embedding_row_output_checked() {
        let dir = std::env::temp_dir().join(format!("micrinf-emb-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("t.safetensors");
        // 3 rows of hidden 4 (fp16)
        let hdr = r#"{"model.embed_tokens.weight":{"dtype":"F16","shape":[3,4],"data_offsets":[0,24]}}"#;
        let mut f = (hdr.len() as u64).to_le_bytes().to_vec();
        f.extend_from_slice(hdr.as_bytes());
        f.extend((0..12u16).flat_map(|v| v.to_le_bytes()));
        std::fs::write(&path, &f).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let mut out = vec![0u16; 4];
        read_embedding(&st, 1, 4, &mut out).unwrap();
        assert_eq!(out, [4, 5, 6, 7]);
        let mut short = vec![0u16; 3];
        assert!(read_embedding(&st, 1, 4, &mut short).is_err());
        // several rows: repeats get the same values, the rest of the output is left alone
        let mut rows = vec![7u16; 6 * 4];
        read_embeddings(&st, &[2, 0, 2, 2, 1], 4, &mut rows).unwrap();
        assert_eq!(rows, [8, 9, 10, 11, 0, 1, 2, 3, 8, 9, 10, 11, 8, 9, 10, 11, 4, 5, 6, 7, 7, 7, 7, 7]);
        read_embeddings(&st, &[], 4, &mut rows).unwrap();
        assert!(read_embeddings(&st, &[2, 3], 4, &mut rows).is_err());
        assert!(read_embeddings(&st, &[0, 0, 0, 0, 0, 0, 0], 4, &mut rows).is_err());
        assert!(read_embedding(&st, 3, 4, &mut out).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
