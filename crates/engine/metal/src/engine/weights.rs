//! Dense weights (`dense-remote.safetensors`) in one GPU arena. The file's tensors start at unaligned offsets
//! (= 14 mod 16), so they cannot be mapped in place: every tensor is read (through a [`Plan`]) into the arena at a
//! 256-byte aligned offset. Projections the MLX reference fuses at load (qkv + z, b + a, k + v, shared gate + up) are
//! placed back to back, which is exactly their row concatenation.
use std::collections::HashMap;
use std::os::unix::fs::FileExt;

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
        let q = ["weight", "scales", "biases"];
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
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EmbedTable {
    pub vocab: usize,
    pub hidden: usize,
    /// file offset of row 0 of the values
    w: u64,
    /// INT8: file offsets of row 0 of the scales and of the biases
    q8: Option<(u64, u64)>,
}

impl EmbedTable {
    /// The table of `st` for rows of `hidden` values (dtype and shapes checked).
    pub fn locate(st: &SafeTensors, hidden: usize) -> Result<EmbedTable> {
        let t = st.info("model.embed_tokens.weight")?;
        let bad = |m: String| Err(Error(format!("model.embed_tokens: {m}")));
        let vocab = t.shape.first().copied().unwrap_or(0);
        let fits = |t: &TensorInfo, cols: usize, el: u64| {
            t.shape == [vocab, cols] && t.end - t.begin == (vocab * cols) as u64 * el
        };
        match t.dtype.as_str() {
            "F16" if fits(t, hidden, 2) => Ok(EmbedTable { vocab, hidden, w: t.begin, q8: None }),
            "U32" if hidden.is_multiple_of(128) && fits(t, hidden / 4, 4) => {
                let (s, b) = (st.info("model.embed_tokens.scales")?, st.info("model.embed_tokens.biases")?);
                if !(s.dtype == "F16" && b.dtype == "F16" && fits(s, hidden / 128, 2) && fits(b, hidden / 128, 2)) {
                    return bad(format!("INT8 scales / biases must be F16 [{vocab}, {}]", hidden / 128));
                }
                Ok(EmbedTable { vocab, hidden, w: t.begin, q8: Some((s.begin, b.begin)) })
            }
            d => {
                bad(format!("weight {d} {:?}: expected F16 [vocab, {hidden}] or U32 [vocab, {}]", t.shape, hidden / 4))
            }
        }
    }

    /// Row `token` (fp16 bits) into `out[..hidden]`, read from `file` (the safetensors file of [`Self::locate`]).
    pub fn read_row(&self, file: &std::fs::File, token: usize, out: &mut [u16]) -> Result<()> {
        let h = self.hidden;
        if token >= self.vocab {
            return Err(Error(format!("token {token} out of the embedding table")));
        }
        // (the row's length is checked: an output shorter than `hidden` was written past its end before)
        let n = out.len();
        let out = out.get_mut(..h).ok_or_else(|| Error(format!("embedding row: output of {n} < {h}")))?;
        match self.q8 {
            None => file.read_exact_at(crate::gpu::bytes_of_mut(out), self.w + (token * h * 2) as u64)?,
            Some((so, bo)) => {
                let (mut q, mut s, mut b) = (vec![0u8; h], vec![0u16; h / 128], vec![0u16; h / 128]);
                file.read_exact_at(&mut q, self.w + (token * h) as u64)?;
                file.read_exact_at(crate::gpu::bytes_of_mut(&mut s), so + (token * h / 128 * 2) as u64)?;
                file.read_exact_at(crate::gpu::bytes_of_mut(&mut b), bo + (token * h / 128 * 2) as u64)?;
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

/// One row of the embedding table (fp16 bits), read from the file ([`EmbedTable`]).
pub fn read_embedding(st: &SafeTensors, token: usize, hidden: usize, out: &mut [u16]) -> Result<()> {
    EmbedTable::locate(st, hidden)?.read_row(&st.file, token, out)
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
        assert!(read_embedding(&st, 3, 4, &mut out).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
