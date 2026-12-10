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
        if used.contains(name) || name == "model.embed_tokens.weight" || name == "vocab_map" {
            continue;
        }
        groups.push(Group { names: vec![name.clone()] });
    }
    groups
}

/// One row of the fp16 embedding table, read from the file (2 * hidden bytes).
pub fn read_embedding(st: &SafeTensors, token: usize, hidden: usize, out: &mut [u16]) -> Result<()> {
    let t = st.info("model.embed_tokens.weight")?;
    let row = 2 * hidden;
    if t.begin + ((token + 1) * row) as u64 > t.end {
        return Err(Error(format!("token {token} out of the embedding table")));
    }
    // (the row's length is checked: an output shorter than `hidden` was written past its end before)
    let n = out.len();
    let out = out.get_mut(..hidden).ok_or_else(|| Error(format!("embedding row: output of {n} < {hidden}")))?;
    st.file.read_exact_at(crate::gpu::bytes_of_mut(out), t.begin + (token * row) as u64)?;
    Ok(())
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
