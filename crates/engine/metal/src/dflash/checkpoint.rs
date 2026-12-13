//! A draft checkpoint directory as `--draft` takes it: `config.json` ([`DraftConfig`]) and the weights in one
//! safetensors file (`model.safetensors`, else the directory's only `*.safetensors`). The weights are the 81 tensors
//! of incoai/Qwen4-35B-A3B-DFlash2 under their names there ([`tensor_names`]), optionally all under one prefix (e.g.
//! `model.` or `draft_model.` from a training framework), in BF16, F16 or F32. Any other tensor is refused (a tensor
//! the engine would ignore, such as a `mask_embedding`, would change the draft's semantics).
//!
//! At load ([`super::DraftModel::load`]) the matrices are quantized to INT8 (MLX affine, groups of 128) from their
//! float values, norms and convolution base kernels are kept as BF16 (rounded to nearest even from F16 / F32), and the
//! selector codebooks are read row by row from the file in their own dtype. A retrained checkpoint of the same
//! architecture is therefore used as it is: point `--draft` at its directory (with the release's `config.json` if the
//! training run wrote none). `MICRINF_TEST_DRAFT=<dir> cargo test --release -p micrinf-engine-metal --test dflash2`
//! checks its forward against the CPU reference.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use super::config::DraftConfig;
use crate::gpu::{Error, Result};
use crate::safetensors::{SafeTensors, TensorInfo};

/// Element type of a checkpoint tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dt {
    Bf16,
    F16,
    F32,
}

impl Dt {
    fn parse(s: &str) -> Option<Dt> {
        match s {
            "BF16" => Some(Dt::Bf16),
            "F16" => Some(Dt::F16),
            "F32" => Some(Dt::F32),
            _ => None,
        }
    }

    pub fn size(self) -> usize {
        if self == Dt::F32 {
            4
        } else {
            2
        }
    }

    /// The values of `raw` (little-endian elements of this type) into `out` (raw.len() / size() values).
    pub fn decode(self, raw: &[u8], out: &mut [f32]) {
        match self {
            Dt::Bf16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16);
                }
            }
            Dt::F16 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(2)) {
                    *o = crate::npy::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            Dt::F32 => {
                for (o, c) in out.iter_mut().zip(raw.chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
        }
    }
}

/// BF16 bits of `x`, rounded to nearest even (NaN stays NaN).
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// The tensor names of a draft with `layers` layers (no prefix), in checkpoint order of no importance.
pub fn tensor_names(layers: usize) -> Vec<String> {
    let mut v = Vec::new();
    for l in 0..layers {
        for s in [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
            "attention_conv.base_kernel",
            "attention_conv.kernel_projection.weight",
            "mlp_conv.base_kernel",
            "mlp_conv.kernel_projection.weight",
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ] {
            v.push(format!("layers.{l}.{s}"));
        }
    }
    for s in [
        "fc.weight",
        "hidden_norm.weight",
        "norm.weight",
        "candidate_selector.hidden_projection.weight",
        "candidate_selector.predecessor_codebook",
        "candidate_selector.successor_codebook",
    ] {
        v.push(s.to_string());
    }
    v
}

pub struct Checkpoint {
    pub cfg: DraftConfig,
    pub st: SafeTensors,
    pub path: PathBuf,
    prefix: String,
}

impl Checkpoint {
    /// Opens and checks the checkpoint in `dir`: config, file, tensor set and dtypes (shapes are checked as tensors
    /// are read).
    pub fn open(dir: &Path) -> Result<Checkpoint> {
        let cfg = DraftConfig::load(dir)?;
        let path = Self::weights_file(dir)?;
        let st = SafeTensors::open(&path)?;
        let bad = |m: String| Error(format!("draft {}: {m}", path.display()));
        let prefix = st
            .tensors
            .keys()
            .find_map(|k| k.strip_suffix("fc.weight").filter(|p| p.is_empty() || p.ends_with('.')))
            .ok_or_else(|| bad("no fc.weight".into()))?
            .to_string();
        let want = tensor_names(cfg.layers);
        let missing: Vec<&String> = want.iter().filter(|n| !st.tensors.contains_key(&format!("{prefix}{n}"))).collect();
        if !missing.is_empty() {
            return Err(bad(format!("{} tensors missing, e.g. {prefix}{}", missing.len(), missing[0])));
        }
        let extra: Vec<&String> = st
            .tensors
            .keys()
            .filter(|k| k.strip_prefix(prefix.as_str()).is_none_or(|n| !want.iter().any(|w| w == n)))
            .collect();
        if !extra.is_empty() {
            return Err(bad(format!("tensors the engine does not implement: {extra:?}")));
        }
        for (k, t) in &st.tensors {
            if Dt::parse(&t.dtype).is_none() {
                return Err(bad(format!("{k}: dtype {} (BF16, F16 or F32)", t.dtype)));
            }
        }
        Ok(Checkpoint { cfg, st, path, prefix })
    }

    fn weights_file(dir: &Path) -> Result<PathBuf> {
        let p = dir.join("model.safetensors");
        if p.exists() {
            return Ok(p);
        }
        let all: Vec<PathBuf> = std::fs::read_dir(dir)
            .map_err(|e| Error(format!("{}: {e}", dir.display())))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .collect();
        match all.as_slice() {
            [one] => Ok(one.clone()),
            [] => Err(Error(format!("{}: no .safetensors file", dir.display()))),
            _ => Err(Error(format!("{}: several .safetensors files (one file expected)", dir.display()))),
        }
    }

    /// Tensor `name` (without the prefix).
    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.st.info(&format!("{}{name}", self.prefix))
    }

    /// Tensor `name` (without the prefix), its dtype, checked against `shape`.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<(&TensorInfo, Dt)> {
        let ti = self.info(name)?;
        let dt = Dt::parse(&ti.dtype).unwrap_or(Dt::F32);
        if ti.shape != shape || ti.end - ti.begin != (dt.size() * shape.iter().product::<usize>()) as u64 {
            return Err(Error(format!("draft tensor {name}: {:?}, expected {shape:?}", ti.shape)));
        }
        Ok((ti, dt))
    }

    /// The raw bytes of tensor `name` of `shape` and their dtype.
    pub fn raw(&self, name: &str, shape: &[usize]) -> Result<(Vec<u8>, Dt)> {
        let (ti, dt) = self.tensor(name, shape)?;
        let mut v = vec![0u8; (ti.end - ti.begin) as usize];
        self.st.file.read_exact_at(&mut v, ti.begin)?;
        Ok((v, dt))
    }

    /// Tensor `name` as float.
    pub fn f32(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let (raw, dt) = self.raw(name, shape)?;
        let mut out = vec![0f32; raw.len() / dt.size()];
        dt.decode(&raw, &mut out);
        Ok(out)
    }

    /// Tensor `name` as BF16 bytes (copied when stored as BF16, else rounded).
    pub fn bf16(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let (raw, dt) = self.raw(name, shape)?;
        if dt == Dt::Bf16 {
            return Ok(raw);
        }
        let mut f = vec![0f32; raw.len() / dt.size()];
        dt.decode(&raw, &mut f);
        Ok(f.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounding() {
        assert_eq!(f32_to_bf16(1.0), 0x3F80);
        // halfway cases round to even
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
        assert_eq!(tensor_names(5).len(), 81);
    }
}
