//! A draft checkpoint directory as `--draft` takes it: `config.json` ([`DraftConfig`]) and the weights in one
//! safetensors file.
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::device::gpu::{Error, Result};
use micrinf_engine_common::format::safetensors::{parse_json, Json, SafeTensors, TensorInfo};

/// A draft checkpoint directory as `--draft` takes it: `config.json` ([`DraftConfig`]) and the weights in one
/// safetensors file (`model.safetensors`, else the directory's only `*.safetensors`). The weights are the 81 tensors
/// of incoai/Qwen4-35B-A3B-DFlash2 under their names there ([`tensor_names`]), optionally all under one prefix (e.g.
/// `model.` or `draft_model.` from a training framework), in BF16, F16 or F32. Any other tensor is refused (a tensor
/// the engine would ignore, such as a `mask_embedding`, would change the draft's semantics).
///
/// At load ([`super::DraftModel::load`]) the matrices are quantized to INT8 (MLX affine, groups of 128) from their
/// float values, norms and convolution base kernels are kept as BF16 (rounded to nearest even from F16 / F32), and the
/// selector codebooks are read row by row from the file in their own dtype. A retrained checkpoint of the same
/// architecture is therefore used as it is: point `--draft` at its directory (with the release's `config.json` if the
/// training run wrote none). `MICRINF_TEST_DRAFT=<dir> cargo test --release -p micrinf-engine-metal --test dflash2`
/// checks its forward against the CPU reference.
///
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
                    *o = crate::weights::npy::f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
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

/// The draft checkpoint's `config.json`: the fields the engine implements, checked against the one architecture it
/// supports (anything else is refused rather than run with different semantics).
/// Shape and DFlash2 settings of a draft (see the module documentation for their meaning).
#[derive(Clone, Debug, PartialEq)]
pub struct DraftConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub vocab: usize,
    /// sliding window of every draft layer (keys at positions > q - window)
    pub window: usize,
    /// block size: the anchor plus `block - 1` drafts
    pub block: usize,
    pub mask_token: u32,
    /// `dflash_config.target_layer_ids`: the target layers whose outputs feed the draft (see
    /// [`DraftConfig::capture_layers`])
    pub target_layers: Vec<usize>,
    pub conv_taps: usize,
    pub conv_group: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub rope_theta: f64,
}

impl DraftConfig {
    /// Reads and checks `<dir>/config.json`.
    pub fn load(dir: &Path) -> Result<DraftConfig> {
        let p = dir.join("config.json");
        let text = std::fs::read(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        Self::parse(&text)
    }

    pub fn parse(text: &[u8]) -> Result<DraftConfig> {
        let j = parse_json(text, "draft config.json")?;
        let bad = |m: String| Error(format!("draft config.json: {m}"));
        let d = j.get("dflash_config").ok_or_else(|| bad("no dflash_config".into()))?;
        let num = |o: &Json, k: &str| -> Result<usize> {
            match o.get(k) {
                Some(Json::Num(v)) => Ok(*v as usize),
                _ => Err(bad(format!("{k} missing or not a non-negative integer"))),
            }
        };
        let flag = |o: &Json, k: &str| -> Option<bool> {
            match o.get(k) {
                Some(Json::Bool(b)) => Some(*b),
                _ => None,
            }
        };
        let arch = match j.get("architectures") {
            Some(Json::Arr(a)) => a.iter().any(|x| matches!(x, Json::Str(s) if s == "DFlash2DraftModel")),
            _ => false,
        };
        if !arch {
            return Err(bad("architectures must name DFlash2DraftModel".into()));
        }
        let target_layers = match d.get("target_layer_ids") {
            Some(Json::Arr(a)) => a
                .iter()
                .map(|x| if let Json::Num(v) = x { Ok(*v as usize) } else { Err(bad("target_layer_ids".into())) })
                .collect::<Result<Vec<_>>>()?,
            _ => return Err(bad("dflash_config.target_layer_ids missing".into())),
        };
        let window = num(&j, "sliding_window")?;
        if let Some(Json::Arr(t)) = j.get("layer_types") {
            if t.iter().any(|x| !matches!(x, Json::Str(s) if s == "sliding_attention")) {
                return Err(bad("only sliding_attention draft layers are supported".into()));
            }
        }
        let c = DraftConfig {
            hidden: num(&j, "hidden_size")?,
            layers: num(&j, "num_hidden_layers")?,
            heads: num(&j, "num_attention_heads")?,
            kv_heads: num(&j, "num_key_value_heads")?,
            head_dim: num(&j, "head_dim")?,
            inter: num(&j, "intermediate_size")?,
            vocab: num(&j, "vocab_size")?,
            window,
            block: num(d, "block_size")?,
            mask_token: num(d, "mask_token_id")? as u32,
            target_layers,
            conv_taps: num(d, "conv_kernel_size")?,
            conv_group: num(d, "conv_group_size")?,
            selector_rank: num(d, "selector_rank")?,
            selector_top_k: num(d, "selector_top_k")?,
            rope_theta: num(&j, "rope_theta")? as f64,
        };
        // the one layout the kernels implement (kernels/draft_dflash2.metal)
        let want = [
            ("hidden_size", c.hidden, super::H),
            ("num_attention_heads", c.heads, super::NH),
            ("num_key_value_heads", c.kv_heads, super::NKV),
            ("head_dim", c.head_dim, super::HD),
            ("conv_kernel_size", c.conv_taps, 2),
            ("conv_group_size", c.conv_group, 16),
            ("selector_rank", c.selector_rank, super::RANK),
            ("selector_top_k", c.selector_top_k, super::TOPK),
            ("target_layer_ids (count)", c.target_layers.len(), super::NF),
        ];
        for (k, got, exp) in want {
            if got != exp {
                return Err(bad(format!("{k} = {got}, the engine implements {exp}")));
            }
        }
        if c.layers == 0
            || c.inter == 0
            || !c.inter.is_multiple_of(128)
            || !c.window.is_multiple_of(128)
            || c.window == 0
        {
            return Err(bad("layers / intermediate_size / sliding_window".into()));
        }
        if !(2..=super::MAX_BLOCK).contains(&c.block) {
            return Err(bad(format!("block_size {} (2..={})", c.block, super::MAX_BLOCK)));
        }
        // causal attention inside the block (is_causal = true): a bidirectional draft would need another mask
        if flag(&j, "is_causal") != Some(true) {
            return Err(bad("is_causal must be true (causal block attention)".into()));
        }
        // the draft reads the target's embeddings and lm_head; options the engine does not implement are refused
        if flag(&j, "has_embed_tokens") == Some(true) || flag(&j, "use_gemma_norm") == Some(true) {
            return Err(bad("has_embed_tokens / use_gemma_norm are not supported".into()));
        }
        for k in ["final_logit_softcapping", "projector_type", "attention_value_scale"] {
            // (any value but null / false: also a fractional one such as a softcapping of 30.0)
            if d.get(k).is_some_and(|v| !matches!(v, Json::Null | Json::Bool(false))) {
                return Err(bad(format!("dflash_config.{k} is not supported")));
            }
        }
        if flag(d, "attention_sink_bias") == Some(true) || flag(&j, "attention_bias") == Some(true) {
            return Err(bad("attention biases are not supported".into()));
        }
        Ok(c)
    }

    /// The engine layers whose attention-input mix (the hyper-connection's `mixed` output) is captured: target layer
    /// id `l` names the output of layer `l` (0-based), which SGLang's Qwen4 reads at the start of layer `l + 1`
    /// (`set_dflash_layers_to_capture([l + 1 ...])`, captured after `attn_boundary.prepare`, i.e. after the PLE and
    /// the attention hyper-connection's mix).
    pub fn capture_layers(&self) -> Vec<usize> {
        self.target_layers.iter().map(|l| l + 1).collect()
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    const CFG: &str = r#"{"hidden_size": 2048, "vocab_size": 248320, "num_hidden_layers": 5, "intermediate_size": 6144,
      "rms_norm_eps": 1e-06, "num_attention_heads": 16, "is_causal": true, "sliding_window": 2048,
      "layer_types": ["sliding_attention", "sliding_attention"], "rope_theta": 10000000, "num_key_value_heads": 2,
      "head_dim": 128, "has_embed_tokens": false, "attention_bias": false,
      "dflash_config": {"block_size": 8, "target_layer_ids": [19, 23, 27, 31, 35], "mask_token_id": 248077,
        "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
        "output_multiplier": 1.0, "final_logit_softcapping": null, "projector_type": null,
        "attention_sink_bias": false, "attention_value_scale": null},
      "architectures": ["DFlash2DraftModel"]}"#;

    #[test]
    fn parses_the_released_layout() {
        let c = DraftConfig::parse(CFG.as_bytes()).unwrap();
        assert_eq!(c.block, 8);
        assert_eq!(c.mask_token, 248077);
        assert_eq!(c.window, 2048);
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!(c.capture_layers(), vec![20, 24, 28, 32, 36]);
    }

    #[test]
    fn refuses_other_semantics() {
        for (from, to) in [
            (r#""is_causal": true"#, r#""is_causal": false"#),
            (r#""conv_kernel_size": 2"#, r#""conv_kernel_size": 3"#),
            (r#""block_size": 8"#, r#""block_size": 16"#),
            (r#""final_logit_softcapping": null"#, r#""final_logit_softcapping": 30"#),
            (r#""final_logit_softcapping": null"#, r#""final_logit_softcapping": 30.0"#),
            (r#"["DFlash2DraftModel"]"#, r#"["DFlashDraftModel"]"#),
            (r#""sliding_attention", "sliding_attention""#, r#""sliding_attention", "full_attention""#),
        ] {
            let t = CFG.replace(from, to);
            assert!(DraftConfig::parse(t.as_bytes()).is_err(), "{to}");
        }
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
