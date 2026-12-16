//! The draft checkpoint's `config.json`: the fields the engine implements, checked against the one architecture it
//! supports (anything else is refused rather than run with different semantics).
use std::path::Path;

use crate::gpu::{Error, Result};
use crate::safetensors::{parse_json, Json};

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
        // the one layout the kernels implement (kernels/dflash.metal)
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
mod tests {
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
