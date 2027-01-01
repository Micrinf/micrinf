// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The model Qwen4-35B-A3B: the sizes both engines compile in, and its configuration (`cpp-meta.txt`).
//!
//! The engines are specialized for this model: the kernels are built for these sizes. [`Config`] is read from the
//! model folder (defaults: the model's values) and has the per-layer lists as well.
use std::path::Path;

use crate::{Error, Result};

/// Layers.
pub const LAYERS: usize = 40;
/// Hidden size.
pub const H: usize = 2048;
/// Hyper-connection streams, their width together, and the width of their low-rank mixing.
pub const NS: usize = 4;
pub const HC: usize = NS * H;
pub const HL: usize = 256;
/// Rows per block of the lm_head top-k pass (and the unit the long-context capacity is rounded to).
pub const BLOCK: usize = 2048;
/// Candidates the lm_head top-k pass keeps per block.
pub const TOPK: usize = 64;
/// Selected groups per query of the long-context indexer (indexer_budget 2048 / indexer_compress_ratio 4).
pub const KG: usize = 512;
/// Full-attention layers (the other 30 are DeltaNet layers).
pub const ATTN_LAYERS: usize = 10;
/// Query heads, KV heads and head dimension of the full-attention layers.
pub const NH: usize = 16;
pub const NKV: usize = 2;
pub const HD: usize = 256;
/// Values of a head that RoPE turns.
pub const RD: usize = 64;
/// Indexer: key dimension, query heads, and the tokens of a group.
pub const ID: usize = 128;
pub const IH: usize = 4;
pub const RATIO: usize = 4;
/// DeltaNet layers: key heads and their dimension, value heads and their dimension, the convolution's width.
pub const NK: usize = 16;
pub const DK: usize = 128;
pub const NV: usize = 32;
pub const DV: usize = 128;
pub const CONV: usize = 4;
/// Routed experts: how many, how many a token uses, and their inner width (the shared expert has the same).
pub const EXPERTS: usize = 256;
pub const PER_TOKEN: usize = 8;
pub const INTER: usize = 512;
/// Per-layer embedding: its width and the convolution's.
pub const PLE: usize = 2048;
pub const PLE_CONV: usize = 4;

/// The vision tower (images): blocks, width, heads and head dimension, the MLP's width; the patch's side in pixels, the
/// frames a patch spans (an image is repeated), the side of the merged group of patches (2 x 2 patches become one row
/// of the language model), the side of the learned position grid, and the hidden size of the language model it feeds.
pub const VIS_DEPTH: usize = 27;
pub const VIS_H: usize = 1152;
pub const VIS_HEADS: usize = 16;
pub const VIS_HD: usize = 72;
pub const VIS_INTER: usize = 4304;
pub const VIS_PATCH: usize = 16;
pub const VIS_TEMPORAL: usize = 2;
pub const VIS_MERGE: usize = 2;
pub const VIS_GRID: usize = 48;
/// Token ids of the vision delimiters and of the pad that stands for one row of an image.
pub const VISION_START: u32 = 248053;
pub const VISION_END: u32 = 248054;
pub const IMAGE_PAD: u32 = 248056;

/// Muse Glimmer 1.5 30B: the sizes the CUDA engine's Muse kernels are compiled for (the Metal engine reads them from
/// `config.json` at run time; the CUDA engine checks `config.json` against these). Its own names: Qwen4's above are
/// another model's.
pub mod muse {
    /// Layers; every `GLOBAL_EVERY`-th layer (3, 7, ...) attends to the whole context without rotary positions, the
    /// others to the last `WINDOW` tokens.
    pub const LAYERS: usize = 52;
    pub const GLOBAL_EVERY: usize = 4;
    pub const WINDOW: usize = 2048;
    /// Hidden size, MLP width, query heads, KV heads, head dimension, vocabulary.
    pub const H: usize = 6656;
    pub const FF: usize = 19968;
    pub const NH: usize = 32;
    pub const NKV: usize = 2;
    pub const HD: usize = 128;
    pub const VOCAB: usize = 202048;
    /// Columns of one activation piece: one INT8 step per piece and row (the products' unit; `H` is one piece).
    pub const PIECE: usize = 6656;
    /// Columns of a weight segment (one rotation block of the trellis codes is 512, four segments).
    pub const SEG: usize = 128;
    /// The DFlash2 draft: layers, the target layers whose rows it reads, its query and KV heads, the rows of a block
    /// pass, the candidates it keeps per position, the selector's rank, the mask token of the block, the channels of
    /// one group of its two-tap convolution.
    pub const DRAFT_LAYERS: usize = 5;
    pub const DRAFT_TAPS: [usize; 5] = [1, 13, 25, 37, 49];
    pub const DRAFT_NH: usize = 32;
    pub const DRAFT_NKV: usize = 8;
    pub const DRAFT_BLOCK: usize = 16;
    pub const DRAFT_TOP: usize = 16;
    pub const DRAFT_RANK: usize = 256;
    pub const DRAFT_MASK: u32 = 201818;
    pub const DRAFT_CONV_GROUP: usize = 16;
    /// The context a server takes when nothing is chosen and the memory holds it (micrinf-models' profile).
    pub const DEFAULT_CONTEXT: usize = 262_144;
}

#[derive(Clone, Debug)]
pub struct Config {
    pub hidden: usize,
    pub layers: usize,
    pub vocab: usize,
    pub hc: usize,
    pub hc_lowrank: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub conv_k: usize,
    pub lin_dk: usize,
    pub lin_nk: usize,
    pub lin_nv: usize,
    pub lin_dv: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub ple_dim: usize,
    pub ple_conv_k: usize,
    pub ngram: usize,
    pub heads_per_ngram: usize,
    pub eos: i64,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub rope_theta: f32,
    pub rotary: f32,
    pub eps: f32,
    /// true = linear attention (Gated DeltaNet)
    pub linear: Vec<bool>,
    pub ple_layers: Vec<usize>,
    pub ngram_mult: Vec<i64>,
    pub ngram_sizes: Vec<i64>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let mut kv = std::collections::HashMap::new();
        let mut c = Config {
            hidden: H,
            layers: LAYERS,
            vocab: 248320,
            hc: NS,
            hc_lowrank: HL,
            n_heads: NH,
            n_kv: NKV,
            head_dim: HD,
            conv_k: CONV,
            lin_dk: DK,
            lin_nk: NK,
            lin_nv: NV,
            lin_dv: DV,
            n_experts: EXPERTS,
            top_k: PER_TOKEN,
            moe_inter: INTER,
            ple_dim: PLE,
            ple_conv_k: PLE_CONV,
            ngram: 3,
            heads_per_ngram: 8,
            eos: 248044,
            idx_budget: KG * RATIO,
            idx_ratio: RATIO,
            rope_theta: 1e7,
            rotary: 0.25,
            eps: 1e-6,
            linear: vec![],
            ple_layers: vec![],
            ngram_mult: vec![],
            ngram_sizes: vec![],
        };
        let bad = |l: &str| Error(format!("cpp-meta: bad line {l:?}"));
        for line in text.lines() {
            let mut it = line.split_whitespace();
            match it.next() {
                Some("config") => {
                    let k = it.next().ok_or_else(|| bad(line))?;
                    kv.insert(k.to_string(), it.collect::<Vec<_>>().join(" "));
                }
                Some("ngram_mult") => {
                    c.ngram_mult = it.map(|v| v.parse().map_err(|_| bad(line))).collect::<Result<_>>()?
                }
                Some("ngram_heads") => {
                    c.ngram_sizes = it.map(|v| v.parse().map_err(|_| bad(line))).collect::<Result<_>>()?
                }
                // (the lines of the old n-gram tables, ngram_scale and ngram_shard, are not read)
                _ => {}
            }
        }
        let gi = |k: &str, v: &mut usize| -> Result<()> {
            if let Some(s) = kv.get(k) {
                *v = s.trim().parse().map_err(|_| Error(format!("cpp-meta: {k}")))?;
            }
            Ok(())
        };
        gi("hidden_size", &mut c.hidden)?;
        gi("num_hidden_layers", &mut c.layers)?;
        gi("vocab_size", &mut c.vocab)?;
        gi("hc_count", &mut c.hc)?;
        gi("hc_lowrank", &mut c.hc_lowrank)?;
        gi("num_attention_heads", &mut c.n_heads)?;
        gi("num_key_value_heads", &mut c.n_kv)?;
        gi("head_dim", &mut c.head_dim)?;
        gi("linear_conv_kernel_dim", &mut c.conv_k)?;
        gi("linear_key_head_dim", &mut c.lin_dk)?;
        gi("linear_num_key_heads", &mut c.lin_nk)?;
        gi("linear_num_value_heads", &mut c.lin_nv)?;
        gi("linear_value_head_dim", &mut c.lin_dv)?;
        gi("num_experts", &mut c.n_experts)?;
        gi("num_experts_per_tok", &mut c.top_k)?;
        gi("moe_intermediate_size", &mut c.moe_inter)?;
        gi("ple_embed_dim", &mut c.ple_dim)?;
        gi("ple_conv_kernel_size", &mut c.ple_conv_k)?;
        gi("ngram_size", &mut c.ngram)?;
        gi("heads_per_ngram", &mut c.heads_per_ngram)?;
        gi("indexer_budget", &mut c.idx_budget)?;
        gi("indexer_compress_ratio", &mut c.idx_ratio)?;
        if let Some(s) = kv.get("eos_token_id") {
            c.eos = s.trim().parse().map_err(|_| Error("cpp-meta: eos".into()))?;
        }
        let gf = |k: &str, v: &mut f32| -> Result<()> {
            if let Some(s) = kv.get(k) {
                *v = s.trim().parse().map_err(|_| Error(format!("cpp-meta: {k}")))?;
            }
            Ok(())
        };
        gf("rope_theta", &mut c.rope_theta)?;
        gf("partial_rotary_factor", &mut c.rotary)?;
        gf("rms_norm_eps", &mut c.eps)?;
        c.linear = kv.get("layer_types").map(|s| s.split_whitespace().map(|v| v == "1").collect()).unwrap_or_default();
        c.ple_layers = kv
            .get("ple_layers")
            .map(|s| s.split_whitespace().filter_map(|v| v.parse().ok()).collect())
            .unwrap_or_default();
        if c.linear.len() != c.layers {
            return Err(Error("cpp-meta: layer_types size mismatch".into()));
        }
        // the kernels are built for these sizes: another model would give nonsense, not an error
        for (name, have, built) in [
            ("layers", c.layers, LAYERS),
            ("hidden size", c.hidden, H),
            ("hyper-connection streams", c.hc, NS),
            ("hyper-connection low rank", c.hc_lowrank, HL),
            ("attention heads", c.n_heads, NH),
            ("KV heads", c.n_kv, NKV),
            ("head dimension", c.head_dim, HD),
            ("experts", c.n_experts, EXPERTS),
            ("experts per token", c.top_k, PER_TOKEN),
            ("expert width", c.moe_inter, INTER),
        ] {
            if have != built {
                return Err(Error(format!("{}: {name} {have}, this version is built for {built}", path.display())));
            }
        }
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_of_another_model_are_refused() {
        let path = std::env::temp_dir().join(format!("micrinf-model-{}.txt", std::process::id()));
        let types = format!("config layer_types{}\n", " 1".repeat(LAYERS));
        std::fs::write(&path, &types).unwrap();
        let c = Config::load(&path).unwrap();
        assert_eq!((c.hidden, c.layers, c.n_experts, c.idx_budget), (H, LAYERS, EXPERTS, KG * RATIO));
        std::fs::write(&path, format!("{types}config hidden_size 1024\n")).unwrap();
        let e = Config::load(&path).unwrap_err().0;
        assert!(e.contains("hidden size 1024") && e.contains("built for 2048"), "{e}");
        let _ = std::fs::remove_file(&path);
    }
}
