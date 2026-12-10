//! Model configuration from `cpp-meta.txt` (the reference's `Config::load` format).
use std::path::Path;

use crate::util::{Error, Result};

#[derive(Clone, Debug)]
pub struct Shard {
    pub idx: usize,
    pub file: String,
    pub offset: u64,
    pub rows: i64,
    pub dim: usize,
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
    pub ngram_scale: f32,
    pub shards: Vec<Shard>,
}

impl Config {
    pub fn load(path: &Path) -> Result<Config> {
        let text = std::fs::read_to_string(path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let mut kv = std::collections::HashMap::new();
        let mut c = Config {
            hidden: 2048,
            layers: 40,
            vocab: 248320,
            hc: 4,
            hc_lowrank: 256,
            n_heads: 16,
            n_kv: 2,
            head_dim: 256,
            conv_k: 4,
            lin_dk: 128,
            lin_nk: 16,
            lin_nv: 32,
            lin_dv: 128,
            n_experts: 256,
            top_k: 8,
            moe_inter: 512,
            ple_dim: 2048,
            ple_conv_k: 4,
            ngram: 3,
            heads_per_ngram: 8,
            eos: 248044,
            idx_budget: 2048,
            idx_ratio: 4,
            rope_theta: 1e7,
            rotary: 0.25,
            eps: 1e-6,
            linear: vec![],
            ple_layers: vec![],
            ngram_mult: vec![],
            ngram_sizes: vec![],
            ngram_scale: 1.0,
            shards: vec![],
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
                Some("ngram_scale") => {
                    c.ngram_scale = it.next().ok_or_else(|| bad(line))?.parse().map_err(|_| bad(line))?
                }
                Some("ngram_shard") => {
                    let f: Vec<&str> = it.collect();
                    if f.len() != 5 {
                        return Err(bad(line));
                    }
                    c.shards.push(Shard {
                        idx: f[0].parse().map_err(|_| bad(line))?,
                        file: f[1].to_string(),
                        offset: f[2].parse().map_err(|_| bad(line))?,
                        rows: f[3].parse().map_err(|_| bad(line))?,
                        dim: f[4].parse().map_err(|_| bad(line))?,
                    });
                }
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
        c.shards.sort_by_key(|s| s.idx);
        Ok(c)
    }
}
