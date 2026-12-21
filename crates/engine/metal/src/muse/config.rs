//! `config.json` of the model folder: the sizes of the text model (read at run time, never compiled in).
use std::path::Path;

use micrinf_engine_common::{Error, Result};
use serde_json::Value;

#[derive(Clone, Debug)]
pub struct MuseConfig {
    pub hidden: usize,
    pub layers: usize,
    pub inter: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocab: usize,
    pub window: usize,
    pub rms_eps: f32,
    pub post_eps: f32,
    pub qk_scale: f32,
    pub out_mult: f32,
    pub softcap: f32,
    pub bos: u32,
    pub eos: Vec<u32>,
    /// per layer: sliding window attention (else global)
    pub sliding: Vec<bool>,
    /// per layer: rope theta (0: no rope)
    pub rope_theta: Vec<f32>,
    /// the token of an image's pads (`<|patch|>`): the rows of the image tower replace their embeddings
    pub image_token: u32,
}

fn num(v: &Value, k: &str) -> Result<f64> {
    v.get(k).and_then(Value::as_f64).ok_or_else(|| Error(format!("config.json: {k} missing")))
}

impl MuseConfig {
    pub fn load(dir: &Path) -> Result<MuseConfig> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let root: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        if root.get("model_type").and_then(Value::as_str) != Some("muse_glimmer") {
            return Err(Error(format!("{}: model_type is not muse_glimmer", p.display())));
        }
        let t = root.get("text_config").ok_or_else(|| Error("config.json: text_config missing".into()))?;
        let layers = num(t, "num_hidden_layers")? as usize;
        let list = |k: &str| t.get(k).and_then(Value::as_array).cloned().unwrap_or_default();
        let sliding: Vec<bool> = list("layer_types").iter().map(|v| v.as_str() == Some("sliding_attention")).collect();
        let rope_theta: Vec<f32> = list("layer_rope_theta").iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect();
        if sliding.len() != layers || rope_theta.len() != layers {
            return Err(Error("config.json: layer_types / layer_rope_theta do not match num_hidden_layers".into()));
        }
        // the stop ids are those of generation_config.json (<|end_of_text|> and <|eot|>; <|eom|> only ends a message of
        // the turn), else the text config's
        let ids = |v: Option<&Value>| -> Vec<u32> {
            match v {
                Some(Value::Array(a)) => a.iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect(),
                Some(v) => v.as_u64().map(|x| vec![x as u32]).unwrap_or_default(),
                None => vec![],
            }
        };
        let gen: Option<Value> = std::fs::read_to_string(dir.join("generation_config.json"))
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok());
        let mut eos = ids(gen.as_ref().and_then(|g| g.get("eos_token_id")));
        if eos.is_empty() {
            eos = ids(t.get("eos_token_id"));
        }
        Ok(MuseConfig {
            hidden: num(t, "hidden_size")? as usize,
            layers,
            inter: num(t, "intermediate_size")? as usize,
            heads: num(t, "num_attention_heads")? as usize,
            kv_heads: num(t, "num_key_value_heads")? as usize,
            head_dim: num(t, "head_dim")? as usize,
            vocab: num(t, "vocab_size")? as usize,
            window: num(t, "sliding_window")? as usize,
            rms_eps: num(t, "rms_norm_eps")? as f32,
            post_eps: num(t, "post_norm_eps")? as f32,
            qk_scale: num(t, "qk_scale_factor")? as f32,
            out_mult: num(t, "output_multiplier")? as f32,
            softcap: num(t, "final_logit_softcapping")? as f32,
            bos: num(t, "bos_token_id")? as u32,
            eos,
            sliding,
            rope_theta,
            image_token: num(&root, "image_token_id")? as u32,
        })
    }
}
