//! The DFlash2 draft model of Muse Glimmer (`<model folder>/dflash2/`): a 5-layer block-diffusion drafter that reads
//! five layers' outputs of the target as context and proposes a block of tokens in one pass.
//!
//! Per committed target row: `h = hidden_norm(fc(features))`, turned by every draft layer into a context K/V row (k_proj,
//! k_norm, rope, v_proj; no input norm, no convolution). The block is `[anchor, MASK x 15]` (raw embeddings of the
//! target's table) at positions p.. p + 15; each layer is
//! `a = input_norm(x); c = attention_conv.kernel_projection(a); a = conv(a, c[0]); x += conv(o(attn(a)), c[1])` and the
//! same for the MLP, attention without a causal mask inside the block (`is_causal: false`), sliding window 2048.
//! Rows 1..15 go through the TARGET's lm_head (no multiplier, no softcap): the top 16 are each row's candidates, and the
//! selector (`hidden_projection`, predecessor / successor codebooks) walks them: position i takes the candidate c
//! with the best `unary[c] + <pred[prev] * proj_i, succ[c]>`. Same algorithm as the Qwen4 drafter
//! (`micrinf-engine-metal::draft::dflash2`), with the sizes of this model.
use std::path::Path;

use crate::device::gpu::{Arg, Buffer};
use micrinf_engine_common::{Error, Result};
use serde_json::Value;

use crate::muse::kv::CHUNK;
use crate::muse::linear::Params;
use crate::muse::model::{Model, TARGET_TAPS};
use crate::muse::weights::{Linear, Weights};

mod pass;
pub use pass::{Block, ContextRows};

pub const BLOCK: usize = 16;
const TAPS: usize = 2;

#[derive(Clone, Debug)]
pub struct DraftConfig {
    pub hidden: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub inter: usize,
    pub eps: f32,
    pub theta: f32,
    pub window: usize,
    pub block: usize,
    pub mask_token: u32,
    pub target_layers: Vec<usize>,
    pub conv_group: usize,
    pub rank: usize,
    pub top_k: usize,
}

impl DraftConfig {
    pub fn load(dir: &Path) -> Result<DraftConfig> {
        let p = dir.join("config.json");
        let text = std::fs::read_to_string(&p).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let c: Value = serde_json::from_str(&text).map_err(|e| Error(format!("{}: {e}", p.display())))?;
        let n = |v: &Value, k: &str| -> Result<f64> {
            v.get(k).and_then(Value::as_f64).ok_or_else(|| Error(format!("{}: {k} missing", p.display())))
        };
        let d = c.get("dflash_config").ok_or_else(|| Error("dflash_config missing".into()))?;
        let target_layers = d
            .get("target_layer_ids")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|v| v.as_u64().map(|x| x as usize)).collect())
            .unwrap_or_default();
        if n(d, "conv_kernel_size")? as usize != TAPS {
            return Err(Error("only conv_kernel_size 2 is implemented".into()));
        }
        Ok(DraftConfig {
            hidden: n(&c, "hidden_size")? as usize,
            layers: n(&c, "num_hidden_layers")? as usize,
            heads: n(&c, "num_attention_heads")? as usize,
            kv_heads: n(&c, "num_key_value_heads")? as usize,
            head_dim: n(&c, "head_dim")? as usize,
            inter: n(&c, "intermediate_size")? as usize,
            eps: n(&c, "rms_norm_eps")? as f32,
            theta: c.get("rope_parameters").and_then(|r| r.get("rope_theta")).and_then(Value::as_f64).unwrap_or(1e6)
                as f32,
            window: n(&c, "sliding_window")? as usize,
            block: n(d, "block_size")? as usize,
            mask_token: n(d, "mask_token_id")? as u32,
            target_layers,
            conv_group: n(d, "conv_group_size")? as usize,
            rank: n(d, "selector_rank")? as usize,
            top_k: n(d, "selector_top_k")? as usize,
        })
    }
}

struct DLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    gate: Linear,
    up: Linear,
    down: Linear,
    attn_conv: Linear,
    attn_base: crate::muse::weights::Slice,
    mlp_conv: Linear,
    mlp_base: crate::muse::weights::Slice,
    input_norm: Buffer,
    post_norm: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
}

struct Scratch {
    x: Buffer,
    xn: Buffer,
    coef: Buffer,
    a: Buffer,
    q: Buffer,
    k: Buffer,
    v: Buffer,
    ao: Buffer,
    part: Buffer,
    proj: Buffer,
    ff_g: Buffer,
    ff_u: Buffer,
    ff_a: Buffer,
    tokens: Buffer,
    // context rows
    cx: Buffer,
    cn: Buffer,
    ck: Buffer,
    cv: Buffer,
    // outputs
    logits: Buffer,
    sel: Buffer,
}

/// What a proposal gives: the drafted tokens (the selector's walk) and, per drafted row, the candidates.
pub struct Proposal {
    pub tokens: Vec<u32>,
    /// per drafted row the candidate with the second best score (what a branch of a tree would try)
    pub alts: Vec<u32>,
}

/// The candidates of a proposal: per drafted row the best `top_k` tokens with their logits (best first) and the row's projection, which
/// the selector scores a candidate with after a given token ([`Draft::scores`]).
#[derive(Clone, Default)]
pub struct Lattice {
    pub cands: Vec<Vec<(f32, u32)>>,
    pub proj: Vec<Vec<f32>>,
}

pub struct Draft {
    /// rows of the successor codebook used so far
    /// (cleared above [`SUCC_ROWS_MAX`] entries: a long server life sees most of the vocabulary)
    succ_rows: std::cell::RefCell<std::collections::HashMap<u32, Vec<f32>>>,
    pub cfg: DraftConfig,
    fc: Linear,
    hidden_norm: Buffer,
    norm: Buffer,
    hproj: Linear,
    /// the selector's predecessor and successor codebooks when they are trellis codes (decoded row by row on the CPU)
    selector: Option<(crate::muse::codes::Trellis, crate::muse::codes::Trellis)>,
    layers: Vec<DLayer>,
    s: Scratch,
    /// the attention scratch of the second and later blocks of a block pass over several conversations
    more_parts: Vec<Buffer>,
    slots: usize,
    /// the context of the conversation it continues now
    ctx: Context,
    /// GPU seconds of the passes so far (command buffers' timestamps), for the benchmarks
    pub gpu_s: f64,
    /// GPU seconds of the last head pass (the target's lm_head over the drafted rows)
    pub head_s: f64,
    /// Profiling: when set, `propose` encodes only the kernels of this stage ([`STAGES`]).
    only: std::cell::Cell<Option<&'static str>>,
    // Declared last so Metal no-copy buffers drop and unpin before munmap.
    weights: Weights,
}

/// The draft's context of one conversation: the context rings (K, V) of its layers, the positions they hold, and its
/// last proposal. The draft holds the one of the conversation it continues; the others are kept apart (several
/// sequences, [`Draft::swap_context`]), and a block pass over several conversations takes theirs
/// ([`Draft::propose_blocks`]).
#[derive(Default)]
pub struct Context {
    rings: Vec<(Buffer, Buffer)>,
    /// positions whose context rows are in the ring (the next context row is at this position)
    len: usize,
    /// first committed row still present, accounting for speculative writes too
    start: usize,
    anchor: u32,
    lattice: Lattice,
}

impl Context {
    /// It has no rings yet (a sequence not used yet).
    pub fn is_empty(&self) -> bool {
        self.rings.is_empty()
    }

    /// The positions from `pos` on are gone (a rewind, or a block written from there).
    fn restore(&mut self, pos: usize) {
        self.start = retained_start(self.start, self.len, pos);
        self.len = pos;
    }
}

/// The stages [`Draft::profile`] times one by one.
pub const STAGES: [&str; 13] =
    ["embed", "norm", "coef", "conv", "qkv", "prep", "attn", "o", "gate_up", "silu", "down", "final_norm", "head"];

fn f32s(model: &Model, w: &Weights, name: &str) -> Result<Buffer> {
    model.gpu.buffer_from(&w.floats(name)?).map_err(|e| Error(e.0))
}

/// Refuses a draft model that reads more target layers than the model's rotation buffer holds ([`TARGET_TAPS`] layers of `hidden`).
fn check_taps(n: usize) -> Result<()> {
    if n == 0 || n > TARGET_TAPS {
        return Err(Error(format!("the draft model reads {n} target layers: this engine takes 1 to {TARGET_TAPS}")));
    }
    Ok(())
}

/// Successor codebook rows kept at most (each is `rank` floats).
const SUCC_ROWS_MAX: usize = 8192;

/// Empties a cache of rows that grew past `max` entries (they are read again from the codebook when asked for).
fn bound_cache<V>(rows: &mut std::collections::HashMap<u32, V>, max: usize) {
    if rows.len() > max {
        rows.clear();
    }
}

fn retained_start(start: usize, end: usize, pos: usize) -> usize {
    if (start..=end).contains(&pos) {
        start
    } else {
        pos
    }
}

impl Draft {
    pub fn load(dir: &Path, model: &Model) -> Result<Draft> {
        let cfg = DraftConfig::load(dir)?;
        // the draft model's own overlay (a pack folder with D<l>/ and top/), never the target's
        let overlay = std::env::var_os("MICRINF_DRAFT_OVERLAY_DIR").map(std::path::PathBuf::from);
        let w = Weights::open_with_overlay(dir, overlay.as_deref())?;
        let (h, qd, kd) = (cfg.hidden, cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let groups = h / cfg.conv_group;
        let slots = 4096;
        let b = |n: usize| model.gpu.buffer(n * 2).map_err(|e| Error(e.0));
        let mut layers = Vec::new();
        for i in 0..cfg.layers {
            let p = format!("layers.{i}.");
            layers.push(DLayer {
                q: w.linear(&model.gpu, &format!("{p}self_attn.q_proj"), qd, h)?,
                k: w.linear(&model.gpu, &format!("{p}self_attn.k_proj"), kd, h)?,
                v: w.linear(&model.gpu, &format!("{p}self_attn.v_proj"), kd, h)?,
                o: w.linear(&model.gpu, &format!("{p}self_attn.o_proj"), h, qd)?,
                gate: w.linear(&model.gpu, &format!("{p}mlp.gate_proj"), cfg.inter, h)?,
                up: w.linear(&model.gpu, &format!("{p}mlp.up_proj"), cfg.inter, h)?,
                down: w.linear(&model.gpu, &format!("{p}mlp.down_proj"), h, cfg.inter)?,
                attn_conv: w.linear(
                    &model.gpu,
                    &format!("{p}attention_conv.kernel_projection"),
                    2 * TAPS * groups,
                    h,
                )?,
                attn_base: w.slice(&model.gpu, &format!("{p}attention_conv.base_kernel"))?,
                mlp_conv: w.linear(&model.gpu, &format!("{p}mlp_conv.kernel_projection"), 2 * TAPS * groups, h)?,
                mlp_base: w.slice(&model.gpu, &format!("{p}mlp_conv.base_kernel"))?,
                input_norm: f32s(model, &w, &format!("{p}input_layernorm.weight"))?,
                post_norm: f32s(model, &w, &format!("{p}post_attention_layernorm.weight"))?,
                q_norm: f32s(model, &w, &format!("{p}self_attn.q_norm.weight"))?,
                k_norm: f32s(model, &w, &format!("{p}self_attn.k_norm.weight"))?,
            });
        }
        let nf = cfg.target_layers.len();
        check_taps(nf)?;
        let s = Scratch {
            x: b(BLOCK * h)?,
            xn: b(BLOCK * h)?,
            coef: b(BLOCK * 2 * TAPS * groups)?,
            a: b(BLOCK * h)?,
            q: b(BLOCK * qd)?,
            k: b(BLOCK * kd)?,
            v: b(BLOCK * kd)?,
            ao: b(BLOCK * qd)?,
            part: crate::muse::attention::partial_buffer(&model.gpu, cfg.heads)?,
            proj: b(BLOCK * h)?,
            ff_g: b(BLOCK * cfg.inter)?,
            ff_u: b(BLOCK * cfg.inter)?,
            ff_a: b(BLOCK * cfg.inter)?,
            tokens: model.gpu.buffer(BLOCK * 4)?,
            cx: b(CHUNK * h)?,
            cn: b(CHUNK * h)?,
            ck: b(CHUNK * kd)?,
            cv: b(CHUNK * kd)?,
            logits: model.gpu.buffer(BLOCK * model.cfg.vocab * 4)?,
            sel: b(BLOCK * cfg.rank)?,
        };
        let selector = if dir.join("selector.safetensors").is_file() {
            let f = dir.join("selector.safetensors");
            Some((
                crate::muse::codes::read_converted(&f, "candidate_selector.predecessor_codebook")?,
                crate::muse::codes::read_converted(&f, "candidate_selector.successor_codebook")?,
            ))
        } else {
            None
        };
        let ring = cfg.kv_heads * slots * cfg.head_dim * 2;
        let rings = (0..layers.len()).map(|_| Ok((model.gpu.buffer(ring)?, model.gpu.buffer(ring)?)));
        let ctx = Context { rings: rings.collect::<Result<Vec<_>>>()?, ..Default::default() };
        Ok(Draft {
            succ_rows: Default::default(),
            selector,
            fc: w.linear(&model.gpu, "fc", h, nf * h)?,
            hidden_norm: f32s(model, &w, "hidden_norm.weight")?,
            norm: f32s(model, &w, "norm.weight")?,
            hproj: w.linear(&model.gpu, "candidate_selector.hidden_projection", cfg.rank, h)?,
            layers,
            s,
            more_parts: Vec::new(),
            slots,
            ctx,
            gpu_s: 0.0,
            head_s: 0.0,
            only: std::cell::Cell::new(None),
            weights: w,
            cfg,
        })
    }

    pub fn reset(&mut self) {
        self.ctx.len = 0;
        self.ctx.start = 0;
    }

    /// Makes the attention scratch of block passes over up to `n` conversations now (not at the first such pass).
    pub fn reserve_blocks(&mut self, model: &Model, n: usize) -> Result<()> {
        while self.more_parts.len() + 1 < n {
            let part = crate::muse::attention::partial_buffer(&model.gpu, self.cfg.heads)?;
            // SAFETY: a new buffer no pass uses yet; no other view
            unsafe { part.as_mut_slice::<u8>().fill(0) };
            self.more_parts.push(part);
        }
        Ok(())
    }

    /// The candidates of the last proposal of the conversation it continues.
    pub fn lattice(&self) -> &Lattice {
        &self.ctx.lattice
    }

    /// An empty context for another conversation: rings of the same size, no positions.
    pub fn new_context(&self, model: &Model) -> Result<Context> {
        let bytes = self.cfg.kv_heads * self.slots * self.cfg.head_dim * 2;
        let rings = (0..self.layers.len())
            .map(|_| Ok((model.gpu.buffer(bytes)?, model.gpu.buffer(bytes)?)))
            .collect::<Result<Vec<_>>>()?;
        for (k, v) in &rings {
            // SAFETY: new buffers no pass uses yet; no other view (the pages are in memory before a pass writes them)
            unsafe {
                k.as_mut_slice::<u8>().fill(0);
                v.as_mut_slice::<u8>().fill(0);
            }
        }
        Ok(Context { rings, ..Default::default() })
    }

    /// Exchanges the draft's context with `c` (the handles of the rings, no copies): the draft then continues `c`'s
    /// conversation, and `c` holds the one it had.
    pub fn swap_context(&mut self, c: &mut Context) {
        std::mem::swap(&mut self.ctx, c);
    }

    /// The context of the conversation it continues, taken out (the draft holds an empty one until
    /// [`Draft::put_context`]): a block pass over several conversations takes all of theirs at once.
    pub fn take_context(&mut self) -> Context {
        std::mem::take(&mut self.ctx)
    }

    /// Whether the context of the conversation it continues has its rings ([`Draft::new_context`]).
    pub fn has_context(&self) -> bool {
        !self.ctx.is_empty()
    }

    /// Gives back the context [`Draft::take_context`] took.
    pub fn put_context(&mut self, c: Context) {
        self.ctx = c;
    }

    pub(super) fn restore(&mut self, pos: usize) {
        self.ctx.restore(pos);
    }
}

fn bf16(b: &[u8], i: usize) -> f32 {
    f32::from_bits((u16::from_le_bytes([b[2 * i], b[2 * i + 1]]) as u32) << 16)
}

impl Draft {
    /// GPU seconds of one block pass of `rows - 1` drafts at position `pos` per stage ([`STAGES`], the head pass last), the whole pass
    /// (blocks, head), and the wall seconds of the whole `propose` (the CPU walk of the selector included). Outputs of the staged
    /// passes are garbage.
    pub fn profile(
        &mut self,
        model: &mut Model,
        anchor: u32,
        pos: usize,
        drafts: usize,
    ) -> Result<(Vec<(&'static str, f64)>, f64, f64)> {
        let (g0, t0) = (self.gpu_s, std::time::Instant::now());
        self.propose(model, anchor, pos, drafts)?;
        let head = self.head_s;
        let (wall, whole) = (t0.elapsed().as_secs_f64(), self.gpu_s - g0);
        let mut out = Vec::new();
        for st in STAGES {
            self.only.set(Some(st));
            let g = self.gpu_s;
            let r = self.propose(model, anchor, pos, drafts);
            self.only.set(None);
            r?;
            out.push((st, if st == "head" { head } else { self.gpu_s - g }));
        }
        Ok((out, whole, wall))
    }

    /// The selector's scores of the candidates of drafted row `i` after the token `prev`: logit + `<pred[prev] * proj_i, succ[c]>`.
    pub fn scores(&self, lat: &Lattice, i: usize, prev: u32) -> Result<Vec<f32>> {
        let r = self.cfg.rank;
        // a codebook row as bf16 values: from the bf16 table, or decoded from the trellis codes
        let book = |t: Option<&crate::muse::codes::Trellis>, name: &str, id: usize| -> Result<Vec<f32>> {
            Ok(match t {
                Some(t) => t.weight_row(id).iter().map(|&v| crate::muse::codes::round_bf16(v as f32)).collect(),
                None => {
                    let table = self.weights.bytes(name)?;
                    (0..r).map(|j| bf16(table, id * r + j)).collect()
                }
            })
        };
        let (pred, succ) = (self.selector.as_ref().map(|s| &s.0), self.selector.as_ref().map(|s| &s.1));
        let p = book(pred, "candidate_selector.predecessor_codebook", prev as usize)?;
        let w: Vec<f32> = p.iter().zip(&lat.proj[i]).map(|(a, b)| a * b).collect();
        let mut rows = self.succ_rows.borrow_mut();
        bound_cache(&mut rows, SUCC_ROWS_MAX);
        lat.cands[i]
            .iter()
            .map(|&(unary, c)| {
                if let std::collections::hash_map::Entry::Vacant(e) = rows.entry(c) {
                    e.insert(book(succ, "candidate_selector.successor_codebook", c as usize)?);
                }
                Ok(unary + w.iter().zip(&rows[&c]).map(|(a, b)| a * b).sum::<f32>())
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewinds_keep_only_surviving_context() {
        let start = 9000 - 4096;
        assert_eq!(super::retained_start(start, 9000, 8000), start);
        assert_eq!(super::retained_start(start, 9000, 3000), 3000);
        assert_eq!(super::retained_start(0, 0, 3000), 3000);
        assert_eq!(super::retained_start(2000, 3000, 4000), 4000);
    }

    #[test]
    fn a_cache_of_rows_is_bounded() {
        let mut rows: std::collections::HashMap<u32, Vec<f32>> = (0..10).map(|i| (i, vec![0.0; 4])).collect();
        bound_cache(&mut rows, 10);
        assert_eq!(rows.len(), 10, "at the bound it stays");
        rows.insert(10, vec![]);
        bound_cache(&mut rows, 10);
        assert!(rows.is_empty(), "past it, it starts again");
    }

    #[test]
    fn a_draft_reading_too_many_target_layers_is_refused() {
        assert!(check_taps(5).is_ok() && check_taps(1).is_ok());
        assert!(check_taps(0).is_err());
        let e = check_taps(6).unwrap_err();
        assert!(e.0.contains("6 target layers"), "{e:?}");
    }
}
