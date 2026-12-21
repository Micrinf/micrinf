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
    kcache: Buffer,
    vcache: Buffer,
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
    /// of the last proposal
    pub lattice: Lattice,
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
    slots: usize,
    /// positions whose context rows are in the ring (the next context row is at this position)
    pub ctx_len: usize,
    /// First committed row still present, accounting for speculative writes too.
    ctx_start: usize,
    anchor: u32,
    /// GPU seconds of the passes so far (command buffers' timestamps), for the benchmarks
    pub gpu_s: f64,
    /// GPU seconds of the last head pass (the target's lm_head over the drafted rows)
    pub head_s: f64,
    /// Profiling: when set, `propose` encodes only the kernels of this stage ([`STAGES`]).
    only: std::cell::Cell<Option<&'static str>>,
    // Declared last so Metal no-copy buffers drop and unpin before munmap.
    weights: Weights,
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
        let w = Weights::open(dir)?;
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
                kcache: model.gpu.buffer(cfg.kv_heads * slots * cfg.head_dim * 2)?,
                vcache: model.gpu.buffer(cfg.kv_heads * slots * cfg.head_dim * 2)?,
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
        Ok(Draft {
            lattice: Lattice::default(),
            succ_rows: Default::default(),
            selector,
            fc: w.linear(&model.gpu, "fc", h, nf * h)?,
            hidden_norm: f32s(model, &w, "hidden_norm.weight")?,
            norm: f32s(model, &w, "norm.weight")?,
            hproj: w.linear(&model.gpu, "candidate_selector.hidden_projection", cfg.rank, h)?,
            layers,
            s,
            slots,
            ctx_len: 0,
            ctx_start: 0,
            anchor: 0,
            gpu_s: 0.0,
            head_s: 0.0,
            only: std::cell::Cell::new(None),
            weights: w,
            cfg,
        })
    }

    pub fn reset(&mut self) {
        self.ctx_len = 0;
        self.ctx_start = 0;
    }

    pub(super) fn restore(&mut self, pos: usize) {
        self.ctx_start = retained_start(self.ctx_start, self.ctx_len, pos);
        self.ctx_len = pos;
    }

    /// Appends the context rows of `rows` committed target positions (`pos0..`): their captured features are the
    /// first `rows` rows of `feats` (`model.features()`).
    pub fn push_context(&mut self, model: &mut Model, feats: &Buffer, rows: usize, pos0: usize) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (cfg, s) = (&self.cfg, &self.s);
        let (pipes, params) = (&model.pipes, &mut model.params);
        params.reset();
        let eps = params.f32s(&[cfg.eps])?;
        let dn = params.u32s(&[rows as u32, 0, cfg.hidden as u32, 0])?;
        let qk = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos0 as u32, self.slots as u32, 0, cfg.kv_heads as u32] {
                bytes.extend(x.to_le_bytes());
            }
            for x in [cfg.eps, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            params.put(&bytes)?
        };
        model
            .gpu
            .run_concurrent(|enc| {
                self.fc.apply(enc, pipes, params, feats.into(), (&s.cx).into(), rows, false)?;
                enc.barrier();
                enc.dispatch(
                    &pipes.rms_norm,
                    &[(&s.cx).into(), (&self.hidden_norm).into(), (&s.cn).into(), params.at(dn), params.at(eps)],
                    [rows * 256, 1, 1],
                    [256, 1, 1],
                )
                .map_err(|e| Error(e.0))?;
                enc.barrier();
                for l in &self.layers {
                    l.k.apply(enc, pipes, params, (&s.cn).into(), (&s.ck).into(), rows, false)?;
                    l.v.apply(enc, pipes, params, (&s.cn).into(), (&s.cv).into(), rows, false)?;
                    enc.barrier();
                    enc.dispatch(
                        &pipes.draft_qk,
                        &[
                            (&s.ck).into(),
                            (&s.ck).into(),
                            (&s.cv).into(),
                            (&l.q_norm).into(),
                            (&l.k_norm).into(),
                            (&l.kcache).into(),
                            (&l.vcache).into(),
                            params.at(qk),
                        ],
                        [rows * 128, cfg.kv_heads, 1],
                        [128, 1, 1],
                    )
                    .map_err(|e| Error(e.0))?;
                    enc.barrier();
                }
                Ok(())
            })
            .map_err(|e| Error(e.0))?;
        self.restore(pos0);
        self.ctx_len = pos0 + rows;
        self.ctx_start = self.ctx_start.max(self.ctx_len.saturating_sub(self.slots));
        Ok(())
    }

    /// One block pass for `anchor` at position `pos` (the context must reach `pos - 1`): the first `drafts` drafted
    /// tokens.
    pub fn propose(&mut self, model: &mut Model, anchor: u32, pos: usize, drafts: usize) -> Result<Proposal> {
        let rows = drafts + 1;
        self.restore(pos);
        self.ctx_start = self.ctx_start.max((pos + rows).saturating_sub(self.slots));
        // Keep the original window on an intact prefix, including the first block.
        let window = if self.ctx_start == 0 { self.cfg.window } else { self.cfg.window.min(pos + 1 - self.ctx_start) };
        self.anchor = anchor;
        let (cfg, s) = (&self.cfg, &self.s);
        let h = cfg.hidden;
        let (qd, kd) = (cfg.heads * cfg.head_dim, cfg.kv_heads * cfg.head_dim);
        let groups = h / cfg.conv_group;
        // SAFETY: the GPU is idle (every pass is waited for); no other view of the buffer
        unsafe {
            let t = s.tokens.as_mut_slice::<u32>();
            t[0] = anchor;
            t[1..rows].fill(cfg.mask_token);
        }
        let (pipes, params) = (&model.pipes, &mut model.params);
        params.reset();
        let eps = params.f32s(&[cfg.eps])?;
        let dh = params.u32s(&[rows as u32, 0, h as u32, 0])?;
        let draw = params.u32s(&[rows as u32, 0, h as u32, 1])?;
        let dconv = |p: &mut Params, side: u32, acc: u32| {
            p.u32s(&[
                rows as u32,
                h as u32,
                cfg.conv_group as u32,
                groups as u32,
                side,
                BLOCK as u32,
                acc,
                (2 * TAPS * groups) as u32,
            ])
        };
        let (c0, c1, c0a, c1a) =
            (dconv(params, 0, 0)?, dconv(params, 1, 1)?, dconv(params, 0, 0)?, dconv(params, 1, 1)?);
        let qk = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos as u32, self.slots as u32, cfg.heads as u32, cfg.kv_heads as u32] {
                bytes.extend(x.to_le_bytes());
            }
            for x in [cfg.eps, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(0u32.to_le_bytes());
            params.put(&bytes)?
        };
        let at = {
            let mut bytes = Vec::new();
            for x in [rows as u32, pos as u32, window as u32, self.slots as u32, cfg.heads as u32, cfg.kv_heads as u32]
            {
                bytes.extend(x.to_le_bytes());
            }
            for x in [(cfg.head_dim as f32).powf(-0.5), cfg.eps, 1.0f32, cfg.theta] {
                bytes.extend(x.to_le_bytes());
            }
            bytes.extend(3u32.to_le_bytes());
            params.put(&bytes)?
        };
        let nff = params.u32s(&[(rows * cfg.inter) as u32])?;
        let model_gpu = &model.gpu;
        // the raw embedding rows (the table's three tensors in the order of the kernels' arguments)
        let (embed_pipe, [e0, e1, e2]) = match &model.embed.fmt {
            crate::muse::weights::Format::Trellis { words, scale, signs, .. } => {
                let t = pipes.trellis.as_ref().ok_or_else(|| Error("no trellis pipelines".into()))?;
                (&t.embed, [words.arg(), scale.arg(), signs.arg()])
            }
            _ => return Err(Error("the embedding must be trellis codes".into())),
        };
        let on = |st: &str| self.only.get().is_none_or(|o| o == st);
        let ran = model_gpu
            .run_concurrent(|enc| {
                let e = |x: Result<()>| x;
                if on("embed") {
                    e(enc.dispatch(
                        embed_pipe,
                        &[(&s.tokens).into(), e0, e1, e2, (&s.x).into(), params.at(draw), params.at(eps)],
                        [rows * 256, 1, 1],
                        [256, 1, 1],
                    ))?;
                }
                // concurrent encoding: a barrier before every kernel that reads what the one before it wrote (q, k, v and gate, up are independent)
                enc.barrier();
                let norm = |st: &str, w: &Buffer, x: &Buffer, out: &Buffer, params: &Params| -> Result<()> {
                    if !on(st) {
                        return Ok(());
                    }
                    e(enc.dispatch(
                        &pipes.rms_norm,
                        &[x.into(), w.into(), out.into(), params.at(dh), params.at(eps)],
                        [rows * 256, 1, 1],
                        [256, 1, 1],
                    ))?;
                    enc.barrier();
                    Ok(())
                };
                let conv = |x: &Buffer,
                            base: &crate::muse::weights::Slice,
                            out: &Buffer,
                            d: usize,
                            params: &Params|
                 -> Result<()> {
                    if !on("conv") {
                        return Ok(());
                    }
                    let args: [Arg; 5] = [x.into(), (&s.coef).into(), base.arg(), out.into(), params.at(d)];
                    e(enc.dispatch(&pipes.grouped_conv, &args, [(rows * h).next_multiple_of(256), 1, 1], [256, 1, 1]))?;
                    enc.barrier();
                    Ok(())
                };
                let _ = (qd, kd);
                for l in &self.layers {
                    // attention
                    norm("norm", &l.input_norm, &s.x, &s.xn, params)?;
                    if on("coef") {
                        l.attn_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.xn, &l.attn_base, &s.a, c0, params)?;
                    if on("qkv") {
                        l.q.apply(enc, pipes, params, (&s.a).into(), (&s.q).into(), rows, false)?;
                        l.k.apply(enc, pipes, params, (&s.a).into(), (&s.k).into(), rows, false)?;
                        l.v.apply(enc, pipes, params, (&s.a).into(), (&s.v).into(), rows, false)?;
                    }
                    enc.barrier();
                    if on("prep") {
                        e(enc.dispatch(
                            &pipes.draft_qk,
                            &[
                                (&s.q).into(),
                                (&s.k).into(),
                                (&s.v).into(),
                                (&l.q_norm).into(),
                                (&l.k_norm).into(),
                                (&l.kcache).into(),
                                (&l.vcache).into(),
                                params.at(qk),
                            ],
                            [rows * 128, cfg.heads + cfg.kv_heads, 1],
                            [128, 1, 1],
                        ))?;
                    }
                    enc.barrier();
                    if on("attn") {
                        e(crate::muse::attention::attention(
                            enc,
                            pipes,
                            params,
                            (
                                (&s.q).into(),
                                (&l.kcache).into(),
                                (&l.vcache).into(),
                                (&s.q).into(),
                                (&s.ao).into(),
                                &s.part,
                            ),
                            [(&l.kcache).into(), (&l.kcache).into(), (&l.vcache).into(), (&l.vcache).into()],
                            crate::muse::kv::KvMode::Bf16,
                            at,
                            rows,
                            cfg.heads,
                            cfg.kv_heads,
                        ))?;
                    }
                    enc.barrier();
                    if on("o") {
                        l.o.apply(enc, pipes, params, (&s.ao).into(), (&s.proj).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.proj, &l.attn_base.at(TAPS * h * 2), &s.x, c1, params)?;
                    // mlp
                    norm("norm", &l.post_norm, &s.x, &s.xn, params)?;
                    if on("coef") {
                        l.mlp_conv.apply(enc, pipes, params, (&s.xn).into(), (&s.coef).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.xn, &l.mlp_base, &s.a, c0a, params)?;
                    if on("gate_up") {
                        l.gate.apply(enc, pipes, params, (&s.a).into(), (&s.ff_g).into(), rows, false)?;
                        l.up.apply(enc, pipes, params, (&s.a).into(), (&s.ff_u).into(), rows, false)?;
                    }
                    enc.barrier();
                    if on("silu") {
                        e(enc.dispatch(
                            &pipes.silu_mul,
                            &[(&s.ff_g).into(), (&s.ff_u).into(), (&s.ff_a).into(), params.at(nff)],
                            [(rows * cfg.inter).next_multiple_of(256), 1, 1],
                            [256, 1, 1],
                        ))?;
                    }
                    enc.barrier();
                    if on("down") {
                        l.down.apply(enc, pipes, params, (&s.ff_a).into(), (&s.proj).into(), rows, false)?;
                    }
                    enc.barrier();
                    conv(&s.proj, &l.mlp_base.at(TAPS * h * 2), &s.x, c1a, params)?;
                }
                norm("final_norm", &self.norm, &s.x, &s.xn, params)?;
                Ok(())
            })
            .map_err(|e| Error(e.0))?;
        self.gpu_s += ran.seconds;
        if self.only.get().is_some() {
            return Ok(Proposal { tokens: vec![], alts: vec![] });
        }
        self.select(model, rows)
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

    /// The head over the drafted rows (rows 1.. of the block), their top candidates, and the selector's walk.
    fn select(&mut self, model: &mut Model, rows: usize) -> Result<Proposal> {
        let n = rows - 1;
        let (cfg, s) = (&self.cfg, &self.s);
        let (pipes, params) = (&model.pipes, &mut model.params);
        let first = Arg { buf: &s.xn, offset: cfg.hidden * 2 };
        let ran = model
            .gpu
            .run_concurrent(|enc| {
                model.head.apply(enc, pipes, params, first, (&s.logits).into(), n, true)?;
                self.hproj.apply(enc, pipes, params, first, (&s.sel).into(), n, false)
            })
            .map_err(|e| Error(e.0))?;
        self.head_s = ran.seconds;
        self.gpu_s += ran.seconds;
        let vocab = model.cfg.vocab;
        // SAFETY: the pass that wrote the buffers has completed
        let (logits, sel) = unsafe { (s.logits.as_slice::<f32>(), s.sel.as_slice::<u16>()) };
        let (k, r) = (cfg.top_k, cfg.rank);
        let mut lat = Lattice::default();
        for i in 0..n {
            let row = &logits[i * vocab..(i + 1) * vocab];
            // the k best (value, id), sorted descending
            let mut best: Vec<(f32, u32)> = Vec::with_capacity(k + 1);
            let mut floor = f32::NEG_INFINITY;
            for (id, &v) in row.iter().enumerate() {
                if v > floor || best.len() < k {
                    let at = best.partition_point(|&(b, _)| b >= v);
                    best.insert(at, (v, id as u32));
                    if best.len() > k {
                        best.pop();
                    }
                    if best.len() == k {
                        floor = best[k - 1].0;
                    }
                }
            }
            lat.cands.push(best);
            lat.proj.push((0..r).map(|j| f32::from_bits((sel[i * r + j] as u32) << 16)).collect());
        }
        let (mut prev, mut out, mut alts) = (self.anchor, Vec::with_capacity(n), Vec::with_capacity(n));
        for i in 0..n {
            let best = &lat.cands[i];
            let (mut top, mut top_score) = (best[0].1, f32::NEG_INFINITY);
            let (mut second, mut second_score) = (best[0].1, f32::NEG_INFINITY);
            for (&(_, c), x) in best.iter().zip(self.scores(&lat, i, prev)?) {
                if x > top_score {
                    (second, second_score) = (top, top_score);
                    (top, top_score) = (c, x);
                } else if x > second_score {
                    (second, second_score) = (c, x);
                }
            }
            alts.push(second);
            out.push(top);
            prev = top;
        }
        self.lattice = lat;
        Ok(Proposal { tokens: out, alts })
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
