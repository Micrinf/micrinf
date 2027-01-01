// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B decode engine on CUDA: the layer order, weights and state of the Metal engine
//! (crates/engine/metal/src/run/mod.rs) with the CUDA kernels of kernels/. One decode step is one
//! CUDA graph, captured once per step variant (conv-state parity, sparse attention, group completed) and replayed;
//! everything that changes per token (position, KV length, embedding row, n-gram row, the experts the router picks)
//! lives in device buffers.
//!
//! Expert residency: [`Residency::Resident`] keeps every expert record in device memory (Jetson Thor: unified memory).
//! The offload strategy (RTX 3080: VRAM slots + pinned host store + CPU experts) is a later phase; it plugs in where
//! `enc_moe` reads the per-layer record table.
//!
//! This file holds the engine's options, buffers and state and what every pass shares; the passes are in the other files
//! of this folder (open, decode, verify, batch, merged, prefill), the operations in ops/, the weights in weights/.

pub mod batch;
mod decode;
pub mod merged;
mod open;
pub(crate) mod prefill;
pub(crate) mod verify;

pub(crate) use std::collections::HashMap;
pub(crate) use std::os::unix::fs::FileExt;
pub(crate) use std::path::PathBuf;
pub(crate) use std::time::Instant;

pub use crate::context::pages::{kv_bytes_per_token, KvCache};
pub(crate) use crate::device::cuda::{launch, Cuda, DevBuf, Event, Graph, HostBuf};
pub(crate) use crate::params::*;
pub(crate) use crate::safetensors::SafeTensors;
pub(crate) use crate::util::{as_bytes, f16_to_f32, f32_to_f16, Error, Result};
pub(crate) use crate::weights::ngram::NGram;
pub(crate) use crate::weights::store::Plan;
pub(crate) use crate::weights::store::{self, LayerExperts};
pub(crate) use micrinf_engine_common::model::Config;
// The sizes of the model (common/src/model.rs). TOPK is the candidates the lm_head top-k pass keeps per block of BLOCK
// rows, not the experts a token uses (PER_TOKEN).
pub(crate) use micrinf_engine_common::model::{
    BLOCK, DK, DV, EXPERTS, H, HC, HD, HL, ID, INTER, KG, NH, NK, NKV, NV, PER_TOKEN, RATIO, TOPK,
};

// Widths made of those sizes (elements per row of the activation buffers; the kernels' strides).
/// Query heads together (the attention output, and the width of the o_proj input).
pub(crate) const Q_DIM: usize = NH * HD;
/// The q projection with its output gate.
pub(crate) const QG_DIM: usize = 2 * Q_DIM;
/// K and V of one token.
pub(crate) const KV_DIM: usize = 2 * NKV * HD;
/// Indexer heads (the kernels idx_q, pf_idx_q: one block each).
pub(crate) const IDX_HEADS: usize = micrinf_engine_common::model::IH;
/// Indexer queries of a token, and with its key (one projection).
pub(crate) const IQ_DIM: usize = IDX_HEADS * ID;
pub(crate) const IQK_DIM: usize = IQ_DIM + ID;
/// DeltaNet: q (or k) of all key heads, v (or z) of all value heads, the q k v the convolution runs on, and q k v z
/// as one projection.
pub(crate) const DN_QK: usize = NK * DK;
pub(crate) const DN_V: usize = NV * DV;
pub(crate) const DN_CONV: usize = 2 * DN_QK + DN_V;
pub(crate) const DN_QKVZ: usize = DN_CONV + DN_V;
/// DeltaNet b and a (beta and the decay input) of all value heads.
pub(crate) const DN_BA: usize = 2 * NV;
/// Rows of the router GEMM: the experts and the shared expert's gate, rounded up to rows of 4.
pub(crate) const ROUTER_ROWS: usize = (EXPERTS + 1).next_multiple_of(4);

// What the files of the passes and operations name through this module.
pub use crate::context::ckpt::{KvSrc, Snapshot};
pub use crate::context::pages::{KvPoolInfo, Region, KV_PAGE};
pub(crate) use crate::context::resize::{KvElastic, KV_STEP};
pub(crate) use crate::context::{pages, seq, swap};
pub(crate) use crate::draft::mtp;
pub(crate) use crate::offload::offload::{offload_pass_max, Off, PF_CPU_MAX, REBALANCE_FIRST};
pub(crate) use crate::ops::dense::tr_chunks;
pub(crate) use crate::ops::head;
pub use crate::weights::dense::lm_head_full_env;
pub(crate) use crate::weights::dense::*;
pub use crate::weights::store::upload_inst3;
/// Repetition guard, host side: micrinf-engine's DRY penalty lists and loop stop, as is (ops/head.rs writes the
/// lists for the kernels pen_topk / pen_argmax).
pub use micrinf_engine_common::repeat;
/// Script-switch penalty, host side: micrinf-engine's text state of the response, as is (which rows penalize the
/// Latin-initial tokens; the kernels pen_topk / pen_argmax apply it).
pub(crate) use micrinf_engine_common::script;

/// Paths and sizes (the fields of micrinf-engine's `EngineOpts` the server sets, plus CUDA options).
#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub model_dir: PathBuf,
    /// expert store (default `model_dir`/d4p-rows4)
    pub store: Option<PathBuf>,
    /// directory for derived files (the KV swap files by default)
    pub cache_dir: Option<PathBuf>,
    /// KV capacity in tokens (preallocated)
    pub capacity: usize,
    /// `capacity` is the default the caller took from [`crate::offload::policy::default_context`] (only changes the log)
    pub capacity_auto: bool,
    /// kept for option compatibility with the Metal engine (unused)
    pub concurrent: bool,
    /// replay each step variant as a captured CUDA graph (false: launch the kernels every token)
    pub icb: bool,
    /// rows per prefill chunk (0: prompts run as decode steps); needs cuBLAS
    pub prefill_rows: usize,
    /// max MTP drafts per cycle (0: off; at most 3)
    pub mtp: usize,
    pub kv_cache: KvCache,
    pub residency: Residency,
    /// text bytes of every token id (from the tokenizer), for the script-switch penalty (None: off)
    pub token_bytes: Option<TokenBytes>,
    /// sequences (conversations held at once, context/seq.rs; 1: the single-stream engine; 0: by the strategy)
    pub seqs: usize,
    /// KV pool of the sequences in tokens (0: sequences x capacity)
    pub kv_pool: usize,
    /// Muse Glimmer: the DFlash2 draft's folder (speculative decoding; None: off). Qwen4 ignores it.
    pub dflash: Option<PathBuf>,
    /// the full-vocabulary lm_head (`lm_head_full`, identity vocabulary map: the "global" language mode) instead of
    /// vocabulary A's (`lm_head`, the "korean" mode); models that carry both heads (MICRINF_LM_HEAD=full)
    pub lm_head_full: bool,
}

/// Text bytes of every token id (byte-level BPE: a token can hold part of a character).
#[derive(Clone)]
pub struct TokenBytes(pub std::sync::Arc<Vec<Vec<u8>>>);

impl TokenBytes {
    /// From a Hugging Face `tokenizer.json` without the tokenizer library (the development driver; the server takes
    /// them from its tokenizer): the byte-level BPE vocabulary decoded through GPT-2's byte <-> character table, added
    /// tokens as written. The same bytes as micrinf-server's `Tok::token_bytes`.
    pub fn from_tokenizer_json(path: &std::path::Path) -> Result<TokenBytes> {
        let bad = |what: &str| Error(format!("{}: {what}", path.display()));
        let text = std::fs::read_to_string(path).map_err(|e| bad(&e.to_string()))?;
        let j: serde_json::Value = serde_json::from_str(&text).map_err(|e| bad(&e.to_string()))?;
        let mut byte = HashMap::new();
        let mut n = 0;
        for b in 0..=255u8 {
            let printable = matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            let c = if printable { b as u32 } else { 256 + n };
            n += !printable as u32;
            byte.insert(char::from_u32(c).unwrap(), b);
        }
        let mut ids: Vec<Vec<u8>> = Vec::new();
        let mut set = |id: usize, b: Vec<u8>| {
            if ids.len() <= id {
                ids.resize(id + 1, Vec::new());
            }
            ids[id] = b;
        };
        let vocab = j["model"]["vocab"].as_object().ok_or_else(|| bad("no model.vocab"))?;
        for (t, id) in vocab {
            let id = id.as_u64().ok_or_else(|| bad("vocab id"))? as usize;
            let mut out = Vec::with_capacity(t.len());
            for c in t.chars() {
                match byte.get(&c) {
                    Some(&b) => out.push(b),
                    None => out.extend_from_slice(c.encode_utf8(&mut [0; 4]).as_bytes()),
                }
            }
            set(id, out);
        }
        for a in j["added_tokens"].as_array().into_iter().flatten() {
            if let (Some(id), Some(c)) = (a["id"].as_u64(), a["content"].as_str()) {
                set(id as usize, c.as_bytes().to_vec());
            }
        }
        Ok(TokenBytes(std::sync::Arc::new(ids)))
    }
}

impl std::fmt::Debug for TokenBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenBytes({} tokens)", self.0.len())
    }
}

/// Where the routed-expert records live.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    /// every record in device memory (Thor)
    Resident,
    /// records in pinned host memory, LRU slot pools in VRAM, part of the misses on the CPU (RTX 30xx; offload/offload.rs)
    Offload,
}

impl EngineOpts {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        EngineOpts {
            model_dir: model_dir.into(),
            store: None,
            cache_dir: default_cache_dir(),
            capacity: 131072,
            capacity_auto: false,
            concurrent: true,
            icb: std::env::var("MICRINF_CUDA_GRAPH").map(|v| v != "0").unwrap_or(true),
            prefill_rows: std::env::var("MICRINF_PREFILL_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(4096),
            mtp: DEFAULT_MTP,
            kv_cache: KvCache::default(),
            // MICRINF_RESIDENCY=offload|resident; default: offload on discrete GPUs (decided at start, see Engine::new)
            residency: match std::env::var("MICRINF_RESIDENCY").as_deref() {
                Ok("offload") => Residency::Offload,
                _ => Residency::Resident,
            },
            token_bytes: None,
            seqs: 1,
            kv_pool: 0,
            dflash: None,
            lm_head_full: lm_head_full_env(),
        }
    }
    pub fn weights_dir(&self) -> PathBuf {
        self.model_dir.clone()
    }
}

pub fn default_cache_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").filter(|h| !h.is_empty()).map(|h| PathBuf::from(h).join(".cache/micrinf"))
}

/// Default MTP drafts per cycle (speculative decoding with the MTP head; 0: off).
pub const DEFAULT_MTP: usize = 1;

pub(crate) const PEN_HEAD: usize = 8;

/// rows with a script-switch flag (rows past it: never penalized)
pub(crate) const SCR_ROWS: usize = 8;
/// words of the header of act.scr: B, the SCR_ROWS row flags, F, Fw, the allowed groups, the SCR_ROWS row masks
pub(crate) const SCR_HEAD: usize = 4 + 2 * SCR_ROWS;
/// word of the first row mask in act.scr
pub(crate) const SCR_MASKS: usize = 4 + SCR_ROWS;
/// words of a batch row's scr: the header and the Latin-initial bitmap over vocabulary A (the token groups are
/// act.scr's, shared by all rows)
pub(crate) fn scr_row_words(vocab_a: usize) -> usize {
    SCR_HEAD + vocab_a.div_ceil(32)
}
/// words of act.scr: a row's, then the token groups (4 bits each) over vocabulary A
pub(crate) fn scr_words(vocab_a: usize) -> usize {
    scr_row_words(vocab_a) + vocab_a.div_ceil(8)
}

pub(crate) struct LayerState {
    /// DeltaNet state slots (current: Engine::scur) and conv state slots (current: Engine::ccur)
    pub(crate) st: Option<Vec<DevBuf>>,
    pub(crate) conv: Option<Vec<DevBuf>>,
    pub(crate) kc: Option<DevBuf>,
    pub(crate) vc: Option<DevBuf>,
    pub(crate) ik: Option<DevBuf>,
    pub(crate) kg: Option<DevBuf>,
}

pub(crate) struct Act {
    pub(crate) hx: DevBuf,
    pub(crate) hn: DevBuf,
    pub(crate) bip: DevBuf,
    pub(crate) act: DevBuf,
    pub(crate) dn: DevBuf,
    pub(crate) mixed: DevBuf,
    pub(crate) inj: DevBuf,
    pub(crate) qkvz: DevBuf,
    /// gated-norm DeltaNet outputs (fp16) and their 16-value chunk sums (f32)
    pub(crate) gx: DevBuf,
    pub(crate) gxs: DevBuf,
    pub(crate) ba: DevBuf,
    pub(crate) o: DevBuf,
    pub(crate) qg: DevBuf,
    pub(crate) kv: DevBuf,
    pub(crate) qk: DevBuf,
    pub(crate) q: DevBuf,
    pub(crate) og: DevBuf,
    pub(crate) iq: DevBuf,
    pub(crate) sc: DevBuf,
    pub(crate) toks: DevBuf,
    pub(crate) part: DevBuf,
    pub(crate) rl: DevBuf,
    pub(crate) idx: DevBuf,
    pub(crate) w: DevBuf,
    pub(crate) xr: DevBuf,
    pub(crate) gu: DevBuf,
    pub(crate) y: DevBuf,
    pub(crate) sgu: DevBuf,
    pub(crate) sh: DevBuf,
    pub(crate) knr: DevBuf,
    pub(crate) kn: DevBuf,
    pub(crate) qn: DevBuf,
    pub(crate) val: DevBuf,
    pub(crate) gv: DevBuf,
    pub(crate) gvn: DevBuf,
    /// PLE conv state slots (current: Engine::ccur)
    pub(crate) ple: Vec<DevBuf>,
    pub(crate) logits: DevBuf,
    pub(crate) cand: DevBuf,
    pub(crate) cand_vals: DevBuf,
    pub(crate) out: DevBuf,
    /// per pass row r < RM: prm i32 x 8 at 32 r | embedding rows fp16 [H] at INP_EMB_ROW | n-gram rows at INP_EMB |
    /// state pointer table rows at INP_TAB
    pub(crate) inp: DevBuf,
    pub(crate) vmap: DevBuf,
    pub(crate) pen: DevBuf,
    /// script-switch and foreign-script penalties: B (f32 bits), SCR_ROWS row flags, F and Fw (f32 bits), the allowed
    /// groups, SCR_ROWS row group masks, then (static) the Latin-initial bitmap and the token groups (4 bits each)
    /// over vocabulary A
    pub(crate) scr: DevBuf,
    /// banned tokens and DRY penalty lists (ops/head.rs)
    pub(crate) gd: DevBuf,
    /// 0..V (exact lm_head mode: every row from the rescoring weights)
    pub(crate) iota: Option<DevBuf>,
}

/// max rows of one pass of one sequence (decode 1, speculative verify k + 1)
pub(crate) const RM: usize = 4;

/// max rows of a batched decode pass (one row per sequence, run/batch.rs); the activations hold BM rows
pub const BM: usize = 32;

pub(crate) const INP_EMB_ROW: usize = BM * 32;

pub(crate) const INP_EMB: usize = INP_EMB_ROW + BM * 2 * H;

pub(crate) const INP_TAB: usize = INP_EMB + BM * 2 * H;

/// state table entries per row (layers + the PLE state), 4 pointers each
pub(crate) const TAB_ENTRIES: usize = 48;

pub(crate) const TAB_ROW: usize = TAB_ENTRIES * 32;

pub(crate) const INP_BYTES: usize = INP_TAB + BM * TAB_ROW;

/// What differs between the captured graphs of two decode steps.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Variant {
    /// tokens of the pass (decode 1, verify k + 1)
    pub(crate) rows: usize,
    /// rows >= sparse_from use the QSA selection
    pub(crate) sparse_from: usize,
    /// launch the indexer group-key kernel
    pub(crate) group: bool,
    /// batched decode (run/batch.rs): row r is a sequence of its own (state and KV pointers from the table)
    pub(crate) batch: bool,
    /// batched: 1 = a merged pass with drafts (run/merged.rs: a sequence's rows are consecutive, the DeltaNet rows
    /// of one sequence run in order); else 0
    pub(crate) smask: u32,
}

/// One decode step's result.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// greedy next token (vocab id) and its logit index (vocabulary A)
    pub token: u32,
    pub index: u32,
    pub gpu_s: f64,
    pub wall_s: f64,
}

pub struct Engine {
    pub cuda: Cuda,
    pub cfg: Config,
    pub(crate) st: SafeTensors,
    pub(crate) _arena: DevBuf,
    pub(crate) lm8: QLin,
    /// lm_head stage 1 trellis-coded (lm_head.s1), decoded to FP16 [vocab A][H]: the approximate logits by FP16 GEMV
    pub(crate) lm1h: Option<DevBuf>,
    /// lm_head stage 1 run directly from its trellis codes (s1: rows4, 384 or 512 bits), and the rotated hidden rows of
    /// the stage 1 / stage 2 signs ([2][64][2048] f32)
    pub(crate) lm1t: Option<Lm1t>,
    pub(crate) lm_xr: DevBuf,
    /// the rotated input rows of a multi-row qmvt pass (tr_prerot_pairs; TR_XR_STREAM halves per stream)
    pub(crate) tr_xr: DevBuf,
    /// next-layer expert prefetch (MICRINF_OFFLOAD_PF = experts predicted, 0 off; MICRINF_OFFLOAD_PF_MAX copies): list buffer
    pub(crate) pf_top: usize,
    pub(crate) pf_max: usize,
    pub(crate) pf_list: DevBuf,
    /// deferred n-gram row of decode steps (MICRINF_NG_DEFER=0 off): [want, ready] sequence words and the fp16 row, mapped
    pub(crate) ng_ctl: crate::device::cuda::HostBuf,
    pub(crate) ng_row: crate::device::cuda::HostBuf,
    pub(crate) ng_seq: i32,
    pub(crate) ng_defer: bool,
    /// the prefetch runs on side stream 3 from the start of layer L's MoE until the start of layer L + 1's
    pub(crate) pf_x: DevBuf,
    pub(crate) pf_fork: Event,
    pub(crate) pf_done: Event,
    pub(crate) pf_pending: std::cell::Cell<bool>,
    /// the stage 2 rescoring rows' signs equal the stage 1 signs (one rotation serves both)
    pub(crate) lm_same_signs: bool,
    pub(crate) mixer: HyperW,
    pub(crate) layers: Vec<LayerW>,
    pub(crate) state: Vec<LayerState>,
    pub(crate) act: Act,
    pub ngram: NGram,
    /// vocabulary A index -> token id
    pub vocab_map: Vec<i32>,
    pub capacity: usize,
    pub kv: KvCache,
    pub pos: usize,
    /// current DeltaNet state slot / conv + PLE state slot, slot counts (k max drafts: k + 1, k + 2)
    pub(crate) scur: usize,
    pub(crate) ccur: usize,
    pub(crate) nds: usize,
    pub(crate) ncs: usize,
    /// max MTP drafts per cycle (0: no speculative decoding)
    pub kmax: usize,
    /// pending speculative verify (run/verify.rs)
    pub(crate) spec: Option<verify::Pending>,
    /// MTP draft head (draft/mtp.rs)
    pub mtp: Option<mtp::Mtp>,
    pub vocab_a: usize,
    pub(crate) graphs: HashMap<Variant, Graph>,
    pub(crate) use_graph: bool,
    pub(crate) inp_h: HostBuf,
    pub(crate) out_h: HostBuf,
    pub(crate) pen_h: Vec<u32>,
    pub(crate) pen_dirty: bool,
    pub(crate) pen_on: bool,
    pub(crate) pen_rev: Vec<i32>,
    /// script-switch and foreign-script penalties: the header of act.scr (B, row flags, F, Fw, allowed, row masks) and
    /// whether it changed since the last upload
    pub(crate) scr_h: [u32; SCR_HEAD],
    pub(crate) scr_dirty: bool,
    /// token id -> text bytes (None: no tokenizer given, the script-switch penalty stays off)
    pub(crate) text: Option<TokenBytes>,
    /// text state of the response while the script-switch or the foreign-script penalty is on
    pub(crate) script: Option<script::Script>,
    /// the foreign-script penalty is on
    pub(crate) foreign: bool,
    /// banned tokens and the repetition guard (ops/head.rs)
    pub(crate) guard: head::Guard,
    pub(crate) ev: (Event, Event),
    /// per-kernel GPU timing of eager steps (`profile_step`): event pairs reused across steps
    pub(crate) prof: std::cell::RefCell<Option<Prof>>,
    /// side streams for independent branches inside a step (forked / joined with events; captured into the graph)
    pub(crate) side: Vec<crate::device::cuda::Stream>,
    pub(crate) fork_ev: Event,
    pub(crate) join_ev: Vec<Event>,
    pub(crate) cur: std::cell::Cell<usize>,
    /// the pass being encoded runs the dense projections as cuBLAS GEMMs on the fp16 copies (batched passes)
    pub(crate) gm: std::cell::Cell<bool>,
    pub(crate) concurrent: bool,
    pub(crate) qmv_direct: bool,
    /// chunked prefill (None: prompts run as decode steps)
    pub(crate) pf: Option<prefill::Pf>,
    /// Offload strategy state (None: every record resident)
    pub(crate) off: Option<Off>,
    /// elastic KV cache (VMM-backed up to `tokens`)
    pub(crate) kv_el: Option<KvElastic>,
    /// load-time decisions (offload/policy.rs)
    pub plan: crate::offload::policy::Plan,
    /// what the plan was chosen from (GPU, free VRAM before loading, model sizes, request): resize re-checks with it
    pub(crate) policy_in:
        Option<(crate::device::hw::Gpu, u64, crate::offload::policy::Sizes, crate::offload::policy::Request)>,
    /// the plan's RAM note and whether the context was the default (record_plan)
    pub(crate) plan_note: (String, bool),
    /// detected hardware
    pub hw: crate::device::hw::Hardware,
    /// batched decode: sequence slots and the rows' penalty words (None until [`Engine::batch_init`]); also the
    /// scratch of merged passes over the sequences (no slots)
    pub(crate) batch: Option<batch::Batch>,
    /// the sequences (context/seq.rs)
    pub(crate) seqs: seq::Seqs,
    /// swap file of the selected sequence, staging buffers, model identity (context/swap.rs)
    pub(crate) swap: swap::SwapState,
    /// paged KV pool (None: contiguous KV, one sequence; [`Engine::kv_pages_init`])
    pub(crate) kvp: Option<pages::KvPages>,
    /// rows of the KV buffers (their head stride, the kernels' `cap`): the capacity, or with the paged pool of
    /// several sequences the pool's rows (each sequence still holds at most `capacity` tokens)
    pub(crate) kv_cap: usize,
}

/// Per-kernel timing: every launch of an eager step is bracketed by two events.
#[derive(Default)]
pub(crate) struct Prof {
    pub(crate) events: Vec<(Event, Event)>,
    pub(crate) names: Vec<&'static str>,
    /// kernel -> (total ms, launches)
    pub(crate) total: HashMap<&'static str, (f64, usize)>,
    pub(crate) steps: usize,
}

impl Engine {
    // ------------------------------------------------------------------------------------------------- launch helpers
    pub(crate) fn k<T: Copy>(
        &self,
        name: &'static str,
        grid: [u32; 3],
        block: [u32; 3],
        smem: u32,
        p: &T,
    ) -> Result<()> {
        let mut prof = self.prof.borrow_mut();
        if let Some(pr) = prof.as_mut() {
            let i = pr.names.len();
            if pr.events.len() <= i {
                pr.events.push((Event::new()?, Event::new()?));
            }
            pr.names.push(name);
            pr.events[i].0.record(&self.cuda.stream)?;
            launch(self.cuda.func(name)?, grid, block, smem, &self.cuda.stream, p)?;
            return pr.events[i].1.record(&self.cuda.stream);
        }
        launch(self.cuda.func(name)?, grid, block, smem, self.stream(), p)
            .map_err(|e| Error(format!("{name}: {}", e.0)))
    }

    /// Runs `f` (e.g. a cuBLAS call) bracketed by profiling events under `name` when profiling.
    pub(crate) fn timed(&self, name: &'static str, f: &dyn Fn() -> Result<()>) -> Result<()> {
        let mut prof = self.prof.borrow_mut();
        if let Some(pr) = prof.as_mut() {
            let i = pr.names.len();
            if pr.events.len() <= i {
                pr.events.push((Event::new()?, Event::new()?));
            }
            pr.names.push(name);
            pr.events[i].0.record(&self.cuda.stream)?;
            f()?;
            return pr.events[i].1.record(&self.cuda.stream);
        }
        drop(prof);
        f()
    }

    /// The stream kernels are launched on (main, or a side stream inside [`Engine::branches`]).
    pub(crate) fn stream(&self) -> &crate::device::cuda::Stream {
        match self.cur.get() {
            0 => &self.cuda.stream,
            i => &self.side[i - 1],
        }
    }

    /// Runs independent branches concurrently: branch 0 on the main stream, the others on side streams forked from
    /// and joined back into the main stream (graph capture turns this into parallel graph branches).
    pub(crate) fn branches(&self, bs: &[&dyn Fn() -> Result<()>]) -> Result<()> {
        // (GEMM passes: cuBLAS runs on the main stream, so the branches run there one after another)
        if !self.concurrent || self.gm.get() || self.prof.borrow().is_some() || bs.len() < 2 {
            for b in bs {
                b()?;
            }
            return Ok(());
        }
        self.fork_ev.record(&self.cuda.stream)?;
        for (i, b) in bs.iter().enumerate().skip(1) {
            self.side[i - 1].wait(&self.fork_ev)?;
            self.cur.set(i);
            let r = b();
            self.cur.set(0);
            r?;
            self.join_ev[i - 1].record(&self.side[i - 1])?;
        }
        bs[0]()?;
        for i in 1..bs.len() {
            self.cuda.stream.wait(&self.join_ev[i - 1])?;
        }
        Ok(())
    }

    /// Per-row decode parameters (8 i32: pos, keys, completed group or -1, groups, T) of pass row `r`.
    pub(crate) fn prm_at(&self, r: usize) -> u64 {
        self.act.inp.at(r * 32)
    }

    /// State-pointer table entry `e` (layer, or `layers` for the PLE state) of pass row `r`.
    pub(crate) fn tab_at(&self, r: usize, e: usize) -> u64 {
        self.act.inp.at(INP_TAB + r * TAB_ROW + e * 32)
    }

    /// Recurrent state slots of pass row `r`: (DeltaNet state in, out, conv / PLE state in, out). Row 0 updates the
    /// current DeltaNet state in place; rows >= 1 write fresh slots (kept until the commit picks one).
    pub(crate) fn slots(&self, r: usize) -> (usize, usize, usize, usize) {
        let din = if r <= 1 { self.scur } else { (self.scur + r - 1) % self.nds };
        let dout = if r == 0 { self.scur } else { (self.scur + r) % self.nds };
        ((din), dout, (self.ccur + r) % self.ncs, (self.ccur + r + 1) % self.ncs)
    }

    /// After a pass, keeps the states of its first `keep` rows.
    pub(crate) fn commit_slots(&mut self, keep: usize) {
        self.scur = (self.scur + keep - 1) % self.nds;
        self.ccur = (self.ccur + keep) % self.ncs;
    }
}

/// Single-stream passes read the cache pointers from the state table (MICRINF_TABLE_KV=0: baked into the graphs, as
/// in v0.2.0; one sequence only).
pub(crate) fn table_kv() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("MICRINF_TABLE_KV").map(|v| v != "0").unwrap_or(true))
}

/// The text bytes of token `id` (empty without token texts or out of range).
pub(crate) fn token_text(text: &Option<TokenBytes>, id: u32) -> &[u8] {
    text.as_ref().and_then(|t| t.0.get(id as usize)).map(|b| &b[..]).unwrap_or(&[])
}
