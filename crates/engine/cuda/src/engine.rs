// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Qwen4-35B-A3B decode engine on CUDA: the layer order, weights and state of the Metal engine
//! (crates/engine/metal/src/engine/mod.rs) with the CUDA kernels of kernels/. One decode step is one
//! CUDA graph, captured once per step variant (conv-state parity, sparse attention, group completed) and replayed;
//! everything that changes per token (position, KV length, embedding row, n-gram row, the experts the router picks)
//! lives in device buffers.
//!
//! Expert residency: [`Residency::Resident`] keeps every expert record in device memory (Jetson Thor: unified memory).
//! The offload strategy (RTX 3080: VRAM slots + pinned host store + CPU experts) is a later phase; it plugs in where
//! `enc_moe` reads the per-layer record table.
use std::collections::HashMap;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

use crate::config::Config;
use crate::cuda::{launch, Cuda, DevBuf, Event, Graph, HostBuf};
pub use crate::kv::{kv_bytes_per_token, KvCache};
use crate::loader::Plan;
use crate::ngram::NGram;
use crate::params::*;
use crate::safetensors::SafeTensors;
use crate::store::{self, LayerExperts};
use crate::util::{as_bytes, f16_to_f32, f32_to_f16, Error, Result};

#[path = "engine_batch.rs"]
pub mod batch;
/// Light checkpoints (snapshot_state / restore_state).
#[path = "engine_ckpt.rs"]
mod ckpt;
pub use ckpt::KvSrc;
#[path = "engine_guard.rs"]
mod guard;
#[path = "engine_mtp.rs"]
pub mod mtp;
/// Paged KV pool: several sequences, shared prefixes, copy-on-write.
#[path = "engine_pages.rs"]
pub mod pages;
pub use pages::{KvPoolInfo, Region, KV_PAGE};
#[path = "engine_prefill.rs"]
mod prefill;
/// Repetition guard, host side: micrinf-engine's DRY penalty lists and loop stop, as is (engine_guard.rs writes the
/// lists for the kernels pen_topk / pen_argmax).
#[path = "../../metal/src/engine/repeat.rs"]
pub mod repeat;
#[path = "engine_resize.rs"]
mod resize;
/// Script-switch penalty, host side: micrinf-engine's text state of the response, as is (which rows penalize the
/// Latin-initial tokens; the kernels pen_topk / pen_argmax apply it).
#[path = "../../metal/src/engine/script.rs"]
pub(crate) mod script;
#[path = "engine_seq.rs"]
pub mod seq;
/// Swap of an idle sequence's KV to the SSD and persistent conversations (engine_swap.rs).
#[path = "engine_swap.rs"]
pub mod swap;
#[path = "engine_verify.rs"]
mod verify;

/// Paths and sizes (the fields of micrinf-engine's `EngineOpts` the server sets, plus CUDA options).
#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub model_dir: PathBuf,
    /// expert store (default `model_dir`/d4p-rows4)
    pub store: Option<PathBuf>,
    /// directory for derived files (the 4-bit lm_head copy); None: rebuilt every start
    pub cache_dir: Option<PathBuf>,
    /// KV capacity in tokens (preallocated)
    pub capacity: usize,
    /// `capacity` is the default the caller took from [`crate::policy::default_context`] (only changes the log)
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
    /// sequences (conversations held at once, engine_seq.rs; 1: the single-stream engine; 0: by the strategy)
    pub seqs: usize,
    /// KV pool of the sequences in tokens (0: sequences x capacity)
    pub kv_pool: usize,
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
    /// records in pinned host memory, LRU slot pools in VRAM, part of the misses on the CPU (RTX 30xx; offload.rs)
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

const H: usize = 2048;
const HC: usize = 8192;
const BLOCK: usize = 2048;
const TOPK: usize = 64;
const KG: usize = 512;
const PEN_HEAD: usize = 8;
/// rows with a script-switch flag (rows past it: never penalized)
const SCR_ROWS: usize = 8;
/// bumped when the lm4 builder changes (invalidates cached copies)
const LM4_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug)]
struct QLin {
    w: u64,
    s: u64,
    b: u64,
    n: usize,
    k: usize,
    /// FP16 weights [n][k] (trellis-coded tensors decoded at load; no scales / biases): the `_h` kernels
    f16: bool,
    /// trellis codes run directly (dense_tr.cuh): bits per 128-weight segment (0: not coded); w the words, s the F32
    /// row scales, b the I8 column signs; `r1`: rows1 layout (the lm_head rescoring rows), else rows4
    tn: u32,
    r1: bool,
}
/// lm_head stage 1 from its trellis codes (lm1t kernels): words (rows4), F32 row scales, I8 column signs
struct Lm1t {
    w: DevBuf,
    sc: DevBuf,
    sg: DevBuf,
}
#[derive(Clone, Copy, Debug)]
struct HLin {
    w: u64,
    n: usize,
    k: usize,
}
struct HyperW {
    norm: u64,
    down: QLin,
    up: QLin,
    inject: Option<HLin>,
}
struct LinW {
    qkvz: QLin,
    ba: HLin,
    conv_w: u64,
    alog: u64,
    dtb: u64,
    nw: u64,
    out: QLin,
}
struct AttnW {
    q: QLin,
    kv: HLin,
    iqk: HLin,
    qn: u64,
    kn: u64,
    iqn: u64,
    ikn: u64,
    o: QLin,
}
struct PleW {
    key: HLin,
    val: HLin,
    norm_key: u64,
    norm_query: u64,
    norm_conv: u64,
    conv_w: u64,
}
struct MoeW {
    /// router rows (256) + shared expert gate row + 3 zero rows, concatenated at load
    router: HLin,
    _router_buf: DevBuf,
    sgu: QLin,
    sdown: QLin,
    sgate: u64,
    ex: LayerExperts,
}
enum Mixer {
    Lin(LinW),
    Attn(AttnW),
}
struct LayerW {
    ple: Option<PleW>,
    attn_hc: HyperW,
    mixer: Mixer,
    mlp_hc: HyperW,
    moe: MoeW,
}

struct LayerState {
    /// DeltaNet state slots (current: Engine::scur) and conv state slots (current: Engine::ccur)
    st: Option<Vec<DevBuf>>,
    conv: Option<Vec<DevBuf>>,
    kc: Option<DevBuf>,
    vc: Option<DevBuf>,
    ik: Option<DevBuf>,
    kg: Option<DevBuf>,
}

struct Act {
    hx: DevBuf,
    hn: DevBuf,
    bip: DevBuf,
    act: DevBuf,
    dn: DevBuf,
    mixed: DevBuf,
    inj: DevBuf,
    qkvz: DevBuf,
    /// gated-norm DeltaNet outputs (fp16) and their 16-value chunk sums (f32)
    gx: DevBuf,
    gxs: DevBuf,
    ba: DevBuf,
    o: DevBuf,
    qg: DevBuf,
    kv: DevBuf,
    qk: DevBuf,
    q: DevBuf,
    og: DevBuf,
    iq: DevBuf,
    sc: DevBuf,
    toks: DevBuf,
    part: DevBuf,
    rl: DevBuf,
    idx: DevBuf,
    w: DevBuf,
    xr: DevBuf,
    gu: DevBuf,
    y: DevBuf,
    sgu: DevBuf,
    sh: DevBuf,
    knr: DevBuf,
    kn: DevBuf,
    qn: DevBuf,
    val: DevBuf,
    gv: DevBuf,
    gvn: DevBuf,
    /// PLE conv state slots (current: Engine::ccur)
    ple: Vec<DevBuf>,
    logits: DevBuf,
    cand: DevBuf,
    cand_vals: DevBuf,
    out: DevBuf,
    /// per pass row r < RM: prm i32 x 8 at 32 r | embedding rows fp16 [H] at INP_EMB_ROW | n-gram rows at INP_EMB |
    /// state pointer table rows at INP_TAB
    inp: DevBuf,
    vmap: DevBuf,
    pen: DevBuf,
    /// script-switch penalty: B (f32 bits), SCR_ROWS row flags, the Latin-initial bitmap over vocabulary A (static)
    scr: DevBuf,
    /// banned tokens and DRY penalty lists (engine_guard.rs)
    gd: DevBuf,
    /// 0..V (exact lm_head mode: every row from the INT8 weights)
    iota: Option<DevBuf>,
}

/// max rows of one pass of one sequence (decode 1, speculative verify k + 1)
pub(crate) const RM: usize = 4;
/// max rows of a batched decode pass (one row per sequence, engine_batch.rs); the activations hold BM rows
pub const BM: usize = 32;
const INP_EMB_ROW: usize = BM * 32;
const INP_EMB: usize = INP_EMB_ROW + BM * 2 * H;
const INP_TAB: usize = INP_EMB + BM * 2 * H;
/// state table entries per row (layers + the PLE state), 4 pointers each
const TAB_ENTRIES: usize = 48;
const TAB_ROW: usize = TAB_ENTRIES * 32;
const INP_BYTES: usize = INP_TAB + BM * TAB_ROW;

/// What differs between the captured graphs of two decode steps.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Variant {
    /// tokens of the pass (decode 1, verify k + 1)
    rows: usize,
    /// rows >= sparse_from use the QSA selection
    sparse_from: usize,
    /// launch the indexer group-key kernel
    group: bool,
    /// batched decode (engine_batch.rs): row r is a sequence of its own (state and KV pointers from the table)
    batch: bool,
    /// batched: 1 = a merged pass with drafts (engine_multi.rs: a sequence's rows are consecutive, the DeltaNet rows
    /// of one sequence run in order); else 0
    smask: u32,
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
    st: SafeTensors,
    /// lm_head source hash computed at load (when the dense file is closed early)
    lm4_src: Option<(u64, u64)>,
    _arena: DevBuf,
    lm8: QLin,
    lm4: [DevBuf; 3],
    /// lm_head stage 1 trellis-coded (lm_head.s1), decoded to FP16 [vocab A][H]: the approximate logits by FP16 GEMV
    lm1h: Option<DevBuf>,
    /// lm_head stage 1 run directly from its trellis codes (s1: rows4, 512 bits), and the rotated hidden rows of
    /// the stage 1 / stage 2 signs ([2][64][2048] f32)
    lm1t: Option<Lm1t>,
    lm_xr: DevBuf,
    /// the rotated input rows of a multi-row qmvt pass (tr_prerot_pairs; TR_XR_STREAM halves per stream)
    tr_xr: DevBuf,
    /// next-layer expert prefetch (MICRINF_OFFLOAD_PF = experts predicted, 0 off; MICRINF_OFFLOAD_PF_MAX copies): list buffer
    pf_top: usize,
    pf_max: usize,
    pf_list: DevBuf,
    /// deferred n-gram row of decode steps (MICRINF_NG_DEFER=0 off): [want, ready] sequence words and the fp16 row, mapped
    ng_ctl: crate::cuda::HostBuf,
    ng_row: crate::cuda::HostBuf,
    ng_seq: i32,
    ng_defer: bool,
    /// the prefetch runs on side stream 3 from the start of layer L's MoE until the start of layer L + 1's
    pf_x: DevBuf,
    pf_fork: Event,
    pf_done: Event,
    pf_pending: std::cell::Cell<bool>,
    /// the stage 2 rescoring rows' signs equal the stage 1 signs (one rotation serves both)
    lm_same_signs: bool,
    mixer: HyperW,
    layers: Vec<LayerW>,
    state: Vec<LayerState>,
    act: Act,
    pub ngram: NGram,
    /// vocabulary A index -> token id
    pub vocab_map: Vec<i32>,
    pub capacity: usize,
    pub kv: KvCache,
    pub pos: usize,
    /// current DeltaNet state slot / conv + PLE state slot, slot counts (k max drafts: k + 1, k + 2)
    scur: usize,
    ccur: usize,
    nds: usize,
    ncs: usize,
    /// max MTP drafts per cycle (0: no speculative decoding)
    pub kmax: usize,
    /// pending speculative verify (engine_verify.rs)
    spec: Option<verify::Pending>,
    /// MTP draft head (engine_mtp.rs)
    pub mtp: Option<mtp::Mtp>,
    pub vocab_a: usize,
    graphs: HashMap<Variant, Graph>,
    use_graph: bool,
    inp_h: HostBuf,
    out_h: HostBuf,
    pen_h: Vec<u32>,
    pen_dirty: bool,
    pen_on: bool,
    pen_rev: Vec<i32>,
    /// script-switch penalty: the header of act.scr (B, row flags) and whether it changed since the last upload
    scr_h: [u32; 1 + SCR_ROWS],
    scr_dirty: bool,
    /// token id -> text bytes (None: no tokenizer given, the script-switch penalty stays off)
    text: Option<TokenBytes>,
    /// text state of the response while the script-switch penalty is on
    script: Option<script::Script>,
    /// banned tokens and the repetition guard (engine_guard.rs)
    guard: guard::Guard,
    ev: (Event, Event),
    /// per-kernel GPU timing of eager steps (`profile_step`): event pairs reused across steps
    prof: std::cell::RefCell<Option<Prof>>,
    /// side streams for independent branches inside a step (forked / joined with events; captured into the graph)
    side: Vec<crate::cuda::Stream>,
    fork_ev: Event,
    join_ev: Vec<Event>,
    cur: std::cell::Cell<usize>,
    /// the pass being encoded runs the dense projections as cuBLAS GEMMs on the fp16 copies (batched passes)
    gm: std::cell::Cell<bool>,
    concurrent: bool,
    qmv_direct: bool,
    /// chunked prefill (None: prompts run as decode steps)
    pf: Option<prefill::Pf>,
    /// Offload strategy state (None: every record resident)
    off: Option<Off>,
    /// elastic KV cache (VMM-backed up to `tokens`)
    kv_el: Option<KvElastic>,
    /// load-time decisions (policy.rs)
    pub plan: crate::policy::Plan,
    /// what the plan was chosen from (GPU, free VRAM before loading, model sizes, request): resize re-checks with it
    policy_in: Option<(crate::hw::Gpu, u64, crate::policy::Sizes, crate::policy::Request)>,
    /// the plan's RAM note and whether the context was the default (record_plan)
    plan_note: (String, bool),
    /// detected hardware
    pub hw: crate::hw::Hardware,
    /// batched decode: sequence slots and the rows' penalty words (None until [`Engine::batch_init`]); also the
    /// scratch of merged passes over the sequences (no slots)
    batch: Option<batch::Batch>,
    /// the sequences (engine_seq.rs)
    seqs: seq::Seqs,
    /// swap file of the selected sequence, staging buffers, model identity (engine_swap.rs)
    swap: swap::SwapState,
    /// paged KV pool (None: contiguous KV, one sequence; [`Engine::kv_pages_init`])
    kvp: Option<pages::KvPages>,
    /// rows of the KV buffers (their head stride, the kernels' `cap`): the capacity, or with the paged pool of
    /// several sequences the pool's rows (each sequence still holds at most `capacity` tokens)
    kv_cap: usize,
}

/// Elastic KV: per attention layer the kc and vc ranges (in that order) and the group-key range (`groups`, one per
/// attention layer); `tokens` positions are backed. (The raw indexer keys are a fixed ring of kv::IK_RING rows per
/// layer, not elastic.)
struct KvElastic {
    arenas: Vec<crate::cuda::VmmArena>,
    /// per attention layer the pooled group keys (cap / 4 rows of 256 bytes), backed for `tokens / 4` groups
    groups: Vec<crate::cuda::VmmArena>,
    tokens: usize,
    /// most positions / bytes backed so far
    peak: (usize, usize),
}

/// Routed pairs a prefill layer may compute on the CPU.
pub(crate) const PF_CPU_MAX: usize = 256;

/// Offload: least rows of an interleaved prefill unit (`Engine::prefill_unit_rows`).
const OFFLOAD_UNIT_ROWS: usize = 2048;
/// Offload: rows routed before the slot pools first follow the routing, and the longest interval between two
/// rebalances (the interval doubles from the first up to this one).
const REBALANCE_FIRST: usize = 256;
const REBALANCE_MAX: usize = 8192;

/// Positions the elastic KV grows by (and keeps backed at least).
const KV_STEP: usize = 4096;

impl Drop for Off {
    fn drop(&mut self) {
        // the CPU threads read the host-mapped job: stop them before the buffers go
        self._cpu = None;
    }
}

/// Offload strategy state (offload.rs, cpu_experts.rs).
struct Off {
    _host: crate::offload::HostStore,
    layers: Vec<crate::offload::OffLayerState>,
    shared: crate::offload::OffShared,
    _cpu: Option<crate::cpu_experts::CpuRunner>,
    opts: crate::offload::OffloadOpts,
    /// slot bytes released to the KV cache since the last reclaim
    yielded: usize,
    yield_peak: usize,
    /// FP16 records kept in VRAM, per layer (until the layer states own them)
    resident: Vec<Vec<DevBuf>>,
    /// prefill: staging slots for the misses of a chunk (DMA from the host store) and the per-round expert table
    staging: DevBuf,
    staging_rec: usize,
    staging_slots: usize,
    round_table: DevBuf,
    /// prefill: copy stream and per-half events (copied, released) of the double-buffered staging
    pf_copy: Option<(crate::cuda::Stream, [crate::cuda::Event; 2], [crate::cuda::Event; 2])>,
    /// prefill CPU experts: mapped output rows [PF_CPU_MAX][H] fp16, then their pair indices i32 [PF_CPU_MAX]
    pf_cpu: Option<crate::cuda::HostBuf>,
    /// routed pairs per [layer * 256 + expert] of the prefill chunks (decode passes count on the device, `freq`)
    pf_freq: std::cell::RefCell<Vec<u32>>,
    /// rows routed so far, and at how many the slot pools are rebalanced next (`slots_tick`)
    routed: usize,
    next_rebalance: usize,
    /// rebalances that changed a layer's pools, and the slot bytes they moved between formats
    rebalanced: (usize, usize),
}

/// Per-kernel timing: every launch of an eager step is bracketed by two events.
#[derive(Default)]
struct Prof {
    events: Vec<(Event, Event)>,
    names: Vec<&'static str>,
    /// kernel -> (total ms, launches)
    total: HashMap<&'static str, (f64, usize)>,
    steps: usize,
}

fn ql(arena: &DevBuf, map: &HashMap<String, (usize, Vec<usize>)>, p: &str) -> Result<QLin> {
    let g = |n: &str| map.get(n).ok_or_else(|| Error(format!("weight {n} missing")));
    let (w, shp) = g(&format!("{p}.weight"))?;
    if shp.len() == 3 && shp[2] == 2 {
        // a trellis-coded tensor decoded to FP16 at load (map shape [rows, cols, 2]: see C8_F16)
        return Ok(QLin { w: arena.at(*w), s: 0, b: 0, n: shp[0], k: shp[1], f16: true, tn: 0, r1: false });
    }
    if shp.len() == 3 && shp[2] == C8_DIRECT {
        // trellis codes run directly: the scales and signs follow in the arena ("<name>#s", "#g"), "#t" = [bits, rows1]
        let (s, _) = g(&format!("{p}.weight#s"))?;
        let (b, _) = g(&format!("{p}.weight#g"))?;
        let (_, t) = g(&format!("{p}.weight#t"))?;
        return Ok(QLin {
            w: arena.at(*w),
            s: arena.at(*s),
            b: arena.at(*b),
            n: shp[0],
            k: shp[1],
            f16: false,
            tn: t[0] as u32,
            r1: t[1] != 0,
        });
    }
    let (s, _) = g(&format!("{p}.scales"))?;
    let (b, _) = g(&format!("{p}.biases"))?;
    Ok(QLin {
        w: arena.at(*w),
        s: arena.at(*s),
        b: arena.at(*b),
        n: shp[0],
        k: shp[1] * 4,
        f16: false,
        tn: 0,
        r1: false,
    })
}

/// MICRINF_LM_HEAD=full: the global (full-vocabulary) lm_head by default.
pub fn lm_head_full_env() -> bool {
    std::env::var("MICRINF_LM_HEAD").is_ok_and(|v| v == "full")
}

/// Dense arena entries of trellis-coded tensors (c8.rs): "<base>.weight" with map shape [rows, cols, C8_F16], FP16
/// [rows][cols] filled after the reads by the host decode.
const C8_F16: usize = 2;
/// ... and with the codes run directly: map shape [rows, cols, C8_DIRECT] (the words), plus "#s" / "#g" / "#t" entries
const C8_DIRECT: usize = 3;
/// Halves of one stream's scratch for the rotated rows of a multi-row qmvt pass: 8 rows of K <= 8192 (the hyper-connection
/// down projection; K / 2 + K / 32 pairs per row).
const TR_XR_STREAM: usize = 8 * 2 * (8192 / 2 + 8192 / 32);

/// Device bytes of a dense arena entry (dense_groups): the file range, or FP16 rows x cols of a coded tensor.
pub(crate) fn dense_bytes(st: &SafeTensors, t: &crate::c8::Table, name: &str) -> Result<usize> {
    match name.strip_suffix(".weight").filter(|b| t.is_c8(b)) {
        Some(base) => crate::c8::dense_shape(st, t, base).map(|(r, c)| r * c * 2),
        None => st.info(name).map(|i| (i.end - i.begin) as usize),
    }
}

/// A coded tensor of a dense group that runs directly from its codes.
pub(crate) struct DirectPart {
    pub base: String,
    pub tag: String,
    pub bits: usize,
    pub rows: usize,
    pub cols: usize,
    pub rows1: bool,
    /// offsets from the group's start: words, scales (F32), signs (I8)
    pub w_off: usize,
    pub s_off: usize,
    pub g_off: usize,
}

/// The hyper-connection projections (input_mix_weight_down / _up, 2 tensors per layer, 4 launches per layer) are
/// decoded to MLX-affine INT8 g128 at load and run by the INT8 kernels: their qmvt launches are latency bound (24 / 15 us
/// cold against 7.5 / 8 us for qmv8) for a quarter of the weight bytes. The down projections always (paired KL against
/// BF16: 3.8C +0.0004 [-0.0014, +0.0030]); the up projections when their trellis tensors have at most 6 bits (2.5C
/// +0.0004 [-0.0020, +0.0021]; 3.8C up only +0.0013; the 8-bit tensors of 3.8C / 5.2C would add +0.0022 / +0.0011).
/// MICRINF_HYPER_INT8=0 keeps them trellis-coded (exact codes, slower).
pub(crate) fn hyper_int8(t: &crate::c8::Table, base: &str) -> bool {
    if std::env::var("MICRINF_HYPER_INT8").is_ok_and(|v| v == "0")
        || !(base.contains("hyper_connection")
            && (base.ends_with("input_mix_weight_down") || base.ends_with("input_mix_weight_up")))
    {
        return false;
    }
    base.ends_with("input_mix_weight_down") || t.dense(base).is_some_and(|(_, c)| c.n <= 768)
}
/// Dense tensors decoded to INT8 g128 at load: the hyper-connection projections.
fn int8_member(t: &crate::c8::Table, base: &str) -> bool {
    hyper_int8(t, base)
}

/// The INT8 layout of a dense group when every member is converted: (base, rows, cols, weights, scales, biases offsets
/// from the group start) per member and the total. Weights, scales and biases of the members are contiguous (fused
/// projections).
#[allow(clippy::type_complexity)]
fn int8_group(
    st: &SafeTensors,
    t: &crate::c8::Table,
    g: &[String],
) -> Option<(Vec<(String, usize, usize, usize, usize, usize)>, usize)> {
    let mut m = Vec::new();
    for n in g {
        let base = n.strip_suffix(".weight").filter(|b| int8_member(t, b))?;
        let (r, c) = crate::c8::dense_shape(st, t, base).ok()?;
        if c % 128 != 0 || r % 4 != 0 {
            return None;
        }
        m.push((base.to_string(), r, c));
    }
    let al = |x: usize| x.div_ceil(16) * 16;
    let wsum: usize = m.iter().map(|x| al(x.1 * x.2)).sum();
    let ssum: usize = m.iter().map(|x| al(x.1 * x.2 / 64)).sum();
    let (mut w, mut sc, mut bi) = (0usize, wsum, wsum + ssum);
    let mut out = Vec::new();
    for (base, r, c) in m {
        out.push((base, r, c, w, sc, bi));
        w += al(r * c);
        sc += al(r * c / 64);
        bi += al(r * c / 64);
    }
    Some((out, wsum + 2 * ssum))
}

/// The direct layout of a dense group (every member a mul1 coded tensor of one segment size and one column count,
/// rows4; the lm_head's rescoring rows rows1): its parts and the group's bytes. None: the group is decoded to FP16
/// at load (MICRINF_DENSE_DIRECT=0 forces that).
pub(crate) fn direct_group(st: &SafeTensors, t: &crate::c8::Table, g: &[String]) -> Option<(Vec<DirectPart>, usize)> {
    if std::env::var("MICRINF_DENSE_DIRECT").is_ok_and(|v| v == "0") {
        return None;
    }
    let mut parts: Vec<DirectPart> = Vec::new();
    let mut off = 0usize;
    for n in g {
        let base = n.strip_suffix(".weight")?;
        if int8_member(t, base) {
            return None;
        }
        let (tag, c) = t.dense(base)?;
        let (rows, cols) = crate::c8::dense_shape(st, t, base).ok()?;
        let rows1 = !c.rows4;
        let ok = crate::c8::direct_ok(&c, rows, cols) && (!rows1 || (base.starts_with("lm_head") && cols == 2048));
        if !ok || parts.last().is_some_and(|p| p.bits != c.n || p.cols != cols || p.rows1 != rows1) {
            return None;
        }
        let wb = rows * cols / 128 * c.n / 8;
        if st.info(&format!("{base}.{tag}_words")).ok()?.end - st.info(&format!("{base}.{tag}_words")).ok()?.begin
            != wb as u64
        {
            return None;
        }
        parts.push(DirectPart { base: base.into(), tag, bits: c.n, rows, cols, rows1, w_off: off, s_off: 0, g_off: 0 });
        off += wb;
    }
    // a fused group (qkv + z, shared gate + up) rotates its input once: its members must share their signs
    if parts.len() > 1 {
        let sg: Vec<Vec<i8>> = parts
            .iter()
            .map(|p| crate::c8::scales_signs(st, &p.base, &p.tag).map(|x| x.1))
            .collect::<Result<_>>()
            .ok()?;
        if sg.iter().any(|x| *x != sg[0]) {
            return None;
        }
    }
    off = off.div_ceil(16) * 16;
    for p in parts.iter_mut() {
        p.s_off = off;
        off += p.rows * 4;
    }
    off = off.div_ceil(16) * 16;
    for p in parts.iter_mut() {
        p.g_off = off;
        off += p.cols;
    }
    Some((parts, off))
}

/// Device bytes of a dense group (the arena's alignment is applied between groups).
pub(crate) fn group_bytes(st: &SafeTensors, t: &crate::c8::Table, g: &[String]) -> Result<usize> {
    if let Some((_, total)) = direct_group(st, t, g) {
        return Ok(total);
    }
    if let Some((_, total)) = int8_group(st, t, g) {
        return Ok(total);
    }
    let mut n = 0;
    for name in g {
        n += dense_bytes(st, t, name)?;
    }
    Ok(n)
}

impl Engine {
    pub fn new(o: &EngineOpts) -> Result<Engine> {
        let t0 = Instant::now();
        let cuda = Cuda::new()?;
        // programmatic dependent launch (SM 9.0+; MICRINF_CUDA_PDL=0 disables)
        crate::cuda::set_pdl(cuda.sm.0 >= 9 && std::env::var("MICRINF_CUDA_PDL").map(|v| v != "0").unwrap_or(true));
        eprintln!(
            "CUDA device {} (sm_{}{}, {} SMs{})",
            cuda.name,
            cuda.sm.0,
            cuda.sm.1,
            cuda.sms,
            if cuda.integrated { ", integrated" } else { "" }
        );
        let hw = crate::hw::detect(Some(&cuda));
        eprintln!("{}", hw.summary());
        crate::hw::set_info("hardware", hw.to_json());
        let wd = o.weights_dir();
        let cfg = Config::load(&wd.join("cpp-meta.txt"))?;
        if cfg.hidden != H
            || cfg.hc != 4
            || cfg.head_dim != 256
            || cfg.n_heads != 16
            || cfg.n_kv != 2
            || cfg.top_k != 8
            || cfg.n_experts != 256
        {
            return Err(Error("unsupported model shape (engine is specialized for Qwen4-35B-A3B)".into()));
        }
        // ---------------------------------------------------------------- policy: residency, context, MTP, prefill rows
        let gpu = hw.gpu.clone().unwrap_or_default();
        let free0 = gpu.free(cuda.mem_info()?.0 as u64);
        let sizes = crate::policy::Sizes::from_model(&wd, o.store.as_deref(), o.lm_head_full)?;
        let forced = if o.residency == Residency::Offload { Some(true) } else { None };
        let req = crate::policy::request_from_env(Some(o.capacity), o.kv_cache, o.mtp, forced, o.prefill_rows);
        let pplan = crate::policy::choose(&gpu, free0, &sizes, &req).map_err(Error)?;
        let cap = pplan.capacity.div_ceil(BLOCK) * BLOCK;
        // the prefill attention keeps a QSA group bitmap per row in shared memory (cap / 4 bits)
        let smem_cap = prefill::max_capacity_for_smem(cuda.max_smem.max(0) as usize);
        if o.prefill_rows > 0 && cap > smem_cap {
            return Err(Error(format!(
                "context {cap}: the prefill attention needs more shared memory than {} has ({} KB per block): use \
                 --max-context {smem_cap} or less",
                cuda.name,
                cuda.max_smem / 1024
            )));
        }
        let dense_path = wd.join("dense-remote.safetensors");
        let st = SafeTensors::open(&dense_path)?;
        let mut plan = Plan::new();
        let dfile = plan.open(&dense_path)?;
        // ---------------------------------------------------------------- dense arena (fused projections contiguous)
        // trellis-coded tensors (fmt2 spec 8.2 v2 draft: evaluation of the Mac editions): decoded to FP16 after the reads
        let c8t = crate::c8::Table::of(&st)?;
        let groups = dense_groups(&st, cfg.layers, o.lm_head_full);
        let mut map: HashMap<String, (usize, Vec<usize>)> = HashMap::new();
        let mut off = 0usize;
        let mut jobs = Vec::new();
        let mut c8_jobs: Vec<(String, usize)> = Vec::new();
        // trellis codes run directly: (base, tag, arena offsets of the scales and signs)
        let mut tr_jobs: Vec<(String, String, usize, usize)> = Vec::new();
        // hyper projections decoded to INT8: (base, arena offsets of the weights, scales, biases)
        let mut hy_jobs: Vec<(String, usize, usize, usize)> = Vec::new();
        for g in &groups {
            off = off.div_ceil(256) * 256;
            if let Some((parts, total)) = direct_group(&st, &c8t, g) {
                for (n, p) in g.iter().zip(&parts) {
                    let t = st.info(&format!("{}.{}_words", p.base, p.tag))?;
                    jobs.push((t.begin, off + p.w_off, (t.end - t.begin) as usize));
                    map.insert(n.clone(), (off + p.w_off, vec![p.rows, p.cols, C8_DIRECT]));
                    map.insert(format!("{n}#s"), (off + p.s_off, vec![]));
                    map.insert(format!("{n}#g"), (off + p.g_off, vec![]));
                    map.insert(format!("{n}#t"), (0, vec![p.bits, p.rows1 as usize]));
                    tr_jobs.push((p.base.clone(), p.tag.clone(), off + p.s_off, off + p.g_off));
                }
                off += total;
                continue;
            }
            if let Some((list, total)) = int8_group(&st, &c8t, g) {
                for (n, (base, r, c, wo, so, bo)) in g.iter().zip(&list) {
                    map.insert(n.clone(), (off + wo, vec![*r, c / 4]));
                    map.insert(format!("{base}.scales"), (off + so, vec![*r, c / 128]));
                    map.insert(format!("{base}.biases"), (off + bo, vec![*r, c / 128]));
                    hy_jobs.push((base.clone(), off + wo, off + so, off + bo));
                }
                off += total;
                continue;
            }
            for n in g {
                if let Some(base) = n.strip_suffix(".weight").filter(|b| c8t.is_c8(b)) {
                    let (r, c) = crate::c8::dense_shape(&st, &c8t, base)?;
                    map.insert(n.clone(), (off, vec![r, c, C8_F16]));
                    c8_jobs.push((base.to_string(), off));
                    off += r * c * 2;
                    continue;
                }
                let t = st.info(n)?;
                let len = (t.end - t.begin) as usize;
                map.insert(n.clone(), (off, t.shape.clone()));
                jobs.push((t.begin, off, len));
                off += len;
            }
        }
        let arena = DevBuf::new(off.div_ceil(256) * 256)?;
        for (fo, ao, len) in jobs {
            plan.add_dev(dfile, fo, arena.at(ao), len);
        }
        // the lm_head: vocabulary A's (vocab_map), or the full vocabulary's (identity map; the global mode)
        let lmb = if o.lm_head_full { "lm_head_full" } else { "lm_head" };
        let vocab_map = if o.lm_head_full {
            if !c8t.is_c8(lmb) || c8t.get(lmb, "s1").is_none() {
                return Err(Error("global mode: the model has no trellis-coded lm_head_full (.c8 and .s1)".into()));
            }
            (0..cfg.vocab as i32).collect::<Vec<i32>>()
        } else {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            st.file.read_exact_at(crate::util::as_bytes_mut(&mut v), tv.begin)?;
            v
        };
        let vocab_a = vocab_map.len();
        if let Some(r) = crate::c8::SsdRows::open(&st, &c8t, "model.embed_tokens", &wd)? {
            // v3: the embedding rows read from the SSD per token (scales and signs in RAM)
            eprintln!("embedding: trellis-coded, {} rows on the SSD (one read and decode per token)", r.rows());
            let _ = EMBED_SSD.set(r);
        } else if c8t.is_c8("model.embed_tokens") {
            // the embedding table decoded to FP16 rows in RAM (one transform per row: as fmt2_ref.lookup_row)
            let t = Instant::now();
            let (rows, cols, v) = crate::c8::decode_dense(&st, &c8t, "model.embed_tokens")?;
            if cols != H {
                return Err(Error(format!("model.embed_tokens: {cols} columns")));
            }
            let _ = EMBED_RAM.set(EmbedRam::F16(v));
            eprintln!(
                "embedding: trellis-coded, {rows} rows decoded to fp16 in RAM in {:.1} s",
                t.elapsed().as_secs_f64()
            );
        } else if std::env::var("MICRINF_EMBED_RAM").map(|v| v == "1").unwrap_or(false) {
            load_embedding_ram(&st)?;
        }
        let lm_rows = if c8t.is_c8(lmb) {
            crate::c8::dense_shape(&st, &c8t, lmb)?.0
        } else {
            st.info("lm_head.weight")?.shape[0]
        };
        if vocab_a != lm_rows || vocab_a % 4 != 0 {
            return Err(Error(format!(
                "vocab_map has {vocab_a} entries; lm_head rows must match and be a multiple of 4"
            )));
        }
        let q = |p: &str| ql(&arena, &map, p);
        let q2 = |a: &str, b: &str| -> Result<QLin> {
            let x = q(a)?;
            let y = q(b)?;
            if x.f16 != y.f16 || x.tn != y.tn {
                return Err(Error(format!("{a} and {b}: one trellis-coded, one INT8 (fused projections must match)")));
            }
            Ok(QLin { n: x.n + y.n, ..x })
        };
        let hl = |p: &str| -> Result<HLin> {
            let (w, shp) =
                map.get(&format!("{p}.weight")).ok_or_else(|| Error(format!("weight {p}.weight missing")))?;
            Ok(HLin { w: arena.at(*w), n: shp[0], k: shp[1] })
        };
        let hl2 = |a: &str, b: &str| -> Result<HLin> {
            let x = hl(a)?;
            let y = hl(b)?;
            Ok(HLin { n: x.n + y.n, ..x })
        };
        let off = |n: &str| -> Result<u64> {
            map.get(n).map(|e| arena.at(e.0)).ok_or_else(|| Error(format!("weight {n} missing")))
        };
        let hyper = |p: &str, comb: bool| -> Result<HyperW> {
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down: q(&format!("{p}input_mix_weight_down"))?,
                up: q(&format!("{p}input_mix_weight_up"))?,
                inject: if comb { Some(hl(&format!("{p}block_inject_weight"))?) } else { None },
            })
        };
        // ---------------------------------------------------------------- experts
        let store_dir = o.store.clone().unwrap_or_else(|| wd.join("d4p-rows4"));
        store::check_store(&store_dir)?;
        // 3INST constants of the store (store.json inst3): host decisions, the CPU experts and the kernels' c_inst3
        let inst3 = store::Inst3::of_store(&store_dir)?;
        store::set_inst3(inst3);
        upload_inst3(&cuda, &inst3)?;
        if inst3 != store::Inst3::QTIP {
            eprintln!("store: 3INST table (rate codes <= {}): {:?}", inst3.max_code, inst3.consts[0]);
        }
        let index = store::read_index(&store_dir.join("index.npy"))?;
        let efile_path = store_dir.join("experts.bin");
        // residency: the policy's (MICRINF_RESIDENCY overrides)
        let store_bytes: u64 = index.iter().filter(|e| (e.layer as usize) < cfg.layers).map(|e| e.size).sum();
        let offload = pplan.offload;
        if gpu.integrated {
            eprintln!("plan: Resident (store {:.1} GB, unified memory): {}", store_bytes as f64 / 1e9, pplan.reason);
        } else {
            eprintln!(
                "plan: {} (store {:.1} GB, VRAM {:.1} GB free of {:.1} GB): {}",
                if offload { "Offload" } else { "Resident" },
                store_bytes as f64 / 1e9,
                free0 as f64 / 1e9,
                gpu.total() as f64 / 1e9,
                pplan.reason
            );
        }
        let mut off_resident: Vec<Vec<DevBuf>> = Vec::new();
        // (a FIFO store is read once, by HostStore::load)
        let efile = match offload {
            true => None,
            false => {
                Some(std::fs::File::open(&efile_path).map_err(|e| Error(format!("{}: {e}", efile_path.display())))?)
            }
        };
        let eidx = if offload { 0 } else { plan.open(&efile_path)? };
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut fmt_counts = [0usize; store::NCODES];
        for li in 0..cfg.layers {
            let p = format!("model.layers.{li}.");
            let ple = if cfg.ple_layers.contains(&li) {
                let qq = format!("{p}ple.");
                Some(PleW {
                    key: hl(&format!("{qq}key_proj"))?,
                    val: hl(&format!("{qq}value_proj"))?,
                    norm_key: off(&format!("{qq}norm_key.weight"))?,
                    norm_query: off(&format!("{qq}norm_query.weight"))?,
                    norm_conv: off(&format!("{qq}norm_conv.weight"))?,
                    conv_w: off(&format!("{qq}conv1d.weight"))?,
                })
            } else {
                None
            };
            let mixer = if cfg.linear[li] {
                let qq = format!("{p}linear_attn.");
                Mixer::Lin(LinW {
                    qkvz: q2(&format!("{qq}in_proj_qkv"), &format!("{qq}in_proj_z"))?,
                    ba: hl2(&format!("{qq}in_proj_b"), &format!("{qq}in_proj_a"))?,
                    conv_w: off(&format!("{qq}conv1d.weight"))?,
                    alog: off(&format!("{qq}A_log"))?,
                    dtb: off(&format!("{qq}dt_bias"))?,
                    nw: off(&format!("{qq}norm.weight"))?,
                    out: q(&format!("{qq}out_proj"))?,
                })
            } else {
                let qq = format!("{p}self_attn.");
                Mixer::Attn(AttnW {
                    q: q(&format!("{qq}q_proj"))?,
                    kv: hl2(&format!("{qq}k_proj"), &format!("{qq}v_proj"))?,
                    iqk: hl(&format!("{qq}indexer.index_qk_proj"))?,
                    qn: off(&format!("{qq}q_norm.weight"))?,
                    kn: off(&format!("{qq}k_norm.weight"))?,
                    iqn: off(&format!("{qq}indexer.q_layernorm.weight"))?,
                    ikn: off(&format!("{qq}indexer.k_layernorm.weight"))?,
                    o: q(&format!("{qq}o_proj"))?,
                })
            };
            let m = format!("{p}mlp.");
            // offload: the experts table is built after the dense weights are in (the store is read last)
            let ex = match offload {
                true => LayerExperts {
                    buf: DevBuf::new(256)?,
                    table: DevBuf::zeroed(256 * 12)?,
                    sign: DevBuf::zeroed(2048)?,
                    counts: [0; store::NCODES],
                },
                false => store::plan_layer(&index, efile.as_ref().unwrap(), &mut plan, eidx, li as i32, cfg.n_experts)?,
            };
            for (a, b) in fmt_counts.iter_mut().zip(ex.counts) {
                *a += b;
            }
            let rb = DevBuf::zeroed(260 * H * 2)?;
            let moe = MoeW {
                router: HLin { w: rb.ptr, n: 257, k: H },
                _router_buf: rb,
                sgu: q2(&format!("{m}shared_expert.gate_proj"), &format!("{m}shared_expert.up_proj"))?,
                sdown: q(&format!("{m}shared_expert.down_proj"))?,
                sgate: off(&format!("{m}shared_expert_gate.weight"))?,
                ex,
            };
            layers.push(LayerW {
                ple,
                attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
                mixer,
                mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
                moe,
            });
        }
        eprintln!("{}", store::format_counts(&fmt_counts));
        let mixer = hyper("model.hyper_connection_mixer.", false)?;
        let lm8 = q(lmb)?;
        if o.lm_head_full {
            eprintln!("lm_head: full vocabulary ({vocab_a} rows, identity map)");
        }
        let ng_store = crate::ngram::Store::locate(&cfg, &wd)?;
        let ng_resident = ng_store.resident_path();
        let ngram = NGram::new(&cfg, ng_store, &mut plan)?;
        let mtp_path = wd.join("mtp").join("mtp-int8.safetensors");
        let mtp_load = match o.mtp {
            0 => None,
            _ if !pplan.mtp => {
                eprintln!("MTP off (plan; MICRINF_OFFLOAD_MTP=1 enables it with the offload strategy)");
                None
            }
            _ if mtp_path.exists() => {
                let main: Vec<i32> = index.iter().map(|e| e.format).collect();
                let m = mtp::MtpLoad::plan(&mut plan, &mtp_path, &main)?;
                if let Some(t) = m.inst3 {
                    store::set_inst3(t);
                    upload_inst3(&cuda, &t)?;
                    eprintln!("store: 3INST table for both expert stores (rate codes <= {})", t.max_code);
                }
                Some(m)
            }
            _ => {
                eprintln!("warning: {} missing: MTP off", mtp_path.display());
                None
            }
        };
        // ---------------------------------------------------------------- reads
        let threads = std::env::var("MICRINF_LOAD_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(8);
        let (bytes, secs) = plan.run(&cuda, threads)?;
        if let Some(m) = &mtp_load {
            m.fill_c8()?;
        }
        // hyper projections: decoded from their trellis codes, quantized to INT8 g128 (w = s q + b)
        if !hy_jobs.is_empty() {
            let t = Instant::now();
            for (base, wo, so, bo) in &hy_jobs {
                let (rows, cols, v) = crate::c8::decode_dense(&st, &c8t, base)?;
                let g = cols / 128;
                let (mut q, mut sc, mut bi) = (vec![0u8; rows * cols], vec![0u16; rows * g], vec![0u16; rows * g]);
                for r in 0..rows * g {
                    let x: Vec<f32> = v[r * 128..(r + 1) * 128].iter().map(|&h| f16_to_f32(h)).collect();
                    let (lo, hi) = x.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |a, &y| (a.0.min(y), a.1.max(y)));
                    // the scale and bias as stored (fp16): the codes are rounded against them
                    let s16 = f32_to_f16(if hi > lo { (hi - lo) / 255.0 } else { 1.0 });
                    let b16 = f32_to_f16(lo);
                    let (sf, bf) = (f16_to_f32(s16), f16_to_f32(b16));
                    sc[r] = s16;
                    bi[r] = b16;
                    for (o, &y) in q[r * 128..(r + 1) * 128].iter_mut().zip(&x) {
                        *o = ((y - bf) / sf).round().clamp(0.0, 255.0) as u8;
                    }
                }
                crate::cuda::copy_h2d(arena.at(*wo), &q)?;
                crate::cuda::copy_h2d(arena.at(*so), crate::util::as_bytes(&sc))?;
                crate::cuda::copy_h2d(arena.at(*bo), crate::util::as_bytes(&bi))?;
            }
            eprintln!("dense: {} projections quantized to INT8 in {:.1} s", hy_jobs.len(), t.elapsed().as_secs_f64());
        }
        // directly run codes: the scales (F32) and signs go to their places in the arena
        for (base, tag, so, go) in &tr_jobs {
            let (sc, sg) = crate::c8::scales_signs(&st, base, tag)?;
            crate::cuda::copy_h2d(arena.at(*so), crate::util::as_bytes(&sc))?;
            crate::cuda::copy_h2d(arena.at(*go), crate::util::as_bytes(&sg))?;
        }
        if !tr_jobs.is_empty() {
            eprintln!("dense: {} trellis-coded tensors run directly from their codes (no FP16 copy)", tr_jobs.len());
        }
        if !c8_jobs.is_empty() {
            let t = Instant::now();
            for (base, off) in &c8_jobs {
                let (_, _, v) = crate::c8::decode_dense(&st, &c8t, base)?;
                crate::cuda::copy_h2d(arena.at(*off), crate::util::as_bytes(&v))?;
            }
            eprintln!(
                "dense: {} trellis-coded tensors decoded to fp16 in {:.1} s",
                c8_jobs.len(),
                t.elapsed().as_secs_f64()
            );
        }
        // lm_head stage 1 trellis-coded (tag s1, instead of lm_head-q4.bin): run directly from its codes (lm1t), or
        // (not mul1 / not rows4 512 bits: the Mac editions) its rows decoded to FP16, an FP16 GEMV
        let mut lm1t = None;
        let lm1h = match c8t.get(lmb, "s1") {
            Some(c) => {
                let t = Instant::now();
                let (rows, cols) =
                    (st.info(&format!("{lmb}.s1_scales"))?.shape[0], st.info(&format!("{lmb}.s1_signs"))?.shape[0]);
                if rows != vocab_a || cols != H {
                    return Err(Error(format!("{lmb}.s1: {rows} x {cols}")));
                }
                if crate::c8::direct_ok(&c, rows, cols)
                    && c.rows4
                    && c.n == 512
                    && cols == 2048
                    && !std::env::var("MICRINF_DENSE_DIRECT").is_ok_and(|v| v == "0")
                {
                    let (sc, sg) = crate::c8::scales_signs(&st, lmb, "s1")?;
                    let (words, _) = crate::c8::read::<u32>(&st, &format!("{lmb}.s1_words"), "U32")?;
                    lm1t = Some(Lm1t {
                        w: DevBuf::from_slice(&words)?,
                        sc: DevBuf::from_slice(&sc)?,
                        sg: DevBuf::from_slice(&sg)?,
                    });
                    eprintln!(
                        "{lmb} stage 1: trellis-coded, run directly from its codes ({rows} rows, {:.2} GB)",
                        (words.len() * 4) as f64 / 1e9
                    );
                    None
                } else {
                    let (rows, cols, v) = crate::c8::decode_f16(&st, lmb, "s1", c)?;
                    let b = DevBuf::from_slice(&v)?;
                    eprintln!(
                        "{lmb} stage 1: trellis-coded, decoded to fp16 in {:.1} s ({rows} rows, {cols} cols)",
                        t.elapsed().as_secs_f64()
                    );
                    Some(b)
                }
            }
            None => None,
        };
        let lm_same_signs = match (lm1t.as_ref(), c8t.dense(lmb)) {
            (Some(l), Some((tag, _))) => {
                let a: Vec<i8> = l.sg.to_vec()?;
                a == crate::c8::scales_signs(&st, lmb, &tag)?.1
            }
            _ => true,
        };
        // the files just read are in device memory / RAM now: their pages need not stay in the page cache
        for f in [dense_path.clone(), ng_resident, mtp_path.clone()].iter().chain(if offload {
            None
        } else {
            Some(&efile_path)
        }) {
            if let Ok(fh) = std::fs::File::open(f) {
                crate::ngram::drop_cache(&fh, 0, 0);
            }
        }
        // MICRINF_EMBED_RAM: everything the engine needs from the dense file is read now; close it before the store
        // loads (its memory can go when it lives on a transient file system)
        let mut lm4_src = None;
        let mut st = st;
        if EMBED_RAM.get().is_some() {
            lm4_src = if c8t.is_c8(lmb) { None } else { Some(lm4_source(&st)?) };
            st.file = std::fs::File::open("/dev/null")?;
            eprintln!("dense model file closed (embedding table in RAM)");
        }
        // offload: now the store (after the dense file, which may then be dropped from a transient file system)
        let kv_full = sizes.kv(o.kv_cache, cap, pplan.mtp);
        let mut ram_why = String::new();
        let host = if offload {
            let mem = crate::hw::detect_memory();
            let avail = mem.effective_available();
            let (budget, why) = crate::policy::pinned_budget(store_bytes, avail, kv_full);
            if budget < store_bytes
                && !crate::cpu_experts::trellis_supported()
                && index.iter().any(|e| store::is_trellis(e.format))
            {
                return Err(Error(format!(
                    "not enough RAM: the expert store ({:.1} GB) must be pinned whole on a CPU without AVX2 (trellis records \
                     cannot be computed on the CPU), but only {:.1} GB can be pinned ({why}); free memory or use a machine with more RAM",
                    store_bytes as f64 / 1e9,
                    budget as f64 / 1e9
                )));
            }
            if budget < store_bytes.min(crate::hw::MIN_PINNED) {
                return Err(Error(format!(
                    "not enough RAM for the Offload strategy: {:.1} GB available (effective: min(MemAvailable, cgroup limit - usage)), \
                     the pinned expert store needs at least {:.1} GB besides {:.1} GB of reserve ({why}); free memory, raise the \
                     container's memory limit, or use a smaller --max-context",
                    avail as f64 / 1e9,
                    crate::hw::MIN_PINNED as f64 / 1e9,
                    (crate::hw::os_headroom() + crate::policy::ram_after_store(kv_full)) as f64 / 1e9
                )));
            }
            eprintln!("expert store: pinned budget {:.2} GB = {why}", budget as f64 / 1e9);
            ram_why = format!("pinned {:.1} GB of {:.1} GB ({why})", budget as f64 / 1e9, store_bytes as f64 / 1e9);
            let h = crate::offload::HostStore::load(&store_dir, &index, cfg.layers, budget as usize)?;
            for (li, l) in layers.iter_mut().enumerate() {
                let (ex, res) = crate::offload::layer_experts(&h, li)?;
                for (a, b) in fmt_counts.iter_mut().zip(ex.counts) {
                    *a += b;
                }
                l.moe.ex = ex;
                off_resident.push(res);
            }
            eprintln!("{}", store::format_counts(&fmt_counts));
            Some(h)
        } else {
            None
        };
        // n-gram: the whole table in RAM when the memory left allows it (MICRINF_NGRAM_FULL=1|0 forces), else tiers 0+1
        let mut ngram = ngram;
        let avail = crate::hw::effective_available();
        let ng_reserve = crate::hw::os_headroom() + crate::policy::ram_after_store(kv_full);
        let ng_full = match std::env::var("MICRINF_NGRAM_FULL").as_deref() {
            Ok("1") => true,
            Ok("0") => false,
            _ => avail + ngram.ram_bytes() >= ngram.full_bytes() + ng_reserve,
        };
        if ng_full && !ngram.is_full() {
            ngram.load_full(16)?;
        }
        let ng_lock = ngram.lock();
        eprintln!(
            "n-gram: {}{} ({:.1} GB available, whole table {:.1} GB + reserve {:.1} GB{})",
            ngram.describe(),
            match &ng_lock {
                Err(e) => format!("; not mlocked: {e}"),
                Ok(()) => String::new(),
            },
            avail as f64 / 1e9,
            ngram.full_bytes() as f64 / 1e9,
            ng_reserve as f64 / 1e9,
            if ng_full { "" } else { ": tiers only" }
        );
        // router + shared expert gate as one fp16 GEMV (rows 0..256 router logits, row 256 the gate)
        for (li, l) in layers.iter().enumerate() {
            let m = format!("model.layers.{li}.mlp.");
            let r = hl(&format!("{m}gate"))?;
            if r.n != 256 || r.k != H {
                return Err(Error(format!("layer {li}: router shape {}x{}", r.n, r.k)));
            }
            crate::cuda::copy_d2d(l.moe.router.w, r.w, 256 * H * 2)?;
            crate::cuda::copy_d2d(l.moe.router.w + (256 * H * 2) as u64, l.moe.sgate, H * 2)?;
        }
        eprintln!(
            "weights {:.2} GB read in {:.1} s ({:.2} GB/s)",
            bytes as f64 / 1e9,
            secs,
            bytes as f64 / 1e9 / secs.max(1e-9)
        );
        // ---------------------------------------------------------------- state + activations
        let mut state = Vec::new();
        // elastic KV (offload; MICRINF_KV_ELASTIC=0 disables): kc / vc are VMM address ranges backed up to the
        // tokens in use, so the expert slots keep the VRAM a long context does not need yet
        let elastic = offload && std::env::var("MICRINF_KV_ELASTIC").map(|v| v != "0").unwrap_or(true);
        let mut kv_arenas: Vec<crate::cuda::VmmArena> = Vec::new();
        let mut kv_groups: Vec<crate::cuda::VmmArena> = Vec::new();
        let dev = cuda.dev;
        let kvbuf = |ar: &mut Vec<crate::cuda::VmmArena>, n: usize| -> Result<DevBuf> {
            if !elastic {
                return DevBuf::zeroed(n);
            }
            let a = crate::cuda::VmmArena::reserve(dev, n)?;
            let v = a.view();
            ar.push(a);
            Ok(v)
        };
        // recurrent state slots: a verify pass of k + 1 rows keeps the state after each row until the commit
        let kmax = if mtp_load.is_some() { o.mtp.min(RM - 1) } else { 0 };
        // offload: state slots for passes of RM rows only when short prompts run as multi-row decode passes
        // (MICRINF_OFFLOAD_PASS_MAX > 0); otherwise a sequence's passes have kmax + 1 rows as with Resident (each
        // further DeltaNet slot is 60 MB of VRAM per sequence that the expert slots keep)
        let slot_rows = if offload && offload_pass_max() > 0 { RM } else { kmax + 1 };
        let (nds, ncs) = (slot_rows, slot_rows + 1);
        if cfg.layers + 1 > TAB_ENTRIES {
            return Err(Error("too many layers for the state table".into()));
        }
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                state.push(LayerState {
                    st: Some(
                        (0..nds)
                            .map(|_| DevBuf::zeroed(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4))
                            .collect::<Result<Vec<_>>>()?,
                    ),
                    conv: Some(
                        (0..ncs).map(|_| DevBuf::zeroed((cfg.conv_k - 1) * cd * 2)).collect::<Result<Vec<_>>>()?,
                    ),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    kc: Some(kvbuf(&mut kv_arenas, 2 * cap * o.kv_cache.row_bytes())?),
                    vc: Some(kvbuf(&mut kv_arenas, 2 * cap * o.kv_cache.row_bytes())?),
                    // raw indexer keys: a ring of IK_RING rows (kv.rs), whatever the capacity
                    ik: Some(DevBuf::zeroed(crate::kv::IK_RING * 128 * 2)?),
                    // (elastic: backed with the K / V rows, 84 MB per sequence at 128K stay with the slots)
                    kg: Some(kvbuf(&mut kv_groups, cap / 4 * 128 * 2)?),
                });
            }
        }
        let kvb = kv_bytes_per_token(o.kv_cache, false) * cap;
        eprintln!(
            "KV cache {} ({} positions, {:.0} MiB + indexer key ring {:.0} MiB)",
            o.kv_cache,
            cap,
            kvb as f64 / (1 << 20) as f64,
            crate::kv::ik_ring_bytes(1) as f64 / (1 << 20) as f64
        );
        let f16b = |n: usize| DevBuf::zeroed(n * 2);
        let nb = vocab_a.div_ceil(BLOCK);
        let pen_words = vocab_a.div_ceil(32);
        let act = Act {
            hx: f16b(BM * HC)?,
            hn: f16b(BM * HC)?,
            bip: DevBuf::zeroed(BM * 16 * 4)?,
            act: DevBuf::zeroed(BM * 8 * 512 * 4)?,
            dn: f16b(BM * 256)?,
            mixed: f16b(BM * H)?,
            inj: f16b(BM * 8)?,
            qkvz: f16b(BM * 12288)?,
            gx: f16b(BM * 4096)?,
            gxs: DevBuf::zeroed(BM * 256 * 4)?,
            ba: f16b(BM * 64)?,
            o: DevBuf::zeroed(BM * 4096 * 4)?,
            qg: f16b(BM * 8192)?,
            kv: f16b(BM * 1024)?,
            qk: f16b(BM * 640)?,
            q: f16b(BM * 4096)?,
            og: f16b(BM * 4096)?,
            iq: f16b(512)?,
            sc: DevBuf::zeroed(cap / 4 * 4)?,
            toks: DevBuf::zeroed((KG * 4 + 4) * 4)?,
            part: DevBuf::zeroed(16 * SDPA_SPLITS * (2 + 256) * 4)?,
            rl: f16b(BM * 260)?,
            idx: DevBuf::zeroed(BM * 8 * 4)?,
            w: f16b(BM * 8)?,
            xr: f16b(BM * H)?,
            gu: DevBuf::zeroed(BM * 8 * 1024 * 4)?,
            y: f16b(BM * 8 * H)?,
            sgu: f16b(BM * 1024)?,
            sh: f16b(BM * H)?,
            knr: f16b(BM * HC)?,
            kn: f16b(BM * HC)?,
            qn: f16b(BM * HC)?,
            val: f16b(BM * H)?,
            gv: f16b(BM * HC)?,
            gvn: f16b(BM * HC)?,
            ple: (0..ncs).map(|_| f16b(9 * HC)).collect::<Result<Vec<_>>>()?,
            logits: f16b(BM * nb * BLOCK)?,
            cand: DevBuf::zeroed(BM * nb * TOPK * 4)?,
            cand_vals: DevBuf::zeroed(BM * nb * TOPK * 4)?,
            out: DevBuf::zeroed(BM * 8)?,
            inp: DevBuf::zeroed(INP_BYTES)?,
            vmap: DevBuf::from_slice(&vocab_map)?,
            pen: DevBuf::zeroed((PEN_HEAD + pen_words) * 4)?,
            scr: {
                // B = 0, no row flagged, the Latin-initial bitmap from the token texts (all zero without them)
                let mut w = vec![0u32; 1 + SCR_ROWS + pen_words];
                if let Some(tb) = &o.token_bytes {
                    for (i, &t) in vocab_map.iter().enumerate() {
                        if t >= 0 && tb.0.get(t as usize).is_some_and(|b| script::latin_initial(b)) {
                            w[1 + SCR_ROWS + i / 32] |= 1 << (i % 32);
                        }
                    }
                }
                DevBuf::from_slice(&w)?
            },
            gd: DevBuf::from_slice(&guard::Guard::new(pen_words).words())?,
            iota: match std::env::var("MICRINF_LM_EXACT").map(|v| v == "1").unwrap_or(false) {
                true => Some(DevBuf::from_slice(&(0..vocab_a as i32).collect::<Vec<_>>())?),
                false => None,
            },
        };
        // the 4-bit stage-1 copy (unused when stage 1 is trellis-coded: lm1h)
        let lm4 = if lm1h.is_some() || lm1t.is_some() {
            [DevBuf::new(256)?, DevBuf::new(256)?, DevBuf::new(256)?]
        } else {
            [DevBuf::new(vocab_a * H / 2)?, DevBuf::new(vocab_a * H / 128 * 2)?, DevBuf::new(vocab_a * H / 128 * 2)?]
        };
        let mut pen_h = vec![0u32; PEN_HEAD + pen_words];
        pen_h[1..PEN_HEAD].fill(u32::MAX);
        let mut pen_rev = vec![-1i32; cfg.vocab.max(1)];
        for (i, &t) in vocab_map.iter().enumerate() {
            if t >= 0 && (t as usize) < pen_rev.len() {
                pen_rev[t as usize] = i as i32;
            }
        }
        let mtp = match mtp_load {
            Some(l) => {
                let m = mtp::Mtp::new(l, cap, o.kv_cache, vocab_a)?;
                eprintln!("MTP head: up to {kmax} drafts per cycle ({:.2} GB)", m.bytes() as f64 / 1e9);
                Some(m)
            }
            None => None,
        };
        // identity of the model for persisted conversations (engine_swap.rs)
        let model_id = swap::model_identity(&wd, &store_dir, mtp.as_ref().map(|_| mtp_path.as_path()));
        let mut e = Engine {
            ev: (Event::new()?, Event::new()?),
            prof: std::cell::RefCell::new(None),
            side: vec![crate::cuda::Stream::new()?, crate::cuda::Stream::new()?, crate::cuda::Stream::new()?],
            fork_ev: Event::new()?,
            join_ev: vec![Event::new()?, Event::new()?, Event::new()?],
            cur: std::cell::Cell::new(0),
            gm: std::cell::Cell::new(false),
            qmv_direct: std::env::var("MICRINF_QMV_STAGED").map(|v| v != "1").unwrap_or(true),
            pf: None,
            kv_el: if elastic {
                Some(KvElastic { arenas: kv_arenas, groups: kv_groups, tokens: 0, peak: (0, 0) })
            } else {
                None
            },
            off: match host {
                Some(h) => Some(Off {
                    _host: h,
                    layers: Vec::new(),
                    shared: crate::offload::OffShared::new()?,
                    _cpu: None,
                    yielded: 0,
                    yield_peak: 0,
                    opts: crate::offload::OffloadOpts::from_env(),
                    resident: off_resident,
                    staging: DevBuf::new(256)?,
                    staging_rec: 0,
                    staging_slots: 0,
                    round_table: DevBuf::zeroed(256 * 8)?,
                    pf_cpu: None,
                    pf_copy: None,
                    pf_freq: std::cell::RefCell::new(vec![0; 256 * cfg.layers]),
                    routed: 0,
                    next_rebalance: REBALANCE_FIRST,
                    rebalanced: (0, 0),
                }),
                None => None,
            },
            concurrent: o.concurrent && std::env::var("MICRINF_CUDA_CONCURRENT").map(|v| v != "0").unwrap_or(true),
            inp_h: HostBuf::new(INP_BYTES)?,
            out_h: HostBuf::new(BM * 8)?,
            cuda,
            cfg,
            st,
            lm4_src,
            _arena: arena,
            lm8,
            lm4,
            lm1h,
            lm1t,
            lm_xr: DevBuf::new(2 * 64 * 2048 * 4)?,
            tr_xr: DevBuf::new(4 * TR_XR_STREAM * 2)?,
            pf_top: std::env::var("MICRINF_OFFLOAD_PF").ok().and_then(|v| v.parse().ok()).unwrap_or(8),
            pf_max: std::env::var("MICRINF_OFFLOAD_PF_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
            pf_list: DevBuf::zeroed(2048)?,
            ng_ctl: crate::cuda::HostBuf::mapped(256, true)?,
            ng_row: crate::cuda::HostBuf::mapped(H * 2, true)?,
            ng_seq: 0,
            ng_defer: std::env::var("MICRINF_NG_DEFER").map(|v| v != "0").unwrap_or(true),
            pf_x: DevBuf::zeroed(2048 * 2)?,
            pf_fork: Event::new()?,
            pf_done: Event::new()?,
            pf_pending: std::cell::Cell::new(false),
            lm_same_signs,
            mixer,
            layers,
            state,
            act,
            ngram,
            vocab_map,
            capacity: cap,
            kv: o.kv_cache,
            pos: 0,
            scur: 0,
            ccur: 0,
            nds,
            ncs,
            kmax,
            spec: None,
            mtp,
            vocab_a,
            graphs: HashMap::new(),
            use_graph: o.icb,
            pen_h,
            pen_dirty: true,
            pen_on: false,
            pen_rev,
            scr_h: [0; 1 + SCR_ROWS],
            scr_dirty: false,
            text: o.token_bytes.clone(),
            script: None,
            guard: guard::Guard::new(pen_words),
            plan: pplan.clone(),
            policy_in: Some((gpu.clone(), free0, sizes.clone(), req.clone())),
            plan_note: (ram_why.clone(), o.capacity_auto),
            hw: hw.clone(),
            batch: None,
            seqs: seq::Seqs::one(),
            swap: swap::SwapState::new(o.cache_dir.as_deref(), model_id),
            kvp: None,
            kv_cap: cap,
        };
        if e.lm1h.is_none() && e.lm1t.is_none() {
            e.init_lm4(o)?;
        }
        // offload (10 GB class GPUs): smaller prefill chunks and no FP16 weight copies (prefill dequantizes per GEMM)
        let rows = match std::env::var("MICRINF_PREFILL_ROWS").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(r) => r,
            None => pplan.pf_rows,
        };
        if rows > 0 {
            e.pf = e.new_prefill(rows)?;
        }
        if e.off.is_some() {
            // the first KV step is backed before the slots take the rest of the VRAM
            e.kv_need(KV_STEP)?;
            e.offload_init()?;
        }
        let tw = Instant::now();
        e.step(0)?;
        e.reset();
        // the first cuBLAS calls load their kernel libraries (~80 ms of GPU idle in the first prompt): a short dummy
        // prefill at start-up (MICRINF_PF_WARMUP rows, 0 = off)
        let wu: usize = std::env::var("MICRINF_PF_WARMUP")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(if e.off.is_some() { 16 } else { 512 });
        if e.pf.is_some() && wu > 4 {
            let ids = vec![e.cfg.eos as u32; wu.min(e.capacity)];
            e.prefill_chunked(&ids, &mut |_, _| {}, &|| false)?;
            e.reset();
        }
        e.ngram.resident_hits = 0;
        e.ngram.ssd_reads = 0;
        e.ngram.ssd_ns = 0;
        // (development: MICRINF_KV_PAGES=N runs every pass through a paged pool of N sequences)
        if let Some(n) = std::env::var("MICRINF_KV_PAGES").ok().and_then(|v| v.parse::<usize>().ok()) {
            e.kv_pages_init(n)?;
        }
        e.record_plan(&ram_why, o.capacity_auto);
        let (free, total) = e.cuda.mem_info()?;
        eprintln!(
            "warm-up step {:.2} s; engine ready in {:.1} s (device memory free {:.1} / {:.1} GB)",
            tw.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            free as f64 / 1e9,
            total as f64 / 1e9
        );
        Ok(e)
    }

    /// Records the load-time decisions for `/engine/v1/status` and the TUI (hw::info "plan") and logs them.
    fn record_plan(&self, ram: &str, capacity_auto: bool) {
        let p = &self.plan;
        let slots = self.off.as_ref().map(|o| {
            let mut n = 0usize;
            let mut b = 0usize;
            for l in &o.layers {
                for f in 1..store::NFMT {
                    n += l.param.slots[f] as usize;
                    b += l.param.slots[f] as usize * l.param.slot_bytes[f] as usize;
                }
            }
            (n, b)
        });
        let mut summary = format!(
            "{} · context {}{} · MTP {}",
            if p.offload { "Offload" } else { "Resident" },
            self.capacity,
            if capacity_auto { " (default for this GPU)" } else { "" },
            if self.mtp.is_some() { format!("on (k={})", self.kmax) } else { "off".into() }
        );
        if let Some((n, b)) = slots {
            summary +=
                &format!(" · slot pool {:.2} GB ({n} slots; planned {:.2} GB)", b as f64 / 1e9, p.pool as f64 / 1e9);
        }
        if let Some(o) = &self.off {
            summary += &format!(" · CPU experts on {} threads", o.opts.cpu_threads);
        }
        if !ram.is_empty() {
            summary += &format!(" · {ram}");
        }
        summary += &format!(" · n-gram {}", self.ngram.describe());
        eprintln!("plan: {summary}");
        crate::hw::set_info(
            "plan",
            serde_json::json!({
                "strategy": if p.offload { "offload" } else { "resident" },
                "context": self.capacity,
                "context_default": capacity_auto,
                "mtp": self.mtp.is_some(),
                "mtp_drafts": self.kmax,
                "slot_pool_bytes": slots.map(|s| s.1),
                "slots": slots.map(|s| s.0),
                "pinned_store_bytes": self.off.as_ref().map(|o| o._host.bytes),
                "cold_store_bytes": self.off.as_ref().map(|o| o._host.cold_bytes),
                "cpu_threads": self.off.as_ref().map(|o| o.opts.cpu_threads),
                "cpu_trellis": crate::cpu_experts::trellis_supported(),
                "prefill_rows": self.pf.as_ref().map(|p| p.rows),
                "f16_copies": p.f16_copies && self.off.is_none(),
                "ngram": self.ngram.describe(),
                "ngram_full": self.ngram.is_full(),
                "ngram_ram_bytes": self.ngram.ram_bytes(),
                "memory_locked_bytes": crate::mlock::stats().cpu,
                "reason": p.reason,
                "ram": ram,
                "summary": summary,
            }),
        );
    }

    /// n-gram counters since the start: rows from RAM, rows read from the SSD and their read time.
    pub fn ngram_stats(&self) -> String {
        let g = &self.ngram;
        format!(
            "n-gram: {} rows from RAM, {} from the SSD in {:.3} s ({:.1} us per row, {})",
            g.resident_hits,
            g.ssd_reads,
            g.ssd_ns as f64 / 1e9,
            if g.ssd_reads > 0 { g.ssd_ns as f64 / 1e3 / g.ssd_reads as f64 } else { 0.0 },
            g.describe()
        )
    }

    // ------------------------------------------------------------------------------------------------- offload
    /// Slot pools (the VRAM left after every other allocation, minus a reserve) and the CPU workers.
    fn offload_init(&mut self) -> Result<()> {
        let off = self.off.as_mut().unwrap();
        // prefill staging (MICRINF_OFFLOAD_STAGING_MB, default 256): slots of the largest record format
        if self.pf.is_some() {
            let rec = (0..store::NCODES as i32)
                .filter(|f| off._host.fmt.contains(f))
                .filter_map(store::record_bytes)
                .max()
                .unwrap_or(1 << 21)
                .div_ceil(256)
                * 256;
            let mb: usize =
                std::env::var("MICRINF_OFFLOAD_STAGING_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
            off.staging_slots = ((mb << 20) / rec).max(1);
            off.staging_rec = rec;
            off.staging = DevBuf::new(off.staging_slots * rec)?;
            // one routing table per round, written before the rounds are queued
            off.round_table = DevBuf::zeroed((2 + 256usize.div_ceil((off.staging_slots / 2).max(1))) * 256 * 8)?;
            off.pf_cpu = Some(crate::cuda::HostBuf::mapped(PF_CPU_MAX * (H * 2 + 4), true)?);
            if std::env::var("MICRINF_OFFLOAD_PF_OVERLAP").map(|v| v != "0").unwrap_or(true) {
                let (ev, fr) = (
                    [crate::cuda::Event::new()?, crate::cuda::Event::new()?],
                    [crate::cuda::Event::new()?, crate::cuda::Event::new()?],
                );
                // the released events start completed (nothing uses the halves yet)
                fr[0].record(&self.cuda.stream)?;
                fr[1].record(&self.cuda.stream)?;
                off.pf_copy = Some((crate::cuda::Stream::new()?, ev, fr));
            }
        }
        // (MICRINF_VRAM_GB: as if the GPU had that much memory)
        let free = self
            .hw
            .gpu
            .as_ref()
            .map(|g| g.free(self.cuda.mem_info().map(|m| m.0 as u64).unwrap_or(0)) as usize)
            .unwrap_or(0);
        let budget = match off.opts.vram_gb {
            Some(g) => (g * 1e9) as usize,
            None => free.saturating_sub(off.opts.reserve_mb << 20),
        };
        let nl = self.layers.len();
        let cpu_trellis = crate::cpu_experts::trellis_supported();
        let host = &off._host;
        let mut slots = [0usize; store::NFMT];
        for li in 0..nl {
            let mut st = crate::offload::layer_state(
                host,
                &self.layers[li].moe.ex,
                li,
                budget / nl,
                &off.opts,
                cpu_trellis,
                self.cuda.dev,
            )?;
            st.keep(std::mem::take(&mut off.resident[li]));
            for (a, b) in slots.iter_mut().zip(st.slots()) {
                *a += b as usize;
            }
            off.layers.push(st);
        }
        let sh = &off.shared;
        let mut cpu_note = String::new();
        if off.opts.cpu_budget > 0 && off.opts.cpu_threads > 0 {
            let runner = crate::cpu_experts::CpuRunner::start(
                sh.job.ptr as *mut OffJob,
                sh.hidden.ptr as *const u16,
                sh.cpu_out.ptr as *mut u16,
                sh.done.ptr as *mut i32,
                off.opts.cpu_threads,
            );
            // the CPU cost of each record class measured on this machine (its threads, its AVX2): a pair of one
            // record of the class; CPU experts are left off when no class beats reading its record over PCIe
            let mut keep = true;
            if off.opts.calibrate && cpu_trellis {
                let t0 = Instant::now();
                let host = &off._host;
                let (mut lo, mut hi, mut wins, mut n) = (f64::MAX, 0f64, 0, 0);
                let mut rate = [0f32; store::NFMT];
                for f in 1..store::NFMT {
                    let sb = host.class_bytes[f].div_ceil(256) * 256;
                    // a record of the class's most common format (a class can hold several formats of one size,
                    // mul1 and 3INST ones among them)
                    let mut count = vec![0usize; store::NCODES];
                    for e in 0..host.cls.len() {
                        if host.cls[e] == f as i32 && host.rec[e].1 != 0 {
                            count[host.fmt[e] as usize] += 1;
                        }
                    }
                    let Some(top) = (0..store::NCODES).filter(|&c| count[c] > 0).max_by_key(|&c| count[c]) else {
                        continue;
                    };
                    let e = (0..host.cls.len()).find(|&e| host.fmt[e] == top as i32 && host.rec[e].1 != 0).unwrap();
                    if sb == 0 {
                        continue;
                    }
                    let t = runner.time_pair(host.rec[e].0, host.fmt[e]);
                    rate[f] = (sb as f64 / (t * off.opts.cpu_gbps as f64 * 1e9)) as f32;
                    (lo, hi, n) = (lo.min(t), hi.max(t), n + 1);
                    wins += usize::from(t < sb as f64 / (off.opts.pcie_gbps as f64 * 1e9));
                }
                if n > 0 {
                    for st in off.layers.iter_mut() {
                        for f in 1..store::NFMT {
                            if rate[f] > 0.0 {
                                st.param.cpu_rate[f] = rate[f];
                            }
                        }
                    }
                    keep = wins > 0;
                    cpu_note = format!(
                        "; CPU measured: {:.0}-{:.0} us per routed pair on {} threads, faster than PCIe for {wins} of {n} \
                         record classes ({:.2} s){}",
                        lo * 1e6,
                        hi * 1e6,
                        off.opts.cpu_threads,
                        t0.elapsed().as_secs_f64(),
                        if keep { "" } else { ": CPU experts off" }
                    );
                }
            }
            if keep {
                off._cpu = Some(runner);
            }
        }
        let (free2, _) = self.cuda.mem_info()?;
        eprintln!(
            "offload: {:.2} GB of VRAM slots (int8 {} int4 {} trellis4 {} trellis6 {} trellis3 {} trellis2 {} fmt2 {} over {nl} layers), {:.2} GB free; CPU experts: {} per pass on {} threads{}{cpu_note}",
            budget as f64 / 1e9,
            slots[1],
            slots[4],
            slots[2],
            slots[3],
            slots[5],
            slots[6],
            slots[7..].iter().sum::<usize>(),
            free2 as f64 / 1e9,
            if off._cpu.is_some() { off.opts.cpu_budget } else { 0 },
            off.opts.cpu_threads,
            if cpu_trellis { " (trellis on the CPU: AVX2)" } else { " (trellis on the GPU only)" }
        );
        Ok(())
    }

    /// Elastic KV: back the KV ranges up to `need` positions (in KV_STEP steps), releasing expert slots when the free
    /// VRAM does not cover it.
    fn kv_need(&mut self, need: usize) -> Result<()> {
        let Some(kv) = self.kv_el.as_ref() else { return Ok(()) };
        if need <= kv.tokens {
            return Ok(());
        }
        let t = need.div_ceil(KV_STEP).max(1) * KV_STEP;
        let t = t.min(self.capacity);
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        // bytes of the chunks still to back (an over-estimate by at most a chunk per range)
        let (old, gran) = (kv.tokens, kv.arenas.first().map(|a| a.gran).unwrap_or(1 << 21));
        let per_layer = 2 * 2 * ((t - old) * row).div_ceil(gran) * gran + ((t - old) / 4 * 256).div_ceil(gran) * gran;
        let want = per_layer * kv.arenas.len() / 2 + (128 << 20);
        let (free, _) = self.cuda.mem_info()?;
        if free < want {
            self.slots_yield(want - free)?;
        }
        let kv = self.kv_el.as_mut().unwrap();
        for a in kv.arenas.iter_mut() {
            a.back(0, t * row)?;
            a.back(cap * row, t * row)?;
        }
        for g in kv.groups.iter_mut() {
            g.back(0, t / 4 * 256)?;
        }
        kv.tokens = t;
        let b = kv.arenas.iter().chain(kv.groups.iter()).map(|a| a.backed_bytes()).sum::<usize>();
        kv.peak = (kv.peak.0.max(t), kv.peak.1.max(b));
        Ok(())
    }

    /// Offload: counts `rows` routed rows; once enough have been routed since the last time (REBALANCE_FIRST, then
    /// doubling up to REBALANCE_MAX), the slot pools are rebalanced (MICRINF_OFFLOAD_REBALANCE=0: never).
    fn slots_tick(&mut self, rows: usize) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        off.routed += rows;
        if off.routed < off.next_rebalance || off.next_rebalance == usize::MAX {
            return Ok(());
        }
        if std::env::var("MICRINF_OFFLOAD_REBALANCE").is_ok_and(|v| v == "0") {
            off.next_rebalance = usize::MAX;
            return Ok(());
        }
        off.next_rebalance = off.routed + off.routed.clamp(REBALANCE_FIRST, REBALANCE_MAX);
        self.slots_rebalance()
    }

    /// Offload: each layer's slots go to its most often routed experts (offload::fill_slots over the decode counts
    /// `freq` and the prefill counts), within the allocation chunks its pools back now (and, for the planned counts
    /// the elastic pools grow back to, within the chunks planned at load). A layer changes only when at least two
    /// chunks of slots move between formats; the slots a pool gives up are its tail ones (their experts go back to
    /// host memory). The counts are halved afterwards, so recent routing weighs more.
    fn slots_rebalance(&mut self) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        self.cuda.stream.sync()?;
        let gran = crate::cuda::VmmArena::granularity(self.cuda.dev)?;
        let mut pf = off.pf_freq.borrow_mut();
        for li in 0..off.layers.len() {
            let st = &mut off.layers[li];
            let dev: Vec<u32> = DevBuf::read_at(st.param.freq, 256 * 4)?
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let pl = &mut pf[li * 256..(li + 1) * 256];
            let count: Vec<u64> = dev.iter().zip(pl.iter()).map(|(&d, &p)| d as u64 + p as u64).collect();
            let half: Vec<u32> = dev.iter().map(|&d| d / 2).collect();
            crate::cuda::copy_h2d(st.param.freq, crate::util::as_bytes(&half))?;
            pl.iter_mut().for_each(|p| *p /= 2);
            let fmt = &off._host.cls[li * 256..(li + 1) * 256];
            let sb = st.param.slot_bytes;
            let act = crate::offload::fill_slots(fmt, &count, &sb, &st.cap, st.chunks_active(gran), gran);
            let moved: usize =
                (1..store::NFMT).map(|f| (act[f] - st.active[f]).unsigned_abs() as usize * sb[f] as usize).sum();
            if moved < 2 * gran {
                continue;
            }
            let mut planned = crate::offload::fill_slots(fmt, &count, &sb, &st.cap, st.chunks_planned, gran);
            if (1..store::NFMT).any(|f| planned[f] < act[f]) {
                planned = act;
            }
            for f in 1..store::NFMT {
                if act[f] < st.active[f] {
                    let p = OffEvictP { l: st.param, f: f as i32, from: act[f], to: st.active[f] };
                    launch(self.cuda.func("off_evict")?, [1, 1, 1], [256, 1, 1], 0, &self.cuda.stream, &p)?;
                }
            }
            self.cuda.stream.sync()?;
            st.param.slots = planned;
            // the shrinking pools release their chunks before the growing ones back theirs
            let old = st.active;
            for f in (1..store::NFMT).filter(|&f| act[f] < old[f]) {
                st.set_active(f, act[f])?;
            }
            for f in (1..store::NFMT).filter(|&f| act[f] > old[f]) {
                st.set_active(f, act[f])?;
            }
            off.rebalanced.0 += 1;
            off.rebalanced.1 += moved;
        }
        Ok(())
    }

    /// Releases at least `bytes` of expert slots (tail slots, spread over the layers; their experts go back to host
    /// memory first).
    fn slots_yield(&mut self, bytes: usize) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        self.cuda.stream.sync()?;
        let mut freed = 0usize;
        let nl = off.layers.len();
        let mut li = 0usize;
        let mut idle = 0;
        while freed < bytes && idle < nl {
            let st = &mut off.layers[li];
            li = (li + 1) % nl;
            let Some(f) = st.largest() else {
                idle += 1;
                continue;
            };
            idle = 0;
            // release whole chunks: enough slots to cross a 2 MiB boundary
            let sb = st.param.slot_bytes[f] as usize;
            let k = (2usize << 20).div_ceil(sb).max(1) as i32;
            let (old, new) = (st.active[f], (st.active[f] - k).max(0));
            let p = OffEvictP { l: st.param, f: f as i32, from: new, to: old };
            launch(self.cuda.func("off_evict")?, [1, 1, 1], [256, 1, 1], 0, &self.cuda.stream, &p)?;
            self.cuda.stream.sync()?;
            freed += st.set_active(f, new)?.0;
        }
        off.yielded += freed;
        off.yield_peak = off.yield_peak.max(off.yielded);
        Ok(())
    }

    /// Gives released expert slots back their VRAM while more than the reserve stays free (2 MiB steps, round robin
    /// over the layers).
    pub(super) fn slots_regrow(&mut self) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        let reserve = off.opts.reserve_mb << 20;
        let (mut free, _) = self.cuda.mem_info()?;
        let nl = off.layers.len();
        let mut idle = 0;
        let mut li = 0;
        while free > reserve + (4 << 20) && idle < nl {
            let st = &mut off.layers[li];
            li = (li + 1) % nl;
            let Some(f) = (1..store::NFMT).find(|&f| st.active[f] < st.param.slots[f]) else {
                idle += 1;
                continue;
            };
            idle = 0;
            let sb = st.param.slot_bytes[f] as usize;
            let k = (2usize << 20).div_ceil(sb).max(1) as i32;
            let n = (st.active[f] + k).min(st.param.slots[f]);
            let (_, backed) = st.set_active(f, n)?;
            free = free.saturating_sub(backed);
            off.yielded = off.yielded.saturating_sub(backed);
        }
        Ok(())
    }

    /// Rows of one prefill work unit of the stepwise backend, `asked` by the scheduler (0: no limit). Offload: every
    /// chunk streams its missed experts over PCIe again, so a chunk of 512 rows stalls the other sequences almost as
    /// long as one of 2048 (RTX 3080, D4++2: 0.94 s vs 1.73 s) while the prompt takes 2-3x longer (33K tokens: 60 s
    /// at 512 rows, 28 s at 2048, 20 s at 4096). So no limit means the largest chunk (as a prompt running alone, same
    /// chunk boundaries and numerics), and a limit is raised to MICRINF_OFFLOAD_UNIT_ROWS (2048). Resident: `asked`,
    /// else the base chunk.
    pub fn prefill_unit_rows(&self, asked: usize) -> usize {
        let base = self.pf_rows().max(1);
        if self.off.is_none() {
            return if asked > 0 { asked } else { base };
        }
        let max = self.pf.as_ref().map_or(base, |p| p.max_rows).max(base);
        if asked == 0 {
            return max;
        }
        let floor: usize =
            std::env::var("MICRINF_OFFLOAD_UNIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(OFFLOAD_UNIT_ROWS);
        asked.max(floor.min(max))
    }

    /// Elastic KV ranges for another sequence (engine_seq.rs): per attention layer the kc, vc and group-key
    /// reservations at the engine's capacity, nothing backed yet (the first pass of the sequence backs them through
    /// `kv_need`), and their views in that order. (The raw indexer keys are a fixed ring per sequence, kv.rs.)
    fn kv_el_new(&self) -> Result<(KvElastic, Vec<[DevBuf; 3]>)> {
        let row = self.kv.row_bytes();
        let cap = self.capacity;
        let mut arenas = Vec::new();
        let mut groups = Vec::new();
        let mut views = Vec::new();
        for s in &self.state {
            if s.kc.is_none() {
                continue;
            }
            let k = crate::cuda::VmmArena::reserve(self.cuda.dev, 2 * cap * row)?;
            let v = crate::cuda::VmmArena::reserve(self.cuda.dev, 2 * cap * row)?;
            let g = crate::cuda::VmmArena::reserve(self.cuda.dev, cap / 4 * 128 * 2)?;
            views.push([k.view(), v.view(), g.view()]);
            arenas.extend([k, v]);
            groups.push(g);
        }
        Ok((KvElastic { arenas, groups, tokens: 0, peak: (0, 0) }, views))
    }

    /// Elastic KV with several sequences: swaps the selected sequence's ranges with `other` (engine_seq.rs `select`).
    fn kv_el_swap(&mut self, other: &mut Option<KvElastic>) {
        std::mem::swap(&mut self.kv_el, other);
    }

    /// Releases at least `bytes` of expert slots for state that is not KV (a further sequence's recurrent state and
    /// group keys), keeping the free VRAM at the slot pool's reserve.
    fn slots_make_room(&mut self, bytes: usize) -> Result<()> {
        let Some(off) = self.off.as_ref() else { return Ok(()) };
        let reserve = off.opts.reserve_mb << 20;
        let (free, _) = self.cuda.mem_info()?;
        let want = bytes + reserve;
        if free < want {
            self.slots_yield(want - free)?;
        }
        Ok(())
    }

    /// Context reset: the KV backing shrinks to one step and the expert slots grow back to their planned counts (with
    /// several sequences: as far as the free VRAM allows, the other sequences keep their backing). With the paged
    /// pool: the backing shrinks to the highest page still mapped ([`Engine::kv_trim`]).
    fn kv_reclaim(&mut self) -> Result<()> {
        if self.kvp.is_some() {
            return self.kv_trim();
        }
        let Some(kv) = self.kv_el.as_ref() else { return Ok(()) };
        if kv.tokens <= KV_STEP {
            return Ok(());
        }
        self.kv_unback_from(KV_STEP)?;
        if self.seqs() > 1 {
            return self.slots_regrow();
        }
        if let Some(off) = self.off.as_mut() {
            for st in off.layers.iter_mut() {
                for f in 1..store::NFMT {
                    if st.active[f] < st.param.slots[f] {
                        let n = st.param.slots[f];
                        st.set_active(f, n)?;
                    }
                }
            }
            off.yielded = 0;
        }
        Ok(())
    }

    /// Device bytes backing the elastic KV ranges of every sequence (the selected one's and the parked ones'; 0 without
    /// elastic KV).
    pub fn kv_backed_bytes(&self) -> usize {
        let b = |k: &KvElastic| k.arenas.iter().chain(k.groups.iter()).map(|a| a.backed_bytes()).sum::<usize>();
        self.kv_el.as_ref().map_or(0, b)
            + self.seqs.parked.iter().flatten().filter_map(|p| p.kv_el.as_ref()).map(b).sum::<usize>()
    }

    /// Elastic KV: releases the backing of the rows [tokens, capacity) of every K / V / group-key range (a multiple
    /// of KV_STEP, at least one step).
    fn kv_unback_from(&mut self, tokens: usize) -> Result<()> {
        let Some(kv) = self.kv_el.as_mut() else { return Ok(()) };
        let cap = self.kv_cap;
        let t = tokens.max(KV_STEP).min(cap);
        if t >= kv.tokens {
            return Ok(());
        }
        self.cuda.stream.sync()?;
        let row = self.kv.row_bytes();
        for a in kv.arenas.iter_mut() {
            a.trim_range(t * row, cap * row - t * row)?;
            a.trim_range(cap * row + t * row, a.len)?;
        }
        for g in kv.groups.iter_mut() {
            g.trim_range(t / 4 * 256, g.len)?;
        }
        kv.tokens = t;
        Ok(())
    }

    /// Elastic KV under the paged pool (Offload): the backing shrinks to the KV_STEP above the highest page any
    /// sequence still maps (the free list hands out the lowest pages first, so the pages in use stay low), and the
    /// expert slots take the VRAM back as far as it is free.
    pub(super) fn kv_trim(&mut self) -> Result<()> {
        if self.kv_el.is_none() {
            return Ok(());
        }
        let Some(hi) = self.kv_pages_live_hi() else { return Ok(()) };
        let t = (hi * KV_PAGE).div_ceil(KV_STEP) * KV_STEP;
        if t >= self.kv_el.as_ref().map_or(0, |k| k.tokens) {
            return Ok(());
        }
        self.kv_unback_from(t)?;
        self.slots_regrow()
    }

    /// Offload counters since the start (MICRINF_OFFLOAD_STATS=1): passes, routed pairs, CPU pairs, PCIe reads
    /// admitted into a slot, PCIe reads without a slot, PCIe bytes.
    pub fn offload_stats(&self) -> Option<String> {
        let off = self.off.as_ref()?;
        let b = off.shared.dev.bytes(OFF_MAX_PAIRS * 20 + 64, 48).ok()?;
        let v: Vec<u64> = b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let pairs = v[1].max(1) as f64;
        Some(format!(
            "offload: {} passes, {} routed pairs: VRAM hits {:.1} %, CPU {:.1} %, PCIe {:.1} % ({:.1} % admitted), {:.2} GB over PCIe",
            v[0],
            v[1],
            100.0 * (v[1] - v[2] - v[3] - v[4]) as f64 / pairs,
            100.0 * v[2] as f64 / pairs,
            100.0 * (v[3] + v[4]) as f64 / pairs,
            100.0 * v[3] as f64 / (v[3] + v[4]).max(1) as f64,
            v[5] as f64 / 1e9
        ) + &{
            let c = *prefill::PF_CPU_STATS.lock().unwrap();
            let kv = self.kv_el.as_ref().map(|k| k.peak).unwrap_or((0, 0));
            format!(
                "; prefill: {} pairs ({} experts) on the CPU, {} misses copied ({} into free slots); KV backed up to {} positions ({:.2} GB), up to {:.2} GB of slots yielded; slot pools of {} layers rebalanced ({:.2} GB moved between formats)",
                c.0,
                c.1,
                c.2,
                prefill::PF_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
                kv.0,
                kv.1 as f64 / 1e9,
                off.yield_peak as f64 / 1e9,
                off.rebalanced.0,
                off.rebalanced.1 as f64 / 1e9
            ) + if off._cpu.is_none() { "; CPU experts off" } else { "" }
        })
    }

    // ------------------------------------------------------------------------------------------------- lm4
    fn init_lm4(&mut self, o: &EngineOpts) -> Result<()> {
        let sizes: Vec<usize> = self.lm4.iter().map(|b| b.len).collect();
        let total: usize = sizes.iter().sum();
        let mf = o.weights_dir().join(crate::lm4::FILE);
        let try_file = |path: &std::path::Path, base: u64| -> Result<bool> {
            let Ok(f) = std::fs::File::open(path) else { return Ok(false) };
            if f.metadata()?.len() != base + total as u64 {
                return Ok(false);
            }
            let mut off = base;
            for b in &self.lm4 {
                let mut v = vec![0u8; b.len];
                f.read_exact_at(&mut v, off)?;
                b.write(0, &v)?;
                off += b.len as u64;
            }
            Ok(true)
        };
        if self.lm8.f16 {
            // the rescoring rows are trellis-coded (no INT8 lm_head to derive from or check against): stage 1 from the
            // model's lm_head-q4.bin as it is (evaluation; it only picks the candidates the coded rows rescore)
            let ok = crate::lm4::Header::read(&mf).is_some_and(|h| {
                h.rows as usize == self.vocab_a
                    && h.cols as usize == H
                    && h.sizes.iter().zip(&sizes).all(|(a, b)| *a == *b as u64)
            });
            if ok && try_file(&mf, crate::lm4::HEADER as u64)? {
                eprintln!("lm4: {} (not checked: the rescoring rows are trellis-coded)", mf.display());
                return Ok(());
            }
            return Err(Error(format!(
                "trellis-coded lm_head without lm_head.s1: stage 1 needs a fitting {}",
                mf.display()
            )));
        }
        if let Some(h) = crate::lm4::Header::read(&mf) {
            // used only when derived from this model's INT8 lm_head (content hash of weight, scales, biases)
            let src = match self.lm4_src {
                Some(x) => x,
                None => lm4_source(&self.st)?,
            };
            let fits = h.rows as usize == self.vocab_a
                && h.cols as usize == H
                && h.sizes.iter().zip(&sizes).all(|(a, b)| *a == *b as u64);
            if fits && src == (h.src_hash, h.src_bytes) && try_file(&mf, crate::lm4::HEADER as u64)? {
                eprintln!("lm4: {}", mf.display());
                return Ok(());
            }
            eprintln!("warning: {} was derived from a different lm_head; not used", mf.display());
        }
        let cache = o.cache_dir.as_ref().and_then(|d| {
            let md = std::fs::metadata(o.weights_dir().join("dense-remote.safetensors")).ok()?;
            let mt = md.modified().ok()?.duration_since(std::time::UNIX_EPOCH).ok()?.as_secs();
            Some(d.join(format!("lm4-cuda{LM4_VERSION}-{}-{mt}.bin", md.len())))
        });
        if let Some(c) = &cache {
            if try_file(c, 0)? {
                eprintln!("lm4: cache {}", c.display());
                return Ok(());
            }
        }
        let t = Instant::now();
        let groups = (self.vocab_a * H / 128) as i32;
        let p = Lm4P {
            w8: self.lm8.w,
            s8: self.lm8.s,
            b8: self.lm8.b,
            q4: self.lm4[0].ptr,
            s4: self.lm4[1].ptr,
            b4: self.lm4[2].ptr,
            groups,
        };
        launch(
            self.cuda.func("lm4_build")?,
            [(groups as u32).div_ceil(8), 1, 1],
            [256, 1, 1],
            0,
            &self.cuda.stream,
            &p,
        )?;
        self.cuda.stream.sync()?;
        eprintln!("lm4 built on the GPU in {:.2} s", t.elapsed().as_secs_f64());
        if let Some(c) = cache {
            let r = (|| -> Result<()> {
                if let Some(d) = c.parent() {
                    std::fs::create_dir_all(d)?;
                }
                let tmp = c.with_extension("tmp");
                let mut all = Vec::with_capacity(total);
                for b in &self.lm4 {
                    all.extend(b.bytes(0, b.len)?);
                }
                std::fs::write(&tmp, &all)?;
                std::fs::rename(&tmp, &c)?;
                Ok(())
            })();
            if let Err(e) = r {
                eprintln!("warning: lm4 cache not written: {e}");
            }
        }
        Ok(())
    }

    /// Writes the engine's lm4 (the 4-bit lm_head copy) as the model directory's `lm_head-q4.bin` (with the hash of
    /// the INT8 lm_head it was derived from).
    pub fn write_lm4_file(&self, path: &std::path::Path) -> Result<()> {
        let mut parts = Vec::new();
        for f in ["weight", "scales", "biases"] {
            let t = self.st.info(&format!("lm_head.{f}"))?;
            let mut v = vec![0u8; (t.end - t.begin) as usize];
            self.st.file.read_exact_at(&mut v, t.begin)?;
            parts.push(v);
        }
        let refs: Vec<&[u8]> = parts.iter().map(|v| v.as_slice()).collect();
        let sections: Vec<Vec<u8>> = self.lm4.iter().map(|b| b.bytes(0, b.len)).collect::<Result<_>>()?;
        let h = crate::lm4::Header {
            rows: self.vocab_a as u64,
            cols: H as u64,
            sizes: [sections[0].len() as u64, sections[1].len() as u64, sections[2].len() as u64],
            src_hash: crate::lm4::hash64(&refs),
            src_bytes: refs.iter().map(|p| p.len() as u64).sum(),
        };
        crate::lm4::write(path, &h, &sections)?;
        Ok(())
    }

    // ------------------------------------------------------------------------------------------------- launch helpers
    fn k<T: Copy>(&self, name: &'static str, grid: [u32; 3], block: [u32; 3], smem: u32, p: &T) -> Result<()> {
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
    fn timed(&self, name: &'static str, f: &dyn Fn() -> Result<()>) -> Result<()> {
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

    /// Prefill of `ids` with every kernel and GEMM timed (adds to the profile).
    pub fn profile_prefill(&mut self, ids: &[u32]) -> Result<()> {
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.prefill_chunked(ids, &mut |_, _| {}, &|| false)?;
        self.cuda.stream.sync()?;
        let mut pr = self.prof.borrow_mut();
        let pr = pr.as_mut().unwrap();
        for (i, n) in pr.names.clone().into_iter().enumerate() {
            let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
            let e = pr.total.entry(n).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        pr.steps += 1;
        pr.names.clear();
        Ok(())
    }

    /// The stream kernels are launched on (main, or a side stream inside [`Engine::branches`]).
    fn stream(&self) -> &crate::cuda::Stream {
        match self.cur.get() {
            0 => &self.cuda.stream,
            i => &self.side[i - 1],
        }
    }

    /// Runs independent branches concurrently: branch 0 on the main stream, the others on side streams forked from
    /// and joined back into the main stream (graph capture turns this into parallel graph branches).
    fn branches(&self, bs: &[&dyn Fn() -> Result<()>]) -> Result<()> {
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

    /// A decode step launched eagerly with every kernel timed (adds to the profile; see [`Engine::profile_report`]).
    pub fn profile_step(&mut self, token: u32) -> Result<Step> {
        let v = self.prep_rows(&[token])?;
        self.upload(1)?;
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.encode(v, &mut |_, _| Ok(()))?;
        let s = &self.cuda.stream;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        {
            let mut pr = self.prof.borrow_mut();
            let pr = pr.as_mut().unwrap();
            for (i, n) in pr.names.clone().into_iter().enumerate() {
                let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
                let e = pr.total.entry(n).or_insert((0.0, 0));
                e.0 += ms;
                e.1 += 1;
            }
            pr.steps += 1;
            pr.names.clear();
        }
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: 0.0 })
    }

    /// Times every kernel of the following passes (eager launches) until [`Engine::profile_report`].
    pub fn profile_start(&mut self) {
        self.prof.borrow_mut().get_or_insert_with(Prof::default).names.clear();
        self.use_graph = false;
    }
    /// Adds the timed kernels of the last pass to the profile (after a stream sync).
    pub(crate) fn prof_collect(&self) -> Result<()> {
        let mut pr = self.prof.borrow_mut();
        let Some(pr) = pr.as_mut() else { return Ok(()) };
        if pr.names.is_empty() {
            return Ok(());
        }
        for (i, n) in pr.names.clone().into_iter().enumerate() {
            let ms = pr.events[i].0.elapsed_ms(&pr.events[i].1)? as f64;
            let e = pr.total.entry(n).or_insert((0.0, 0));
            e.0 += ms;
            e.1 += 1;
        }
        pr.names.clear();
        Ok(())
    }
    /// Counts one unit (token) for the per-step averages of the profile.
    pub fn profile_tick(&self, n: usize) {
        if let Some(pr) = self.prof.borrow_mut().as_mut() {
            pr.steps += n;
        }
    }

    /// Table of the profiled kernels: µs per step, launches per step, share; then stops profiling.
    pub fn profile_report(&mut self) -> String {
        let Some(pr) = self.prof.borrow_mut().take() else { return String::new() };
        let n = pr.steps.max(1) as f64;
        let mut rows: Vec<_> = pr.total.iter().collect();
        rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let tot: f64 = rows.iter().map(|r| r.1 .0).sum::<f64>() / n;
        let mut s = format!(
            "kernel                        us/step  launches  share   (sum of isolated kernels {:.2} ms/step)\n",
            tot
        );
        for (k, (ms, c)) in rows {
            s += &format!("{:<28} {:>9.1} {:>9.1} {:>6.1}%\n", k, ms * 1e3 / n, *c as f64 / n, ms / n / tot * 100.0);
        }
        s
    }

    /// Kernel name of the R-row variant (`base` for one row, `base_r{n}` otherwise).
    /// The FP16-weight twin of a qmv8 kernel (`<name>_h`).
    fn hname(name: &'static str) -> &'static str {
        thread_local! {
            static NAMES: std::cell::RefCell<HashMap<&'static str, &'static str>> = std::cell::RefCell::new(HashMap::new());
        }
        NAMES.with(|m| *m.borrow_mut().entry(name).or_insert_with(|| Box::leak(format!("{name}_h").into_boxed_str())))
    }
    fn rname(base: &'static str, n: usize) -> &'static str {
        if n == 1 {
            return base;
        }
        thread_local! {
            static NAMES: std::cell::RefCell<HashMap<(&'static str, usize), &'static str>> = std::cell::RefCell::new(HashMap::new());
        }
        NAMES.with(|m| {
            *m.borrow_mut().entry((base, n)).or_insert_with(|| Box::leak(format!("{base}_r{n}").into_boxed_str()))
        })
    }

    /// y = W x (MLX affine INT8) for `n` input rows (row strides in `p.xrs` / `p.yrs`); per row exactly the one-row
    /// arithmetic.
    fn qmv(&self, mode: &str, l: &QLin, p: QmvP, n: usize) -> Result<()> {
        if l.tn != 0
            && !(self.gm.get()
                && mode != "hup"
                && gemm_part(match mode {
                    "plain" => 2,
                    "swiglu" => 4,
                    _ => 8,
                }))
        {
            // trellis codes: chunks of 8 / 4 / 3 / 2 / 1 rows (the staged and rotated inputs of a chunk must fit the
            // block's shared memory), the row pointers offset
            let rmax = [8usize, 4, 3, 2, 1]
                .into_iter()
                .find(|&r| tr_smem_n(l.k, r) <= (self.cuda.max_smem.max(16 * 1024) as usize) - 8 * 1024)
                .unwrap_or(1);
            for (o, c) in tr_chunks(n, rmax) {
                let mut q = p;
                let off = |ptr: u64, bytes: usize| if ptr == 0 { 0 } else { ptr + (o * bytes) as u64 };
                q.x = off(p.x, p.xrs as usize * 2);
                q.y = off(p.y, p.yrs as usize * 2);
                q.inj = off(p.inj, 4 * 2);
                q.y2 = off(p.y2, 4 * 2);
                q.bi = off(p.bi, 16 * 4);
                q.xf = off(p.xf, l.k / 16 * 4);
                if mode == "hup" {
                    q.hx = off(p.hx, HC * 2);
                }
                self.qmv_tr(mode, l, q, c)?;
            }
            return Ok(());
        }
        if self.gm.get()
            && mode != "hup"
            && gemm_part(match mode {
                "plain" => 2,
                "swiglu" => 4,
                _ => 8,
            })
        {
            return self.qmv_gemm(mode, l, p, n);
        }
        if n <= RM {
            return self.qmv_n(mode, l, p, n);
        }
        // batched passes: chunks of the instantiated row counts (16, 8, 4, 3, 2, 1), the row pointers offset
        for (o, c) in row_chunks(n, qmv_rows_max()) {
            let mut q = p;
            let off = |ptr: u64, bytes: usize| if ptr == 0 { 0 } else { ptr + (o * bytes) as u64 };
            q.x = off(p.x, p.xrs as usize * 2);
            q.y = off(p.y, p.yrs as usize * 2);
            q.inj = off(p.inj, 4 * 2);
            q.y2 = off(p.y2, 4 * 2);
            q.bi = off(p.bi, 16 * 4);
            q.xf = off(p.xf, l.k / 16 * 4);
            if mode == "hup" {
                q.hx = off(p.hx, HC * 2);
            }
            self.qmv_n(mode, l, q, c)?;
        }
        Ok(())
    }
    /// The INT8 projection of a batched pass as a cuBLAS GEMM on the fp16 copy (the prefill's arithmetic): plain
    /// (y = W x), swiglu (W silu(g) u), pre / inject (hx += inj * W x).
    fn qmv_gemm(&self, mode: &str, l: &QLin, p: QmvP, n: usize) -> Result<()> {
        let pf = self.pf.as_ref().unwrap();
        let b = self.batch.as_ref().unwrap();
        match mode {
            "plain" if p.xrs as usize == l.k && p.yrs as usize == l.n => self.g(pf, p.x, l, p.y, n),
            "swiglu" if p.yrs as usize == l.n => {
                let m = (n * l.k) as i64;
                self.k(
                    "pf_elt",
                    [(m as usize).div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &PfEltP { x: p.x, out: b.gt.ptr, n: m, i: l.k as i32 },
                )?;
                self.g(pf, b.gt.ptr, l, p.y, n)
            }
            "pre" | "inject" if p.xrs as usize == l.k && l.n == H => {
                self.g(pf, p.x, l, b.gy.ptr, n)?;
                self.k(
                    "pf_inject",
                    [(H / 256) as u32, n as u32, 1],
                    [256, 1, 1],
                    0,
                    &PfInjectP { y: b.gy.ptr, inj: p.inj, hx: p.y },
                )
            }
            _ => Err(Error(format!("batched GEMM: no {mode} projection {}x{}", l.n, l.k))),
        }
    }
    /// `n` (1, 2, 3, 4 or 8) rows of a trellis-coded projection (dense_tr.cuh qmvt).
    fn qmv_tr(&self, mode: &str, l: &QLin, mut p: QmvP, n: usize) -> Result<()> {
        p.w = l.w;
        p.s = l.s;
        p.b = l.b;
        p.k = l.k as i32;
        p.n = l.n as i32;
        p.eps = self.cfg.eps;
        p.tn = l.tn as i32;
        p.tmode = match mode {
            "plain" => 0,
            "inject" => 1,
            "swiglu" => 2,
            "hup" => 4,
            "dout" => 5,
            "adde" => 8,
            "pre" => 9,
            _ => return Err(Error(format!("qmv mode {mode}"))),
        };
        // lanes per 4-row group: whole warps share a group the more the fewer rows there are (as the INT8 kernels'
        // split), but never more lanes than the group has tasks (K / 16: row, segment, half)
        let tasks = l.k / 16;
        let mut split = if l.n >= 4096 {
            1
        } else if l.n >= 2048 {
            2
        } else if l.n >= 1024 {
            4
        } else {
            8
        };
        while split > 1 && 32 * split > tasks {
            split /= 2;
        }
        let lg = if tasks < 32 { tasks.max(8) } else { 32 * split };
        p.tlg = lg as i32;
        // the rotated input is computed once per block: at most `sms x 6` blocks, each looping over groups
        let blocks = (l.n / 4).div_ceil(256 / lg).min(self.cuda.sms as usize * 6);
        // the rotated inputs once per pass instead of once per block: rows 2.. only
        if n >= 2 {
            // one scratch per stream (the shared expert runs on a side stream)
            p.xr = self.tr_xr.ptr + (self.cur.get() * TR_XR_STREAM * 2) as u64;
            self.k("tr_prerot_pairs", [n as u32, 1, 1], [256, 1, 1], (4 * (l.k + 256)) as u32, &p)?;
        }
        let name = match n {
            1 => "qmvt_r1",
            2 => "qmvt_r2",
            3 => "qmvt_r3",
            4 => "qmvt_r4",
            8 => "qmvt_r8",
            _ => return Err(Error(format!("qmvt rows {n}"))),
        };
        self.k(name, [blocks as u32, 1, 1], [256, 1, 1], tr_smem_n(l.k, n) as u32, &p)
    }
    fn qmv_n(&self, mode: &str, l: &QLin, mut p: QmvP, n: usize) -> Result<()> {
        if l.tn != 0 {
            return self.qmv_tr(mode, l, p, n);
        }
        p.w = l.w;
        p.s = l.s;
        p.b = l.b;
        p.k = l.k as i32;
        p.n = l.n as i32;
        p.eps = self.cfg.eps;
        let (name, rows): (&'static str, usize) = match mode {
            // x read from global memory (MICRINF_QMV_STAGED=1: staged in shared memory, the earlier variant)
            "plain" if self.qmv_direct && l.n >= 4096 => ("qmv8_direct_l32_s1", 32),
            "plain" if self.qmv_direct && l.n >= 2048 => ("qmv8_direct_l32_s2", 16),
            "plain" if self.qmv_direct && l.n >= 1024 => ("qmv8_direct_l32_s4", 8),
            "plain" if self.qmv_direct => ("qmv8_direct_l32_s8", 4),
            "plain" if l.n >= 4096 => ("qmv8_plain_l32_s1", 32),
            "plain" if l.n >= 2048 => ("qmv8_plain_l32_s2", 16),
            "plain" if l.n >= 1024 => ("qmv8_plain_l32_s4", 8),
            "plain" => ("qmv8_plain_l32_s8", 4),
            "inject" if self.qmv_direct => ("qmv8_injectd_l32_s2", 16),
            "inject" => ("qmv8_inject_l32_s2", 16),
            "dout" => ("qmv8_dout_l32_s2", 16),
            "swiglu" => ("qmv8_swiglu_l32_s1", 32),
            "hup" => ("qmv8_hup_l16_s1", 64),
            "adde" => ("qmv8_adde_l32_s2", 16),
            "pre" => ("qmv8_pre_l32_s2", 16),
            _ => return Err(Error(format!("qmv mode {mode}"))),
        };
        if n > 1 && !self.qmv_direct && (mode == "plain" || mode == "inject") {
            return Err(Error("multi-row GEMV needs the direct variants (MICRINF_QMV_STAGED unset)".into()));
        }
        let name = Self::rname(name, n);
        let name = if l.f16 { Self::hname(name) } else { name };
        let blocks = l.n.div_ceil(rows);
        let direct = ["qmv8_direct", "qmv8_injectd", "qmv8_adde", "qmv8_pre"].iter().any(|d| name.starts_with(d));
        let smem = if direct { 0 } else { (n * (l.k + l.k / 16) * 4) as u32 };
        let pairs = if p.eidx != 0 { 8 } else { 1 };
        self.k(name, [blocks as u32, pairs, 1], [256, 1, 1], smem, &p)
    }
    /// FP16 GEMV for `n` rows (input rows of `xrs`, output rows of `yrs` elements).
    #[allow(clippy::too_many_arguments)]
    fn gemv(&self, l: &HLin, x: u64, y: u64, sig_from: Option<usize>, n: usize, xrs: usize, yrs: usize) -> Result<()> {
        if self.gm.get() && xrs == l.k && gemm_part(16) {
            let pf = self.pf.as_ref().unwrap();
            self.gh(pf, x, l, y, n, yrs)?;
            if let Some(c) = sig_from.filter(|&c| c < l.n) {
                for col in c..l.n {
                    self.k(
                        "sig_col",
                        [1, 1, 1],
                        [32, 1, 1],
                        0,
                        &SigColP { y, ys: yrs as i32, col: col as i32, rows: n as i32 },
                    )?;
                }
            }
            return Ok(());
        }
        if n > RM {
            for (o, c) in row_chunks(n, 8) {
                self.gemv_n(l, x + (o * xrs * 2) as u64, y + (o * yrs * 2) as u64, sig_from, c, xrs, yrs)?;
            }
            return Ok(());
        }
        self.gemv_n(l, x, y, sig_from, n, xrs, yrs)
    }
    #[allow(clippy::too_many_arguments)]
    fn gemv_n(
        &self,
        l: &HLin,
        x: u64,
        y: u64,
        sig_from: Option<usize>,
        n: usize,
        xrs: usize,
        yrs: usize,
    ) -> Result<()> {
        let p = GemvP {
            w: l.w,
            x,
            y,
            k: l.k as i32,
            n: l.n as i32,
            sig: sig_from.unwrap_or(l.n) as i32,
            xrs: xrs as i32,
            yrs: yrs as i32,
        };
        let (name, rows) = if l.k >= 2048 { ("gemv16_s8", 4) } else { ("gemv16_s2", 16) };
        self.k(Self::rname(name, n), [l.n.div_ceil(rows) as u32, 1, 1], [256, 1, 1], (n * l.k * 2) as u32, &p)
    }
    fn rms(&self, x: u64, w: u64, y: u64, rows: usize, axis: usize, wmod: usize) -> Result<()> {
        let p = RmsP { x, w, y, axis: axis as i32, wmod: wmod as i32, eps: self.cfg.eps };
        self.k("rms_rows", [rows as u32, 1, 1], [256, 1, 1], 0, &p)
    }
    /// Per-row decode parameters (8 i32: pos, keys, completed group or -1, groups, T) of pass row `r`.
    fn prm_at(&self, r: usize) -> u64 {
        self.act.inp.at(r * 32)
    }
    /// State-pointer table entry `e` (layer, or `layers` for the PLE state) of pass row `r`.
    fn tab_at(&self, r: usize, e: usize) -> u64 {
        self.act.inp.at(INP_TAB + r * TAB_ROW + e * 32)
    }
    /// Recurrent state slots of pass row `r`: (DeltaNet state in, out, conv / PLE state in, out). Row 0 updates the
    /// current DeltaNet state in place; rows >= 1 write fresh slots (kept until the commit picks one).
    fn slots(&self, r: usize) -> (usize, usize, usize, usize) {
        let din = if r <= 1 { self.scur } else { (self.scur + r - 1) % self.nds };
        let dout = if r == 0 { self.scur } else { (self.scur + r) % self.nds };
        ((din), dout, (self.ccur + r) % self.ncs, (self.ccur + r + 1) % self.ncs)
    }
    /// After a pass, keeps the states of its first `keep` rows.
    fn commit_slots(&mut self, keep: usize) {
        self.scur = (self.scur + keep - 1) % self.nds;
        self.ccur = (self.ccur + keep) % self.ncs;
    }

    /// Hyper-connection of `n` bus rows at `hx` (rows of 4 H): hn, dn -> act.mixed rows (+ act.inj rows with inject).
    fn hyper(&self, h: &HyperW, hx: u64, n: usize) -> Result<()> {
        let a = &self.act;
        let bw = h.inject.map(|i| i.w).unwrap_or(0);
        let p = HnP { hx, nw: h.norm, bw, hn: a.hn.ptr, bip: a.bip.ptr, eps: self.cfg.eps };
        self.k("hyper_norm", [4, n as u32, 1], [256, 1, 1], 0, &p)?;
        if self.gm.get() && gemm_part(1) {
            // the prefill's arithmetic: down GEMM, silu(x / 4), up GEMM, mix
            let (pf, b) = (self.pf.as_ref().unwrap(), self.batch.as_ref().unwrap());
            self.g(pf, a.hn.ptr, &h.down, a.dn.ptr, n)?;
            let m = (n * 256) as i64;
            self.k(
                "pf_elt",
                [(m as usize).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &PfEltP { x: a.dn.ptr, out: b.gt.ptr, n: m, i: 0 },
            )?;
            self.g(pf, b.gt.ptr, &h.up, b.gup.ptr, n)?;
            let p = PfMixP {
                up: b.gup.ptr,
                hn: a.hn.ptr,
                bip: if bw != 0 { a.bip.ptr } else { 0 },
                mixed: a.mixed.ptr,
                inj: a.inj.ptr,
            };
            return self.k("pf_hyper_mix", [(H / 256) as u32, n as u32, 1], [256, 1, 1], 0, &p);
        }
        self.qmv(
            "plain",
            &h.down,
            QmvP { x: a.hn.ptr, y: a.dn.ptr, xrs: HC as i32, yrs: 256, ..Default::default() },
            n,
        )?;
        let p = QmvP {
            x: a.dn.ptr,
            hx: a.hn.ptr,
            bi: if bw != 0 { a.bip.ptr } else { 0 },
            y: a.mixed.ptr,
            y2: a.inj.ptr,
            xrs: 256,
            yrs: H as i32,
            ..Default::default()
        };
        self.qmv("hup", &h.up, p, n)
    }
    fn enc_hyper(&self, h: &HyperW, n: usize) -> Result<()> {
        self.hyper(h, self.act.hx.ptr, n)
    }

    fn enc_ple(&self, p: &PleW, n: usize) -> Result<()> {
        let a = &self.act;
        let emb = a.inp.at(INP_EMB);
        self.gemv(&p.key, emb, a.knr.ptr, None, n, H, p.key.n)?;
        self.gemv(&p.val, emb, a.val.ptr, None, n, H, p.val.n)?;
        self.rms(a.hx.ptr, p.norm_query, a.qn.ptr, 4 * n, H, 4)?;
        self.rms(a.knr.ptr, p.norm_key, a.kn.ptr, 4 * n, H, 4)?;
        let g = PleGateP { kn: a.kn.ptr, qn: a.qn.ptr, val: a.val.ptr, gv: a.gv.ptr, sq: (H as f32).sqrt() };
        self.k("ple_gate", [4, n as u32, 1], [512, 1, 1], 0, &g)?;
        self.rms(a.gv.ptr, p.norm_conv, a.gvn.ptr, 4 * n, H, 4)?;
        for r in 0..n {
            let o = (r * HC * 2) as u64;
            let c = PleConvP {
                st: 0,
                gvn: a.gvn.ptr + o,
                gv: a.gv.ptr + o,
                cw: p.conv_w,
                hx: a.hx.ptr + o,
                nst: 0,
                tab: self.tab_at(r, self.layers.len()),
            };
            self.k("ple_conv", [(HC / 256) as u32, 1, 1], [256, 1, 1], 0, &c)?;
        }
        Ok(())
    }

    fn enc_lin(&self, li: usize, w: &LinW, v: Variant) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.qkvz,
                    QmvP { x: a.mixed.ptr, y: a.qkvz.ptr, xrs: H as i32, yrs: 12288, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.ba, a.mixed.ptr, a.ba.ptr, None, n, H, 64),
        ])?;
        let dp = |r: usize| DeltaP {
            qkvz: a.qkvz.at(r * 12288 * 2),
            ba: a.ba.at(r * 64 * 2),
            cst: 0,
            cw: w.conv_w,
            alog: w.alog,
            dtb: w.dtb,
            st: 0,
            o: a.o.at(r * 4096 * 4),
            ncst: 0,
            eps: self.cfg.eps,
            tab: self.tab_at(r, li),
        };
        if v.batch && v.smask != 0 {
            // merged pass with drafts: each sequence's rows in order (engine_multi.rs)
            self.delta_multi(dp(0), n)?;
        } else if v.batch {
            // rows of different sequences: one block row per sequence, each with its own states
            let p = DeltaRowsP { d: dp(0), tstride: (TAB_ROW / 8) as i32 };
            self.k("delta_batch", [128, n as u32, 1], [256, 1, 1], 0, &p)?;
        } else if n == 1 || std::env::var("MICRINF_DELTA_ROWS").map(|v| v == "0").unwrap_or(false) {
            for r in 0..n {
                self.k("delta_step", [128, 1, 1], [256, 1, 1], 0, &dp(r))?;
            }
        } else {
            // all rows in one kernel (state read once)
            let p = DeltaRowsP { d: dp(0), tstride: (TAB_ROW / 8) as i32 };
            self.k(Self::rname("delta_rows", n), [128, 1, 1], [256, 1, 1], 0, &p)?;
        }
        // RMSNormGated once per row (gated_norm), then the out_proj GEMV on it (the arithmetic of qmv8_dout)
        let g = GnP {
            xf: a.o.ptr,
            z: a.qkvz.ptr,
            nw: w.nw,
            x: a.gx.ptr,
            xsum: a.gxs.ptr,
            k: 4096,
            xrs: 4096,
            zrs: 12288,
            zoff: 8192,
            eps: self.cfg.eps,
        };
        self.k("gated_norm", [32, n as u32, 1], [32, 1, 1], 0, &g)?;
        let p = QmvP {
            x: a.gx.ptr,
            xf: a.gxs.ptr,
            inj: a.inj.ptr,
            y: a.hx.ptr,
            xrs: 4096,
            yrs: HC as i32,
            ..Default::default()
        };
        self.qmv("pre", &w.out, p, n)
    }

    fn enc_attn(&self, li: usize, s: &LayerState, w: &AttnW, v: Variant) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        let cap = self.kv_cap;
        let q8 = self.kv.kq() != 0;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.q,
                    QmvP { x: a.mixed.ptr, y: a.qg.ptr, xrs: H as i32, yrs: 8192, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.kv, a.mixed.ptr, a.kv.ptr, None, n, H, 1024),
            &|| self.gemv(&w.iqk, a.mixed.ptr, a.qk.ptr, None, n, H, 640),
        ])?;
        if v.batch {
            return self.enc_attn_batch(li, w, n);
        }
        let (kc, vc, ik, kg) = (
            s.kc.as_ref().unwrap().ptr,
            s.vc.as_ref().unwrap().ptr,
            s.ik.as_ref().unwrap().ptr,
            s.kg.as_ref().unwrap().ptr,
        );
        let rb = self.cfg.rope_theta.log2();
        for r in 0..n {
            let prm = self.prm_at(r);
            // the cache pointers from the row's table entry (prep_rows): no sequence's buffers in the graph
            let tab = if table_kv() { self.tab_at(r, li) } else { 0 };
            let sparse = r >= v.sparse_from;
            let p = AttnPrepP {
                qg: a.qg.at(r * 8192 * 2),
                kv: a.kv.at(r * 1024 * 2),
                qk: a.qk.at(r * 640 * 2),
                qn: w.qn,
                kn: w.kn,
                prm,
                q: a.q.at(r * 4096 * 2),
                kc,
                vc,
                ik,
                rb,
                eps: self.cfg.eps,
                cap: cap as i32,
                tab,
            };
            self.k(if q8 { "attn_prep_q8" } else { "attn_prep_f16" }, [18, 1, 1], [64, 1, 1], 0, &p)?;
            if sparse {
                let p = IdxQP { qk: a.qk.at(r * 640 * 2), w: w.iqn, prm, iq: a.iq.ptr, rb, eps: self.cfg.eps };
                self.k("idx_q", [4, 1, 1], [32, 1, 1], 0, &p)?;
            }
            if v.group {
                let p = IdxGroupP { ik, w: w.ikn, prm, kg, theta: self.cfg.rope_theta, eps: self.cfg.eps, tab };
                self.k("idx_group_key", [1, 1, 1], [32, 1, 1], 0, &p)?;
            }
            if sparse {
                let p = IdxScoreP { iq: a.iq.ptr, kg, prm, sc: a.sc.ptr, isq: (128f32).sqrt(), tab };
                self.k("idx_score", [(cap / 4).div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                let p = IdxTopkP { sc: a.sc.ptr, prm, toks: a.toks.ptr };
                self.k("idx_topk", [1, 1, 1], [1024, 1, 1], 0, &p)?;
            }
            self.sdpa_t(
                a.q.at(r * 4096 * 2),
                kc,
                vc,
                prm,
                sparse,
                a.qg.at(r * 8192 * 2),
                a.og.at(r * 4096 * 2),
                cap,
                tab,
            )?;
        }
        self.qmv(
            "inject",
            &w.o,
            QmvP { x: a.og.ptr, inj: a.inj.ptr, y: a.hx.ptr, xrs: 4096, yrs: HC as i32, ..Default::default() },
            n,
        )
    }

    /// Attention of a batched pass: every row against its own cache (pointers from its table entry), the kernels over
    /// all rows in one launch each; per row the single-stream kernels' arithmetic (engine_batch.rs).
    fn enc_attn_batch(&self, li: usize, w: &AttnW, n: usize) -> Result<()> {
        let a = &self.act;
        let b = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
        let cap = b.slot_cap;
        // the caches' head stride: a slot's, or (merged passes over the sequences) the engine's KV buffers'
        let stride = if b.has_slots() { cap } else { self.kv_cap };
        let q8 = self.kv.kq() != 0;
        let nu = n as u32;
        let ts = (TAB_ROW / 8) as i32;
        let tab = self.tab_at(0, li);
        let prm = self.prm_at(0);
        let rb = self.cfg.rope_theta.log2();
        let scs = (cap / 4) as i32;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.q,
                    QmvP { x: a.mixed.ptr, y: a.qg.ptr, xrs: H as i32, yrs: 8192, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.kv, a.mixed.ptr, a.kv.ptr, None, n, H, 1024),
            &|| self.gemv(&w.iqk, a.mixed.ptr, a.qk.ptr, None, n, H, 640),
        ])?;
        let p = AttnPrepP {
            qg: a.qg.ptr,
            kv: a.kv.ptr,
            qk: a.qk.ptr,
            qn: w.qn,
            kn: w.kn,
            prm,
            q: a.q.ptr,
            kc: 0,
            vc: 0,
            ik: 0,
            rb,
            eps: self.cfg.eps,
            cap: stride as i32,
            tab,
        };
        self.k(
            if q8 { "attn_prep_b_q8" } else { "attn_prep_b_f16" },
            [18, nu, 1],
            [64, 1, 1],
            0,
            &AttnPrepBP { a: p, ts },
        )?;
        let p = IdxQP { qk: a.qk.ptr, w: w.iqn, prm, iq: b.iq.ptr, rb, eps: self.cfg.eps };
        self.k("idx_q_b", [4, nu, 1], [32, 1, 1], 0, &p)?;
        let p = IdxGroupP { ik: 0, w: w.ikn, prm, kg: 0, theta: self.cfg.rope_theta, eps: self.cfg.eps, tab };
        self.k("idx_group_key_b", [1, nu, 1], [32, 1, 1], 0, &IdxGroupBP { a: p, ts })?;
        let p = IdxScoreP { iq: b.iq.ptr, kg: 0, prm, sc: b.sc.ptr, isq: (128f32).sqrt(), tab };
        self.k("idx_score_b", [(cap / 4).div_ceil(8) as u32, nu, 1], [256, 1, 1], 0, &IdxScoreBP { a: p, ts, scs })?;
        let p = IdxTopkP { sc: b.sc.ptr, prm, toks: b.toks.ptr };
        self.k("idx_topk_b", [1, nu, 1], [1024, 1, 1], 0, &IdxTopkBP { a: p, scs })?;
        let p = SdpaP {
            q: a.q.ptr,
            kc: 0,
            vc: 0,
            toks: b.toks.ptr,
            prm,
            part: b.part.ptr,
            scale: 1.0 / (256f32).sqrt(),
            cap: stride as i32,
            tab,
        };
        self.k(
            if q8 { "sdpa_part_b_q8" } else { "sdpa_part_b_f16" },
            [16, SDPA_SPLITS as u32, nu],
            [256, 1, 1],
            0,
            &SdpaBP { a: p, ts },
        )?;
        self.k(
            "sdpa_combine_b",
            [16, nu, 1],
            [256, 1, 1],
            0,
            &SdpaCombP { part: b.part.ptr, qg: a.qg.ptr, og: a.og.ptr },
        )?;
        self.qmv(
            "inject",
            &w.o,
            QmvP { x: a.og.ptr, inj: a.inj.ptr, y: a.hx.ptr, xrs: 4096, yrs: HC as i32, ..Default::default() },
            n,
        )
    }

    /// One-query attention of the 16 heads at `q` over the cache (keys / selection from `prm`), gated by qg -> og;
    /// `tab` non-zero: the cache pointers from the row's table entry.
    #[allow(clippy::too_many_arguments)]
    fn sdpa_t(
        &self,
        q: u64,
        kc: u64,
        vc: u64,
        prm: u64,
        sparse: bool,
        qg: u64,
        og: u64,
        cap: usize,
        tab: u64,
    ) -> Result<()> {
        let a = &self.act;
        let q8 = self.kv.kq() != 0;
        let p = SdpaP {
            q,
            kc,
            vc,
            toks: a.toks.ptr,
            prm,
            part: a.part.ptr,
            scale: 1.0 / (256f32).sqrt(),
            cap: cap as i32,
            tab,
        };
        let name = match (q8, sparse) {
            (false, false) => "sdpa_part_f16",
            (false, true) => "sdpa_part_f16_sparse",
            (true, false) => "sdpa_part_q8",
            (true, true) => "sdpa_part_q8_sparse",
        };
        self.k(name, [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &p)?;
        let p = SdpaCombP { part: a.part.ptr, qg, og };
        self.k("sdpa_combine", [16, 1, 1], [256, 1, 1], 0, &p)
    }

    /// `li`: the base layer (None: MTP head, whose experts are resident).
    fn enc_moe(&self, m: &MoeW, n: usize, li: Option<usize>) -> Result<()> {
        let a = &self.act;
        let nu = n as u32;
        // offload: per-pair sources / read-through targets / CPU flags from off_plan
        let (src, dst, cpu) = match (&self.off, li) {
            (Some(o), Some(_)) => (o.shared.src(), o.shared.dst(), o.shared.cpu()),
            _ => (0, 0, 0),
        };
        // next-layer prefetch (decode steps, MICRINF_OFFLOAD_PF): the previous layer's copies must have landed before this
        // layer's routing plan; this layer starts the copies for the next (on side stream 3, while its experts and the next
        // layer's mixer compute)
        if self.pf_pending.get() {
            self.cuda.stream.wait(&self.pf_done)?;
            self.pf_pending.set(false);
        }
        if self.pf_top > 0
            && n == 1
            && self.concurrent
            && !self.gm.get()
            && self.prof.borrow().is_none()
            && self.off.is_some()
            && li.is_some_and(|l| l + 1 < self.layers.len())
        {
            let (o, li) = (self.off.as_ref().unwrap(), li.unwrap());
            self.cuda.stream.d2d(self.pf_x.ptr, a.mixed.ptr, 2048 * 2)?;
            self.pf_fork.record(&self.cuda.stream)?;
            self.side[2].wait(&self.pf_fork)?;
            self.cur.set(3);
            let p = OffPfPlanP {
                l: o.layers[li + 1].param,
                rec_bytes: o.layers[li + 1].param.cls + 256 * 4,
                gate: self.layers[li + 1].moe.router.w,
                x: self.pf_x.ptr,
                list: self.pf_list.ptr,
                top: self.pf_top as i32,
                max_copies: self.pf_max as i32,
                lfu: o.opts.lfu,
            };
            let r = self
                .k("off_pf_gate", [32, 1, 1], [256, 1, 1], 0, &p)
                .and_then(|_| self.k("off_pf_plan", [1, 1, 1], [32, 1, 1], 0, &p))
                .and_then(|_| self.k("off_pf_copy", [16, 1, 1], [256, 1, 1], 0, &self.pf_list.ptr));
            self.cur.set(0);
            r?;
            self.pf_done.record(&self.side[2])?;
            self.pf_pending.set(true);
        }
        let routed = || -> Result<()> {
            // router logits (rows 0..256) and the shared expert gate sigmoid (row 256) in one GEMV
            self.gemv(&m.router, a.mixed.ptr, a.rl.ptr, Some(256), n, H, 260)?;
            self.k(
                "router_topk",
                [nu, 1, 1],
                [256, 1, 1],
                0,
                &RouterP { logits: a.rl.ptr, idx: a.idx.ptr, w: a.w.ptr },
            )?;
            if let (Some(o), Some(li)) = (&self.off, li) {
                let sh = &o.shared;
                let p = OffPlanP {
                    l: o.layers[li].param,
                    idx: a.idx.ptr,
                    pairs: (8 * n) as i32,
                    topk: 8,
                    hidden: a.mixed.ptr,
                    hrows: n as i32,
                    src,
                    dst,
                    cpu,
                    job: sh.job.dev,
                    hout: sh.hidden.dev,
                    seq: sh.seq(),
                    expected: sh.expected(),
                    stats: if o.opts.stats { sh.stats() } else { 0 },
                    // multi-row passes (short prompts) carry more misses: a larger CPU share
                    cpu_budget: match (o._cpu.is_some(), n > 1) {
                        (false, _) => 0,
                        (true, false) => o.opts.cpu_budget as i32,
                        (true, true) => o.opts.cpu_budget_pass as i32,
                    },
                    cpu_gbps: o.opts.cpu_gbps,
                    pcie_gbps: o.opts.pcie_gbps,
                    lfu: o.opts.lfu,
                };
                self.k("off_plan", [1, 1, 1], [32, 1, 1], 0, &p)?;
            }
            let (rec, fmt) = (m.ex.rec_ptr(), m.ex.fmt_ptr());
            let p = ExpAP { rec, fmt, idx: a.idx.ptr, x: a.mixed.ptr, xr: a.xr.ptr, gu: a.gu.ptr, src, dst, cpu };
            self.k("exp_gate_up", [32, 8 * nu, 1], [256, 1, 1], 0, &p)?;
            self.k(
                "exp_act",
                [8 * nu, 1, 1],
                [256, 1, 1],
                0,
                &ExpActP { rec, fmt, idx: a.idx.ptr, gu: a.gu.ptr, act: a.act.ptr, src, cpu },
            )?;
            self.k(
                "exp_down",
                [64, 8 * nu, 1],
                [256, 1, 1],
                0,
                &ExpBP { rec, fmt, idx: a.idx.ptr, act: a.act.ptr, y: a.y.ptr, src, dst, cpu },
            )
        };
        let shared = || -> Result<()> {
            self.qmv(
                "plain",
                &m.sgu,
                QmvP { x: a.mixed.ptr, y: a.sgu.ptr, xrs: H as i32, yrs: 1024, ..Default::default() },
                n,
            )?;
            self.qmv(
                "swiglu",
                &m.sdown,
                QmvP { x: a.sgu.ptr, y: a.sh.ptr, xrs: 1024, yrs: H as i32, ..Default::default() },
                n,
            )
        };
        // the input rotation is tiny: before the fork, on the main stream
        self.k("had_in", [nu, 1, 1], [256, 1, 1], 0, &HadP { x: a.mixed.ptr, sign: m.ex.sign.ptr, xr: a.xr.ptr })?;
        self.branches(&[&routed, &shared])?;
        let p = match &self.off {
            Some(o) if cpu != 0 => CombineP {
                y: a.y.ptr,
                w: a.w.ptr,
                sh: a.sh.ptr,
                sg: a.rl.at(256 * 2),
                inj: a.inj.ptr,
                hx: a.hx.ptr,
                cpu,
                cpu_out: o.shared.cpu_out.dev,
                done: o.shared.done.dev,
                expected: o.shared.expected(),
            },
            _ => CombineP {
                y: a.y.ptr,
                w: a.w.ptr,
                sh: a.sh.ptr,
                sg: a.rl.at(256 * 2),
                inj: a.inj.ptr,
                hx: a.hx.ptr,
                ..Default::default()
            },
        };
        self.k("moe_combine", [(H / 256) as u32, nu, 1], [256, 1, 1], 0, &p)
    }

    /// Two-stage lm_head + presence / script-switch penalty + greedy pick of `n` rows of act.mixed -> act.out[2 r ..]
    /// (row r also penalizes the verify drafts pen[1 .. 1 + r], and its script flag is scr[1 + r]).
    fn enc_lm(&self, n: usize) -> Result<()> {
        self.enc_lm_v(n, self.vocab_a)
    }
    /// The lm_head of a batched pass: as [`Engine::enc_lm`], each row with its own penalty words (engine_batch.rs).
    fn enc_lm_batch(&self, n: usize) -> Result<()> {
        let b = self.batch.as_ref().ok_or_else(|| Error("batch not initialized".into()))?;
        self.enc_lm_w(n, self.vocab_a, b.words_at())
    }
    /// As [`Engine::enc_lm`] over the first `v` rows of vocabulary A only (MTP drafts: `MICRINF_MTP_VOCAB`).
    fn enc_lm_v(&self, n: usize, v: usize) -> Result<()> {
        let a = &self.act;
        self.enc_lm_w(n, v, (a.pen.ptr, a.scr.ptr, a.gd.ptr, 0))
    }
    /// `words`: (pen, scr, gd, row stride in words; 0: one set for all rows, row m = verify row m).
    fn enc_lm_w(&self, n: usize, v: usize, words: (u64, u64, u64, usize)) -> Result<()> {
        let a = &self.act;
        let nu = n as u32;
        let lm16 = self
            .batch
            .as_ref()
            .filter(|b| self.gm.get() && n >= b.lm16_from && v == self.vocab_a)
            .and_then(|b| b.lm16.as_ref());
        // rotated rows of the final hidden state for the trellis-coded stages (stage 1: region 0, stage 2: region 1)
        let xr1 = self.lm_xr.ptr;
        let xr2 = if self.lm_same_signs { xr1 } else { self.lm_xr.at(64 * 2048 * 4) };
        if n > 64 {
            return Err(Error(format!("lm_head of {n} rows (at most 64)")));
        }
        if let Some(t) = &self.lm1t {
            let rp = TrRotP { x: a.mixed.ptr, sg: t.sg.ptr, out: xr1, xrs: H as i32 };
            self.k("tr_rot_rows", [nu, 1, 1], [256, 1, 1], 0, &rp)?;
            for (o, c) in tr_chunks(n, 8) {
                let p = Lm1tP {
                    w: t.w.ptr,
                    sc: t.sc.ptr,
                    xr: xr1 + (o * 2048 * 4) as u64,
                    y: a.logits.at(o * v * 2),
                    n: v as i32,
                    ldy: v as i32,
                };
                let kn = match c {
                    1 => "lm1t_r1",
                    2 => "lm1t_r2",
                    3 => "lm1t_r3",
                    4 => "lm1t_r4",
                    _ => "lm1t_r8",
                };
                self.k(kn, [v.div_ceil(32) as u32, 1, 1], [256, 1, 1], 0, &p)?;
            }
        } else if let Some(w) = &self.lm1h {
            // stage 1 trellis-coded: the FP16 rows of vocabulary A's first v entries
            self.gemv(&HLin { w: w.ptr, n: v, k: H }, a.mixed.ptr, a.logits.ptr, None, n, H, v)?;
        } else if let (Some(w), Some(pf)) = (lm16, self.pf.as_ref()) {
            // large GEMM passes: stage 1 as one GEMM on the fp16 copy of the 4-bit weights
            self.timed("gemm_lm16", &|| pf.blas.gemm(a.mixed.ptr, w.ptr, a.logits.ptr, n, v, H, v, false))?;
        }
        for (o, c) in
            row_chunks(if lm16.is_some() || self.lm1h.is_some() || self.lm1t.is_some() { 0 } else { n }, lm_rows_max())
        {
            let p = Qmv4P {
                w: self.lm4[0].ptr,
                s: self.lm4[1].ptr,
                b: self.lm4[2].ptr,
                x: a.mixed.at(o * H * 2),
                y: a.logits.at(o * v * 2),
                n: v as i32,
            };
            self.k(Self::rname("qmv4_lm", c), [v.div_ceil(32) as u32, 1, 1], [256, 1, 1], 0, &p)?;
        }
        let nb = v.div_ceil(BLOCK);
        let (pen, scr, gd, rs) = words;
        let rs = rs as i32;
        let p =
            PenTopkP { approx: a.logits.ptr, pen, scr, gd, cand: a.cand.ptr, v: v as i32, prs: rs, srs: rs, grs: rs };
        self.k("pen_topk", [nb as u32, nu, 1], [256, 1, 1], 0, &p)?;
        let l8 = self.lm8;
        if l8.tn != 0 && !self.lm_same_signs {
            let rp = TrRotP { x: a.mixed.ptr, sg: l8.b, out: xr2, xrs: H as i32 };
            self.k("tr_rot_rows", [nu, 1, 1], [256, 1, 1], 0, &rp)?;
        } else if l8.tn != 0 && self.lm1t.is_none() {
            let rp = TrRotP { x: a.mixed.ptr, sg: l8.b, out: xr2, xrs: H as i32 };
            self.k("tr_rot_rows", [nu, 1, 1], [256, 1, 1], 0, &rp)?;
        }
        for r in 0..n {
            let (m, idx) = match &a.iota {
                // MICRINF_LM_EXACT=1 (evaluation): every row exact
                Some(io) => (v, io.ptr),
                None => (nb * TOPK, a.cand.at(r * nb * TOPK * 4)),
            };
            if l8.tn != 0 {
                let p = Lm2tP {
                    xr: xr2 + (r * 2048 * 4) as u64,
                    w: l8.w,
                    sc: l8.s,
                    idx,
                    logits: a.logits.at(r * v * 2),
                    m: m as i32,
                    tn: l8.tn as i32,
                };
                self.k("lm2t_scatter", [m.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
                continue;
            }
            let p = Q8RowsP {
                x: a.mixed.at(r * H * 2),
                w: l8.w,
                s: l8.s,
                b: l8.b,
                idx,
                logits: a.logits.at(r * v * 2),
                m: m as i32,
            };
            let kn = if l8.f16 { "h_rows_scatter" } else { "q8_rows_scatter" };
            self.k(kn, [m.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &p)?;
        }
        let p = PenArgmaxP {
            vmap: a.vmap.ptr,
            pen,
            scr,
            gd,
            logits: a.logits.ptr,
            out: a.out.ptr,
            v: v as i32,
            vp: v as i32,
            prs: rs,
            srs: rs,
            grs: rs,
        };
        self.k("pen_argmax", [1, nu, 1], [1024, 1, 1], 0, &p)
    }

    /// Encodes one pass of `v.rows` tokens; `hook(2 layer)` runs after the mixer, `hook(2 layer + 1)` after the MoE
    /// (eager debugging).
    fn encode(&self, v: Variant, hook: &mut dyn FnMut(&Engine, usize) -> Result<()>) -> Result<()> {
        let n = v.rows;
        self.gm.set(v.batch && self.batch.as_ref().is_some_and(|b| b.gemm_min(v.smask != 0) <= n) && self.pf.is_some());
        let r = self.encode_rows(v, hook);
        self.gm.set(false);
        r
    }
    fn encode_rows(&self, v: Variant, hook: &mut dyn FnMut(&Engine, usize) -> Result<()>) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        self.k(
            "embed",
            [(H / 256) as u32, n as u32, 1],
            [256, 1, 1],
            0,
            &EmbedP { row: a.inp.at(INP_EMB_ROW), hx: a.hx.ptr },
        )?;
        // (the n-gram row of a decode step is waited for once, before the first PLE layer: it stays in the inputs)
        let mut ng_wait = n == 1 && !self.gm.get();
        for (li, l) in self.layers.iter().enumerate() {
            let s = &self.state[li];
            if let Some(p) = &l.ple {
                if std::mem::take(&mut ng_wait) {
                    // (the n-gram row of a decode step may still be on its way: see Engine::step)
                    let ngp = NgWaitP {
                        ctl: self.ng_ctl.dev,
                        src: self.ng_row.dev,
                        dst: a.inp.at(INP_EMB),
                        n16: (H * 2 / 16) as i32,
                    };
                    self.k("ng_wait", [1, 1, 1], [256, 1, 1], 0, &ngp)?;
                }
                self.enc_ple(p, n)?;
            }
            self.enc_hyper(&l.attn_hc, n)?;
            match &l.mixer {
                Mixer::Lin(w) => self.enc_lin(li, w, v)?,
                Mixer::Attn(w) => self.enc_attn(li, s, w, v)?,
            }
            hook(self, 2 * li)?;
            self.enc_hyper(&l.mlp_hc, n)?;
            self.enc_moe(&l.moe, n, Some(li))?;
            hook(self, 2 * li + 1)?;
        }
        self.enc_hyper(&self.mixer, n)?;
        if v.batch {
            return self.enc_lm_batch(n);
        }
        self.enc_lm(n)
    }

    // ------------------------------------------------------------------------------------------------- steps
    /// Host inputs of a pass over `ids` at positions pos.. (embedding rows, n-gram rows, per-row parameters, state
    /// table); advances the n-gram context by the ids. Returns the pass variant.
    fn prep_rows(&mut self, ids: &[u32]) -> Result<Variant> {
        self.prep_rows_ex(ids, false)
    }
    /// `defer`: a decode step whose n-gram row is read after the launch (see [`Engine::step`]).
    fn prep_rows_ex(&mut self, ids: &[u32], defer: bool) -> Result<Variant> {
        let n = ids.len();
        // (sequence 0: no deferred row this pass: ng_wait returns at once)
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        unsafe {
            std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, 0);
            std::ptr::write_volatile((self.ng_ctl.ptr as *mut i32).add(2), 0);
        }
        if n == 0 || n > RM {
            return Err(Error(format!("pass of {n} rows (1..={RM})")));
        }
        let pos = self.pos;
        if pos + n > self.capacity {
            return Err(Error(format!("context full ({} tokens)", self.capacity)));
        }
        self.kv_rows(pos, pos + n)?;
        self.slots_tick(n)?;
        let pt = self.kv_prm_pt();
        let ple = self.layers.iter().any(|l| l.ple.is_some());
        let mut sparse_from = n;
        let mut group = false;
        for (r, &token) in ids.iter().enumerate() {
            if token as usize >= self.cfg.vocab {
                return Err(Error(format!("token {token} out of range")));
            }
            let row = self.inp_h.slice::<u16>(INP_EMB_ROW + r * H * 2, H);
            read_embedding(&self.st, token as usize, row)?;
            if ple && n == 1 && defer {
                self.ng_seq = self.ng_seq.wrapping_add(1).max(1);
                // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
                unsafe { std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, self.ng_seq) };
            } else if ple && n == 1 {
                let e = self.ngram.embed(token as i64)?;
                let dst = self.inp_h.slice::<u16>(INP_EMB + r * H * 2, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(v);
                }
            }
            let p = pos + r;
            let t_ = p + 1;
            let ng = t_ / 4;
            let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
            let g = if t_ % 4 == 0 { (t_ / 4) as i32 - 1 } else { -1 };
            let prm: [i32; 8] = [p as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, pt];
            self.inp_h.slice::<i32>(r * 32, 8).copy_from_slice(&prm);
            if ng > KG && sparse_from == n {
                sparse_from = r;
            }
            group |= t_ % 4 == 0;
        }
        if ple && n > 1 {
            // the n-gram rows of a multi-row pass together (the rows missing from RAM read by a pool of threads, the
            // rows decoded on several): as embed per row, in order
            let dst = self.inp_h.slice::<u16>(INP_EMB, n * H);
            self.ngram.embed_batch_f16(ids, dst)?;
        }
        // state pointer table
        let nl = self.layers.len();
        for r in 0..n {
            let (din, dout, cin, cout) = self.slots(r);
            let mut row = vec![0u64; TAB_ENTRIES * 4];
            for (li, s) in self.state.iter().enumerate() {
                if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                    row[li * 4..li * 4 + 4].copy_from_slice(&[st[din].ptr, st[dout].ptr, c[cin].ptr, c[cout].ptr]);
                } else if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                    // the caches from the table too (engine_seq.rs): the graphs serve every sequence
                    row[li * 4..li * 4 + 4].copy_from_slice(&[kc.ptr, vc.ptr, ik.ptr, kg.ptr]);
                }
            }
            row[nl * 4] = self.act.ple[cin].ptr;
            row[nl * 4 + 1] = self.act.ple[cout].ptr;
            self.inp_h.slice::<u64>(INP_TAB + r * TAB_ROW, TAB_ENTRIES * 4).copy_from_slice(&row);
        }
        // one-row passes launch the group-key kernel only when a group completes (multi-row passes: always, the
        // kernel skips rows without one)
        Ok(Variant { rows: n, sparse_from, group: if n == 1 { group } else { true }, batch: false, smask: 0 })
    }

    fn upload(&mut self, n: usize) -> Result<()> {
        let s = &self.cuda.stream;
        s.h2d(self.act.inp.ptr, self.inp_h.ptr, INP_EMB_ROW + n * H * 2)?;
        if self.layers.iter().any(|l| l.ple.is_some()) {
            // SAFETY: INP_EMB and INP_TAB are offsets of regions inside inp_h (INP_BYTES)
            s.h2d(self.act.inp.at(INP_EMB), unsafe { self.inp_h.ptr.add(INP_EMB) }, n * H * 2)?;
        }
        s.h2d(self.act.inp.at(INP_TAB), unsafe { self.inp_h.ptr.add(INP_TAB) }, n * TAB_ROW)?;
        self.pen_sync()
    }

    /// Uploads the penalty words changed since the last pass (presence bitmap / drafts, script-switch header, banned
    /// tokens and DRY lists).
    fn pen_sync(&mut self) -> Result<()> {
        if self.pen_dirty {
            self.act.pen.write(0, as_bytes(&self.pen_h))?;
            self.pen_dirty = false;
        }
        if self.scr_dirty {
            self.act.scr.write(0, as_bytes(&self.scr_h[..]))?;
            self.scr_dirty = false;
        }
        self.guard_sync()
    }

    /// Runs the pass `v` (captured graph or eager launches).
    fn run_pass(&mut self, v: Variant) -> Result<()> {
        let s = &self.cuda.stream;
        if self.use_graph {
            if !self.graphs.contains_key(&v) {
                s.begin_capture()?;
                let r = self.encode(v, &mut |_, _| Ok(()));
                let g = s.end_capture();
                r?;
                self.graphs.insert(v, g?);
            }
            self.graphs[&v].launch(s)?;
        } else {
            self.encode(v, &mut |_, _| Ok(()))?;
        }
        Ok(())
    }

    /// The n-gram row can be read after the launch: PLE layers exist and `ng_wait` is in the graph.
    fn ngram_deferrable(&self) -> bool {
        self.layers.iter().any(|l| l.ple.is_some())
    }

    /// Consumes `token` at position `pos` and returns the greedy next token.
    pub fn step(&mut self, token: u32) -> Result<Step> {
        let r = self.step_inner(token);
        // the deferred-row sequence is only valid within its step: other passes must not see it in the graph
        self.ng_clear();
        r
    }

    fn ng_clear(&self) {
        // SAFETY: ng_ctl is a mapped page of 256 bytes; the step's stream has finished (or never launched ng_wait)
        unsafe { std::ptr::write_volatile(self.ng_ctl.ptr as *mut i32, 0) };
    }

    fn step_inner(&mut self, token: u32) -> Result<Step> {
        let t0 = Instant::now();
        let defer = self.ng_defer && self.ngram_deferrable();
        let v = self.prep_rows_ex(&[token], defer)?;
        self.upload(1)?;
        self.ev.0.record(&self.cuda.stream)?;
        let launched = self.run_pass(v);
        let mut row = Ok(());
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        if defer && self.ng_seq != 0 && unsafe { std::ptr::read_volatile(self.ng_ctl.ptr as *const i32) } != 0 {
            // the n-gram row while the GPU runs. The sequence is published whatever happens here (an error or a panic
            // of the read included), so that ng_wait never waits for a host that is gone.
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.ngram.embed(token as i64)));
            if let Ok(Ok(e)) = &r {
                let dst = self.ng_row.slice::<u16>(0, H);
                for (d, v) in dst.iter_mut().zip(e) {
                    *d = f32_to_f16(*v);
                }
            }
            std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
            // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
            unsafe { std::ptr::write_volatile((self.ng_ctl.ptr as *mut i32).add(1), self.ng_seq) };
            match r {
                Ok(r) => row = r.map(|_| ()),
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        launched?;
        let s = &self.cuda.stream;
        self.ev.1.record(s)?;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        row?;
        // SAFETY: ng_ctl is a mapped host page of 256 bytes (3 i32 words used), alive as long as the engine
        if unsafe { std::ptr::read_volatile((self.ng_ctl.ptr as *const i32).add(2)) } != 0 {
            return Err(Error("n-gram row not published within 5 s (the device stopped waiting)".into()));
        }
        let gpu_ms = self.ev.0.elapsed_ms(&self.ev.1)? as f64;
        self.prof_collect()?;
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: gpu_ms / 1e3, wall_s: t0.elapsed().as_secs_f64() })
    }

    /// Prompt tokens as decode passes of up to RM rows (offload: the passes use the slots, PCIe reads and CPU experts
    /// like decode steps, which beats a chunked prefill that reads every routed expert once per chunk for short
    /// prompts). Returns the step of the last token.
    pub fn prefill_passes(&mut self, ids: &[u32]) -> Result<Option<Step>> {
        let mut last = None;
        for c in ids.chunks(RM.min(self.nds)) {
            let n = c.len();
            let v = self.prep_rows(c)?;
            self.upload(n)?;
            self.run_pass(v)?;
            let s = &self.cuda.stream;
            s.d2h(self.out_h.ptr, self.act.out.ptr, 8 * n)?;
            s.sync()?;
            self.pos += n;
            self.commit_slots(n);
            let out = self.out_h.slice::<i32>(0, 2 * n);
            last = Some(Step { token: out[2 * n - 1] as u32, index: out[2 * n - 2] as u32, gpu_s: 0.0, wall_s: 0.0 });
        }
        Ok(last)
    }

    /// A prompt token as a decode step, keeping the MTP rows in step: the pending row gets its next token `token`,
    /// this position's bus becomes the pending row.
    pub fn step_mtp(&mut self, token: u32) -> Result<Step> {
        if self.mtp.is_none() {
            return self.step(token);
        }
        self.mtp_resolve(token)?;
        let st = self.step(token)?;
        self.mtp_pend(self.act.hx.ptr)?;
        Ok(st)
    }

    /// A decode step launched eagerly, returning the residual bus (4 x 2048, f32) after the mixer and the MoE of every layer (debugging and
    /// layer-by-layer comparison with a reference).
    pub fn step_dump(&mut self, token: u32) -> Result<(Step, Vec<Vec<f32>>)> {
        let v = self.prep_rows(&[token])?;
        self.upload(1)?;
        let mut dumps = Vec::new();
        self.encode(v, &mut |e, _li| {
            e.cuda.stream.sync()?;
            let h: Vec<u16> =
                e.act.hx.bytes(0, HC * 2).map(|b| b.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())?;
            dumps.push(h.iter().map(|&x| f16_to_f32(x)).collect());
            Ok(())
        })?;
        let s = &self.cuda.stream;
        s.d2h(self.out_h.ptr, self.act.out.ptr, 8)?;
        s.sync()?;
        self.pos += 1;
        self.commit_slots(1);
        let out = self.out_h.slice::<i32>(0, 2);
        Ok((Step { token: out[1] as u32, index: out[0] as u32, gpu_s: 0.0, wall_s: 0.0 }, dumps))
    }

    /// Logits (vocabulary A, fp16 -> f32) of the last step (presence, script-switch and DRY penalty applied; banned
    /// tokens -inf).
    pub fn logits(&self) -> Vec<f32> {
        let v: Vec<u16> = self.act.logits.to_vec().unwrap_or_default();
        v[..self.vocab_a.min(v.len())].iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// The lm_head candidates of the last step: (logit, vocabulary-A index) of the per-2048-block top 64 (exact INT8
    /// logits, presence and script-switch penalty applied), deduplicated. Every top-k with k <= 64 of the full logits is among them.
    pub fn candidates(&self) -> Result<Vec<(f32, usize)>> {
        let m = self.vocab_a.div_ceil(BLOCK) * TOPK;
        let vals = &self.act.cand_vals;
        let p = GatherP { cand: self.act.cand.ptr, logits: self.act.logits.ptr, vals: vals.ptr, m: m as i32 };
        launch(
            self.cuda.func("gather_logits")?,
            [m.div_ceil(256) as u32, 1, 1],
            [256, 1, 1],
            0,
            &self.cuda.stream,
            &p,
        )?;
        self.cuda.stream.sync()?;
        let v: Vec<f32> = vals.to_vec()?;
        let c: Vec<i32> = self.act.cand.to_vec()?;
        let mut out: Vec<(f32, usize)> = c.iter().zip(v).map(|(&i, x)| (x, i as usize)).collect();
        out.sort_by_key(|x| x.1);
        out.dedup_by_key(|x| x.1);
        Ok(out)
    }

    /// The final mixed hidden state (fp16 -> f32) of the last step (input of lm_head).
    pub fn hidden(&self) -> Vec<f32> {
        let v: Vec<u16> = self.act.mixed.to_vec().unwrap_or_default();
        v.iter().map(|&h| f16_to_f32(h)).collect()
    }

    /// Prompt prefill: chunked (engine_prefill.rs) when available, else decode steps; returns the last step (None if
    /// `ids` is empty or cancelled before the first id) and how many ids were consumed.
    pub fn prefill_cancellable(
        &mut self,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        self.prefill_chunked(ids, progress, cancelled)
    }

    /// Prompt prefill as decode steps.
    pub fn prefill_steps(
        &mut self,
        ids: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<(Option<Step>, usize)> {
        let mut last = None;
        for (i, &t) in ids.iter().enumerate() {
            if i > 0 && i % 256 == 0 {
                if cancelled() {
                    return Ok((last, i));
                }
                progress(i, ids.len());
            }
            last = Some(self.step_mtp(t)?);
        }
        Ok((last, ids.len()))
    }

    // ------------------------------------------------------------------------------------------------- penalty
    /// Starts a new response with presence penalty `p` and script-switch penalty `b` (micrinf-engine engine/script.rs;
    /// 0 = off, also without token texts): clears the bitmap; nothing generated yet, so no row is script-flagged.
    pub fn penalty_reset(&mut self, p: f32, b: f32) {
        let p = if p.is_finite() { p } else { 0.0 };
        let b = if b.is_finite() && self.text.is_some() { b } else { 0.0 };
        if self.pen_on {
            self.pen_h[PEN_HEAD..].fill(0);
        }
        self.pen_h[0] = p.to_bits();
        self.pen_h[1..PEN_HEAD].fill(u32::MAX);
        self.pen_on = p != 0.0;
        self.pen_dirty = true;
        let h = std::array::from_fn(|i| if i == 0 { b.to_bits() } else { 0 });
        if self.scr_h != h {
            self.scr_h = h;
            self.scr_dirty = true;
        }
        self.script = (b != 0.0).then(script::Script::default);
    }

    /// Script-switch flags of the next pass: row m follows the texts of `drafts[..m]` after the response so far (row
    /// 0: the response so far). No effect while the penalty is off.
    pub(crate) fn script_flags(&mut self, drafts: &[u32]) {
        let Some(st) = &self.script else { return };
        let text = &self.text;
        let f: [bool; SCR_ROWS] = st.row_flags(drafts.iter().map(|&d| token_text(text, d)));
        for (w, f) in self.scr_h[1..].iter_mut().zip(f) {
            if *w != f as u32 {
                *w = f as u32;
                self.scr_dirty = true;
            }
        }
    }
    /// Vocabulary-A index of a token id (None: not in vocabulary A).
    pub fn vocab_index(&self, token: u32) -> Option<usize> {
        self.pen_rev.get(token as usize).copied().filter(|&i| i >= 0).map(|i| i as usize)
    }

    /// Marks `token` as generated in this response (presence bitmap; the script-switch text state, which sets the
    /// flags of the next pass; the repetition guard's history and the once token, engine_guard.rs).
    pub fn penalty_add(&mut self, token: u32) {
        if let Some(st) = &mut self.script {
            st.push(token_text(&self.text, token));
            self.script_flags(&[]);
        }
        self.guard_add(token);
        if !self.pen_on {
            return;
        }
        if let Some(&i) = self.pen_rev.get(token as usize) {
            if i >= 0 {
                let i = i as usize;
                self.pen_h[PEN_HEAD + i / 32] |= 1 << (i % 32);
                self.pen_dirty = true;
            }
        }
    }

    // ------------------------------------------------------------------------------------------------- state
    /// Empty context (all states zero).
    pub fn reset(&mut self) {
        // (a pool shared with other sequences keeps its rows and its backing)
        let pooled = self.kv_pool_shared();
        for s in &self.state {
            // (elastic KV views are not cleared: rows past the context are never read)
            for b in [&s.kc, &s.vc, &s.ik, &s.kg].into_iter().flatten().filter(|b| !b.view && !pooled) {
                let _ = b.zero();
            }
            for b in [&s.st, &s.conv].into_iter().flatten().flatten() {
                let _ = b.zero();
            }
        }
        for b in &self.act.ple {
            let _ = b.zero();
        }
        self.pos = 0;
        self.scur = 0;
        self.ccur = 0;
        self.spec = None;
        self.ngram.ctx.clear();
        self.drop_swap();
        if self.kv_el.is_some() && self.kv_seqs() > 1 {
            // Offload, paged pool: the empty context's pages go back to the pool and the backing above the pages still
            // in use to the expert slots (pages shared with another sequence stay its; the next writes map pages again)
            self.kv_release();
        } else if !pooled {
            let _ = self.kv_reclaim();
        }
        if let Some(m) = self.mtp.as_mut() {
            m.offset = 0;
            m.pending = false;
        }
    }

    /// Copy of the whole decoding state (KV prefix only), through the pinned staging buffers.
    pub fn snapshot(&mut self) -> Result<Snapshot> {
        let pos = self.pos;
        let row = self.kv.row_bytes();
        let cap = self.kv_cap;
        // device runs per buffer (the KV rows through the selected page table)
        let mut r: Vec<Vec<(u64, usize)>> = Vec::new();
        let mut tails: Vec<(usize, usize)> = Vec::new();
        for (li, s) in self.state.iter().enumerate() {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                r.push(vec![(st[self.scur].ptr, st[self.scur].len)]);
                r.push(vec![(c[self.ccur].ptr, c[self.ccur].len)]);
            }
            if let (Some(kc), Some(vc), Some(_), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                for h in 0..2 {
                    r.push(self.kv_runs(kc.ptr, h, cap, row, KV_PAGE, 0, pos));
                    r.push(self.kv_runs(vc.ptr, h, cap, row, KV_PAGE, 0, pos));
                }
                // raw indexer keys: only the incomplete group's (the ring may overwrite them before a restore); a
                // placeholder here, read below
                tails.push((r.len(), li));
                r.push(Vec::new());
                r.push(self.kv_runs(kg.ptr, 0, 0, 256, KV_PAGE / 4, 0, pos / 4));
            }
        }
        r.push(vec![(self.act.ple[self.ccur].ptr, self.act.ple[self.ccur].len)]);
        // MTP rows 0..offset per kv head, the pending bus
        let mtp = self.mtp.as_ref().map_or((0, false), |m| (m.offset, m.pending));
        if let Some((kc, vc, pend)) = self.mtp_bufs() {
            for h in 0..2 {
                r.push(self.kv_runs(kc, h, cap, row, KV_PAGE, 0, mtp.0));
                r.push(self.kv_runs(vc, h, cap, row, KV_PAGE, 0, mtp.0));
            }
            r.push(vec![(pend, HC * 2)]);
        }
        let mut bufs = self.d2h_items(&r)?;
        for (i, li) in tails {
            bufs[i] = ik_tail(self.state[li].ik.as_ref().unwrap(), pos)?;
        }
        Ok(Snapshot { pos, ctx: self.ngram.ctx.clone(), bufs, mtp, light: false })
    }

    pub fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if s.light {
            return self.restore_state(s, KvSrc::Live);
        }
        // the snapshot replaces the conversation (a swapped-out one included)
        self.drop_swap();
        self.kv_rows(0, s.pos.max(1))?;
        self.scur = 0;
        self.ccur = 0;
        self.spec = None;
        let row = self.kv.row_bytes();
        let cap = self.kv_cap;
        let pos = s.pos;
        let mut it = s.bufs.iter();
        let mut r: Vec<(Vec<(u64, usize)>, &[u8])> = Vec::new();
        let mut tails: Vec<(usize, &[u8])> = Vec::new();
        for (li, st) in self.state.iter().enumerate() {
            if let (Some(b), Some(c)) = (&st.st, &st.conv) {
                r.push((vec![(b[0].ptr, b[0].len)], it.next().unwrap()));
                r.push((vec![(c[0].ptr, c[0].len)], it.next().unwrap()));
            }
            if let (Some(kc), Some(vc), Some(_), Some(kg)) = (&st.kc, &st.vc, &st.ik, &st.kg) {
                for h in 0..2 {
                    r.push((self.kv_runs(kc.ptr, h, cap, row, KV_PAGE, 0, pos), it.next().unwrap()));
                    r.push((self.kv_runs(vc.ptr, h, cap, row, KV_PAGE, 0, pos), it.next().unwrap()));
                }
                tails.push((li, it.next().unwrap()));
                r.push((self.kv_runs(kg.ptr, 0, 0, 256, KV_PAGE / 4, 0, pos / 4), it.next().unwrap()));
            }
        }
        r.push((vec![(self.act.ple[0].ptr, self.act.ple[0].len)], it.next().unwrap()));
        if let Some((kc, vc, pend)) = self.mtp_bufs() {
            for h in 0..2 {
                r.push((self.kv_runs(kc, h, cap, row, KV_PAGE, 0, s.mtp.0), it.next().unwrap()));
                r.push((self.kv_runs(vc, h, cap, row, KV_PAGE, 0, s.mtp.0), it.next().unwrap()));
            }
            r.push((vec![(pend, HC * 2)], it.next().unwrap()));
        }
        self.h2d_items(&r)?;
        for (li, t) in tails {
            put_ik_tail(self.state[li].ik.as_ref().unwrap(), s.pos, t)?;
        }
        if let Some(m) = self.mtp.as_mut() {
            m.offset = s.mtp.0;
            m.pending = s.mtp.1;
        }
        self.pos = s.pos;
        self.ngram.ctx = s.ctx.clone();
        Ok(())
    }
}

/// Offload: prompts of up to this many tokens run as multi-row decode passes (MICRINF_OFFLOAD_PASS_MAX, default 0:
/// the chunked prefill with expert rounds was faster even for 31-51-token prompts).
pub(crate) fn offload_pass_max() -> usize {
    std::env::var("MICRINF_OFFLOAD_PASS_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// Single-stream passes read the cache pointers from the state table (MICRINF_TABLE_KV=0: baked into the graphs, as
/// in v0.2.0; one sequence only).
pub(crate) fn table_kv() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("MICRINF_TABLE_KV").map(|v| v != "0").unwrap_or(true))
}

/// Dynamic shared memory of qmvt for `n` rows: with the pass's rotated rows (tr_prerot_pairs, rows 2..) only those.
fn tr_smem_n(k: usize, n: usize) -> usize {
    if n >= 2 {
        4 * n * (k / 2 + k / 32)
    } else {
        tr_smem(k, n)
    }
}

/// The kernels' 3INST table (trellis.cuh c_inst3, c_inst3_max).
pub fn upload_inst3(cuda: &Cuda, t: &store::Inst3) -> Result<()> {
    let flat: Vec<u8> = t.consts.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let (p, n) = cuda.global("c_inst3")?;
    if n != flat.len() {
        return Err(Error(format!("c_inst3: {n} bytes on the device, {} expected", flat.len())));
    }
    crate::cuda::copy_h2d(p, &flat)?;
    let (p, _) = cuda.global("c_inst3_max")?;
    crate::cuda::copy_h2d(p, &(t.max_code as i32).to_le_bytes())
}

/// Most rows of one INT8 GEMV launch in batched passes (MICRINF_QMV_ROWS: 16, 8 or 4; default 16).
fn qmv_rows_max() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("MICRINF_QMV_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|r| [4, 8, 16].contains(r))
            .unwrap_or(16)
    })
}

/// Which projections of a GEMM pass run as GEMMs (MICRINF_BATCH_GEMM_PARTS bits: 1 hyper-connections, 2 plain INT8,
/// 4 shared expert down, 8 out / o projections, 16 fp16 projections; default all).
fn gemm_part(bit: u32) -> bool {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("MICRINF_BATCH_GEMM_PARTS").ok().and_then(|v| v.parse().ok()).unwrap_or(31)) & bit
        != 0
}

/// Most rows of one 4-bit lm_head launch (MICRINF_LM_ROWS: 8, 4, 2 or 1; default 8).
fn lm_rows_max() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("MICRINF_LM_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|r| [1, 2, 4, 8].contains(r))
            .unwrap_or(8)
    })
}

fn tr_smem(k: usize, r: usize) -> usize {
    4 * (k + 256) + 4 * r * (k / 2 + k / 32)
}
/// Row chunks of the trellis kernels (R = 8, 4, 3, 2, 1 rows per launch, at most `max`).
fn tr_chunks(n: usize, max: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut o = 0;
    while o < n {
        let c = [8, 4, 3, 2, 1].into_iter().find(|&c| c <= n - o && c <= max).unwrap();
        v.push((o, c));
        o += c;
    }
    v
}
/// Row chunks (offset, rows) of a pass of `n` rows for kernels instantiated for 1..=4, 8 and 16 rows (up to `max`).
fn row_chunks(n: usize, max: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut o = 0;
    while o < n {
        let c = [16, 8, 4, 3, 2, 1].into_iter().find(|&c| c <= n - o && c <= max).unwrap();
        v.push((o, c));
        o += c;
    }
    v
}

/// The raw indexer keys of the incomplete group at `pos`: rows pos / 4 * 4 .. pos of the ring (kv::IK_RING).
pub(super) fn ik_tail(ik: &DevBuf, pos: usize) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(pos % 4 * 256);
    for t in pos / 4 * 4..pos {
        out.extend(ik.bytes(t % crate::kv::IK_RING * 256, 256)?);
    }
    Ok(out)
}

/// Writes [`ik_tail`] rows back into the ring.
pub(super) fn put_ik_tail(ik: &DevBuf, pos: usize, tail: &[u8]) -> Result<()> {
    for (k, t) in (pos / 4 * 4..pos).enumerate() {
        if let Some(r) = tail.get(k * 256..(k + 1) * 256) {
            ik.write(t % crate::kv::IK_RING * 256, r)?;
        }
    }
    Ok(())
}

/// Saved decoding state (see [`Engine::snapshot`]).
#[derive(Clone)]
pub struct Snapshot {
    pub pos: usize,
    ctx: Vec<i64>,
    bufs: Vec<Vec<u8>>,
    /// MTP cache rows, pending row
    mtp: (usize, bool),
    /// recurrent state only (a light checkpoint, engine_ckpt.rs `snapshot_state`): no KV rows
    light: bool,
}

impl Snapshot {
    /// No KV rows (a light checkpoint, [`Engine::snapshot_state`]).
    pub fn is_light(&self) -> bool {
        self.light
    }
    /// Host bytes held.
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.len() as u64).sum::<u64>() + self.ctx.len() as u64 * 8
    }
}

/// Every tensor of the dense file except the embedding table (read per token) and vocab_map, grouped so that the
/// fused projections (qkv + z, b + a, k + v, shared gate + up) are contiguous (as micrinf-engine's weights.rs).
///
/// A model with both heads (`lm_head` of vocabulary A, `lm_head_full`) loads the selected one only (`lm_full`).
pub(crate) fn dense_groups(st: &SafeTensors, layers: usize, lm_full: bool) -> Vec<Vec<String>> {
    // trellis-coded tensors: one FP16 "<base>.weight" entry each (its coded parts are not loaded)
    let c8t = crate::c8::Table::of(st).unwrap_or_default();
    let has = |n: &str| st.tensors.contains_key(n) || n.strip_suffix(".weight").is_some_and(|b| c8t.is_c8(b));
    let mut used = std::collections::HashSet::new();
    let mut groups = Vec::new();
    let mut fuse = |parts: &[String], suffixes: &[&str], groups: &mut Vec<Vec<String>>| {
        // coded parts: their weight only
        let coded = parts.iter().all(|p| c8t.is_c8(p));
        for suf in suffixes.iter().filter(|s| !coded || **s == "weight") {
            let names: Vec<String> = parts.iter().map(|p| format!("{p}.{suf}")).collect();
            if names.iter().all(|n| has(n)) {
                for n in &names {
                    used.insert(n.clone());
                }
                groups.push(names);
            }
        }
    };
    for i in 0..layers {
        let p = format!("model.layers.{i}.");
        let q = ["weight", "scales", "biases"];
        fuse(&[format!("{p}linear_attn.in_proj_qkv"), format!("{p}linear_attn.in_proj_z")], &q, &mut groups);
        fuse(&[format!("{p}linear_attn.in_proj_b"), format!("{p}linear_attn.in_proj_a")], &["weight"], &mut groups);
        fuse(&[format!("{p}self_attn.k_proj"), format!("{p}self_attn.v_proj")], &["weight"], &mut groups);
        fuse(&[format!("{p}mlp.shared_expert.gate_proj"), format!("{p}mlp.shared_expert.up_proj")], &q, &mut groups);
    }
    let mut rest: Vec<String> = st
        .tensors
        .keys()
        .filter(|n| !c8t.is_part(n))
        .cloned()
        .chain(c8t.dense_bases().into_iter().map(|b| format!("{b}.weight")))
        .collect();
    rest.sort();
    for name in rest {
        let other_head = if lm_full { "lm_head." } else { "lm_head_full." };
        if used.contains(&name)
            || name.starts_with("model.embed_tokens.")
            || name == "vocab_map"
            || name.starts_with(other_head)
        {
            continue;
        }
        groups.push(vec![name]);
    }
    groups
}

/// Bytes of the prefill buffers for chunks of `rows` with KV capacity `cap` (policy.rs).
pub(crate) fn prefill_buffer_bytes(rows: usize, cap: usize) -> usize {
    prefill::pf_bufs(rows, cap, Some(0)).map(|(_, n)| n).unwrap_or(0)
}

/// The embedding table in RAM (MICRINF_EMBED_RAM=1: the model file is not read after the start, so it may live on a
/// transient file system): the fp16 rows, or the INT8 rows with their scales and biases.
static EMBED_RAM: std::sync::OnceLock<EmbedRam> = std::sync::OnceLock::new();
/// The trellis-coded embedding rows on the SSD (fmt2_c8 v3 "storage": "ssd"), read per token.
static EMBED_SSD: std::sync::OnceLock<crate::c8::SsdRows> = std::sync::OnceLock::new();

enum EmbedRam {
    F16(Vec<u16>),
    Int8 { q: Vec<u8>, s: Vec<u16>, b: Vec<u16> },
}

fn read_tensor(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let t = st.info(name)?;
    let mut v = vec![0u8; (t.end - t.begin) as usize];
    st.file.read_exact_at(&mut v, t.begin)?;
    Ok(v)
}

fn load_embedding_ram(st: &SafeTensors) -> Result<()> {
    let e = if st.tensors.contains_key("model.embed_tokens.scales") {
        let h = |v: Vec<u8>| v.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        EmbedRam::Int8 {
            q: read_tensor(st, "model.embed_tokens.weight")?,
            s: h(read_tensor(st, "model.embed_tokens.scales")?),
            b: h(read_tensor(st, "model.embed_tokens.biases")?),
        }
    } else {
        let t = st.info("model.embed_tokens.weight")?;
        let mut v = vec![0u16; ((t.end - t.begin) / 2) as usize];
        st.file.read_exact_at(crate::util::as_bytes_mut(&mut v), t.begin)?;
        EmbedRam::F16(v)
    };
    let _ = EMBED_RAM.set(e);
    Ok(())
}

/// One INT8 embedding row (MLX affine 8-bit, group 128: w = scale q + bias) as fp16: each
/// value computed in f32 and rounded once.
fn dequant_embed_row(q: &[u8], s: &[u16], b: &[u16], out: &mut [u16]) {
    for (g, (qs, os)) in q.chunks_exact(128).zip(out.chunks_exact_mut(128)).enumerate() {
        let (sc, bi) = (f16_to_f32(s[g]), f16_to_f32(b[g]));
        for (o, &x) in os.iter_mut().zip(qs) {
            *o = f32_to_f16(x as f32 * sc + bi);
        }
    }
}

/// Content hash and size of the INT8 lm_head (weight, scales, biases) that a 4-bit copy must derive from.
fn lm4_source(st: &SafeTensors) -> Result<(u64, u64)> {
    let mut parts = Vec::new();
    for f in ["weight", "scales", "biases"] {
        let t = st.info(&format!("lm_head.{f}"))?;
        let mut v = vec![0u8; (t.end - t.begin) as usize];
        st.file.read_exact_at(&mut v, t.begin)?;
        parts.push(v);
    }
    let refs: Vec<&[u8]> = parts.iter().map(|v| v.as_slice()).collect();
    Ok((crate::lm4::hash64(&refs), refs.iter().map(|p| p.len() as u64).sum::<u64>()))
}

/// One row of the fp16 embedding table, read from the file (or the RAM copy).
fn read_embedding(st: &SafeTensors, token: usize, out: &mut [u16]) -> Result<()> {
    let n = out.len();
    let oob = || Error(format!("token {token} out of the embedding table"));
    if let Some(r) = EMBED_SSD.get() {
        return r.row(token, out);
    }
    match EMBED_RAM.get() {
        Some(EmbedRam::F16(v)) => {
            out.copy_from_slice(v.get(token * n..(token + 1) * n).ok_or_else(oob)?);
            return Ok(());
        }
        Some(EmbedRam::Int8 { q, s, b }) => {
            let g = n / 128;
            let qr = q.get(token * n..(token + 1) * n).ok_or_else(oob)?;
            dequant_embed_row(qr, &s[token * g..(token + 1) * g], &b[token * g..(token + 1) * g], out);
            return Ok(());
        }
        None => {}
    }
    let t = st.info("model.embed_tokens.weight")?;
    if let Ok(ts) = st.info("model.embed_tokens.scales") {
        // INT8 rows: n bytes, n / 128 fp16 scales and biases
        let tb = st.info("model.embed_tokens.biases")?;
        let g = n / 128;
        if t.begin + ((token + 1) * n) as u64 > t.end {
            return Err(oob());
        }
        let mut q = vec![0u8; n];
        st.file.read_exact_at(&mut q, t.begin + (token * n) as u64)?;
        let (mut sc, mut bi) = (vec![0u16; g], vec![0u16; g]);
        st.file.read_exact_at(crate::util::as_bytes_mut(&mut sc), ts.begin + (token * g * 2) as u64)?;
        st.file.read_exact_at(crate::util::as_bytes_mut(&mut bi), tb.begin + (token * g * 2) as u64)?;
        dequant_embed_row(&q, &sc, &bi, out);
        return Ok(());
    }
    let row = 2 * n;
    if t.begin + ((token + 1) * row) as u64 > t.end {
        return Err(oob());
    }
    st.file.read_exact_at(crate::util::as_bytes_mut(out), t.begin + (token * row) as u64)?;
    Ok(())
}

/// The text bytes of token `id` (empty without token texts or out of range).
fn token_text(text: &Option<TokenBytes>, id: u32) -> &[u8] {
    text.as_ref().and_then(|t| t.0.get(id as usize)).map(|b| &b[..]).unwrap_or(&[])
}

#[cfg(test)]
mod embed_tests {
    /// INT8 embedding rows against the reference decode (test vectors in MICRINF_TEST_FMT2_DIR): each value the fp16
    /// rounding of the reference's f32.
    #[test]
    fn int8_embedding_rows() {
        let Ok(dir) = std::env::var("MICRINF_TEST_FMT2_DIR") else {
            eprintln!("MICRINF_TEST_FMT2_DIR not set: skipped");
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        let rd = |n: &str| std::fs::read(dir.join(n)).unwrap();
        let u16s = |b: Vec<u8>| -> Vec<u16> { b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect() };
        let (q, sc, bi) = (rd("embed_q.u8"), u16s(rd("embed_s.f16")), u16s(rd("embed_b.f16")));
        let want: Vec<f32> =
            rd("embed_deq.f32").chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        let rows = q.len() / 2048;
        for r in 0..rows {
            let mut out = vec![0u16; 2048];
            super::dequant_embed_row(
                &q[r * 2048..(r + 1) * 2048],
                &sc[r * 16..(r + 1) * 16],
                &bi[r * 16..(r + 1) * 16],
                &mut out,
            );
            for j in 0..2048 {
                assert_eq!(out[j], super::f32_to_f16(want[r * 2048 + j]), "row {r} column {j}");
            }
        }
    }
}
