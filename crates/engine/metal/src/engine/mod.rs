//! Qwen4-35B-A3B decode engine: one token = one command buffer with a concurrent compute encoder and buffer barriers
//! between dependent stages. The kernels follow the op sequence of the reference decode path
//! (`Model::hidden`, `lm_head_two_stage`: the model as MLX ops, used to validate the engine). Some add up in another
//! order than MLX, so the results differ in the last digits: the wide trellis projections, the attention and the
//! indexer scores. Decode steps and verify passes use the same order.
//!
//! Prompts: [`Engine::prefill`] (src/engine/prefill.rs, chunked S-row kernels of src/prefill) for > 4 tokens, decode
//! steps otherwise.
mod blockio;
pub mod config;
mod encode;
mod layer;
pub mod lm4;
mod lmhead;
pub mod longseq;
pub mod ngram;
mod open;
mod penalty;
mod pipes;
mod prefill;
mod reads;
pub mod repeat;
mod resize;
pub(crate) mod script;
pub mod seq;
mod state;
pub mod sums;
mod swap;
pub mod tiered;
mod trellis_dense;
mod verify;
pub mod weights;

pub use prefill::{PrefillStats, READ_AHEAD};
pub(crate) use trellis_dense::c8_fa;
pub use trellis_dense::set_c8_fa;
pub(crate) use trellis_dense::{
    c8_chunk, c8_chunks, c8_mvn_args, c8_mvn_inj_args, c8_nax_fits, t_c8can, t_c8mix, t_c8rot, t_c8rows_m, C8_ROWS,
};
pub use verify::tree::TreeShape;
pub use verify::{
    EmbTable, SharedHead, MMAX as MERGED_MAX_ROWS, SMAX as VERIFY_MAX_ROWS, TMAX as TREE_MAX_ROWS,
    VMAX as VERIFY_BLOCK_ROWS,
};

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::gpu::{Arg, Buffer, Error, Gpu, Pipeline, Recorder, Result};
pub use crate::kv::{kv_bytes_per_token, KvCache};
use crate::loader::Plan;
use crate::mlx_kernel::{Dtype, TArg};
use crate::mtp::MtpWeights;
use crate::npy::f32_to_f16;
use crate::safetensors::SafeTensors;
use crate::specs::{self, b, i, spec, t, Instance};
use crate::store::{plan_layer_bank, read_index, Format, IndexEntry, Kind, LayerBank};
use config::Config;
use ngram::NGram;
use weights::Arena;

use layer::*;
pub(crate) use lmhead::check_vocab_a;
use lmhead::*;
pub use penalty::LoopProbe;
use pipes::*;
pub use state::Snapshot;

/// Paths and sizes.
#[derive(Clone, Debug)]
pub struct EngineOpts {
    /// model directory laid out like the Hugging Face upload (cpp-meta.txt, dense-remote.safetensors, d4p-rows4/,
    /// ngram-fp8/ + ngram-tiers/ or ngram-trellis/, mtp/, tokenizer/)
    pub model_dir: PathBuf,
    /// directory for derived files (the 4-bit lm_head copy, built at the first start); None: rebuilt every start
    pub cache_dir: Option<PathBuf>,
    /// KV capacity in tokens (preallocated)
    pub capacity: usize,
    /// rows per prefill chunk (0: prompts run as decode steps); default 2048
    pub prefill_rows: usize,
    /// speculative decoding in `backend::MetalBackend`: drafts per cycle of the MTP head (0 = off, 1..=3)
    pub mtp: usize,
    /// speculative decoding with a DFlash2 draft instead (src/dflash; None: off, the default). Needs `mtp` = 0.
    pub dflash: Option<DraftOpts>,
    /// KV cache format of the attention layers and the MTP layer (default INT8; f16: bit-identical to the reference)
    pub kv_cache: KvCache,
    /// text bytes of every token id (from the tokenizer), for the script-switch penalty (engine/script.rs; None: off)
    pub token_bytes: Option<TokenBytes>,
    /// sequences sharing the engine and its KV pool of `capacity` tokens (engine/seq.rs; default 1)
    pub seqs: usize,
    /// contexts beyond the KV pool through the SSD tier (engine/longseq.rs; None: off). With several sequences, a
    /// sequence turns long only while no other one holds KV pages (it then maps the whole pool), and no other sequence
    /// can be selected until it ends ([`Engine::select`]).
    pub long: Option<LongCfg>,
    /// which lm_head of the model to use (models with trellis heads may carry two; default `a`)
    pub lm_head: LmHeadChoice,
}

/// The lm_head an engine uses ([`EngineOpts::lm_head`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LmHeadChoice {
    /// `lm_head` (+ `.s1`): the rows of vocabulary A in `vocab_map` order
    #[default]
    A,
    /// `lm_head_full` (trellis C5 or C8 with S1): every token id, in id order (no `vocab_map`)
    Full,
}

impl std::str::FromStr for LmHeadChoice {
    type Err = String;
    fn from_str(s: &str) -> std::result::Result<Self, String> {
        match s {
            "a" => Ok(LmHeadChoice::A),
            "full" => Ok(LmHeadChoice::Full),
            _ => Err(format!("lm head {s:?}: expected a or full")),
        }
    }
}

impl std::fmt::Display for LmHeadChoice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            LmHeadChoice::A => "a",
            LmHeadChoice::Full => "full",
        })
    }
}

/// A DFlash2 draft for [`EngineOpts::dflash`].
#[derive(Clone, Debug)]
pub struct DraftOpts {
    /// the draft's directory (config.json, model.safetensors)
    pub dir: PathBuf,
    /// drafts verified per cycle (0: chosen per cycle from the measured acceptance, up to block_size - 1)
    pub drafts: usize,
    /// generations verify a tree of up to `tree` rows per cycle (engine/tree.rs, crate::dflash::tree; sampled ones
    /// with speculative sampling over the tree; 0: a chain of `drafts`)
    pub tree: usize,
}

/// Opt-in beyond-RAM contexts ([`EngineOpts::long`]): requests that do not fit the KV pool (`capacity`) run as a long
/// sequence of up to `max_tokens` with its K / V in a file in `dir`.
#[derive(Clone, Debug)]
pub struct LongCfg {
    pub dir: PathBuf,
    pub max_tokens: usize,
}

/// Text bytes of every token id (byte-level BPE: a token can hold part of a character).
#[derive(Clone)]
pub struct TokenBytes(pub std::sync::Arc<Vec<Vec<u8>>>);

impl std::fmt::Debug for TokenBytes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "TokenBytes({} tokens)", self.0.len())
    }
}

impl EngineOpts {
    /// Defaults for the model in `model_dir`; derived files are cached in [`default_cache_dir`].
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        EngineOpts {
            model_dir: model_dir.into(),
            cache_dir: default_cache_dir(),
            capacity: 131072,
            prefill_rows: 2048,
            mtp: DEFAULT_MTP,
            dflash: None,
            kv_cache: KvCache::default(),
            token_bytes: None,
            seqs: 1,
            long: None,
            lm_head: LmHeadChoice::A,
        }
    }

    /// Directory holding the model files.
    pub fn weights_dir(&self) -> PathBuf {
        self.model_dir.clone()
    }
}

/// `$MICRINF_HOME/cache`, else `~/.micrinf/cache` (None without $HOME).
pub fn default_cache_dir() -> Option<PathBuf> {
    let env = |k: &str| std::env::var_os(k).filter(|h| !h.is_empty()).map(PathBuf::from);
    env("MICRINF_HOME").or_else(|| env("HOME").map(|h| h.join(".micrinf"))).map(|h| h.join("cache"))
}

/// Default drafts per cycle of `EngineOpts::mtp`.
pub const DEFAULT_MTP: usize = 1;

/// One decode step's result.
#[derive(Clone, Copy, Debug)]
pub struct Step {
    /// greedy next token (vocab id) and its logit index (vocabulary A)
    pub token: u32,
    pub index: u32,
    /// GPU execution time of the step's command buffer
    pub gpu_s: f64,
    /// wall time of the step (host prep + encode + GPU + completion)
    pub wall_s: f64,
}

pub struct Engine {
    /// weight reads still running during `Engine::open` (first field: dropped, i.e. waited for, before the buffers)
    loading: Option<crate::loader::Loading>,
    pub gpu: Gpu,
    pub cfg: Config,
    st: SafeTensors,
    arena: Arena,
    lm8: QLin,
    lm4: [Buffer; 3],
    /// the trellis lm_head stage 1 (`lm_head.s1`; replaces lm4)
    lm_s1: Option<QLin>,
    /// lm_head.s1 and lm_head.c8 rotate with the same signs: one x' for both stages
    lm_share: bool,
    mixer: HyperW,
    layers: Vec<LayerW>,
    /// the part codecs of the expert store's trellis records: the expert kernels decode these (store::codecs_of)
    codecs: Vec<crate::codec::Codec>,
    state: Vec<LayerState>,
    act: Act,
    pipes: Vec<Pipeline>,
    pidx: HashMap<PKey, usize>,
    pub ngram: NGram,
    /// vocabulary A index -> token id
    pub vocab_map: Vec<i32>,
    pub capacity: usize,
    /// KV cache format (EngineOpts::kv_cache)
    pub kv: KvCache,
    /// tokens consumed (KV offset)
    pub pos: usize,
    /// conv-state ping-pong parity
    par: usize,
    pub vocab_a: usize,
    /// the recorded commands per step variant as indirect command buffers (executed every token)
    icbs: HashMap<Variant, crate::gpu::Icb>,
    /// chunked prefill (None: prompts as decode steps)
    pf: Option<prefill::Pf>,
    /// speculative verify pass (built on first use)
    vf: Option<verify::Verify>,
    /// where the bus rows of the last prefill / verify call live
    bus_src: verify::BusSrc,
    /// position of the first of those rows
    bus_pos: usize,
    /// rows a verify pass may have ([`Engine::set_verify_rows`]; default `SMAX`)
    verify_rows: usize,
    /// smallest verify pass on the merged multi-row kernels ([`Engine::set_block_min`])
    block_min: usize,
    /// smallest verify pass whose routed experts run grouped by expert ([`Engine::set_grouped_min`])
    grouped_min: usize,
    /// DFlash2 target-feature capture ([`Engine::set_capture`]; None: off)
    capture: Option<Capture>,
    /// commit copy still running on the GPU (see `Engine::settle`)
    ///
    /// CPU access to the shared buffers (the invariant behind the engine's `as_slice` / `as_mut_slice` calls, "GPU
    /// idle"): every compute command buffer is waited for before the engine call that submitted it returns (the
    /// prefill's two overlapping ones and the tiered step's included, on error paths too), so between calls the GPU
    /// runs at most these commit command buffers, which write the DeltaNet / conv / PLE state buffers and (a tree
    /// commit, engine/tree.rs) the KV / indexer key / group key rows, the verify pass's feature and bus rows and the
    /// tree buffers: code that reads or writes those, or reallocates buffers, calls `settle` first.
    pending_copy: std::cell::RefCell<Vec<crate::gpu::Pending>>,
    /// MTP head weights read with the engine (`Engine::open` with_mtp), until taken
    mtp_w: Option<MtpWeights>,
    /// the MTP head file has trellis-coded projections (the MTP cache prefill runs them through the prefill's
    /// trellis path: [`Engine::new_prefill`] enables it)
    mtp_c8: bool,
    /// presence penalty of the current response (engine/penalty.rs)
    pen: penalty::Penalty,
    /// bytes between the router top-k slots of consecutive layers in act.idx (and the verify pass's idx): 0 = one
    /// slot shared by all layers; with usage statistics (crate::stats) one per layer, read after each pass
    idx_stride: usize,
    /// selected sequence (engine/seq.rs); the others' state is parked
    slot: usize,
    parked: Vec<Option<seq::Parked>>,
    /// the paged KV pool: page tables and refcounts (engine/seq.rs)
    kvp: seq::KvPages,
    /// the MTP layer's K / V pool buffers (paged with the sequences' tables)
    mtp_kv: Option<[Buffer; 2]>,
    /// per sequence: its KV swapped out to a file (engine/swap.rs)
    swapped: Vec<Option<swap::Swapped>>,
    /// tiered KV of the selected sequence (engine/tiered.rs; None: off, the normal decode path)
    tier: Option<tiered::TierGpu>,
    /// beyond-RAM sequence (engine/longseq.rs): SSD file, page table, residency
    long: Option<longseq::LongSeq>,
    /// EngineOpts::long
    pub long_cfg: Option<LongCfg>,
    /// its prefill window (one layer's whole K / V) while a long prefill runs
    long_pf: Option<longseq::Window>,
}

/// DFlash2 target-feature capture: the attention-input mix (hyper-connection `mixed` rows) of `layers` is copied into
/// a [rows][5][H] fp16 buffer by verify passes (`Verify::feat`) and prefill chunks (`prefill`).
pub(crate) struct Capture {
    pub(crate) layers: Vec<usize>,
    pub(crate) prefill: Option<Buffer>,
}

const H: usize = 2048;
const HC: usize = 8192;
const BLOCK: usize = 2048;
const TOPK: usize = 64;
const KG: usize = 512;

impl Engine {
    pub fn new(o: &EngineOpts) -> Result<Engine> {
        Engine::open(o, false)
    }

    fn pipe(&self, src: &'static str, targs: &[(&'static str, TArg)]) -> &Pipeline {
        let k = pkey(src, targs);
        &self.pipes[*self.pidx.get(&k).unwrap_or_else(|| panic!("pipeline {src} {targs:?} not registered"))]
    }

    fn wa(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena.buf, offset: off }
    }

    /// Lets verify passes take up to `rows` rows (`VERIFY_MAX_ROWS` ..= `VERIFY_BLOCK_ROWS`: block verification of
    /// a DFlash2 draft); allocates max(4, rows - 1) DeltaNet scratch slots (~60 MB each). Before the first verify pass.
    /// Verify passes of at least `rows` rows run on the merged multi-row kernels (default: more than
    /// `VERIFY_MAX_ROWS`).
    pub fn set_block_min(&mut self, rows: usize) {
        self.block_min = rows;
    }

    pub fn set_verify_rows(&mut self, rows: usize) -> Result<()> {
        if !(1..=VERIFY_BLOCK_ROWS).contains(&rows) {
            return Err(Error(format!("verify rows {rows} (1..={VERIFY_BLOCK_ROWS})")));
        }
        if self.vf.is_some() {
            return Err(Error("set_verify_rows after the verify pass was built".into()));
        }
        self.verify_rows = rows.max(VERIFY_MAX_ROWS);
        Ok(())
    }

    /// Captures the attention input (the attention hyper-connection's mixed rows) of `layers` (5, in feature order)
    /// in verify passes and prefill chunks, for a DFlash2 draft ([`Engine::spec_features`]). Before the first verify
    /// pass; does not change any output.
    pub fn set_capture(&mut self, layers: &[usize]) -> Result<()> {
        if layers.len() != crate::dflash::NF || layers.iter().any(|&l| l >= self.layers.len()) {
            return Err(Error(format!("capture layers {layers:?}")));
        }
        if self.vf.is_some() {
            return Err(Error("set_capture after the verify pass was built".into()));
        }
        let prefill = match self.pf.as_ref() {
            Some(pf) => Some(self.gpu.buffer(pf.c.rows * crate::dflash::FEAT * 2)?),
            None => None,
        };
        self.capture = Some(Capture { layers: layers.to_vec(), prefill });
        Ok(())
    }

    /// The MTP head weights read with the engine (`Engine::open` with MTP), once.
    pub(crate) fn take_mtp_weights(&mut self) -> Option<MtpWeights> {
        self.mtp_w.take()
    }
}
