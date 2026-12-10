//! Qwen4-35B-A3B decode engine: one token = one command buffer with a concurrent compute encoder and buffer barriers
//! between dependent stages. Every kernel reproduces the MLX op sequence of the reference
//! decode path (`Model::hidden`, `lm_head_two_stage`: the model as MLX ops, used to validate the engine) bit for bit, except the indexer
//! scores at > 2051 tokens of context (see kIdxScore).
//!
//! Prompts: [`Engine::prefill`] (src/engine/prefill.rs, chunked S-row kernels of src/prefill) for > 4 tokens, decode
//! steps otherwise.
pub mod config;
pub mod lm4;
pub mod longseq;
pub mod ngram;
mod penalty;
mod prefill;
pub mod repeat;
mod resize;
pub(crate) mod script;
pub mod seq;
mod swap;
pub mod tiered;
mod verify;
pub mod weights;

pub use prefill::{take_prefill_profile, PrefillStats, READ_AHEAD};
pub use verify::{EmbTable, SharedHead, MMAX as MERGED_MAX_ROWS, SMAX as VERIFY_MAX_ROWS};

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::gpu::{Arg, Buffer, Cmd, Error, Gpu, Pipeline, Recorder, Result};
pub use crate::kv::{kv_bytes_per_token, KvCache};
use crate::loader::Plan;
use crate::mlx_kernel::{Dtype, TArg};
use crate::mtp::MtpWeights;
use crate::npy::f32_to_f16;
use crate::safetensors::SafeTensors;
use crate::specs::{self, b, i, spec, t, Instance};
use crate::store::{plan_layer_bank, read_index, IndexEntry, LayerBank};
use config::Config;
use ngram::NGram;
use weights::Arena;

/// Paths and sizes.
#[derive(Clone, Debug)]
pub struct EngineOpts {
    /// model directory laid out like the Hugging Face upload (cpp-meta.txt, dense-remote.safetensors, d4p-rows4/,
    /// ngram-fp8/, ngram-tiers/, mtp/, tokenizer/)
    pub model_dir: PathBuf,
    /// directory for derived files (the 4-bit lm_head copy, built at the first start); None: rebuilt every start
    pub cache_dir: Option<PathBuf>,
    /// KV capacity in tokens (preallocated)
    pub capacity: usize,
    /// rows per prefill chunk (0: prompts run as decode steps); default 2048
    pub prefill_rows: usize,
    /// speculative decoding in `backend::MetalBackend`: drafts per cycle of the MTP head (0 = off, 1..=3)
    pub mtp: usize,
    /// KV cache format of the attention layers and the MTP layer (default INT8; f16: bit-identical to the reference)
    pub kv_cache: KvCache,
    /// text bytes of every token id (from the tokenizer), for the script-switch penalty (engine/script.rs; None: off)
    pub token_bytes: Option<TokenBytes>,
    /// sequences sharing the engine and its KV pool of `capacity` tokens (engine/seq.rs; default 1)
    pub seqs: usize,
    /// contexts beyond the KV pool through the SSD tier (engine/longseq.rs; None: off). One sequence only.
    pub long: Option<LongCfg>,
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
            kv_cache: KvCache::default(),
            token_bytes: None,
            seqs: 1,
            long: None,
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

// ------------------------------------------------------------------ pipelines
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct PKey {
    src: &'static str,
    a: [i64; 12],
}

type TArgs = Vec<(&'static str, TArg)>;

fn pkey(src: &'static str, targs: &[(&'static str, TArg)]) -> PKey {
    let mut a = [i64::MIN; 12];
    for (j, (_, v)) in targs.iter().enumerate() {
        a[j] = match v {
            TArg::Int(x) => *x,
            TArg::Bool(x) => *x as i64,
            TArg::Type(d) => *d as i64 + 1_000_000,
        };
    }
    PKey { src, a }
}

#[derive(Default)]
struct Reg {
    insts: Vec<Instance>,
    index: HashMap<PKey, usize>,
}

impl Reg {
    fn add(&mut self, src: &'static str, targs: TArgs, constant: &[&'static str]) {
        let k = pkey(src, &targs);
        if self.index.contains_key(&k) {
            return;
        }
        self.index.insert(k, self.insts.len());
        self.insts.push(spec(src).instance(&targs, constant));
    }
}

// template argument lists (shared by registration and dispatch)
fn t_qmv(k: usize, n: usize, bits: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("BITS", i(bits as i64))]
}
fn t_inject(k: usize, n: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("NS", i(4))]
}
fn t_hup(comb: bool) -> TArgs {
    vec![("K", i(256)), ("H", i(2048)), ("NS", i(4)), ("COMB", b(comb))]
}
fn t_swiglu_qmv() -> TArgs {
    vec![("K", i(512)), ("N", i(2048))]
}
/// MLX gemv_axbpy tile choice (non-transposed kernel) for y[N] = W[N, K] x
fn gemv_cfg(n: usize, k: usize) -> [usize; 6] {
    let (tn, mut sm, mut sn, mut bn) = (4, 1, 32, 1);
    let mut bm = if n >= 4096 { 8 } else { 4 };
    if k <= 64 {
        bm = 1;
        sm = 8;
        sn = 4;
    } else if k >= 16 * n {
        bm = 1;
        bn = 8;
    }
    let tm = if n < 4 { 1 } else { 4 };
    [bm, bn, sm, sn, tm, tn]
}
fn t_gemv(n: usize, k: usize, gate: bool) -> TArgs {
    let c = gemv_cfg(n, k);
    vec![
        ("K", i(k as i64)),
        ("N", i(n as i64)),
        ("BM", i(c[0] as i64)),
        ("BN", i(c[1] as i64)),
        ("SM", i(c[2] as i64)),
        ("SN", i(c[3] as i64)),
        ("TM", i(c[4] as i64)),
        ("TN", i(c[5] as i64)),
        ("GATE", b(gate)),
    ]
}
/// simdgroups per 4-row group of the hyper down projection (K split, bit-identical)
const HSPLIT: usize = 8;
fn t_hdown(k: usize, n: usize) -> TArgs {
    vec![("K", i(k as i64)), ("N", i(n as i64)), ("SPLIT", i(HSPLIT as i64))]
}
fn t_gemv_hn(n: usize, k: usize) -> TArgs {
    let mut v = t_gemv(n, k, false);
    v.pop();
    v
}
fn t_rms(axis: usize, xs: usize, ys: usize, wr: usize) -> TArgs {
    vec![("AXIS", i(axis as i64)), ("XS", i(xs as i64)), ("YS", i(ys as i64)), ("WR", i(wr as i64))]
}
/// routed experts: row pairs per simdgroup of kExpA and passes per threadgroup of kExpB. One each: the most
/// threadgroups (the trellis decode is ALU-bound and a decode token's 8 experts give few threadgroups otherwise:
/// RP = RB = 4 left the GPU under-occupied, -15 % expert time at 1)
const EXP_RP: usize = 1;
const EXP_RB: usize = 1;
fn t_exp_a() -> TArgs {
    vec![("RP", i(EXP_RP as i64)), ("HAS_Q8", b(false)), ("XDIV", i(8))]
}
fn t_exp_b() -> TArgs {
    vec![("RB", i(EXP_RB as i64)), ("HAS_Q8", b(false))]
}
/// grid of kExpA / kExpB (and the verify pass's kVExpA / kVExpB) for `pairs` (row, expert) pairs
fn exp_a_grid(pairs: usize) -> [usize; 3] {
    [(512 / (8 * EXP_RP)) * 256, pairs, 1]
}
fn exp_b_grid(pairs: usize) -> [usize; 3] {
    [(2048 * 4 / (256 * EXP_RB)) * 256, pairs, 1]
}
fn t_delta() -> TArgs {
    vec![("NK", i(16)), ("NV", i(32)), ("DK", i(128)), ("DV", i(128))]
}
fn t_router() -> TArgs {
    vec![("E", i(256)), ("K", i(8)), ("OutT", t(Dtype::F16))]
}
fn t_attn_prep(cap: usize, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![
        ("NH", i(16)),
        ("NKV", i(2)),
        ("HD", i(256)),
        ("RD", i(64)),
        ("CAP", i(cap as i64)),
        ("ID", i(128)),
        ("IH", i(4)),
        kq,
        t_lp(),
        ("WR", b(false)),
    ]
}
fn t_sdpa(cap: usize, sparse: bool, kv: KvCache) -> TArgs {
    let kq = ("KQ", i(kv.kq() as i64));
    vec![("NH", i(16)), ("NKV", i(2)), ("D", i(256)), ("CAP", i(cap as i64)), ("SPARSE", b(sparse)), kq, t_lp()]
}
/// KV page template argument (`LP` = log2 of the page size, crate::kv::page_log)
pub(crate) fn t_lp() -> (&'static str, TArg) {
    ("LP", i(crate::kv::page_log() as i64))
}
/// kIdxGroupKey template arguments
pub(crate) fn t_group_key() -> TArgs {
    vec![("ID", i(128)), ("RD", i(64)), t_lp()]
}
/// kIdxTopk template arguments (it writes the selected tokens' physical rows)
pub(crate) fn t_topk() -> TArgs {
    vec![("KG", i(KG as i64)), t_lp()]
}
/// kIdxScore template arguments
pub(crate) fn t_idx_score() -> TArgs {
    vec![("ID", i(128)), ("IH", i(4)), t_lp()]
}
/// The decode kernels compiled for a KV capacity (`CAP` template argument; engine/resize.rs adds them for a new one)
fn cap_kernels(cap: usize, kv: KvCache) -> [(&'static str, TArgs); 3] {
    [("kAttnPrep", t_attn_prep(cap, kv)), ("kSdpa", t_sdpa(cap, false, kv)), ("kSdpa", t_sdpa(cap, true, kv))]
}

// ------------------------------------------------------------------ weights
#[derive(Clone, Copy, Debug)]
struct QLin {
    w: usize,
    s: usize,
    b: usize,
    n: usize,
    k: usize,
    bits: usize,
}
#[derive(Clone, Copy, Debug)]
struct HLin {
    w: usize,
    n: usize,
    k: usize,
}

struct HyperW {
    norm: usize,
    down: QLin,
    up: QLin,
    inject: Option<HLin>,
}
struct LinW {
    qkvz: QLin,
    ba: HLin,
    conv_w: usize,
    alog: usize,
    dtb: usize,
    nw: usize,
    out: QLin,
}
struct AttnW {
    q: QLin,
    kv: HLin,
    iqk: HLin,
    qn: usize,
    kn: usize,
    iqn: usize,
    ikn: usize,
    o: QLin,
}
struct PleW {
    key: HLin,
    val: HLin,
    norm_key: usize,
    norm_query: usize,
    norm_conv: usize,
    conv_w: usize,
}
struct SpecialExpert {
    e: i32,
    gu: Buffer,
    dn: Buffer,
}
struct MoeW {
    router: HLin,
    sgu: QLin,
    sdown: QLin,
    sgate: usize,
    bank: LayerBank,
    special: Option<SpecialExpert>,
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

// ------------------------------------------------------------------ state
struct LayerState {
    /// DeltaNet: state [NV][DV][DK] f32 (in place), conv state ping-pong [2][3][CD] fp16
    st: Option<Buffer>,
    conv: Option<[Buffer; 2]>,
    /// attention: K, V [NKV][CAP][HD], indexer keys [CAP][128], group keys [CAP/4][128]
    kc: Option<Buffer>,
    vc: Option<Buffer>,
    ik: Option<Buffer>,
    kg: Option<Buffer>,
}

/// Activations and small per-token buffers (shared by all layers; stages are separated by barriers).
struct Act {
    hx: Buffer,
    inv: Buffer,
    dn: Buffer,
    bi: Buffer,
    mixed: Buffer,
    inj: Buffer,
    qkvz: Buffer,
    ba: Buffer,
    hout: Buffer,
    qg: Buffer,
    kv: Buffer,
    qk: Buffer,
    q: Buffer,
    og: Buffer,
    iq: Buffer,
    sc: Buffer,
    toks: Buffer,
    rl: Buffer,
    idx: Buffer,
    w: Buffer,
    xh: Buffer,
    h: Buffer,
    y: Buffer,
    sgu: Buffer,
    sh: Buffer,
    sg: Buffer,
    spgu: Buffer,
    spa: Buffer,
    spy: Buffer,
    emb: Buffer,
    emb_row: Buffer,
    knr: Buffer,
    kn: Buffer,
    qn: Buffer,
    val: Buffer,
    gv: Buffer,
    gvn: Buffer,
    ple: [Buffer; 2],
    logits: Buffer,
    cand: Buffer,
    out: Buffer,
    /// per-token int params: [pos, attention keys, group to finish, groups, T, 0, 0, 0]
    prm: Buffer,
    /// float constants: [log2(theta), 1/sqrt(hd), sqrt(hidden), sqrt(128), theta]
    fc: Buffer,
    /// deltanet [eps, eps / dk, 1 / sqrt(dk)]
    dprm: Buffer,
    /// per layer [special expert id or -1, 0]
    spprm: Buffer,
    du: Buffer,
    dh: Buffer,
    qslot: Buffer,
    vmap: Buffer,
}

/// What differs between the recorded command lists of two decode steps: everything else (position, KV length,
/// group count, token, n-gram row, experts) lives in GPU buffers, so a variant's list is recorded once and replayed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Variant {
    /// sequence (engine/seq.rs: its state buffers and KV offsets are bound)
    slot: usize,
    /// conv-state ping-pong parity
    par: usize,
    /// sparse attention (context > 2051 tokens): indexer scoring + top-k
    sparse: bool,
    /// this token completes an indexer group (its pooled key is computed)
    group_done: bool,
    /// tiered KV (engine/tiered.rs): the selection among resident pages, mapped to slot rows
    tier: bool,
}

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
    mixer: HyperW,
    layers: Vec<LayerW>,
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
    /// recorded command lists per step variant (replayed every token)
    lists: HashMap<Variant, Vec<Cmd>>,
    /// the same baked into indirect command buffers (executed every token)
    icbs: HashMap<Variant, crate::gpu::Icb>,
    /// chunked prefill (None: prompts as decode steps)
    pf: Option<prefill::Pf>,
    /// speculative verify pass (built on first use)
    vf: Option<verify::Verify>,
    /// where the bus rows of the last prefill / verify call live
    bus_src: verify::BusSrc,
    /// commit copy still running on the GPU (see `Engine::settle`)
    pending_copy: std::cell::RefCell<Option<crate::gpu::Pending>>,
    /// MTP head weights read with the engine (`Engine::open` with_mtp), until taken
    mtp_w: Option<MtpWeights>,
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

const H: usize = 2048;
const HC: usize = 8192;
const BLOCK: usize = 2048;
const TOPK: usize = 64;
const KG: usize = 512;

impl Engine {
    pub fn new(o: &EngineOpts) -> Result<Engine> {
        Engine::open(o, false)
    }

    /// Loads the engine. All large reads (expert banks, dense arena, n-gram resident tiers, lm4 from a file, and with
    /// `with_mtp` the MTP head weights, kept for [`Engine::take_mtp_weights`]) run as one background [`Plan`] while the
    /// pipelines and buffers are built.
    pub(crate) fn open(o: &EngineOpts, with_mtp: bool) -> Result<Engine> {
        let t0 = Instant::now();
        let gpu = Gpu::new()?;
        let wd = o.weights_dir();
        let cfg = Config::load(&wd.join("cpp-meta.txt"))?;
        if cfg.hidden != H || cfg.hc != 4 || cfg.head_dim != 256 || cfg.n_heads != 16 || cfg.n_kv != 2 || cfg.top_k != 8
        {
            return Err(Error("unsupported model shape (engine is specialized for Qwen4-35B-A3B)".into()));
        }
        let cap = o.capacity.div_ceil(BLOCK) * BLOCK;
        let st = SafeTensors::open(&wd.join("dense-remote.safetensors"))?;
        ngram::set_nocache(&st.file); // embedding rows read per token
        let mut plan = Plan::new();
        let groups = weights::dense_groups(&st, cfg.layers);
        let dense_file = plan.open(&wd.join("dense-remote.safetensors"))?;
        let arena = Arena::plan(&gpu, &st, &groups, &mut plan, dense_file)?;
        let vocab_map = {
            let tv = st.info("vocab_map")?;
            let mut v = vec![0i32; ((tv.end - tv.begin) / 4) as usize];
            // SAFETY: i32 slice as bytes
            let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) };
            std::os::unix::fs::FileExt::read_exact_at(&st.file, bytes, tv.begin)?;
            v
        };
        let vocab_a = vocab_map.len();
        check_vocab_a(vocab_a, st.info("lm_head.weight")?.shape[0])?;

        let ql = |p: &str, bits: usize| -> Result<QLin> {
            let w = format!("{p}.weight");
            let shp = arena.shape(&w)?.to_vec();
            Ok(QLin {
                w: arena.off(&w)?,
                s: arena.off(&format!("{p}.scales"))?,
                b: arena.off(&format!("{p}.biases"))?,
                n: shp[0],
                k: shp[1] * 32 / bits,
                bits,
            })
        };
        // fused (rows concatenated): first part's offsets, summed rows
        let ql2 = |p1: &str, p2: &str| -> Result<QLin> {
            let a = ql(p1, 8)?;
            let b2 = ql(p2, 8)?;
            Ok(QLin { n: a.n + b2.n, ..a })
        };
        let hl = |p: &str| -> Result<HLin> {
            let w = format!("{p}.weight");
            let shp = arena.shape(&w)?;
            Ok(HLin { w: arena.off(&w)?, n: shp[0], k: shp[1] })
        };
        let hl2 = |p1: &str, p2: &str| -> Result<HLin> {
            let a = hl(p1)?;
            let b2 = hl(p2)?;
            Ok(HLin { n: a.n + b2.n, ..a })
        };
        let off = |n: &str| arena.off(n);
        let hyper = |p: &str, comb: bool| -> Result<HyperW> {
            Ok(HyperW {
                norm: off(&format!("{p}hc_norm.weight"))?,
                down: ql(&format!("{p}input_mix_weight_down"), 8)?,
                up: ql(&format!("{p}input_mix_weight_up"), 8)?,
                inject: if comb { Some(hl(&format!("{p}block_inject_weight"))?) } else { None },
            })
        };

        // experts
        let store = wd.join("d4p-rows4");
        {
            let js = std::fs::read_to_string(store.join("store.json"))?;
            if !js.contains("\"trellis_layout\": \"rows4\"") {
                return Err(Error("expert store is not in rows4 order".into()));
            }
        }
        let index: Vec<IndexEntry> = read_index(&store.join("index.npy"))?;
        let ebin = plan.open(&store.join("experts.bin"))?;
        let mut bank_signs = Vec::with_capacity(cfg.layers);

        let mut layers = Vec::with_capacity(cfg.layers);
        for li in 0..cfg.layers {
            let p = format!("model.layers.{li}.");
            let ple = if cfg.ple_layers.contains(&li) {
                let q = format!("{p}ple.");
                Some(PleW {
                    key: hl(&format!("{q}key_proj"))?,
                    val: hl(&format!("{q}value_proj"))?,
                    norm_key: off(&format!("{q}norm_key.weight"))?,
                    norm_query: off(&format!("{q}norm_query.weight"))?,
                    norm_conv: off(&format!("{q}norm_conv.weight"))?,
                    conv_w: off(&format!("{q}conv1d.weight"))?,
                })
            } else {
                None
            };
            let mixer = if cfg.linear[li] {
                let q = format!("{p}linear_attn.");
                Mixer::Lin(LinW {
                    qkvz: ql2(&format!("{q}in_proj_qkv"), &format!("{q}in_proj_z"))?,
                    ba: hl2(&format!("{q}in_proj_b"), &format!("{q}in_proj_a"))?,
                    conv_w: off(&format!("{q}conv1d.weight"))?,
                    alog: off(&format!("{q}A_log"))?,
                    dtb: off(&format!("{q}dt_bias"))?,
                    nw: off(&format!("{q}norm.weight"))?,
                    out: ql(&format!("{q}out_proj"), 8)?,
                })
            } else {
                let q = format!("{p}self_attn.");
                Mixer::Attn(AttnW {
                    q: ql(&format!("{q}q_proj"), 8)?,
                    kv: hl2(&format!("{q}k_proj"), &format!("{q}v_proj"))?,
                    iqk: hl(&format!("{q}indexer.index_qk_proj"))?,
                    qn: off(&format!("{q}q_norm.weight"))?,
                    kn: off(&format!("{q}k_norm.weight"))?,
                    iqn: off(&format!("{q}indexer.q_layernorm.weight"))?,
                    ikn: off(&format!("{q}indexer.k_layernorm.weight"))?,
                    o: ql(&format!("{q}o_proj"), 8)?,
                })
            };
            let m = format!("{p}mlp.");
            let (bank, signs) = plan_layer_bank(&gpu, &index, &mut plan, ebin, li as i32)?;
            bank_signs.push(signs);
            let special = match bank.special.as_slice() {
                [] => None,
                [e] => {
                    let rec = index.iter().find(|r| r.layer == li as i32 && r.expert == *e).unwrap();
                    if rec.format != 0 {
                        return Err(Error(format!("L{li} E{e}: expert format {} not supported", rec.format)));
                    }
                    let gu = gpu.buffer(2 * 512 * H * 2)?;
                    let dn = gpu.buffer(H * 512 * 2)?;
                    // SAFETY: fresh buffers, not used before the plan ran
                    unsafe {
                        plan.add(ebin, rec.offset, gu.raw_ptr(), gu.len())?;
                        plan.add(ebin, rec.offset + (2 * 512 * H * 2) as u64, dn.raw_ptr(), dn.len())?;
                    }
                    Some(SpecialExpert { e: *e, gu, dn })
                }
                _ => return Err(Error(format!("layer {li}: more than one FP16 expert"))),
            };
            let moe = MoeW {
                router: hl(&format!("{m}gate"))?,
                sgu: ql2(&format!("{m}shared_expert.gate_proj"), &format!("{m}shared_expert.up_proj"))?,
                sdown: ql(&format!("{m}shared_expert.down_proj"), 8)?,
                sgate: off(&format!("{m}shared_expert_gate.weight"))?,
                bank,
                special,
            };
            layers.push(LayerW {
                ple,
                attn_hc: hyper(&format!("{p}attn_hyper_connection."), true)?,
                mixer,
                mlp_hc: hyper(&format!("{p}mlp_hyper_connection."), true)?,
                moe,
            });
        }
        let mixer = hyper("model.hyper_connection_mixer.", false)?;
        let lm8 = ql("lm_head", 8)?;
        let ngram = NGram::new(&cfg, &wd.join("ngram-fp8"), &wd.join("ngram-tiers"), &mut plan)?;
        let mtp_path = wd.join("mtp/mtp-int8.safetensors");
        let mtp_w = match with_mtp && mtp_path.exists() {
            true => Some(MtpWeights::plan(&gpu, &mtp_path, &mut plan)?),
            false => None,
        };
        let lm4 =
            [gpu.buffer(vocab_a * H / 2)?, gpu.buffer(vocab_a * H / 128 * 2)?, gpu.buffer(vocab_a * H / 128 * 2)?];
        let lm4_src = plan_lm4(o, &wd, &lm4, &mut plan)?;
        let plan_bytes = plan.bytes();
        let loading = plan.start();
        // ask for residency of the weight buffers now, while they are being filled: requested after the reads (at the
        // warm-up step) it cost 2.5-10 s on a loaded 32 GB machine, now ~0.3 s here + ~0.2 s at the warm-up
        gpu.sync_residency();

        // ---------------------------------------------------------------- pipelines
        let mut reg = Reg::default();
        let q8a: &[&'static str] = &["qw", "qsc", "qb"];
        let q8b: &[&'static str] = &["qdw", "qds", "qdb"];
        let mut add_ql = |reg: &mut Reg, l: &QLin| reg.add("kQmv", t_qmv(l.k, l.n, l.bits), &[]);
        let add_hl = |reg: &mut Reg, l: &HLin, gate: bool| reg.add("kGemvF16", t_gemv(l.n, l.k, gate), &[]);
        let hyper_regs = |reg: &mut Reg, h: &HyperW, _add_ql: &mut dyn FnMut(&mut Reg, &QLin)| {
            reg.add("kQmvHyperDown", t_hdown(h.down.k, h.down.n), &[]);
            if let Some(inj) = &h.inject {
                reg.add("kGemvHn", t_gemv_hn(inj.n, inj.k), &[]);
            }
        };
        reg.add("kRms", t_rms(H, H, H, 4), &[]);
        reg.add("kQmvHyperUp", t_hup(true), &[]);
        reg.add("kQmvHyperUp", t_hup(false), &[]);
        reg.add("kEmbed", vec![("H", i(H as i64)), ("NS", i(4))], &[]);
        for l in &layers {
            hyper_regs(&mut reg, &l.attn_hc, &mut add_ql);
            hyper_regs(&mut reg, &l.mlp_hc, &mut add_ql);
            if let Some(p) = &l.ple {
                add_hl(&mut reg, &p.key, false);
                add_hl(&mut reg, &p.val, false);
            }
            match &l.mixer {
                Mixer::Lin(w) => {
                    add_ql(&mut reg, &w.qkvz);
                    add_hl(&mut reg, &w.ba, false);
                    reg.add("kQmvInject", t_inject(w.out.k, w.out.n), &[]);
                }
                Mixer::Attn(w) => {
                    add_ql(&mut reg, &w.q);
                    add_hl(&mut reg, &w.kv, false);
                    add_hl(&mut reg, &w.iqk, false);
                    reg.add("kQmvInject", t_inject(w.o.k, w.o.n), &[]);
                }
            }
            add_hl(&mut reg, &l.moe.router, false);
            add_ql(&mut reg, &l.moe.sgu);
            if let Some(_sp) = &l.moe.special {
                reg.add("kGemvF16", t_gemv(1024, H, true), &[]);
                reg.add("kGemvF16", t_gemv(H, 512, true), &[]);
            }
        }
        hyper_regs(&mut reg, &mixer, &mut add_ql);
        reg.add("kQmv", t_qmv(H, vocab_a, 4), &[]);
        reg.add("kQmvSwiglu", t_swiglu_qmv(), &[]);
        reg.add("kDot", vec![("K", i(H as i64)), ("OUT_SIG", b(true))], &[]);
        reg.add("kHadamardSin", vec![], &[]);
        reg.add("kRouterTopK", t_router(), &[]);
        reg.add("kExpA", t_exp_a(), q8a);
        reg.add("kExpB", t_exp_b(), q8b);
        reg.add("kVExpA", vec![("RP", i(EXP_RP as i64))], q8a);
        reg.add("kVExpB", vec![("RB", i(EXP_RB as i64))], q8b);
        reg.add("kSwiglu", vec![("I", i(512))], &[]);
        reg.add("kMoeCombine", vec![("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(false))], &[]);
        reg.add("kMoeCombine", vec![("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(true))], &[]);
        reg.add("kDeltaStep", t_delta(), &["prm"]);
        for (src, targs) in cap_kernels(cap, o.kv_cache) {
            reg.add(src, targs, &[]);
        }
        reg.add("kIdxGroupKey", t_group_key(), &[]);
        reg.add("kIdxQ", vec![("ID", i(128)), ("RD", i(64))], &[]);
        reg.add("kIdxScore", t_idx_score(), &[]);
        reg.add("kIdxTopk", t_topk(), &[]);
        reg.add("kPleGate", vec![("H", i(H as i64)), ("NS", i(4))], &[]);
        reg.add("kPleConv", vec![("HC", i(HC as i64))], &[]);
        reg.add(
            "kBlockTopkR",
            vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))],
            &[],
        );
        let nb = vocab_a.div_ceil(BLOCK);
        reg.add("kQ8RowsScatter", vec![("K", i(H as i64)), ("M", i((nb * TOPK) as i64))], &[]);
        reg.add("kArgmax", vec![("V", i(vocab_a as i64))], &[]);
        reg.add("kPenTopk", vec![("V", i(vocab_a as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))], &[]);
        reg.add("kPenArgmax", vec![("V", i(vocab_a as i64)), ("VP", i(vocab_a as i64))], &[]);
        reg.add("kDeq8", vec![("FMA", b(false))], &[]);
        reg.add("kQuant4", vec![], &[]);
        let t2 = Instant::now();
        gpu.icb_pipelines.set(true);
        let pipes = specs::build(&gpu, &reg.insts)?;
        eprintln!("{} pipelines in {:.1} s", pipes.len(), t2.elapsed().as_secs_f64());

        // ---------------------------------------------------------------- state + activations
        let mut state = Vec::new();
        for li in 0..cfg.layers {
            if cfg.linear[li] {
                let cd = 2 * cfg.lin_nk * cfg.lin_dk + cfg.lin_nv * cfg.lin_dv;
                state.push(LayerState {
                    st: Some(gpu.buffer(cfg.lin_nv * cfg.lin_dv * cfg.lin_dk * 4)?),
                    conv: Some([gpu.buffer((cfg.conv_k - 1) * cd * 2)?, gpu.buffer((cfg.conv_k - 1) * cd * 2)?]),
                    kc: None,
                    vc: None,
                    ik: None,
                    kg: None,
                });
            } else {
                state.push(LayerState {
                    st: None,
                    conv: None,
                    // capacity-sized, mostly unused rows: locked last (crate::mlock)
                    kc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::mlock::Prio::State)?),
                    vc: Some(gpu.buffer_prio(2 * cap * o.kv_cache.row_bytes(), crate::mlock::Prio::State)?),
                    // raw indexer keys: a ring of IK_RING rows per sequence (crate::kv::IK_RING)
                    ik: Some(gpu.buffer_prio(o.seqs.max(1) * crate::kv::IK_RING * 128 * 2, crate::mlock::Prio::State)?),
                    kg: Some(gpu.buffer_prio(cap / 4 * 128 * 2, crate::mlock::Prio::State)?),
                });
            }
        }
        let kvb = kv_bytes_per_token(o.kv_cache, false) * cap;
        eprintln!("KV cache {} ({} positions, {:.0} MiB)", o.kv_cache, cap, kvb as f64 / (1 << 20) as f64);
        let f16b = |n: usize| gpu.buffer(n * 2);
        let theta = cfg.rope_theta;
        let fc: [f32; 5] = [theta.log2(), 1.0 / (256f32).sqrt(), (H as f32).sqrt(), (128f32).sqrt(), theta];
        let inv = 1.0 / (cfg.lin_dk as f32).sqrt();
        let dprm: [f32; 3] = [cfg.eps, 1e-6 * inv * inv, inv];
        let mut spprm = vec![0i32; 2 * cfg.layers];
        for (li, l) in layers.iter().enumerate() {
            spprm[2 * li] = l.moe.special.as_ref().map(|s| s.e).unwrap_or(-1);
        }
        let act = Act {
            hx: f16b(HC)?,
            inv: gpu.buffer(16)?,
            dn: f16b(256)?,
            bi: f16b(8)?,
            mixed: f16b(H)?,
            inj: f16b(8)?,
            qkvz: f16b(12288)?,
            ba: f16b(64)?,
            hout: f16b(4096)?,
            qg: f16b(8192)?,
            kv: f16b(1024)?,
            qk: f16b(640)?,
            q: f16b(4096)?,
            og: f16b(4096)?,
            iq: f16b(512)?,
            sc: gpu.buffer(cap / 4 * 4)?,
            toks: gpu.buffer((KG * 4 + 4) * 4)?,
            rl: f16b(256)?,
            idx: gpu.buffer(8 * 4 * if crate::stats::on() { cfg.layers } else { 1 })?,
            w: f16b(8)?,
            xh: f16b(H)?,
            h: f16b(8 * 512)?,
            y: f16b(8 * H)?,
            sgu: f16b(1024)?,
            sh: f16b(H)?,
            sg: f16b(8)?,
            spgu: f16b(1024)?,
            spa: f16b(512)?,
            spy: f16b(H)?,
            emb: f16b(H)?,
            emb_row: f16b(H)?,
            knr: f16b(HC)?,
            kn: f16b(HC)?,
            qn: f16b(HC)?,
            val: f16b(H)?,
            gv: f16b(HC)?,
            gvn: f16b(HC)?,
            ple: [f16b(9 * HC)?, f16b(9 * HC)?],
            logits: f16b(nb * BLOCK)?,
            cand: gpu.buffer(nb * TOPK * 4)?,
            out: gpu.buffer(16)?,
            prm: gpu.buffer(8 * 4)?,
            fc: gpu.buffer_from(&fc)?,
            dprm: gpu.buffer_from(&dprm)?,
            spprm: gpu.buffer_from(&spprm)?,
            du: gpu.buffer(16)?,
            dh: gpu.buffer(16)?,
            qslot: gpu.buffer_from(&[-1i32; 256])?,
            vmap: gpu.buffer_from(&vocab_map)?,
        };
        let pidx = reg.index.clone();
        let pen = penalty::Penalty::new(&gpu, &vocab_map, cfg.vocab, cfg.eos, o.token_bytes.clone())?;
        let kvp = seq::KvPages::new(&gpu, cap, o.seqs.max(1))?;
        let mut e = Engine {
            loading: Some(loading),
            gpu,
            cfg,
            st,
            arena,
            lm8,
            lm4,
            mixer,
            layers,
            state,
            act,
            pipes,
            pidx,
            ngram,
            vocab_map,
            capacity: cap,
            kv: o.kv_cache,
            pos: 0,
            par: 0,
            vocab_a,
            lists: HashMap::new(),
            icbs: HashMap::new(),
            pf: None,
            vf: None,
            bus_src: verify::BusSrc::None,
            pending_copy: std::cell::RefCell::new(None),
            mtp_w,
            pen,
            idx_stride: if crate::stats::on() { 8 * 4 } else { 0 },
            slot: 0,
            parked: (0..o.seqs.max(1)).map(|_| None).collect(),
            kvp,
            mtp_kv: None,
            swapped: (0..o.seqs.max(1)).map(|_| None).collect(),
            tier: None,
            long: None,
            long_pf: None,
            long_cfg: if o.seqs.max(1) == 1 { o.long.clone() } else { None },
        };
        // more pipelines and buffers while the reads run (no GPU work)
        if o.prefill_rows + 4 > crate::kv::IK_RING {
            return Err(Error(format!(
                "prefill_rows {} > {} (indexer key ring)",
                o.prefill_rows,
                crate::kv::IK_RING - 4
            )));
        }
        if o.prefill_rows > 0 {
            e.pf = Some(e.new_prefill(o.prefill_rows)?);
        }
        if with_mtp {
            e.enable_verify()?;
        }
        let tl = Instant::now();
        let ls = e.loading.take().unwrap().wait()?;
        eprintln!(
            "weights {:.2} GB read in {:.1} s ({:.2} GB/s), waited {:.1} s for them after building pipelines and buffers",
            plan_bytes as f64 / 1e9,
            ls.seconds,
            ls.gbps(),
            tl.elapsed().as_secs_f64()
        );
        for (l, sg) in e.layers.iter().zip(bank_signs) {
            sg.finish(&l.moe.bank)?;
        }
        let t3 = Instant::now();
        let lm4_cache = lm4_cache_path(o, &wd)?;
        let ok = match lm4_src {
            Lm4Src::Model(h) => {
                let src = e.lm8_hash();
                if src == (h.src_hash, h.src_bytes) {
                    true
                } else {
                    eprintln!(
                        "warning: {} was derived from a different lm_head; not used",
                        wd.join(lm4::FILE).display()
                    );
                    false
                }
            }
            Lm4Src::Cache => true,
            Lm4Src::None => false,
        };
        let cached = ok
            || match &lm4_cache {
                Some(p) => e.load_lm4(p).unwrap_or(false),
                None => false,
            };
        if !cached {
            e.build_lm4()?;
            if let Some(p) = &lm4_cache {
                if let Err(err) = e.save_lm4(p) {
                    eprintln!("warning: lm4 cache {} not written: {err}", p.display());
                }
            }
        }
        // one throw-away step: the first command buffer that references the 20 GB of weight buffers pays the GPU
        // residency / page-table setup (seconds); do it at load instead of during the first prompt
        let tw = Instant::now();
        e.reserve(1)?;
        e.step(0)?;
        e.release();
        eprintln!("warm-up step {:.2} s", tw.elapsed().as_secs_f64());
        e.gpu.sync_residency();
        eprintln!(
            "lm4 (4-bit copy of lm_head: {}) + warm-up in {:.2} s; engine ready in {:.1} s; resident set {:.2} GB",
            match (lm4_src, ok, cached) {
                (Lm4Src::Model(_), true, _) => "model file",
                (_, _, true) => "cache",
                _ => "built on the GPU",
            },
            t3.elapsed().as_secs_f64(),
            t0.elapsed().as_secs_f64(),
            e.gpu.pinned_bytes() as f64 / 1e9
        );
        Ok(e)
    }

    fn pipe(&self, src: &'static str, targs: &[(&'static str, TArg)]) -> &Pipeline {
        let k = pkey(src, targs);
        &self.pipes[*self.pidx.get(&k).unwrap_or_else(|| panic!("pipeline {src} {targs:?} not registered"))]
    }

    fn wa(&self, off: usize) -> Arg<'_> {
        Arg { buf: &self.arena.buf, offset: off }
    }

    /// lm4 = MLX quantize(dequantize(lm_head 8-bit), 128, 4), in row chunks (kDeq8 + kQuant4, bit-exact with MLX).
    fn build_lm4(&mut self) -> Result<()> {
        let rows = 8192;
        let tmp = self.gpu.buffer(rows * H * 2)?;
        let n = self.vocab_a;
        let (lm8, k) = (self.lm8, H);
        let deq = self.pipe("kDeq8", &[("FMA", b(false))]);
        let qnt = self.pipe("kQuant4", &[]);
        let mut r0 = 0;
        while r0 < n {
            let r = rows.min(n - r0);
            self.gpu.run(|enc| {
                let a = [
                    Arg { buf: &self.arena.buf, offset: lm8.w + r0 * k },
                    Arg { buf: &self.arena.buf, offset: lm8.s + r0 * (k / 128) * 2 },
                    Arg { buf: &self.arena.buf, offset: lm8.b + r0 * (k / 128) * 2 },
                    Arg::from(&tmp),
                ];
                enc.dispatch(deq, &a, [r * k, 1, 1], [256, 1, 1])?;
                let q = [
                    Arg::from(&tmp),
                    Arg { buf: &self.lm4[0], offset: r0 * k / 2 },
                    Arg { buf: &self.lm4[1], offset: r0 * (k / 128) * 2 },
                    Arg { buf: &self.lm4[2], offset: r0 * (k / 128) * 2 },
                ];
                enc.dispatch(qnt, &q, [r * k / 4, 1, 1], [1024, 1, 1])
            })?;
            r0 += r;
        }
        self.gpu.unpin(&tmp);
        Ok(())
    }

    /// [`crate::loader::hash64`] and size of the INT8 lm_head (weight, scales, biases) in the arena.
    fn lm8_hash(&self) -> (u64, u64) {
        // SAFETY: the GPU does not write the arena
        let a = unsafe { self.arena.buf.as_slice::<u8>() };
        let parts: Vec<&[u8]> = ["weight", "scales", "biases"]
            .iter()
            .map(|f| {
                let (o, n, _) = &self.arena.map[&format!("lm_head.{f}")];
                &a[*o..*o + *n]
            })
            .collect();
        (crate::loader::hash64(&parts), parts.iter().map(|p| p.len() as u64).sum())
    }

    /// The MTP head weights read with the engine (`Engine::open` with MTP), once.
    pub(crate) fn take_mtp_weights(&mut self) -> Option<MtpWeights> {
        self.mtp_w.take()
    }

    /// Builds lm4 on the GPU and writes it with a header to `path` (the model directory's [`lm4::FILE`]); returns
    /// whether the GPU-built copy is bit-identical to the lm4 the engine was using (loaded from a file or built).
    pub fn write_lm4_file(&mut self, path: &std::path::Path) -> Result<bool> {
        // SAFETY: GPU idle between steps
        let before: Vec<Vec<u8>> = self.lm4.iter().map(|b| unsafe { b.as_slice::<u8>() }.to_vec()).collect();
        self.build_lm4()?;
        // SAFETY: build_lm4 waited for the GPU
        let now: Vec<&[u8]> = self.lm4.iter().map(|b| unsafe { b.as_slice::<u8>() }).collect();
        let same = before.iter().zip(&now).all(|(a, b)| a[..] == b[..]);
        let (src_hash, src_bytes) = self.lm8_hash();
        let h = lm4::Header {
            rows: self.vocab_a as u64,
            cols: H as u64,
            sizes: [now[0].len() as u64, now[1].len() as u64, now[2].len() as u64],
            src_hash,
            src_bytes,
        };
        lm4::write(path, &h, &now)?;
        Ok(same)
    }

    /// Reads the lm4 buffers from a cache file written by [`Engine::save_lm4`]; false when absent / wrong size.
    fn load_lm4(&self, path: &std::path::Path) -> Result<bool> {
        use std::os::unix::fs::FileExt;
        let Ok(f) = std::fs::File::open(path) else { return Ok(false) };
        let total: usize = self.lm4.iter().map(|b| b.len()).sum();
        if f.metadata()?.len() != total as u64 {
            return Ok(false);
        }
        ngram::set_nocache(&f);
        let mut off = 0u64;
        for b in &self.lm4 {
            // SAFETY: the GPU does not use lm4 yet
            f.read_exact_at(unsafe { b.as_mut_slice::<u8>() }, off)?;
            off += b.len() as u64;
        }
        Ok(true)
    }

    /// Writes the lm4 buffers (4-bit copy of lm_head, built on the GPU) to `path` (atomically: temp file + rename).
    fn save_lm4(&self, path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        let mut f = std::fs::File::create(&tmp)?;
        for b in &self.lm4 {
            // SAFETY: GPU idle (build_lm4 waited)
            f.write_all(unsafe { b.as_slice::<u8>() })?;
        }
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }

    // ---------------------------------------------------------------- encoding helpers
    fn d(
        &self,
        enc: &Recorder,
        src: &'static str,
        targs: &[(&'static str, TArg)],
        args: &[Arg],
        grid: [usize; 3],
        tg: [usize; 3],
    ) -> Result<()> {
        enc.dispatch(self.pipe(src, targs), args, grid, tg)
    }

    fn qmv(&self, enc: &Recorder, l: &QLin, x: &Buffer, y: Arg) -> Result<()> {
        let a = [self.wa(l.w), self.wa(l.s), self.wa(l.b), Arg::from(x), y];
        self.d(enc, "kQmv", &t_qmv(l.k, l.n, l.bits), &a, [32, l.n / 4, 1], [32, 2, 1])
    }

    fn gemv(
        &self,
        enc: &Recorder,
        w: Arg,
        n: usize,
        k: usize,
        x: &Buffer,
        y: &Buffer,
        gate: Option<usize>,
    ) -> Result<()> {
        let c = gemv_cfg(n, k);
        let block_m = c[0] * c[2] * c[4];
        let ntg = n.div_ceil(block_m);
        let prm = match gate {
            Some(li) => Arg { buf: &self.act.spprm, offset: li * 8 },
            None => Arg { buf: &self.act.spprm, offset: 0 },
        };
        let ix = Arg { buf: &self.act.idx, offset: gate.map_or(0, |li| li * self.idx_stride) };
        let a = [w, Arg::from(x), ix, prm, Arg::from(y)];
        self.d(enc, "kGemvF16", &t_gemv(n, k, gate.is_some()), &a, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])
    }

    fn hl(&self, enc: &Recorder, l: &HLin, x: &Buffer, y: &Buffer) -> Result<()> {
        self.gemv(enc, self.wa(l.w), l.n, l.k, x, y, None)
    }

    fn rms4(&self, enc: &Recorder, x: &Buffer, w: usize, y: &Buffer) -> Result<()> {
        self.d(enc, "kRms", &t_rms(H, H, H, 4), &[Arg::from(x), self.wa(w), Arg::from(y)], [512 * 4, 1, 1], [512, 1, 1])
    }

    fn fc(&self, i: usize) -> Arg<'_> {
        Arg { buf: &self.act.fc, offset: 4 * i }
    }

    /// `KQ` template argument of the KV cache kernels
    fn kq(&self) -> (&'static str, TArg) {
        ("KQ", i(self.kv.kq() as i64))
    }

    /// hyper-connection (reference Model::hyper): hx -> mixed (+ inj); the RMS is recomputed inside the
    /// down / inject kernels (bit-identical, one stage less)
    fn enc_hyper(&self, enc: &Recorder, h: &HyperW) -> Result<()> {
        let a = &self.act;
        let d = &h.down;
        let args = [
            self.wa(d.w),
            self.wa(d.s),
            self.wa(d.b),
            Arg::from(&a.hx),
            self.wa(h.norm),
            Arg::from(&a.dn),
            Arg::from(&a.inv),
        ];
        self.d(enc, "kQmvHyperDown", &t_hdown(d.k, d.n), &args, [32 * HSPLIT, d.n / 4, 1], [32 * HSPLIT, 1, 1])?;
        if let Some(inj) = &h.inject {
            let c = gemv_cfg(inj.n, inj.k);
            let ntg = inj.n.div_ceil(c[0] * c[2] * c[4]);
            let args = [self.wa(inj.w), Arg::from(&a.hx), self.wa(h.norm), Arg::from(&a.bi)];
            self.d(enc, "kGemvHn", &t_gemv_hn(inj.n, inj.k), &args, [ntg * 32, c[1], c[0]], [32, c[1], c[0]])?;
        }
        enc.barrier();
        let comb = h.inject.is_some();
        let args = [
            self.wa(h.up.w),
            self.wa(h.up.s),
            self.wa(h.up.b),
            Arg::from(&a.dn),
            Arg::from(&a.hx),
            self.wa(h.norm),
            Arg::from(&a.inv),
            Arg::from(if comb { &a.bi } else { &a.dh }),
            Arg::from(&a.mixed),
            Arg::from(if comb { &a.inj } else { &a.dh }),
        ];
        self.d(enc, "kQmvHyperUp", &t_hup(comb), &args, [32, H, 1], [32, 2, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_ple(&self, enc: &Recorder, p: &PleW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.hl(enc, &p.key, &a.emb, &a.knr)?;
        self.hl(enc, &p.val, &a.emb, &a.val)?;
        self.rms4(enc, &a.hx, p.norm_query, &a.qn)?;
        enc.barrier();
        self.rms4(enc, &a.knr, p.norm_key, &a.kn)?;
        enc.barrier();
        let args = [Arg::from(&a.kn), Arg::from(&a.qn), Arg::from(&a.val), self.fc(2), Arg::from(&a.gv)];
        self.d(enc, "kPleGate", &[("H", i(H as i64)), ("NS", i(4))], &args, [4 * 512, 1, 1], [512, 1, 1])?;
        enc.barrier();
        self.rms4(enc, &a.gv, p.norm_conv, &a.gvn)?;
        enc.barrier();
        let (cur, nxt) = (&a.ple[v.par], &a.ple[1 - v.par]);
        let args = [
            Arg::from(cur),
            Arg::from(&a.gvn),
            Arg::from(&a.gv),
            self.wa(p.conv_w),
            Arg::from(&a.hx),
            Arg::from(&a.hx),
            Arg::from(nxt),
        ];
        self.d(enc, "kPleConv", &[("HC", i(HC as i64))], &args, [HC, 1, 1], [256, 1, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_lin(&self, enc: &Recorder, s: &LayerState, w: &LinW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.qmv(enc, &w.qkvz, &a.mixed, Arg::from(&a.qkvz))?;
        self.hl(enc, &w.ba, &a.mixed, &a.ba)?;
        enc.barrier();
        let conv = s.conv.as_ref().unwrap();
        let st = s.st.as_ref().unwrap();
        let args = [
            Arg::from(&a.qkvz),
            Arg::from(&a.ba),
            Arg::from(&conv[v.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&a.dprm),
            Arg::from(&a.hout),
            Arg::from(st),
            Arg::from(&conv[1 - v.par]),
        ];
        self.d(enc, "kDeltaStep", &t_delta(), &args, [32 * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        let o = &w.out;
        let args = [
            self.wa(o.w),
            self.wa(o.s),
            self.wa(o.b),
            Arg::from(&a.hout),
            Arg::from(&a.hx),
            Arg::from(&a.inj),
            Arg::from(&a.hx),
        ];
        self.d(enc, "kQmvInject", &t_inject(o.k, o.n), &args, [32, o.n / 4, 1], [32, 2, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_attn(&self, enc: &Recorder, s: &LayerState, w: &AttnW, v: Variant, ai: usize) -> Result<()> {
        if v.tier {
            return self.enc_attn_tier(enc, s, w, v, ai);
        }
        let a = &self.act;
        let cap = self.capacity;
        let sparse = v.sparse;
        self.qmv(enc, &w.q, &a.mixed, Arg::from(&a.qg))?;
        self.hl(enc, &w.kv, &a.mixed, &a.kv)?;
        self.hl(enc, &w.iqk, &a.mixed, &a.qk)?;
        enc.barrier();
        let [kc, vc, ik, kg, pt] = self.kv_args(s);
        let tprep = t_attn_prep(cap, self.kv);
        let args = [
            Arg::from(&a.qg),
            Arg::from(&a.kv),
            Arg::from(&a.qk),
            self.wa(w.qn),
            self.wa(w.kn),
            Arg::from(&a.prm),
            self.fc(0),
            pt,
            Arg::from(&a.q),
            kc,
            vc,
            ik,
        ];
        self.d(enc, "kAttnPrep", &tprep, &args, [18 * 64, 1, 1], [64, 1, 1])?;
        if sparse {
            let args = [Arg::from(&a.qk), self.wa(w.iqn), Arg::from(&a.prm), self.fc(0), Arg::from(&a.iq)];
            self.d(enc, "kIdxQ", &[("ID", i(128)), ("RD", i(64))], &args, [4 * 32, 1, 1], [32, 1, 1])?;
        }
        enc.barrier();
        if v.group_done {
            let args = [ik, self.wa(w.ikn), Arg::from(&a.prm), self.fc(4), pt, kg];
            self.d(enc, "kIdxGroupKey", &t_group_key(), &args, [32, 1, 1], [32, 1, 1])?;
            enc.barrier();
        }
        if sparse {
            let args = [Arg::from(&a.iq), kg, Arg::from(&a.prm), self.fc(3), pt, Arg::from(&a.sc)];
            // grid for the capacity's groups; threadgroups past ng = prm[3] exit at once (replayable at any length)
            self.d(enc, "kIdxScore", &t_idx_score(), &args, [(cap / 4).div_ceil(8) * 256, 1, 1], [256, 1, 1])?;
            enc.barrier();
            self.d(
                enc,
                "kIdxTopk",
                &t_topk(),
                &[Arg::from(&a.sc), Arg::from(&a.prm), pt, Arg::from(&a.toks)],
                [1024, 1, 1],
                [1024, 1, 1],
            )?;
            enc.barrier();
        }
        let tsd = t_sdpa(cap, sparse, self.kv);
        let args = [
            Arg::from(&a.q),
            kc,
            vc,
            Arg::from(&a.qg),
            Arg::from(&a.toks),
            Arg::from(&a.prm),
            self.fc(1),
            pt,
            Arg::from(&a.og),
        ];
        self.d(enc, "kSdpa", &tsd, &args, [16 * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        let o = &w.o;
        let args = [
            self.wa(o.w),
            self.wa(o.s),
            self.wa(o.b),
            Arg::from(&a.og),
            Arg::from(&a.hx),
            Arg::from(&a.inj),
            Arg::from(&a.hx),
        ];
        self.d(enc, "kQmvInject", &t_inject(o.k, o.n), &args, [32, o.n / 4, 1], [32, 2, 1])?;
        enc.barrier();
        Ok(())
    }

    fn enc_moe(&self, enc: &Recorder, li: usize, m: &MoeW) -> Result<()> {
        let a = &self.act;
        let bk = &m.bank;
        let ix = Arg { buf: &a.idx, offset: li * self.idx_stride };
        self.hl(enc, &m.router, &a.mixed, &a.rl)?;
        self.qmv(enc, &m.sgu, &a.mixed, Arg::from(&a.sgu))?;
        self.d(
            enc,
            "kDot",
            &[("K", i(H as i64)), ("OUT_SIG", b(true))],
            &[Arg::from(&a.mixed), self.wa(m.sgate), Arg::from(&a.sg)],
            [512, 1, 1],
            [512, 1, 1],
        )?;
        self.d(
            enc,
            "kHadamardSin",
            &[],
            &[Arg::from(&a.mixed), Arg::from(&bk.sin), Arg::from(&a.xh)],
            [128, 1, 1],
            [128, 1, 1],
        )?;
        enc.barrier();
        self.d(enc, "kRouterTopK", &t_router(), &[Arg::from(&a.rl), ix, Arg::from(&a.w)], [256, 1, 1], [256, 1, 1])?;
        let sd = &m.sdown;
        self.d(
            enc,
            "kQmvSwiglu",
            &t_swiglu_qmv(),
            &[self.wa(sd.w), self.wa(sd.s), self.wa(sd.b), Arg::from(&a.sgu), Arg::from(&a.sh)],
            [32, sd.n / 4, 1],
            [32, 2, 1],
        )?;
        enc.barrier();
        let args = [
            Arg::from(&a.mixed),
            Arg::from(&a.xh),
            ix,
            Arg::from(&bk.tslot),
            Arg::from(&bk.t3slot),
            Arg::from(&bk.t5slot),
            Arg::from(&bk.t6slot),
            Arg::from(&a.qslot),
            Arg::from(&bk.gv),
            Arg::from(&bk.gs),
            Arg::from(&bk.gv3),
            Arg::from(&bk.gs3),
            Arg::from(&bk.gv5),
            Arg::from(&bk.gs5),
            Arg::from(&bk.gv6),
            Arg::from(&bk.gs6),
            Arg::from(&a.du),
            Arg::from(&a.dh),
            Arg::from(&a.dh),
            Arg::from(&a.h),
        ];
        self.d(enc, "kExpA", &t_exp_a(), &args, exp_a_grid(8), [256, 1, 1])?;
        if let Some(sp) = &m.special {
            self.gemv(enc, Arg::from(&sp.gu), 1024, H, &a.mixed, &a.spgu, Some(li))?;
        }
        enc.barrier();
        let args = [
            Arg::from(&a.h),
            Arg::from(&bk.sdn),
            ix,
            Arg::from(&bk.tslot),
            Arg::from(&bk.t3slot),
            Arg::from(&bk.t5slot),
            Arg::from(&bk.t6slot),
            Arg::from(&a.qslot),
            Arg::from(&bk.dv),
            Arg::from(&bk.ds),
            Arg::from(&bk.dv3),
            Arg::from(&bk.ds3),
            Arg::from(&bk.dv5),
            Arg::from(&bk.ds5),
            Arg::from(&bk.dv6),
            Arg::from(&bk.ds6),
            Arg::from(&a.du),
            Arg::from(&a.dh),
            Arg::from(&a.dh),
            Arg::from(&a.y),
        ];
        self.d(enc, "kExpB", &t_exp_b(), &args, exp_b_grid(8), [256, 1, 1])?;
        if let Some(sp) = &m.special {
            let sprm = Arg { buf: &a.spprm, offset: li * 8 };
            self.d(
                enc,
                "kSwiglu",
                &[("I", i(512))],
                &[Arg::from(&a.spgu), ix, sprm, Arg::from(&a.spa)],
                [512, 1, 1],
                [256, 1, 1],
            )?;
            enc.barrier();
            self.gemv(enc, Arg::from(&sp.dn), H, 512, &a.spa, &a.spy, Some(li))?;
        }
        enc.barrier();
        let sp = m.special.is_some();
        let args = [
            Arg::from(&a.y),
            Arg::from(&a.w),
            Arg::from(&a.sh),
            Arg::from(&a.sg),
            Arg::from(&a.inj),
            Arg::from(&a.hx),
            Arg::from(&a.spy),
            ix,
            Arg { buf: &a.spprm, offset: li * 8 },
            Arg::from(&a.hx),
        ];
        self.d(
            enc,
            "kMoeCombine",
            &[("H", i(H as i64)), ("NS", i(4)), ("KE", i(8)), ("SP", b(sp))],
            &args,
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        Ok(())
    }

    fn enc_head(&self, enc: &Recorder) -> Result<()> {
        self.enc_hyper(enc, &self.mixer)?;
        self.enc_lm(enc)
    }

    /// two-stage lm_head of act.mixed -> act.logits with the presence penalty (engine/penalty.rs), greedy pick -> act.out
    fn enc_lm(&self, enc: &Recorder) -> Result<()> {
        let a = &self.act;
        let v = self.vocab_a;
        let args = [
            Arg::from(&self.lm4[0]),
            Arg::from(&self.lm4[1]),
            Arg::from(&self.lm4[2]),
            Arg::from(&a.mixed),
            Arg::from(&a.logits),
        ];
        self.d(enc, "kQmv", &t_qmv(H, v, 4), &args, [32, v / 4, 1], [32, 2, 1])?;
        enc.barrier();
        let nb = v.div_ceil(BLOCK);
        let tb: TArgs = vec![("V", i(v as i64)), ("BLOCK", i(BLOCK as i64)), ("TOPK", i(TOPK as i64))];
        self.d(
            enc,
            "kPenTopk",
            &tb,
            &[Arg::from(&a.logits), Arg::from(&self.pen.buf), Arg::from(&a.cand)],
            [nb * 256, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let m = nb * TOPK;
        let l8 = self.lm8;
        let args = [
            Arg::from(&a.mixed),
            self.wa(l8.w),
            self.wa(l8.s),
            self.wa(l8.b),
            Arg::from(&a.cand),
            Arg::from(&a.logits),
        ];
        self.d(
            enc,
            "kQ8RowsScatter",
            &[("K", i(H as i64)), ("M", i(m as i64))],
            &args,
            [m.div_ceil(8) * 256, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let ta: TArgs = vec![("V", i(v as i64)), ("VP", i(v as i64))];
        self.d(
            enc,
            "kPenArgmax",
            &ta,
            &[Arg::from(&a.vmap), Arg::from(&self.pen.buf), Arg::from(&a.logits), Arg::from(&a.out)],
            [1024, 1, 1],
            [1024, 1, 1],
        )?;
        Ok(())
    }

    fn encode(&self, enc: &Recorder, v: Variant) -> Result<()> {
        let a = &self.act;
        self.d(
            enc,
            "kEmbed",
            &[("H", i(H as i64)), ("NS", i(4))],
            &[Arg::from(&a.emb_row), Arg::from(&a.hx)],
            [H, 1, 1],
            [256, 1, 1],
        )?;
        enc.barrier();
        let mut ai = 0;
        for (li, l) in self.layers.iter().enumerate() {
            let s = &self.state[li];
            if let Some(p) = &l.ple {
                self.enc_ple(enc, p, v)?;
            }
            self.enc_hyper(enc, &l.attn_hc)?;
            match &l.mixer {
                Mixer::Lin(w) => self.enc_lin(enc, s, w, v)?,
                Mixer::Attn(w) => {
                    self.enc_attn(enc, s, w, v, ai)?;
                    ai += 1;
                }
            }
            self.enc_hyper(enc, &l.mlp_hc)?;
            self.enc_moe(enc, li, &l.moe)?;
        }
        self.enc_head(enc)
    }

    /// Consumes `token` at position `pos` (appends it to the context) and returns the greedy next token.
    pub fn step(&mut self, token: u32) -> Result<Step> {
        if self.long.is_some() {
            return self.long_step(token);
        }
        let t0 = Instant::now();
        let v = self.prep_step(token)?;
        let list = &self.lists[&v];
        let icb = self.icbs.get(&v);
        let tm = self.gpu.run_concurrent(|enc| {
            match icb {
                Some(i) => enc.execute_icb(i),
                None => enc.replay(list),
            }
            Ok(())
        })?;
        self.pos += 1;
        self.par ^= 1;
        if self.idx_stride > 0 {
            crate::stats::experts(&self.act.idx.to_vec::<i32>(), self.layers.len(), self.idx_stride / 4, 1);
        }
        let out = self.act.out.to_vec::<i32>();
        Ok(Step { token: out[1] as u32, index: out[0] as u32, gpu_s: tm.seconds, wall_s: t0.elapsed().as_secs_f64() })
    }

    /// Host side of a decode step (embedding / n-gram rows and parameters written, the variant's command list recorded
    /// once); returns the variant to run (for [`Engine::step`]).
    fn prep_step(&mut self, token: u32) -> Result<Variant> {
        self.prep_step_v(token, false)
    }

    /// [`Engine::prep_step`]; `tier`: the tiered variant (engine/tiered.rs; sparse steps only).
    fn prep_step_v(&mut self, token: u32, tier: bool) -> Result<Variant> {
        self.bus_src = verify::BusSrc::None;
        let pos = self.pos;
        let limit = match (&self.tier, tier) {
            (Some(t), true) => t.lcap,
            _ => self.mapped(self.slot),
        };
        if pos >= limit {
            return Err(Error(format!("context full ({limit} tokens)")));
        }
        if token as usize >= self.cfg.vocab {
            return Err(Error(format!("token {token} out of range")));
        }
        // SAFETY: the GPU is idle between steps (synchronous decode)
        unsafe {
            weights::read_embedding(&self.st, token as usize, H, self.act.emb_row.as_mut_slice::<u16>())?;
        }
        if self.layers.iter().any(|l| l.ple.is_some()) {
            let e = self.ngram.embed(token as i64)?;
            let dst = unsafe { self.act.emb.as_mut_slice::<u16>() };
            for (d, v) in dst.iter_mut().zip(e) {
                *d = f32_to_f16(v);
            }
        }
        let t_ = pos + 1;
        let ng = t_ / 4;
        let n_attn = if ng > KG { KG * 4 + (t_ - ng * 4) } else { t_ };
        let g = if t_.is_multiple_of(4) { (t_ / 4) as i32 - 1 } else { -1 };
        let prm: [i32; 8] = [pos as i32, n_attn as i32, g, ng as i32, t_ as i32, 0, 0, 0];
        unsafe { self.act.prm.as_mut_slice::<i32>() }.copy_from_slice(&prm);
        let v = Variant {
            slot: self.slot,
            par: self.par,
            sparse: ng > KG,
            group_done: t_.is_multiple_of(4),
            tier: tier && ng > KG,
        };
        if !self.lists.contains_key(&v) {
            let rec = Recorder::default();
            self.encode(&rec, v)?;
            let cmds = rec.finish();
            self.icbs.insert(v, self.gpu.make_icb(&cmds)?);
            self.lists.insert(v, cmds);
        }
        Ok(v)
    }

    /// Logits (vocabulary A, fp16 -> f32) of the last step.
    pub fn logits(&self) -> Vec<f32> {
        let v = self.act.logits.to_vec::<u16>();
        v[..self.vocab_a].iter().map(|&h| crate::npy::f16_to_f32(h)).collect()
    }

    /// Empty context (all states zero).
    pub fn reset(&mut self) {
        let _ = self.settle();
        self.drop_swap();
        for s in &self.state {
            // (the KV pool rows are not cleared: other sequences use the pool, and rows past a position are never
            // read before they are written)
            if let Some(b) = &s.st {
                zero(b);
            }
            if let Some(c) = &s.conv {
                zero(&c[0]);
                zero(&c[1]);
            }
        }
        zero(&self.act.ple[0]);
        zero(&self.act.ple[1]);
        self.pos = 0;
        self.par = 0;
        self.ngram.ctx.clear();
        self.clear_spec();
    }

    /// Forgets a pending verify pass and the bus rows (after reset / restore).
    fn clear_spec(&mut self) {
        if let Some(v) = self.vf.as_mut() {
            v.clear();
        }
        self.bus_src = verify::BusSrc::None;
    }

    /// Copy of the whole decoding state (KV prefix only).
    pub fn snapshot(&self) -> Snapshot {
        let _ = self.settle();
        let pos = self.pos;
        let mut bufs = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                bufs.push(bytes(st, st.len()));
                bufs.push(bytes(&c[self.par], c[self.par].len()));
            }
            if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&s.kc, &s.vc, &s.ik, &s.kg) {
                let row = self.kv.row_bytes();
                let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
                for h in 0..2 {
                    bufs.push(seq::gather_rows(kc, h, cap, row, pt, p, 0, pos));
                    bufs.push(seq::gather_rows(vc, h, cap, row, pt, p, 0, pos));
                }
                bufs.push(ik_tail(ik, self.ik_offset(), pos));
                bufs.push(seq::gather_rows(kg, 0, cap / 4, 256, pt, p / 4, 0, pos / 4));
            }
        }
        bufs.push(bytes(&self.act.ple[self.par], self.act.ple[self.par].len()));
        // locked while the snapshot lives (within the snapshot cap): restoring it must not page it in from swap
        let bufs = bufs.into_iter().map(|b| crate::mlock::LockedBytes::new(b, crate::mlock::Kind::Snapshot)).collect();
        Snapshot { pos, ctx: self.ngram.ctx.clone(), bufs, kv: true }
    }

    /// Copy of the recurrent state only (DeltaNet + conv states, PLE conv state, n-gram context), without KV rows: a
    /// light checkpoint (~64 MB for Qwen4 whatever the position). Restoring it ([`Engine::restore_state`]) needs the
    /// KV rows [0, pos) from elsewhere: still in the KV buffers, or from a full snapshot of the same token prefix.
    pub fn snapshot_state(&self) -> Snapshot {
        let _ = self.settle();
        let mut bufs = Vec::new();
        for s in &self.state {
            if let (Some(st), Some(c)) = (&s.st, &s.conv) {
                bufs.push(bytes(st, st.len()));
                bufs.push(bytes(&c[self.par], c[self.par].len()));
            }
        }
        bufs.push(bytes(&self.act.ple[self.par], self.act.ple[self.par].len()));
        // the raw indexer keys of the incomplete group (the ring may have overwritten them by the time of a restore)
        let oi = self.ik_offset();
        for s in &self.state {
            if let Some(ik) = &s.ik {
                bufs.push(ik_tail(ik, oi, self.pos));
            }
        }
        let bufs = bufs.into_iter().map(|b| crate::mlock::LockedBytes::new(b, crate::mlock::Kind::Snapshot)).collect();
        Snapshot { pos: self.pos, ctx: self.ngram.ctx.clone(), bufs, kv: false }
    }

    /// Restores the light checkpoint `cp` (from [`Engine::snapshot_state`]): the context becomes its token prefix.
    /// The KV rows [0, cp.pos) are copied from the full snapshot `kv` (whose first cp.pos tokens must be the same),
    /// or with None they must already be in the KV buffers (the caller tracks which tokens the rows hold; rows past
    /// a position are never read before they are written again, as after [`Engine::restore`]).
    pub fn restore_state(&mut self, cp: &Snapshot, kv: Option<&Snapshot>) -> Result<()> {
        if cp.kv {
            return Err(Error("restore_state: not a light checkpoint".into()));
        }
        if let Some(k) = kv {
            if !k.kv || k.pos < cp.pos {
                return Err(Error(format!(
                    "restore_state: KV source holds {} rows, the checkpoint needs {}",
                    k.pos, cp.pos
                )));
            }
        }
        let _ = self.settle();
        let pos = cp.pos;
        let limit = match (&self.long, &self.tier) {
            (Some(_), Some(t)) => t.lcap,
            _ => self.mapped(self.slot),
        };
        if pos > limit {
            return Err(Error(format!("restore_state: {pos} rows do not fit the sequence's KV region")));
        }
        if kv.is_some() && !self.make_private(self.slot, 0, pos)? {
            return Err(Error("restore_state: no free KV page for a copy".into()));
        }
        let row = self.kv.row_bytes();
        let oi = self.ik_offset();
        let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
        let mut kit = kv.map(|k| k.bufs.iter());
        for st in &self.state {
            if st.st.is_some() {
                if let Some(it) = kit.as_mut() {
                    // the full snapshot's DeltaNet + conv states (not used)
                    it.next();
                    it.next();
                }
            }
            if let (Some(kc), Some(vc), Some(kg), Some(it)) = (&st.kc, &st.vc, &st.kg, kit.as_mut()) {
                for h in 0..2 {
                    seq::scatter_rows(kc, h, cap, row, pt, p, 0, &it.next().unwrap()[..pos * row]);
                    seq::scatter_rows(vc, h, cap, row, pt, p, 0, &it.next().unwrap()[..pos * row]);
                }
                it.next(); // raw indexer keys: from the checkpoint itself (below)
                seq::scatter_rows(kg, 0, cap / 4, 256, pt, p / 4, 0, &it.next().unwrap()[..pos / 4 * 256]);
            }
        }
        self.par = 0;
        let mut it = cp.bufs.iter();
        for st in &self.state {
            if let (Some(b), Some(c)) = (&st.st, &st.conv) {
                put(b, 0, it.next().unwrap());
                put(&c[0], 0, it.next().unwrap());
            }
        }
        put(&self.act.ple[0], 0, it.next().unwrap());
        // (only the attention layers have a ring and a saved tail: do not consume a tail for the other layers)
        for ik in self.state.iter().filter_map(|st| st.ik.as_ref()) {
            if let Some(t) = it.next() {
                put_ik_tail(ik, oi, pos, t);
            }
        }
        self.pos = pos;
        self.ngram.ctx = cp.ctx.clone();
        self.clear_spec();
        self.long_restored(pos);
        Ok(())
    }

    /// Replaces the selected sequence's state with snapshot `s` (its KV region must hold `s.pos` rows:
    /// [`Engine::reserve`]).
    pub fn restore(&mut self, s: &Snapshot) {
        let _ = self.settle();
        assert!(s.pos <= self.mapped(self.slot), "restore: {} rows do not fit the KV region", s.pos);
        assert!(self.make_private(self.slot, 0, s.pos).unwrap_or(false), "restore: no free KV page for a copy");
        let oi = self.ik_offset();
        self.par = 0;
        let (cap, p, pt) = (self.capacity, self.kv_page(), self.pages_of(self.slot));
        let mut it = s.bufs.iter();
        for st in &self.state {
            if let (Some(b), Some(c)) = (&st.st, &st.conv) {
                put(b, 0, it.next().unwrap());
                put(&c[0], 0, it.next().unwrap());
            }
            if let (Some(kc), Some(vc), Some(ik), Some(kg)) = (&st.kc, &st.vc, &st.ik, &st.kg) {
                let row = self.kv.row_bytes();
                for h in 0..2 {
                    seq::scatter_rows(kc, h, cap, row, pt, p, 0, it.next().unwrap());
                    seq::scatter_rows(vc, h, cap, row, pt, p, 0, it.next().unwrap());
                }
                put_ik_tail(ik, oi, s.pos, it.next().unwrap());
                seq::scatter_rows(kg, 0, cap / 4, 256, pt, p / 4, 0, it.next().unwrap());
            }
        }
        put(&self.act.ple[0], 0, it.next().unwrap());
        self.pos = s.pos;
        self.ngram.ctx = s.ctx.clone();
        self.clear_spec();
    }
}

/// Where lm4 is read from during the load.
#[derive(Clone, Copy, Debug)]
enum Lm4Src {
    /// `lm_head-q4.bin` of the model directory (used if the INT8 lm_head hash matches)
    Model(lm4::Header),
    /// the cache file
    Cache,
    /// nothing to read: built on the GPU
    None,
}

/// Adds the read of lm4 to `plan`: from the model directory's [`lm4::FILE`] when its header fits the buffers, else
/// from the cache file when it has the right size.
fn plan_lm4(o: &EngineOpts, wd: &std::path::Path, lm4: &[Buffer; 3], plan: &mut Plan) -> Result<Lm4Src> {
    let sizes: Vec<u64> = lm4.iter().map(|b| b.len() as u64).collect();
    let total: u64 = sizes.iter().sum();
    let add = |plan: &mut Plan, path: &std::path::Path, base: u64| -> Result<()> {
        let f = plan.open(path)?;
        let mut off = base;
        for b in lm4 {
            // SAFETY: fresh buffers, not used before the plan ran
            unsafe { plan.add(f, off, b.raw_ptr(), b.len())? };
            off += b.len() as u64;
        }
        Ok(())
    };
    let mf = wd.join(lm4::FILE);
    if let Some(h) = lm4::Header::read(&mf) {
        if h.rows as usize * H == lm4[0].len() * 2 && h.cols as usize == H && h.sizes[..] == sizes[..] {
            add(plan, &mf, lm4::HEADER as u64)?;
            return Ok(Lm4Src::Model(h));
        }
        eprintln!("warning: {} does not fit this model; not used", mf.display());
    }
    if let Some(p) = lm4_cache_path(o, wd)? {
        if std::fs::metadata(&p).map(|m| m.len() == total).unwrap_or(false) {
            add(plan, &p, 0)?;
            return Ok(Lm4Src::Cache);
        }
    }
    Ok(Lm4Src::None)
}

/// lm4 cache file (`cache_dir`/lm4-<size>-<mtime>.bin, keyed by dense-remote.safetensors); None without a cache dir.
/// The output vocabulary ("vocabulary A") is whatever the dense file holds: `vocab_map` [V] (logits index -> token id)
/// and lm_head [V, ...]. The lm_head GEMVs (kQmv / kMtpQmv, MLX qmv_fast) compute 4 rows per simdgroup without a tail,
/// so V must be a multiple of 4; the block top-k kernels, the penalty bitmap and argmax take any V.
pub(crate) fn check_vocab_a(vocab_a: usize, lm_rows: usize) -> Result<()> {
    if vocab_a != lm_rows {
        return Err(Error(format!("vocab_map has {vocab_a} entries but lm_head has {lm_rows} rows")));
    }
    if vocab_a == 0 || !vocab_a.is_multiple_of(4) {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: must be a positive multiple of 4 (lm_head GEMV)"
        )));
    }
    Ok(())
}

fn lm4_cache_path(o: &EngineOpts, wd: &std::path::Path) -> Result<Option<PathBuf>> {
    let Some(dir) = &o.cache_dir else {
        return Ok(None);
    };
    let md = std::fs::metadata(wd.join("dense-remote.safetensors"))?;
    let mt =
        md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    Ok(Some(dir.join(format!("lm4-{}-{mt}.bin", md.len()))))
}

/// Saved decoding state (see [`Engine::snapshot`]).
#[derive(Clone)]
pub struct Snapshot {
    pub pos: usize,
    ctx: Vec<i64>,
    bufs: Vec<crate::mlock::LockedBytes>,
    /// holds the KV rows [0, pos) ([`Engine::snapshot`]); false: recurrent state only ([`Engine::snapshot_state`])
    kv: bool,
}

impl Snapshot {
    /// Recurrent state only ([`Engine::snapshot_state`]): no KV rows.
    pub fn is_light(&self) -> bool {
        !self.kv
    }

    /// Host bytes held.
    pub fn bytes(&self) -> u64 {
        self.bufs.iter().map(|b| b.len() as u64).sum::<u64>() + (self.ctx.len() * 8) as u64
    }
}

fn zero(b: &Buffer) {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_mut_slice::<u8>() };
    s.fill(0);
}
fn bytes(b: &Buffer, n: usize) -> Vec<u8> {
    bytes_at(b, 0, n)
}
/// The raw indexer keys of the incomplete group at `pos` (rows pos / 4 * 4 .. pos of the ring at byte offset `oi`).
fn ik_tail(ik: &Buffer, oi: usize, pos: usize) -> Vec<u8> {
    let mut out = Vec::new();
    for t in pos / 4 * 4..pos {
        out.extend(bytes_at(ik, oi + (t % crate::kv::IK_RING) * 256, 256));
    }
    out
}

/// Writes [`ik_tail`] rows back into the ring.
fn put_ik_tail(ik: &Buffer, oi: usize, pos: usize, tail: &[u8]) {
    for (k, t) in (pos / 4 * 4..pos).enumerate() {
        if let Some(r) = tail.get(k * 256..(k + 1) * 256) {
            put(ik, oi + (t % crate::kv::IK_RING) * 256, r);
        }
    }
}

fn bytes_at(b: &Buffer, off: usize, n: usize) -> Vec<u8> {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_slice::<u8>() };
    s[off..off + n].to_vec()
}
fn put(b: &Buffer, off: usize, v: &[u8]) {
    // SAFETY: GPU idle between steps
    let s = unsafe { b.as_mut_slice::<u8>() };
    s[off..off + v.len()].copy_from_slice(v);
}
