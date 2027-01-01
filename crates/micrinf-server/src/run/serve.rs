//! `serve`: the resident API server (loads the model once): the `micrinf-server` binary and `micrinf serve`.
use std::io::IsTerminal;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::Args;

use crate::api::server::EFFORTS;
use crate::api::server::{router, AppState, Bound, Config, ServerInfo};
use crate::cache::{CheckpointConfig, Decoder, StateCache, TextMatch};
use crate::run::brand;
use crate::run::daemon::{self, ServerFile};
use crate::run::model;
use crate::scheduler::backend::Backend;
use crate::scheduler::fake::{FakeBackend, FakeConfig};
use crate::scheduler::Engine;

/// The default of `--checkpoint-min-tokens`, and what a family with cheap checkpoints uses instead of it.
const CHECKPOINT_MIN_TOKENS: usize = 2048;
const CHEAP_CHECKPOINT_MIN_TOKENS: usize = 64;

/// Default of `--interleave-rows`.
const INTERLEAVE_ROWS: usize = if cfg!(target_os = "macos") { 0 } else { 512 };

/// Options of `serve`.
#[derive(Args, Debug, Clone)]
pub struct ServeArgs {
    /// Model directory (laid out like the Hugging Face download: tokenizer/, d4p-rows4/, dense-remote.safetensors, ...);
    #[cfg_attr(
        target_os = "macos",
        doc = " default $MICRINF_MODEL or ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Mac"
    )]
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " default $MICRINF_MODEL or ~/.micrinf/models/Qwen4-35B-A3B-Trellis-3.8bit-Cuda"
    )]
    #[arg(long)]
    pub model: Option<PathBuf>,
    /// Compute engine: metal (in-process Rust Metal engine) or fake (canned replies, no weights)
    #[cfg_attr(not(target_os = "macos"), doc = " (Linux: metal, alias cuda, is the in-process CUDA engine)")]
    #[arg(long, default_value = "metal")]
    pub engine: String,
    /// Same as --engine fake
    #[arg(long)]
    pub fake: bool,
    /// MTP speculative decoding: draft tokens per cycle (0 = off; greedy output is identical either way)
    #[arg(long, default_value_t = micrinf_engine::engine::DEFAULT_MTP)]
    pub mtp: usize,
    /// Speculative decoding: auto (dflash2 when a draft is found: --draft or the model's dflash2/ folder, Mac; else
    /// mtp), dflash2 (a DFlash2 block draft; an error without one), mtp (the model's MTP head, --mtp drafts per
    /// cycle) or off. The output is the model's either way.
    #[arg(long, default_value = "auto", value_parser = ["auto", "dflash2", "mtp", "off"])]
    pub speculate: String,
    /// DFlash2 draft directory for --speculate dflash2 [default: the model's dflash2/ folder]: config.json + one
    /// .safetensors file with the 81 draft tensors in BF16 / F16 / F32 (incoai/Qwen4-35B-A3B-DFlash2 or a retrained
    /// checkpoint of the same architecture; quantized to INT8 at load)
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// DFlash2 drafts verified per cycle (0 = adaptive: chosen per cycle from the measured acceptance, 0..=7)
    #[arg(long, default_value_t = 0)]
    pub draft_tokens: usize,
    /// DFlash2: verify a tree of up to N draft nodes per cycle (greedy and sampled requests; 2..=16 rows incl. the
    /// root, larger values are capped; 0 = a chain of drafts)
    #[arg(long, default_value_t = 16)]
    pub draft_tree: usize,
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// 0 = pick a free port (printed on stderr and written to the state file)
    #[arg(long, default_value_t = brand::DEFAULT_PORT)]
    pub port: u16,
    /// Model id reported by /v1/models (requests may use any model string; it is echoed back)
    #[arg(long, default_value = brand::MODEL_ID)]
    pub model_id: String,
    /// Require this key in x-api-key or Authorization: Bearer (default: no auth)
    #[arg(long)]
    pub api_key: Option<String>,
    /// Effort when the request does not set one (max|xhigh|high|medium|low|off)
    #[arg(long, default_value = "off")]
    pub default_effort: String,
    /// Effort of every request, whatever it asks (max|xhigh|high|medium|low|off; over the x-micrinf-effort header and
    /// --anthropic-effort). The effort is the first line of the prompt: a change re-prefills the whole conversation
    #[arg(long, value_parser = parse_effort_arg)]
    pub force_effort: Option<String>,
    /// Effort of every /v1/messages request (max|xhigh|high|medium|low|off), or "client" for the request's own. A request's
    /// x-micrinf-effort header takes precedence
    #[arg(long, default_value = "client", value_parser = parse_client_effort)]
    pub anthropic_effort: String,
    /// Sampling temperature when the request has none [default: by mode: thinking 0.6, effort off 0.7]
    #[arg(long)]
    pub temperature: Option<f32>,
    /// [default: by mode: thinking 0.95, effort off 0.8]
    #[arg(long)]
    pub top_p: Option<f32>,
    /// [default: 20]
    #[arg(long)]
    pub top_k: Option<u32>,
    /// Presence penalty, 0..2, when the request has none [default: 0 in both modes]
    #[arg(long, value_parser = parse_presence)]
    pub presence_penalty: Option<f32>,
    /// Script-switch penalty, 0..10 (0 = off): subtracted from the logit of tokens that start an English (Latin)
    /// word right after Korean text, outside code and not after "(" (chat requests; not /v1/completions)
    #[arg(long, default_value_t = crate::text::sampling::SCRIPT_PENALTY, value_parser = parse_script)]
    pub script_penalty: f32,
    /// Foreign-script penalty, 0..10 (0 = off; global mode only): subtracted from the logit of tokens that switch
    /// into a script (Chinese/Japanese, Cyrillic, Arabic, ...) that the request's messages do not contain, outside code
    /// and not after "(" (chat requests without images; not /v1/completions)
    #[arg(long, default_value_t = crate::text::sampling::FOREIGN_PENALTY, value_parser = parse_script)]
    pub foreign_penalty: f32,
    #[command(flatten)]
    pub repeat: RepeatArgs,
    /// Do not add the built-in hint to the system prompt of chat requests (no Hanja/kana in the output vocabulary;
    /// natural Korean words in Korean answers; in the global mode only the latter)
    #[arg(long)]
    pub no_system_hint: bool,
    /// Ignore temperature/top_p/top_k/presence_penalty from requests (Claude Code sends temperature 1)
    #[arg(long)]
    pub force_sampling: bool,
    /// KV capacity in tokens (preallocated; prompt + output must fit)
    #[cfg_attr(target_os = "macos", doc = " (0 = 65536, or the largest size that fits when memory is short)")]
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " (Linux: 0 = by the GPU's memory, smaller on small GPUs, 262144 when there is room)"
    )]
    #[arg(long, default_value_t = crate::run::model::MAX_CONTEXT_ARG)]
    pub max_context: usize,
    /// KV cache format: int8 (default) or f16 (BF16 on Muse, FP16 on Qwen4)
    #[arg(long, default_value = "int8")]
    pub kv_cache: micrinf_engine::kv::KvCache,
    /// Language mode of a model with two output heads: korean (vocabulary tuned for Korean, English and code,
    /// slightly faster) or global (all languages, ~3-5 % slower; models with both heads only). Only that head is
    /// loaded. Also --lm-head a|full
    #[arg(long = "mode", alias = "lm-head", default_value = "korean")]
    pub mode: micrinf_models::LangMode,
    /// Deprecated: an alias of --max-concurrency ("auto" = 32), which now serves many requests together (merged
    /// decode passes, with the prefix cache, priorities and MTP for a request alone)
    #[cfg(not(target_os = "macos"))]
    #[arg(long, value_parser = parse_max_batch)]
    pub max_batch: Option<usize>,
    /// Deprecated, ignored: each request has --max-context tokens of its own
    #[cfg(not(target_os = "macos"))]
    #[arg(long, hide = true)]
    pub batch_context: Option<usize>,
    /// max_tokens when a request has none
    #[arg(long, default_value_t = 32768)]
    pub default_max_tokens: u32,
    /// Requests served at once, 1..4: each holds a sequence of the engine (its own conversation state) and their work
    /// is interleaved (prefill chunks, decode steps) by priority (x-micrinf-priority: interactive | main | side);
    /// the KV capacity (--max-context) is shared by them. More requests wait in the queue
    #[cfg_attr(
        not(target_os = "macos"),
        doc = " (Linux: 1..32, each with --max-context tokens of its own; 0 = by the strategy: 4 with Resident, 2 with \
               Offload)"
    )]
    #[cfg_attr(
        target_os = "macos",
        arg(long, default_value_t = DEFAULT_CONCURRENCY, value_parser = clap::value_parser!(u16).range(1..=4))
    )]
    #[cfg_attr(
        not(target_os = "macos"),
        arg(long, default_value_t = 0, value_parser = clap::value_parser!(u16).range(0..=32))
    )]
    pub max_concurrency: u16,
    /// Prefill chunk rows while other requests run (smaller: they stall less; larger: faster prefill). 0: the same
    /// chunks as for a request alone. On the Mac other chunks round differently, and the answer to a prompt could then
    /// depend on what else runs.
    #[arg(long, default_value_t = INTERLEAVE_ROWS)]
    pub interleave_rows: usize,
    /// Number of saved conversation states (LRU; each conversation's prefix stays warm)
    #[arg(long, default_value_t = 4)]
    pub slots: usize,
    /// Only save the live state into a slot when it holds at least this many tokens
    #[arg(long, default_value_t = 1024)]
    pub slot_min_tokens: usize,
    /// Host memory for prefix checkpoints (recurrent state at message boundaries, ~64 MB each; LRU). 0 = off
    #[arg(long, default_value_t = 512)]
    pub checkpoint_mb: u64,
    /// Also checkpoint every this many prompt tokens (0 = only at message boundaries)
    #[arg(long, default_value_t = 16384)]
    pub checkpoint_every: usize,
    /// No checkpoints before this position (a checkpoint saves this many tokens of prefill)
    #[arg(long, default_value_t = CHECKPOINT_MIN_TOKENS)]
    pub checkpoint_min_tokens: usize,
    /// usage.input_tokens: "uncached" (Anthropic semantics: prompt - cache_read) or "full" (whole prompt)
    #[arg(long, default_value = "uncached", value_parser = ["uncached", "full"])]
    pub usage_input: String,
    /// Seconds between SSE pings / keep-alives while no other event is sent
    #[arg(long, default_value_t = 5.0)]
    pub ping_secs: f64,
    /// Start even if the hardware / OS / model checks fail
    #[arg(long)]
    pub skip_checks: bool,
    /// Do not lock the engine's memory with mlock (GPU buffers, n-gram tiers, prefix-cache snapshots). Unlocked, macOS
    /// may compress / swap it while the server idles, and the next request pages it back in (seconds to minutes under
    /// memory pressure). Same as MICRINF_MLOCK=off; MICRINF_MLOCK=cpu locks only the CPU-side data
    #[arg(long)]
    pub no_mlock: bool,
    /// Release memory locks after this many idle minutes on Metal. Zero keeps locks until shutdown.
    #[cfg(target_os = "macos")]
    #[arg(long, default_value_t = 10)]
    pub idle_unlock_minutes: u32,
    /// Share of the routed experts to keep locked in memory, in percent (0 to 100). macOS may move the rest out of
    /// memory between requests when other apps need it. Default: 100, on Macs with less than 32 GB 0
    #[cfg(target_os = "macos")]
    #[arg(long, value_name = "PERCENT", value_parser = clap::value_parser!(u8).range(0..=100))]
    pub lock_experts: Option<u8>,
    /// Do not write the state file (clients then only find this server with --server)
    #[arg(long)]
    pub no_state_file: bool,
    /// State directory (server.json, server.log); default $MICRINF_STATE_DIR or ~/.micrinf
    #[arg(long)]
    pub state_dir: Option<PathBuf>,
    /// Contexts beyond what fits in memory (opt-in, experimental): "ssd" keeps the attention KV of a conversation that
    /// does not fit the RAM pool in a file on the SSD (next to the state dir, or $TMPDIR with --no-state-file) and
    /// decodes with the pages it needs in RAM (approximate: each step attends to the best resident tokens). Off unless
    /// --max-context exceeds what fits in memory; requests run side by side as usual, except that a conversation beyond
    /// memory runs alone (the others wait for it, it waits for them); --max-context up to 1048576. Needs free disk
    /// space: ~11 GB per 1M tokens, plus 3 GB kept free
    #[arg(long, default_value = "off", value_parser = ["off", "ssd"])]
    pub kv_tier: String,
    /// Collect usage statistics (n-gram RAM / SSD lookups and row demand, expert routing; no text, but the n-gram row
    /// file can reveal which phrases occurred: keep it private) into <state dir>/stats/ (also MICRINF_STATS=1);
    /// `micrinf stats` shows them
    #[arg(long)]
    pub stats: bool,
}

impl ServeArgs {
    fn engine_kind(&self) -> Result<&'static str> {
        if self.fake {
            return Ok("fake");
        }
        match self.engine.as_str() {
            "metal" | "local" => Ok("metal"),
            "cuda" if cfg!(not(target_os = "macos")) => Ok("metal"),
            "fake" => Ok("fake"),
            e => bail!("--engine must be metal or fake, got {e:?}"),
        }
    }
}

fn init_tracing() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal())
        .try_init();
}

/// The built-in system hint: [`crate::text::qwen4::SYSTEM_HINTS`] for the head `a` (korean mode), whose vocabulary has
/// no Hanja/Kanji or kana; the global head outputs them, so its hint keeps only the sentence on English words in
/// Korean answers ([`crate::text::qwen4::GLOBAL_HINTS`]).
fn system_hints(dialect: &crate::text::dialect::Dialect, a: &ServeArgs) -> &'static [&'static str] {
    dialect.system_hints(a.mode == micrinf_models::LangMode::Global)
}

/// `--max-concurrency` default.
pub const DEFAULT_CONCURRENCY: u16 = 4;

/// The `serve` options of this process, kept in the state file so that a client can restart the server with the same
/// options (`daemon::restart_args`): [`serve_options`] of its arguments.
fn serve_argv() -> Vec<String> {
    serve_options(std::env::args().skip(1))
}

/// The `serve` options in the arguments of `micrinf serve <options>` (the subcommand comes first: `micrinf` takes no
/// options of its own with a subcommand) or `micrinf-server <options>` (all of them; an option value "serve" is kept).
fn serve_options(args: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut v: Vec<String> = args.into_iter().collect();
    if v.first().is_some_and(|a| a == "serve") {
        v.remove(0);
    }
    v
}

/// The requests at once a per-request context's KV pool is sized for (`memory::pool_for`): --max-concurrency on
/// macOS and with the fake backend; 1 with the CUDA engine (each of its sequences has --max-context tokens of its own).
fn concurrency(a: &ServeArgs, kind: &str) -> usize {
    if cfg!(target_os = "macos") || kind == "fake" {
        requested_concurrency(a)
    } else {
        1
    }
}

/// --max-concurrency with Linux's 0 (by the strategy: the CUDA engine decides) as the default for the fake backend.
fn requested_concurrency(a: &ServeArgs) -> usize {
    if a.max_concurrency == 0 {
        DEFAULT_CONCURRENCY as usize
    } else {
        a.max_concurrency as usize
    }
}

/// Bytes of the SSD tier's file at `tokens` (Metal engine; 0 elsewhere).
fn tier_file_bytes(tokens: usize, kv: micrinf_engine::kv::KvCache) -> u64 {
    #[cfg(target_os = "macos")]
    return micrinf_engine::engine::longseq::file_bytes(tokens, kv.row_bytes()) as u64;
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (tokens, kv);
        0
    }
}

/// macOS: the SSD tier's RAM pool (`--kv-tier ssd`, None: off or everything fits) and the KV pool the requests share
/// (at least 128K with several at once, memory::pool_tokens; each request stays within --max-context).
#[cfg(target_os = "macos")]
fn metal_pool(
    a: ServeArgs,
    kind: &str,
    paths: &model::ModelPaths,
    max_context: usize,
) -> Result<(ServeArgs, Option<usize>, usize)> {
    let tier = a.kv_tier == "ssd" && kind == "metal" && paths.family().profile().ssd_tier;
    // (--max-concurrency stays: the scheduler runs a request beyond memory alone, crate::scheduler)
    // with the SSD tier: the RAM pool that leaves room for the tier's buffers at --max-context
    let long_pool = if tier {
        let files = crate::run::memory::Files::read(&paths.model_dir);
        let lim = model::memory_limits();
        let budget =
            if lim.working_set > 0 { lim.working_set.saturating_sub(crate::run::memory::GPU_MARGIN) } else { u64::MAX };
        // MICRINF_KV_TIER_POOL=<tokens>: a smaller RAM pool (tests and measurements)
        let forced = std::env::var("MICRINF_KV_TIER_POOL").ok().and_then(|v| v.parse::<usize>().ok());
        let planned = crate::run::memory::long_pool(&files, max_context, a.kv_cache, a.mtp > 0, budget);
        match forced.filter(|&f| f < max_context).map(|f| Some(f.div_ceil(8192) * 8192)).unwrap_or(planned) {
            Some(p) if p >= max_context => None, // fits in memory: no tier
            Some(p) => Some(p),
            None => bail!(
                "--kv-tier ssd: no room for a KV pool next to the tier's buffers at --max-context {}",
                max_context
            ),
        }
    } else {
        None
    };
    let pool = if let Some(p) = long_pool {
        p
    } else if kind == "metal" {
        let files = crate::run::memory::Files::read(&paths.model_dir);
        let lim = model::memory_limits();
        crate::run::memory::pool_for(&files, max_context, a.max_concurrency as usize, a.kv_cache, a.mtp > 0, &lim)
    } else {
        max_context
    };
    Ok((a, long_pool, pool))
}

type MakeBackend = Box<dyn FnOnce() -> Result<Box<dyn Backend>> + Send>;

/// The speculative decoding the server runs (`dflash2`, `mtp` or `off`) from `--speculate`, `--draft` and the model
/// directory; sets `a.draft` (the draft found) and `a.mtp` (0 when not MTP). `auto`: DFlash2 with `--draft` or the
/// draft inside the model (`<model>/dflash2/`, Metal engine), else MTP with a notice.
/// Whether requests may carry images: the model folder has a vision part (`vision/`) and the engine takes images
/// (the fake does; the native engine: `crate::scheduler::backend::NATIVE_IMAGES`). Otherwise images stay "[image
/// omitted]".
fn images_on(kind: &str, model_dir: &Path) -> bool {
    let engine = if kind == "fake" { true } else { crate::scheduler::backend::NATIVE_IMAGES };
    engine && micrinf_engine_common::vision::vision_in(model_dir).is_some()
}

fn context_warning(context: usize, default: usize) -> Option<String> {
    let tested = 131072.max(default);
    (context > tested)
        .then(|| format!("note: contexts above {tested} tokens are experimental (not validated on the real model)"))
}

fn speculation(a: &mut ServeArgs, model_dir: &Path, metal: bool) -> Result<&'static str> {
    let found = || a.draft.clone().or_else(|| micrinf_models::draft_in(model_dir));
    // `metal`: the real engine (Linux: the CUDA engine, `--engine metal` or `cuda`); on Linux it runs the draft of a model
    // whose profile says so
    let auto_draft = metal && (cfg!(target_os = "macos") || cuda_draft(model_dir));
    let dflash = match a.speculate.as_str() {
        "dflash2" => match found() {
            Some(d) => Some(d),
            None => bail!(
                "--speculate dflash2 needs a draft model: {} has no {}/ folder; pass --draft <draft directory>",
                model_dir.display(),
                micrinf_models::DRAFT_DIR
            ),
        },
        "auto" if auto_draft => {
            let d = found();
            if d.is_none() && a.mtp > 0 {
                eprintln!(
                    "no DFlash2 draft in {} ({}/): speculative decoding with the MTP head",
                    model_dir.display(),
                    micrinf_models::DRAFT_DIR
                );
            }
            d
        }
        _ => None,
    };
    if a.speculate == "off" {
        a.mtp = 0;
    }
    Ok(match dflash {
        Some(d) => {
            tracing::info!("DFlash2 draft: {}", d.display());
            a.draft = Some(d);
            // the draft replaces the MTP head (which is then not loaded)
            a.mtp = 0;
            "dflash2"
        }
        None => {
            a.draft = None;
            if a.mtp > 0 {
                "mtp"
            } else {
                "off"
            }
        }
    })
}

/// Linux: whether the CUDA engine runs a DFlash2 draft for the model in `dir` (its profile says; the others speculate
/// with their MTP head there).
fn cuda_draft(dir: &Path) -> bool {
    cfg!(not(target_os = "macos")) && micrinf_models::family_of(dir).profile().cuda_draft
}

pub fn run(#[allow(unused_mut)] mut a: ServeArgs) -> Result<()> {
    init_tracing();
    #[cfg(not(target_os = "macos"))]
    {
        // --max-batch: the former batch worker, now the scheduler's merged passes (--max-concurrency)
        if let Some(n) = a.max_batch {
            eprintln!("note: --max-batch is deprecated: it means --max-concurrency {n} now");
            if a.max_concurrency == 0 {
                a.max_concurrency = n as u16;
            }
        }
        if a.batch_context.is_some() {
            eprintln!("note: --batch-context is deprecated and ignored (each request has --max-context tokens)");
        }
    }
    if !EFFORTS.contains(&a.default_effort.as_str()) {
        bail!("--default-effort must be one of {}", EFFORTS.join(", "));
    }
    let kind = a.engine_kind()?;
    #[cfg(target_os = "macos")]
    {
        micrinf_engine::mlock::set_idle_minutes(a.idle_unlock_minutes);
        micrinf_engine::mlock::set_expert_share(a.lock_experts);
    }
    if a.no_mlock {
        micrinf_engine::mlock::configure(micrinf_engine::mlock::Mode::Off);
    }
    let state_dir = daemon::state_dir(a.state_dir.as_deref());
    let stats_dir = crate::run::stats::dir(&state_dir);
    if a.stats || crate::run::stats::enabled_by_env() {
        // before the engine is created (its router index buffers get one slot per layer)
        micrinf_engine::stats::enable();
        crate::run::stats::spawn_saver(stats_dir.clone());
        tracing::info!("usage statistics on: {}", stats_dir.display());
    }
    if a.mtp > 3 {
        bail!("--mtp must be 0 (off) to 3");
    }
    let paths = model::resolve(a.model.as_deref())?;
    if a.speculate == "dflash2" && cfg!(not(target_os = "macos")) && !cuda_draft(&paths.model_dir) {
        bail!("--speculate dflash2 is only implemented in the Metal engine, and in the CUDA engine for a model that has it");
    }
    let profile = paths.family().profile();
    // (what the family has not: no MTP head; its most requests at once)
    if !profile.mtp {
        a.mtp = 0;
    }
    if let (true, Some(id)) = (a.model_id == brand::MODEL_ID, profile.model_id) {
        a.model_id = id.into();
    }
    a.max_concurrency = a.max_concurrency.min(profile.max_sequences);
    let speculate = speculation(&mut a, &paths.model_dir, kind == "metal")?;
    #[cfg(target_os = "macos")]
    let dflash = speculate == "dflash2";
    // (the CUDA engine's context default and memory check count the draft only when it loads)
    #[cfg(not(target_os = "macos"))]
    micrinf_engine::policy::set_draft(a.draft.clone().filter(|_| speculate == "dflash2"));
    if kind == "metal" && !a.skip_checks {
        model::check_all(&paths.model_dir)?;
    }
    if kind == "metal" && profile.lang_modes {
        model::check_mode(a.mode, &paths.model_dir)?;
        // the memory estimates count the lm head of this mode and the draft
        #[cfg(target_os = "macos")]
        crate::run::memory::configure(a.mode, a.draft.as_deref().filter(|_| dflash));
    }
    // (nothing chosen: the family's default, shrunk to what fits the memory when a real engine runs)
    let max_context = if a.max_context == 0 && kind != "metal" {
        profile.default_context
    } else {
        model::resolve_context(a.max_context, Some(paths.model_dir.as_path()), a.kv_cache, a.mtp)
    };
    if max_context == 0 || max_context > profile.max_context {
        bail!("--max-context must be between 1 and {} with this model, got {max_context}", profile.max_context);
    }
    // macOS (Metal engine): the SSD tier and the KV pool shared by --max-concurrency requests; Linux (CUDA engine):
    // each of the --max-concurrency requests has --max-context tokens
    #[cfg(target_os = "macos")]
    let (a, long_pool, pool) = metal_pool(a, kind, &paths, max_context)?;
    #[cfg(not(target_os = "macos"))]
    if a.kv_tier != "off" && kind != "fake" {
        bail!("--kv-tier ssd needs the Metal engine (macOS)");
    }
    #[cfg(not(target_os = "macos"))]
    let (long_pool, pool): (Option<usize>, usize) = (None, max_context);
    let estimate = if kind == "metal" {
        let e = model::check_memory(&paths.model_dir, pool, a.kv_cache, a.mtp > 0, a.skip_checks, true)?;
        if let Some(note) = context_warning(max_context, profile.default_context) {
            eprintln!("{note}");
        }
        if let Some(p) = long_pool {
            let files = crate::run::memory::Files::read(&paths.model_dir);
            let peak = crate::run::memory::long_peak(&files, p, max_context, a.kv_cache, a.mtp > 0) as f64 / 1e9;
            eprintln!(
                "SSD KV tier on: contexts up to {max_context} tokens; RAM pool {p} tokens ({:.0} % of the largest \
                 context), GPU peak {peak:.1} GB; up to {:.1} GB on the disk; a conversation beyond the pool runs \
                 alone",
                100.0 * p as f64 / max_context as f64,
                tier_file_bytes(max_context, a.kv_cache) as f64 / 1e9
            );
        }
        Some(e.total())
    } else {
        None
    };
    if !a.no_state_file {
        already_running(&state_dir)?;
    }
    #[cfg(target_os = "macos")]
    if let Some(need) = estimate {
        take_one_model(&a, need, &state_dir)?;
    }
    let (tok, tpl) = paths.load_text()?;
    let dialect = tpl.dialect().clone();
    let label = crate::run::brand::engine_label(kind);
    tracing::info!(
        "model {} (engine {label}, context {max_context} per request, KV pool {pool} tokens, {} at once)",
        paths.model_dir.display(),
        concurrency(&a, kind)
    );

    let make: MakeBackend = match kind {
        "fake" => {
            let t = tok.clone();
            let fake_dialect = dialect.clone();
            let n = requested_concurrency(&a);
            Box::new(move || {
                let mut c = FakeConfig::from_env();
                c.seqs = c.seqs.max(n);
                c.dialect = fake_dialect;
                Ok(Box::new(FakeBackend::new(t, c)) as Box<dyn Backend>)
            })
        }
        _ => {
            let mut opts = model::engine_opts(&paths, pool, a.mtp, &state_dir);
            opts.kv_cache = a.kv_cache;
            #[cfg(target_os = "macos")]
            {
                opts.lm_head = model::lm_head(a.mode);
            }
            #[cfg(not(target_os = "macos"))]
            {
                opts.lm_head_full = a.mode == micrinf_models::LangMode::Global;
            }
            opts.token_bytes = Some(tok.token_bytes());
            #[cfg(not(target_os = "macos"))]
            let spawn = {
                opts.capacity_auto = a.max_context == 0;
                if speculate == "dflash2" {
                    opts.dflash = a.draft.clone();
                }
                // the stepwise engine with --max-concurrency sequences (0: by the strategy)
                opts.seqs = a.max_concurrency as usize;
                move || crate::scheduler::backend::NativeEngine::spawn(opts)
            };
            #[cfg(target_os = "macos")]
            let spawn = {
                opts.seqs = a.max_concurrency as usize;
                if dflash {
                    let dir = a.draft.clone().unwrap_or_default();
                    opts.dflash =
                        Some(micrinf_engine::engine::DraftOpts { dir, drafts: a.draft_tokens, tree: a.draft_tree });
                }
                if long_pool.is_some() {
                    let dir = if a.no_state_file { std::env::temp_dir() } else { state_dir.join("longctx") };
                    opts.long = Some(micrinf_engine::engine::LongCfg { dir, max_tokens: max_context });
                }
                move || crate::scheduler::backend::NativeEngine::spawn(opts)
            };
            let eos = dialect.eos();
            let pad = dialect.image_tokens().map(|t| t.pad);
            Box::new(move || {
                let mut engine = spawn()?;
                engine.set_end_tokens(eos);
                if let Some(pad) = pad {
                    engine.set_image_pad(pad);
                }
                Ok(Box::new(engine) as Box<dyn Backend>)
            })
        }
    };
    let (sd, write_state) = (state_dir.clone(), !a.no_state_file);
    // (a family whose checkpoints are cheap, the rings of its sliding layers and a length, takes one after the system
    // prompt too: a new chat then does not read the template's system block again)
    let checkpoint_min = match profile.token_bytes {
        Some(_) if a.checkpoint_min_tokens == CHECKPOINT_MIN_TOKENS => CHEAP_CHECKPOINT_MIN_TOKENS,
        _ => a.checkpoint_min_tokens,
    };
    let cache = StateCache::new(a.slots, a.slot_min_tokens)
        .with_checkpoints(CheckpointConfig {
            boundary: dialect.boundary(&tok),
            boundaries: 2,
            every: a.checkpoint_every,
            min_tokens: checkpoint_min,
            max_bytes: a.checkpoint_mb << 20,
        })
        .with_decoder(
            {
                let t = tok.clone();
                Decoder(Arc::new(move |ids: &[u32]| t.decode(ids)))
            },
            // MICRINF_LOG_PROMPTS=1: quote the prompt text around a cache miss in the log
            std::env::var_os("MICRINF_LOG_PROMPTS").is_some_and(|v| v == "1"),
        )
        .with_text(TextMatch::new(tok.clone()))
        .with_capacity(if long_pool.is_some() { max_context } else { pool });
    // (slots of a family whose conversations are large together take 2 GB at most; checkpoints are the cheap way)
    let cache = match profile.token_bytes {
        Some(t) => {
            let c = cache.with_slot_memory(t.for_precision(a.kv_cache == micrinf_engine::kv::KvCache::F16), 2 << 30);
            match profile.slot_ring {
                Some((per_token, max_tokens)) => c.with_slot_rings(per_token, max_tokens),
                None => c,
            }
        }
        None => cache,
    };
    let sched = crate::scheduler::SchedConfig {
        // (Linux 0: the CUDA engine's sequences decide)
        max_concurrency: if a.max_concurrency == 0 { usize::MAX } else { a.max_concurrency as usize },
        interleave_rows: a.interleave_rows,
        alone_rows: std::env::var("MICRINF_ALONE_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(0),
        slice_units: std::env::var("MICRINF_SLICE_UNITS").ok().and_then(|v| v.parse().ok()).unwrap_or(1),
        persist: if a.no_state_file {
            None
        } else {
            crate::scheduler::PersistConfig::from_env(&state_dir).map(|p| p.for_model(&paths.model_dir))
        },
    };
    let (engine, _worker) = Engine::start_sched(make, cache, sched, move |r| match r {
        Ok(()) => tracing::info!("model ready"),
        Err(e) => {
            tracing::error!("the model failed to load: {e}");
            // keep answering status requests for a while (clients show the error), then exit
            std::thread::spawn(move || {
                std::thread::sleep(Duration::from_secs(10));
                if write_state {
                    daemon::remove_server_file(&sd, std::process::id());
                }
                std::process::exit(1);
            });
        }
    });
    if a.mode != micrinf_models::LangMode::Global && a.foreign_penalty != crate::text::sampling::FOREIGN_PENALTY {
        eprintln!(
            "--foreign-penalty {} is ignored: it applies in the global mode only (--mode global)",
            a.foreign_penalty
        );
    }
    let global = a.mode == micrinf_models::LangMode::Global;
    let cfg = Config {
        model_id: a.model_id.clone(),
        display_name: brand::DISPLAY_NAME.into(),
        api_key: a.api_key.clone(),
        default_effort: a.default_effort.clone(),
        force_effort: a.force_effort.clone(),
        anthropic_effort: (a.anthropic_effort != "client").then(|| a.anthropic_effort.clone()),
        sampling: crate::text::sampling::Overrides {
            temperature: a.temperature,
            top_p: a.top_p,
            top_k: a.top_k,
            presence_penalty: a.presence_penalty,
        },
        force_sampling: a.force_sampling,
        script_penalty: dialect.script_penalty(a.script_penalty),
        foreign_penalty: if global { dialect.script_penalty(a.foreign_penalty) } else { 0.0 },
        repeat: a.repeat.get(&dialect),
        think_budgets: a.repeat.think_budget,
        system_hint: if a.no_system_hint { &[] } else { system_hints(&dialect, &a) },
        max_context,
        default_max_tokens: a.default_max_tokens,
        usage_full_input: a.usage_input == "full",
        ping_interval: Duration::from_secs_f64(a.ping_secs.max(0.05)),
        vision: images_on(kind, &paths.model_dir)
            .then(|| crate::vision::VisionConfig::of(paths.family()))
            .filter(|_| dialect.image_tokens().is_some()),
    };
    let info = ServerInfo {
        engine: kind.to_string(),
        model_dir: Some(paths.model_dir.clone()),
        slots: a.slots,
        memory_estimate: estimate,
        stats_dir: stats_dir.clone(),
        kv_cache: a.kv_cache,
        mtp: a.mtp > 0,
        skip_checks: a.skip_checks,
        state_dir: (!a.no_state_file).then(|| state_dir.clone()),
        max_concurrency: concurrency(&a, kind),
        lang_mode: Some(a.mode),
        lang_modes: micrinf_models::modes_in(&paths.model_dir),
        speculate,
    };
    let state = Arc::new(AppState::new(cfg, tok, tpl, engine, info));
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    let pid = std::process::id();
    let result: Result<()> = rt.block_on(async {
        let listener = tokio::net::TcpListener::bind((a.host.as_str(), a.port))
            .await
            .with_context(|| format!("cannot listen on {}:{} (in use? pick another --port)", a.host, a.port))?;
        let addr = listener.local_addr()?;
        eprintln!("listening on http://{addr}");
        tracing::info!("model id {} (any requested model name is accepted)", a.model_id);
        if !a.no_state_file {
            daemon::write_server_file(
                &state_dir,
                &ServerFile {
                    pid,
                    url: format!("http://{addr}"),
                    model_id: a.model_id.clone(),
                    model_dir: Some(paths.model_dir.clone()),
                    engine: crate::run::brand::engine_label(kind).to_string(),
                    max_context,
                    started_unix: daemon::now_unix(),
                    version: env!("CARGO_PKG_VERSION").to_string(),
                    api_key: a.api_key.clone(),
                    args: Some(serve_argv()),
                },
            )?;
        }
        let st2 = state.clone();
        let (sd, write_state) = (state_dir.clone(), !a.no_state_file);
        let shutdown = async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
            tokio::select! {
                _ = tokio::signal::ctrl_c() => {}
                _ = async { match term.as_mut() { Some(t) => { t.recv().await; } None => std::future::pending().await } } => {}
                _ = st2.shutdown.notified() => {}
            }
            tracing::info!("shutting down");
            // a request that is open (a stream still being written) must not keep the model busy: its job is
            // stopped, as `POST /engine/v1/shutdown` does, so the worker is free for the saving below
            st2.engine.cancel_all();
            // persistent prefix cache: the idle sequences' conversations for the next start (bounded wait)
            match tokio::time::timeout(Duration::from_secs(30), st2.engine.persist()).await {
                Ok(r) => tracing::info!("persistent prefix cache: {r}"),
                Err(_) => tracing::warn!("persistent prefix cache: not saved (busy for 30 s)"),
            }
            save_stats(stats_dir.clone()).await;
            // streams of cancelled jobs end at once; do not wait long for anything else
            tokio::spawn(async move {
                tokio::time::sleep(Duration::from_secs(3)).await;
                tracing::warn!("open connections did not close; exiting");
                if write_state {
                    daemon::remove_server_file(&sd, std::process::id());
                }
                std::process::exit(0);
            });
        };
        axum::serve(listener, router(state, Bound::new(&a.host, addr))).with_graceful_shutdown(shutdown).await?;
        Ok(())
    });
    if !a.no_state_file {
        daemon::remove_server_file(&state_dir, pid);
    }
    rt.block_on(save_stats(crate::run::stats::dir(&state_dir)));
    result?;
    // the process exit unloads the model
    std::process::exit(0)
}

/// Saves the usage statistics (when on).
async fn save_stats(dir: PathBuf) {
    if micrinf_engine::stats::on() {
        if let Ok(Err(e)) = tokio::task::spawn_blocking(move || crate::run::stats::flush(&dir)).await {
            tracing::warn!("usage statistics: {e:#}");
        }
    }
}

/// `--force-effort`: max|xhigh|high|medium|low|off (API alias none accepted)
pub fn parse_effort_arg(s: &str) -> std::result::Result<String, String> {
    crate::api::server::parse_effort(s)
        .map(str::to_string)
        .ok_or_else(|| format!("expected max, xhigh, high, low or off, got {s:?}"))
}

/// `--anthropic-effort`: an effort or `client`
pub fn parse_client_effort(s: &str) -> std::result::Result<String, String> {
    if s == "client" {
        return Ok(s.to_string());
    }
    parse_effort_arg(s)
}

/// `--script-penalty`: a number in 0..=10
pub fn parse_script(s: &str) -> std::result::Result<f32, String> {
    let b: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::text::sampling::check_script_penalty("penalty", b)
}

/// The repetition guard's options and the thinking budget (`serve`, `chat`).
#[derive(Args, Debug, Clone)]
pub struct RepeatArgs {
    /// DRY repetition penalty multiplier, 0..5 (0 = off): a token that would extend a repeat of more than
    /// --dry-allowed-length tokens of the response gets multiplier * base^(length - allowed) subtracted from its logit
    /// (not across newlines or table cells, not in code; chat answers). Default: 0.8 for Qwen4, 0 (off) for Muse Glimmer
    #[arg(long, value_parser = parse_dry_multiplier)]
    pub dry_multiplier: Option<f32>,
    /// DRY base, 1..4 (default 1.75)
    #[arg(long, value_parser = parse_dry_base)]
    pub dry_base: Option<f32>,
    /// DRY: repeats of up to this many tokens are free, 1..64 (default 2)
    #[arg(long, value_parser = parse_dry_allowed_length)]
    pub dry_allowed_length: Option<u32>,
    /// End a chat response that ends in the same pattern (1..16 tokens, >= 4 characters) repeated this many times
    /// in a row, 2..100 (0 = off). Default 8 for both models (for Muse Glimmer it is the only guard)
    #[arg(long, value_parser = parse_loop_stop)]
    pub loop_stop: Option<u32>,
    /// Reasoning tokens per effort before the reasoning is ended with the model's early-stop text ("Considering the limited
    /// time, I have to give the solution based on the thinking directly now.") and the model answers; 0 = unlimited,
    /// e.g. low=4096 or 0 (every effort). A request's thinking.budget_tokens (Anthropic) or thinking_budget (OpenAI)
    /// takes precedence unless the server pins the effort; the budget leaves 256 tokens of max_tokens for the answer
    #[arg(long, default_value_t = crate::text::sampling::THINK_BUDGETS, value_parser = parse_think_budget)]
    pub think_budget: crate::text::sampling::ThinkBudgets,
}

impl RepeatArgs {
    /// The guard of the model's dialect with the options given on top.
    pub fn get(&self, dialect: &crate::text::dialect::Dialect) -> crate::scheduler::backend::Repeat {
        let d = dialect.repeat();
        crate::scheduler::backend::Repeat {
            multiplier: self.dry_multiplier.unwrap_or(d.multiplier),
            base: self.dry_base.unwrap_or(d.base),
            allowed_len: self.dry_allowed_length.unwrap_or(d.allowed_len),
            loop_stop: self.loop_stop.unwrap_or(d.loop_stop),
        }
    }
}

/// `--think-budget`: `low=N,medium=N,high=N,xhigh=N` (any of them; the others keep their defaults) or one N for every effort
pub fn parse_think_budget(s: &str) -> std::result::Result<crate::text::sampling::ThinkBudgets, String> {
    crate::text::sampling::THINK_BUDGETS.parse_over(s)
}

/// `--dry-multiplier`: a number in 0..=5
pub fn parse_dry_multiplier(s: &str) -> std::result::Result<f32, String> {
    let m: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::text::sampling::check_repeat(crate::scheduler::backend::Repeat { multiplier: m, ..Default::default() })
        .map(|r| r.multiplier)
}

/// `--dry-base`: a number in 1..=4
pub fn parse_dry_base(s: &str) -> std::result::Result<f32, String> {
    let b: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::text::sampling::check_repeat(crate::scheduler::backend::Repeat { base: b, ..Default::default() })
        .map(|r| r.base)
}

/// `--dry-allowed-length`: an integer in 1..=64
pub fn parse_dry_allowed_length(s: &str) -> std::result::Result<u32, String> {
    let n: u32 = s.parse().map_err(|_| format!("expected an integer, got {s:?}"))?;
    crate::text::sampling::check_repeat(crate::scheduler::backend::Repeat { allowed_len: n, ..Default::default() })
        .map(|r| r.allowed_len)
}

/// `--loop-stop`: 0 (off) or an integer in 2..=100
pub fn parse_loop_stop(s: &str) -> std::result::Result<u32, String> {
    let n: u32 = s.parse().map_err(|_| format!("expected an integer, got {s:?}"))?;
    crate::text::sampling::check_repeat(crate::scheduler::backend::Repeat { loop_stop: n, ..Default::default() })
        .map(|r| r.loop_stop)
}

/// `--max-batch` (deprecated alias of --max-concurrency): 1..=32, or "auto" (32: the engine's rows per pass; fewer
/// when the memory does not hold them, 1 with the Offload strategy).
#[cfg(not(target_os = "macos"))]
pub fn parse_max_batch(s: &str) -> std::result::Result<usize, String> {
    if s == "auto" {
        return Ok(32);
    }
    match s.parse::<usize>() {
        Ok(n) if (1..=32).contains(&n) => Ok(n),
        _ => Err(format!("expected 1..32 or auto, got {s:?}")),
    }
}

/// `--presence-penalty`: a number in 0..=2
pub fn parse_presence(s: &str) -> std::result::Result<f32, String> {
    let p: f32 = s.parse().map_err(|_| format!("expected a number, got {s:?}"))?;
    crate::text::sampling::check_presence_penalty(p)
}

/// An error when the server of `state_dir` answers.
fn already_running(state_dir: &Path) -> Result<()> {
    match daemon::find_running(state_dir) {
        Some(r) => bail!(
            "a server is already running (pid {}, {}); stop it with `{} stop`, or pass --state-dir / --no-state-file",
            r.file.pid,
            r.file.url,
            brand::CLI
        ),
        None => Ok(()),
    }
}

/// The lock for one model at a time, for a server that takes about `need` bytes.
#[cfg(target_os = "macos")]
fn take_one_model(a: &ServeArgs, need: u64, state_dir: &Path) -> Result<()> {
    // (--port 0: the port is not known yet)
    let port = if a.port == 0 { String::new() } else { format!(":{}", a.port) };
    let url = Some(format!("http://{}{port}", a.host));
    let dir = (!a.no_state_file).then_some(state_dir);
    crate::run::one_model::take(need, &model::memory_limits(), url, dir, a.skip_checks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Cli {
        #[command(flatten)]
        serve: ServeArgs,
    }

    /// The guard is the dialect's unless an option says otherwise, for both models.
    #[test]
    fn a_repeat_option_wins_over_the_dialects_default() {
        let get = |args: &[&str], d: &crate::text::dialect::Dialect| {
            let mut v = vec!["x"];
            v.extend_from_slice(args);
            Cli::try_parse_from(v).unwrap().serve.repeat.get(d)
        };
        let (q, m) = (crate::text::dialect::Dialect::Qwen4, crate::text::dialect::Dialect::Muse(Default::default()));
        assert_eq!(get(&[], &q), crate::text::sampling::REPEAT);
        assert_eq!((get(&[], &m).multiplier, get(&[], &m).loop_stop), (0.0, 8));
        let r = get(&["--dry-multiplier", "0.5", "--loop-stop", "0"], &m);
        assert_eq!((r.multiplier, r.loop_stop, r.base), (0.5, 0, 1.75));
        let r = get(&["--dry-multiplier", "0", "--dry-allowed-length", "4"], &q);
        assert_eq!((r.multiplier, r.allowed_len, r.loop_stop), (0.0, 4, 8));
    }

    #[test]
    fn context_warning_names_the_threshold() {
        for (default, limit) in [(65536, 131072), (262144, 262144)] {
            assert!(context_warning(limit, default).is_none());
            assert!(context_warning(limit + 1, default).unwrap().contains(&limit.to_string()));
        }
    }

    #[test]
    fn serve_options_of_both_binaries() {
        let v = |a: &[&str]| serve_options(a.iter().map(|s| s.to_string()));
        assert_eq!(v(&["serve", "--port", "8484"]), ["--port", "8484"]);
        assert_eq!(v(&["serve"]), Vec::<String>::new());
        // micrinf-server: every argument is a serve option, also a value "serve"
        assert_eq!(v(&["--api-key", "k", "--model-id", "serve"]), ["--api-key", "k", "--model-id", "serve"]);
        assert_eq!(v(&[]), Vec::<String>::new());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn system_hint_by_mode() {
        use crate::text::dialect::Dialect;
        use crate::text::qwen4::{GLOBAL_HINTS, SYSTEM_HINTS};
        let a = |m: &[&str]| Cli::parse_from(std::iter::once("micrinf-server").chain(m.iter().copied())).serve;
        assert_eq!(system_hints(&Dialect::Qwen4, &a(&[])), &SYSTEM_HINTS);
        assert_eq!(system_hints(&Dialect::Qwen4, &a(&["--mode", "korean"])), &SYSTEM_HINTS);
        assert_eq!(system_hints(&Dialect::Qwen4, &a(&["--mode", "global"])), &GLOBAL_HINTS);
        assert_eq!(system_hints(&Dialect::Qwen4, &a(&["--lm-head", "full"])), &GLOBAL_HINTS);
    }

    /// auto: DFlash2 with the draft inside the model (or --draft), else MTP; mtp / off as asked; dflash2 needs a draft.
    #[test]
    fn speculation_by_draft() {
        let a = |m: &[&str]| Cli::parse_from(std::iter::once("micrinf-server").chain(m.iter().copied())).serve;
        let dir = std::env::temp_dir().join(format!("micrinf-spec-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = |m: &[&str]| {
            let mut x = a(m);
            speculation(&mut x, &dir, true).map(|s| (s, x.mtp, x.draft.is_some()))
        };
        assert_eq!(run(&[]).unwrap(), ("mtp", 1, false));
        assert_eq!(run(&["--speculate", "off"]).unwrap(), ("off", 0, false));
        assert_eq!(run(&["--mtp", "0"]).unwrap(), ("off", 0, false));
        assert!(run(&["--speculate", "dflash2"]).is_err());
        let d = dir.join(micrinf_models::DRAFT_DIR);
        std::fs::create_dir_all(&d).unwrap();
        std::fs::write(d.join("config.json"), b"{}").unwrap();
        std::fs::write(d.join("model.safetensors"), b"x").unwrap();
        #[cfg(target_os = "macos")]
        assert_eq!(run(&[]).unwrap(), ("dflash2", 0, true));
        assert_eq!(run(&["--speculate", "mtp"]).unwrap(), ("mtp", 1, false));
        assert_eq!(run(&["--speculate", "off"]).unwrap(), ("off", 0, false));
        assert_eq!(run(&["--speculate", "dflash2"]).unwrap(), ("dflash2", 0, true));
        assert_eq!(a(&[]).draft_tree, 16);
        // a model whose draft both engines run (Muse Glimmer): auto takes it on the real engine, not on the fake one
        std::fs::write(dir.join("config.json"), br#"{"model_type": "muse_glimmer"}"#).unwrap();
        let mut x = a(&[]);
        x.mtp = 0;
        assert_eq!(speculation(&mut x, &dir, true).unwrap(), "dflash2");
        assert_eq!(x.draft.as_deref(), Some(d.as_path()));
        let mut x = a(&[]);
        x.mtp = 0;
        assert_eq!(speculation(&mut x, &dir, false).unwrap(), "off");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
