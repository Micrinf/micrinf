//! micrinf-server's `Backend` contract on the in-process Metal engine: one handle, one engine thread, for either model
//! family. The commands, the cancel flag, the progress counter, the keep-warm, the memory-lock retry, the idle
//! release and the error handling are common ([`serve`], [`idle`]); a family only runs the commands ([`serve::Worker`]).
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::device::gpu::{Error, Result};
pub use crate::qwen4::context::seq::{PoolInfo, Region};
pub use crate::qwen4::run::repeat::Repeat;
pub use crate::qwen4::run::script::Foreign;
use crate::qwen4::run::EngineOpts;
use micrinf_engine_common::vision::ImageSource;

pub mod idle;
pub mod serve;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    Live,
    Snap,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off
    pub top_k: u32,
    /// subtracted from the logit of every token generated so far in this response (0 = off; OpenAI semantics)
    pub presence_penalty: f32,
    /// subtracted from the logit of the Latin-initial tokens after Korean text (engine/script.rs; 0 = off)
    pub script_penalty: f32,
    /// subtracted from the logit of tokens that switch into another script (engine/script.rs; default: off)
    pub foreign: Foreign,
    /// tokens the response may not contain (ops/head.rs; default: none)
    pub ban: Ban,
    /// repetition guard: DRY penalty and loop stop (engine/repeat.rs; default: off)
    pub repeat: Repeat,
    pub seed: Option<u64>,
}

/// Token ids a response may not contain: probability 0 in greedy and sampled decoding (with MTP too). EOS is never
/// banned.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Ban {
    /// banned at every step
    pub ids: Vec<u32>,
    /// allowed until it is generated, banned after (the end of the reasoning, `</think>`)
    pub once: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Eos,
    Length,
    /// stopped through [`MetalBackend::cancel_handle`]
    Cancelled,
    /// the response ended in a loop ([`Repeat::loop_stop`])
    Loop,
}

#[derive(Debug, Clone, PartialEq)]
pub struct End {
    pub reason: EndReason,
    pub n_prompt: usize,
    pub n_gen: usize,
    pub prefill_s: f64,
    pub decode_s: f64,
    /// tokens in live after the call
    pub context: usize,
    /// speculative decoding (MTP) of this call: verify cycles, drafts, accepted drafts (0 without MTP)
    pub mtp_cycles: usize,
    pub mtp_drafted: usize,
    pub mtp_accepted: usize,
    /// light checkpoints saved during the prefill (see [`MetalBackend::generate_with`]): name, host bytes
    pub checkpoints: Vec<(String, u64)>,
}

/// Where [`MetalBackend::load_checkpoint`] takes the KV rows [0, pos) of a light checkpoint from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSource {
    /// they are still in the KV buffers (the caller checked that the rows hold the checkpoint's tokens)
    Live,
    /// from saved slot `name` (its first pos tokens are the checkpoint's)
    Slot(String),
    /// from the snapshot of the last prompt
    Snap,
    /// copied from sequence `n`'s KV rows (its first pos tokens are the checkpoint's)
    Seq(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    Token(u32),
    Progress(usize, usize),
    /// a light checkpoint was saved during the prefill (name, host bytes); it is listed in `End::checkpoints` too
    Checkpoint(String, u64),
}

/// Constrained decoding (structured outputs): the token ids allowed at each step. Runs on the engine thread, once
/// per generated token (the masked lm_head: ops/head.rs). A generation with a mask runs plain decode steps
/// (no MTP: the verify rows would need one mask per draft).
pub trait TokenMask: Send {
    /// The token ids allowed next, as a bitmap (bit t % 32 of word t / 32), or None: any token.
    fn allowed(&mut self) -> Option<&[u32]>;
    /// `token` was generated.
    fn push(&mut self, token: u32);
}

pub(crate) enum Cmd {
    Gen {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        images: Vec<(Arc<ImageSource>, usize)>,
        /// [`MetalBackend::set_end_tokens`]
        end: Vec<u32>,
        events: Sender<Ev>,
    },
    LoadCheckpoint(String, KvSource, Sender<Result<()>>),
    Save(String, Sender<Result<()>>),
    SlotBytes(String, Sender<Result<Option<u64>>>),
    Load(String, Sender<Result<()>>),
    Drop(String, Sender<Result<()>>),
    Reset(Sender<Result<()>>),
    Resize(usize, Sender<Result<Resized>>),
    Select(usize, Sender<Result<()>>),
    Start {
        from: From,
        ids: Vec<u32>,
        max_new: u32,
        sampling: Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        images: Vec<(Arc<ImageSource>, usize)>,
        /// [`MetalBackend::set_end_tokens`] (a family that knows its own end tokens ignores them, as in `Gen`)
        end: Vec<u32>,
        reply: Sender<Result<()>>,
    },
    PrefillSoon {
        before: Vec<u32>,
        ids: Vec<u32>,
        rows: usize,
    },
    Run {
        seq: usize,
        quota: Quota,
        events: Sender<Ev>,
    },
    Reserve(usize, Sender<Result<bool>>),
    Release(Sender<Result<()>>),
    SwapOut(Sender<Result<bool>>),
    Persist(std::path::PathBuf, Sender<Result<Option<u64>>>),
    LoadPersisted(std::path::PathBuf, Sender<Result<Option<usize>>>),
    Pool(Sender<PoolInfo>),
    RunMerged {
        seqs: Vec<usize>,
        events: Sender<Ev>,
    },
}

/// Result of [`MetalBackend::resize`].
#[derive(Debug, Clone, PartialEq)]
pub struct Resized {
    /// the new KV capacity (rounded up to a multiple of 2048)
    pub capacity: usize,
    /// live tokens kept
    pub kept: usize,
    /// slots and checkpoints dropped because they hold more tokens than the new capacity
    pub dropped: Vec<String>,
    /// seconds the resize took
    pub seconds: f64,
}

pub(crate) enum Ev {
    E(GenEvent),
    Done(Result<End>),
    Run(Result<RunOut>),
    /// an event of sequence n (merged pass)
    Seq(usize, GenEvent),
    Merged(Result<Vec<RunOut>>),
}

/// The engine lives on a dedicated thread (Metal objects never leave it); [`MetalBackend`] only sends commands, so it
/// is `Send` as the server's `Backend` trait requires. The types mirror `micrinf_server::backend` one to one, so the
/// server-side adapter is mechanical:
///
/// ```ignore
/// struct Metal(micrinf_engine_metal::qwen4::backend::MetalBackend);
/// impl Backend for Metal {
///     fn generate(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling, on: &mut dyn FnMut(GenEvent)) -> Result<End> {
///         let from = match from { From::Live => mb::From::Live, From::Snap => mb::From::Snap };
///         let s = mb::Sampling { temperature: s.temperature, top_p: s.top_p, top_k: s.top_k,
///                                presence_penalty: s.presence_penalty, script_penalty: s.script_penalty,
///                                foreign: s.foreign,
///                                ban: s.ban.clone(), repeat: s.repeat, seed: s.seed };
///         let e = self.0.generate(from, ids, max_new, &s, None, &mut |ev| on(match ev {
///             mb::GenEvent::Token(t) => GenEvent::Token(t),
///             mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
///         }))?;
///         Ok(End { reason: match e.reason { mb::EndReason::Eos => EndReason::Eos, mb::EndReason::Loop => EndReason::Loop,
///                                           _ => EndReason::Length },
///                  n_prompt: e.n_prompt, n_gen: e.n_gen, prefill_s: e.prefill_s, decode_s: e.decode_s, context: e.context })
///     }
///     fn save(&mut self, n: &str) -> Result<()> { Ok(self.0.save(n)?) }
///     fn load(&mut self, n: &str) -> Result<()> { Ok(self.0.load(n)?) }
///     fn drop_slot(&mut self, n: &str) -> Result<()> { Ok(self.0.drop_slot(n)?) }
///     fn reset(&mut self) -> Result<()> { Ok(self.0.reset()?) }
/// }
/// ```
pub struct MetalBackend {
    tx: Option<Sender<Cmd>>,
    thread: Option<JoinHandle<()>>,
    cancel: Arc<AtomicBool>,
    progress: Arc<AtomicUsize>,
    family: Family,
    seqs: usize,
    /// rows per prefill chunk of the engine
    chunk: usize,
    /// the images of the next generation's prompt ([`MetalBackend::set_images`])
    images: Vec<(Arc<ImageSource>, usize)>,
    end_tokens: Vec<u32>,
}

/// The model families the engine runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Qwen4,
    Muse,
}

impl Family {
    /// The family of a model folder: Muse Glimmer has a `config.json` with `model_type` `muse_glimmer`, Qwen4 is every
    /// other folder.
    pub fn of(dir: &std::path::Path) -> Result<Family> {
        let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return Ok(Family::Qwen4) };
        let kind = serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| v.get("model_type")?.as_str().map(String::from));
        Ok(if kind.as_deref() == Some("muse_glimmer") { Family::Muse } else { Family::Qwen4 })
    }
}

impl MetalBackend {
    /// Loads the model of `opts.model_dir` on its own thread (the family is the folder's: [`Family::of`]); returns
    /// once it is ready (or failed to load).
    /// Qwen4: with `opts.mtp > 0` the MTP head (mtp/mtp-int8.safetensors) is loaded too and every generation runs
    /// speculative decoding with `opts.mtp` drafts per cycle.
    /// Muse Glimmer: `opts.dflash` (the drafter's folder, drafts per cycle, tree rows) switches the DFlash2 draft on;
    /// `opts.capacity` (the pool the sequences share), `opts.seqs` (1 to 4), `opts.kv_cache` (f16 selects BF16) and
    /// `opts.token_bytes` apply here too; the other options are Qwen4's and are ignored.
    pub fn spawn(opts: EngineOpts) -> Result<MetalBackend> {
        let family = Family::of(&opts.model_dir)?;
        let nseq = match family {
            Family::Qwen4 => opts.seqs.max(1),
            Family::Muse => opts.seqs.clamp(1, crate::muse::seqs::MAX_SEQS),
        };
        let chunk = opts.prefill_rows;
        let (tx, rx) = channel::<Cmd>();
        let (ready_tx, ready_rx) = channel::<Result<()>>();
        let cancel = Arc::new(AtomicBool::new(false));
        let progress = Arc::new(AtomicUsize::new(0));
        let (cflag, pflag) = (cancel.clone(), progress.clone());
        let thread = std::thread::Builder::new()
            .name("micrinf-engine".into())
            .spawn(move || match family {
                Family::Qwen4 => serve::run(crate::qwen4::backend::open(&opts), rx, cflag, ready_tx),
                Family::Muse => serve::run(crate::muse::worker::open(&opts, pflag), rx, cflag, ready_tx),
            })
            .map_err(|e| Error(format!("engine thread: {e}")))?;
        ready_rx.recv().map_err(|_| Error("engine thread exited".into()))??;
        Ok(MetalBackend {
            tx: Some(tx),
            thread: Some(thread),
            cancel,
            progress,
            family,
            seqs: nseq,
            chunk,
            images: Vec::new(),
            end_tokens: Vec::new(),
        })
    }

    /// The model family this backend runs.
    pub fn family(&self) -> Family {
        self.family
    }

    /// The setting of the engine's sums: a conversation computed with another one is not continued.
    pub fn arithmetic(&self) -> &'static str {
        match self.family {
            Family::Qwen4 => crate::device::choose::sums::sums().name(),
            Family::Muse => crate::muse::arithmetic(),
        }
    }

    /// Whether [`MetalBackend::start`] / [`MetalBackend::run`] (generations in work units, several sequences) are
    /// used: Qwen4 always, Muse with several sequences (with one, [`MetalBackend::generate`] runs each request whole).
    pub fn stepwise(&self) -> bool {
        self.family == Family::Qwen4 || self.seqs > 1
    }

    /// Tokens of the running pass that are through (the prompt of a prefill, about: it moves inside a pass), for a
    /// progress display. Muse only; Qwen4 reports progress through [`GenEvent::Progress`] per chunk.
    pub fn progress_handle(&self) -> Arc<AtomicUsize> {
        self.progress.clone()
    }

    /// The token ids that end the next generations (the server's side knows them: for Muse `<|end_of_text|>` and
    /// `<|eot|>`; `<|eom|>` ends a message, not the turn). Empty: the model's own. Qwen4 ignores it (its own).
    pub fn set_end_tokens(&mut self, ids: Vec<u32>) {
        self.end_tokens = ids;
    }

    /// The images of the next generation's prompt (`generate_with` / `start`), in order, each with the ordinal of the
    /// pad its run starts with (0, or more when the prompt continues a cached prefix cut inside the image): the
    /// prompt's `ids` hold one run of the image pad token for each, of `grid.pads()` tokens less that ordinal. The
    /// engine runs its vision tower on them and puts the rows at the pads' positions; the tower is loaded for that
    /// and freed after it.
    pub fn set_images(&mut self, images: Vec<(Arc<ImageSource>, usize)>) {
        self.images = images;
    }

    /// Cancel flag of the running (or next) generation: setting it makes [`MetalBackend::generate`] stop before its
    /// next decode step / verify cycle / prefill chunk and return `EndReason::Cancelled` (the flag is cleared then).
    /// Everything processed so far stays consumed (live = prompt prefix + generated tokens but the last, as after a
    /// normal end). A flag left set while no generation runs is cleared when the next one starts.
    pub fn cancel_handle(&self) -> std::sync::Arc<std::sync::atomic::AtomicBool> {
        self.cancel.clone()
    }

    fn send(&self, c: Cmd) -> Result<()> {
        self.tx.as_ref().unwrap().send(c).map_err(|_| Error("engine thread exited".into()))
    }

    fn simple(&self, f: impl FnOnce(Sender<Result<()>>) -> Cmd) -> Result<()> {
        let (tx, rx) = channel();
        self.send(f(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }

    /// Appends `ids` to live (after restoring snap if `from == Snap`), prefills, generates up to `max_new` tokens
    /// (only tokens `mask` allows, when given).
    pub fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        self.generate_with(from, ids, max_new, sampling, mask, Vec::new(), on_event)
    }

    /// As [`MetalBackend::generate`], also saving a light checkpoint (recurrent state only, see
    /// [`crate::qwen4::run::Engine::snapshot_state`]) named `name` once the prefill has consumed `ids[..at]`, for each
    /// `(at, name)` of `checkpoints` with 0 < at < ids.len() (the prefill ends a chunk there). `End::checkpoints`
    /// lists the ones saved (a cancelled prefill saves only those it reached).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        if ids.is_empty() {
            return Err(Error("gen needs at least one id".into()));
        }
        let (tx, rx) = channel();
        let images = std::mem::take(&mut self.images);
        self.send(Cmd::Gen {
            from,
            ids: ids.to_vec(),
            max_new,
            sampling: sampling.clone(),
            mask,
            checkpoints,
            images,
            end: self.end_tokens.clone(),
            events: tx,
        })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::E(e) => on_event(e),
                Ev::Done(r) => return r,
                _ => return Err(Error("unexpected run result".into())),
            }
        }
    }
    pub fn save(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Save(n, tx))
    }
    /// Host bytes slot `name` holds (None: this family does not report them). A Muse slot copies the rows in use, so
    /// its size follows the conversation's length (6.8 KB a token and the sliding rings); the server's limit counts it.
    pub fn slot_bytes(&self, name: &str) -> Result<Option<u64>> {
        let (tx, rx) = channel();
        self.send(Cmd::SlotBytes(name.to_string(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    pub fn load(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Load(n, tx))
    }
    /// Frees slot or checkpoint `name`.
    pub fn drop_slot(&mut self, name: &str) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::Drop(n, tx))
    }
    /// Replaces live with light checkpoint `name` (its recurrent state) over the KV rows of `kv`.
    pub fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        let n = name.to_string();
        self.simple(|tx| Cmd::LoadCheckpoint(n, kv, tx))
    }
    pub fn reset(&mut self) -> Result<()> {
        self.simple(Cmd::Reset)
    }
    /// Sequences of the engine (`EngineOpts::seqs`).
    pub fn seqs(&self) -> usize {
        self.seqs
    }
    /// Makes `seq` the selected sequence: save / load / drop / load_checkpoint / reset / start / reserve / release act
    /// on it.
    pub fn select(&mut self, seq: usize) -> Result<()> {
        self.simple(|tx| Cmd::Select(seq, tx))
    }
    /// Starts a generation on the selected sequence (as [`MetalBackend::generate_with`]); [`MetalBackend::run`] does
    /// the work.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: Vec<(usize, String)>,
    ) -> Result<()> {
        let (ids, sampling) = (ids.to_vec(), sampling.clone());
        let (images, end) = (std::mem::take(&mut self.images), self.end_tokens.clone());
        self.simple(|reply| Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, images, end, reply })
    }
    /// Hint, before the calls that prepare a sequence for a generation (saving the old conversation, restoring a
    /// prefix, [`MetalBackend::start`]): it will prefill `ids`, after the tokens `before`, in chunks of `rows` rows
    /// (0: the engine's). The first chunk's rows are read from the SSD from now. Never changes an output.
    pub fn prefill_soon(&mut self, before: &[u32], ids: &[u32], rows: usize) {
        // (the n-gram context is the last few tokens; a chunk has at most the engine's rows)
        let before = before[before.len().saturating_sub(16)..].to_vec();
        let ids = ids[..ids.len().min(self.chunk)].to_vec();
        let _ = self.send(Cmd::PrefillSoon { before, ids, rows });
    }
    /// Runs work units of sequence `seq`'s generation (started with [`MetalBackend::start`]) within `quota`,
    /// reporting tokens and progress through `on_event`.
    pub fn run(&mut self, seq: usize, quota: Quota, on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        let (tx, rx) = channel();
        self.send(Cmd::Run { seq, quota, events: tx })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::E(e) => on_event(e),
                Ev::Run(r) => return r,
                _ => return Err(Error("unexpected generation end".into())),
            }
        }
    }
    /// One merged decode pass (track C2: Qwen4 run/merged.rs, Muse muse/merged.rs) over the generations of `seqs`
    /// (2..=4 sequences, each in its decode phase, not constrained): every sequence emits one token (greedy or sampled
    /// from its row's logits, as its own decode step would), or with the drafts several (the tokens its own verify of
    /// the same drafts would give). Per sequence: `Yield` (continues), `Blocked` (no KV room: it was left out of the
    /// pass) or `Done`.
    pub fn run_merged(&mut self, seqs: &[usize], on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        let (tx, rx) = channel();
        self.send(Cmd::RunMerged { seqs: seqs.to_vec(), events: tx })?;
        loop {
            match rx.recv().map_err(|_| Error("engine thread exited".into()))? {
                Ev::Seq(q, e) => on_event(q, e),
                Ev::Merged(r) => return r,
                _ => return Err(Error("unexpected merged-pass event".into())),
            }
        }
    }

    /// Makes the selected sequence's KV region hold `tokens` rows; false: the pool has no room.
    pub fn reserve(&mut self, tokens: usize) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::Reserve(tokens, tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Frees the selected sequence's KV region (its state is reset; its snapshot is dropped).
    pub fn release(&mut self) -> Result<()> {
        self.simple(Cmd::Release)
    }
    /// Moves the selected (idle) sequence's KV rows to the SSD and frees its region, keeping its conversation; its
    /// next `reserve` brings them back (context/swap.rs). Ok(false): not done (the caller releases it instead).
    pub fn swap_out(&mut self) -> Result<bool> {
        let (tx, rx) = channel();
        self.send(Cmd::SwapOut(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Saves the selected sequence's conversation to `<path>.kv` / `.state` / `.mtp` (persistent prefix cache,
    /// context/swap.rs). Returns the bytes written (None: empty sequence).
    pub fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        let (tx, rx) = channel();
        self.send(Cmd::Persist(path.to_path_buf(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// Loads a conversation saved by [`MetalBackend::persist`] into the selected sequence; its position, or None (no
    /// room, or saved by another engine configuration).
    pub fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        let (tx, rx) = channel();
        self.send(Cmd::LoadPersisted(path.to_path_buf(), tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
    /// KV pool occupancy.
    pub fn pool(&self) -> Result<PoolInfo> {
        let (tx, rx) = channel();
        self.send(Cmd::Pool(tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))
    }

    /// Changes the KV capacity (of the engine and the MTP cache) to `capacity` tokens without reloading, keeping live
    /// ([`Engine::resize`]); slots, checkpoints and snap holding more tokens than the new capacity are dropped.
    /// Refused below the live length; on an error the old capacity stays.
    pub fn resize(&mut self, capacity: usize) -> Result<Resized> {
        let (tx, rx) = channel();
        self.send(Cmd::Resize(capacity, tx))?;
        rx.recv().map_err(|_| Error("engine thread exited".into()))?
    }
}

impl Drop for MetalBackend {
    fn drop(&mut self) {
        self.tx.take();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Work one [`MetalBackend::run`] call may do on a sequence.
#[derive(Clone, Debug, Default)]
pub struct Quota {
    /// work units (prefill chunk, decode step, MTP cycle) before returning; 0: until the generation ends
    pub units: usize,
    /// rows per prefill chunk in this call (0: the engine's chunk, `EngineOpts::prefill_rows`)
    pub prefill_rows: usize,
    /// return at the next unit boundary once set (checked after every unit; not cleared)
    pub yield_flag: Option<Arc<AtomicBool>>,
    /// end the generation now (`EndReason::Cancelled`; the state stays consistent as after a cancel flag)
    pub cancel: bool,
}

/// What a [`MetalBackend::run`] call ended with.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOut {
    /// quota used up (or yield flag set): the generation continues with the next call
    Yield,
    /// the KV pool has no room for the next unit: the sequence needs `need` rows (free another sequence's region
    /// with [`MetalBackend::release`], or wait for one to end)
    Blocked { need: usize },
    /// the generation ended
    Done(End),
}
