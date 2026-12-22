//! Model backends behind one trait: the in-process native engine (`NativeEngine`: `MetalEngine` on macOS,
//! micrinf-engine; `CudaEngine` on Linux, micrinf-cuda) and the in-process fake (`crate::scheduler::fake::FakeBackend`, tests
//! and UI trials).
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use anyhow::{anyhow, bail, Result};
pub use micrinf_engine::backend::{Ban, Repeat, TokenMask};

/// Whether the native engine takes images. The server offers image input (`Config::vision`) only when the model has a
/// vision part and the engine takes images (the Metal engine does: vision tower and 3-D positions; the CUDA engine not
/// yet).
pub const NATIVE_IMAGES: bool = cfg!(target_os = "macos");

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum From {
    /// the current decoding state
    Live,
    /// the state right after the previous gen's prompt prefill
    Snap,
}

/// Where a checkpoint's KV rows come from when it is restored (`Backend::load_checkpoint`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KvSource {
    /// still in the backend's KV buffers (the prefix cache tracks which tokens the rows hold)
    Live,
    /// from slot `name` (its first tokens are the checkpoint's)
    Slot(String),
    /// from snap (the last prompt)
    Snap,
    /// copied from backend sequence `n` (its KV rows hold the checkpoint's tokens; `Backend::select`)
    Seq(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Sampling {
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off
    pub top_k: u32,
    /// subtracted from the logit of every token already generated in this response (0 = off)
    pub presence_penalty: f32,
    /// subtracted from the logit of Latin-initial tokens after Korean text (micrinf-engine engine/script.rs; 0 = off)
    pub script_penalty: f32,
    /// subtracted from the logit of tokens that switch into a script the request does not contain (global mode, chat
    /// requests: `crate::text::sampling::foreign_of`; default: off)
    pub foreign: micrinf_engine_common::script::Foreign,
    /// tokens the response may not contain (chat: `Tok::chat_ban`; default: none)
    pub ban: Ban,
    /// repetition guard: DRY penalty and loop stop (micrinf-engine engine/repeat.rs; default: off)
    pub repeat: Repeat,
    pub seed: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EndReason {
    Eos,
    Length,
    /// stopped through the backend's cancel flag (`Backend::cancel_handle`)
    Cancelled,
    /// the response ended in a loop (`Repeat::loop_stop`); a client sees a normal stop
    Loop,
}

impl EndReason {
    pub fn as_str(self) -> &'static str {
        match self {
            EndReason::Eos => "eos",
            EndReason::Length => "length",
            EndReason::Cancelled => "cancelled",
            EndReason::Loop => "loop",
        }
    }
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
    /// the server's speed figures (set by the worker, `crate::scheduler::timing`; None from a backend)
    pub timing: Option<crate::scheduler::timing::Timing>,
}

/// Result of `Backend::resize`.
#[derive(Debug, Clone, PartialEq)]
pub struct Resized {
    /// the new KV capacity (the backend's granularity: a multiple of 2048)
    pub capacity: usize,
    /// live tokens kept
    pub kept: usize,
    pub seconds: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GenEvent {
    /// one generated id (EOS included when produced)
    Token(u32),
    /// prefill progress (done, total)
    Progress(usize, usize),
    /// a checkpoint was saved during the prefill (name, host bytes; also reported by `take_checkpoints`)
    Checkpoint(String, u64),
}

/// What a `Backend::run` call ended with.
#[derive(Debug, Clone, PartialEq)]
pub enum RunOut {
    /// the quota is used up (or the yield flag was set): the generation continues with the next call
    Yield,
    /// the KV pool has no room for the next work unit: the sequence needs `need` rows
    Blocked { need: usize },
    /// the generation ended
    Done(End),
}

/// Work one `Backend::run` call may do.
#[cfg(target_os = "macos")]
pub use micrinf_engine::backend::Quota;

/// Work one `Backend::run` call may do (the Metal engine's `Quota`; mapped to the CUDA engine's).
#[cfg(not(target_os = "macos"))]
#[derive(Clone, Debug, Default)]
pub struct Quota {
    /// work units (prefill chunk, decode step, MTP cycle) before returning; 0: until the generation ends
    pub units: usize,
    /// rows per prefill chunk in this call (0: the engine's chunk)
    pub prefill_rows: usize,
    /// return at the next unit boundary once set (checked after every unit; not cleared)
    pub yield_flag: Option<Arc<AtomicBool>>,
    /// end the generation now (`EndReason::Cancelled`; the state stays consistent as after a cancel flag)
    pub cancel: bool,
}

/// KV pool occupancy: capacity and, per sequence, (rows reserved, tokens in use).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PoolStatus {
    pub capacity: usize,
    pub seqs: Vec<(usize, usize)>,
    /// per sequence: it has no buffers of its own yet (made at its first use); empty: none is cold. A new conversation
    /// goes to a sequence that is not cold before it makes one cold sequence warm (`scheduler::admission`).
    pub cold: Vec<bool>,
    /// free rows, when the backend knows them (a paged pool: rows shared by several sequences count once)
    pub free: Option<usize>,
    /// rows of pages shared by several sequences (counted once)
    pub shared: usize,
    /// the sequence that is beyond RAM (SSD KV tier): it holds the whole pool, no other sequence can be selected
    /// until it is released
    pub long: Option<usize>,
    /// largest context of a beyond-RAM sequence (0: none; a generation that does not fit `capacity` turns the
    /// selected sequence long when every other sequence holds no KV)
    pub long_max: usize,
}

impl PoolStatus {
    /// Rows in use: capacity - free, else the sum of the sequences' reservations.
    pub fn reserved(&self) -> usize {
        match self.free {
            Some(f) => self.capacity.saturating_sub(f),
            None => self.seqs.iter().map(|s| s.0).sum(),
        }
    }
}

/// A model that keeps decoding state between calls (live / snap / named slots).
///
/// Several sequences (`sequences() > 1`, each with its own live / snap) and stepwise generation (`start` + `run`
/// in work units: a prefill chunk, a decode step or an MTP cycle) let the worker interleave requests
/// (crate::scheduler). The other calls act on the sequence chosen with `select`.
pub trait Backend: Send {
    /// Append `ids` to live (after restoring snap if `from == Snap`), prefill, then generate up to `max_new` tokens,
    /// reporting each through `on_event`. After the call live has consumed ids + every generated id but the last.
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        sampling: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End>;
    /// Copy live into slot `name`.
    fn save(&mut self, name: &str) -> Result<()>;
    /// Replace live with a copy of slot `name`.
    fn load(&mut self, name: &str) -> Result<()>;
    /// Free slot `name`.
    fn drop_slot(&mut self, name: &str) -> Result<()>;
    /// live = snap = empty (slots are kept).
    fn reset(&mut self) -> Result<()>;
    /// Called after an error. Returns true if all state (including slots) was lost (e.g. the process restarted).
    fn recover(&mut self) -> Result<bool> {
        self.reset().map(|_| false)
    }
    /// Constrained decoding: the next `generate` call may only pick tokens that `mask` allows (it is consumed by
    /// that call).
    fn set_mask(&mut self, _mask: Box<dyn TokenMask>) -> Result<()> {
        bail!("constrained decoding is not supported by this backend")
    }
    /// The images of the next `generate` / `start` call's prompt (`ids` holds image keys for their pads, see
    /// `crate::vision::prompt`): the backend turns each key into the pad token and supplies the image's rows at the
    /// pad's position. Only called for a prompt with images; Err: not supported.
    fn set_images(&mut self, _images: Vec<std::sync::Arc<crate::vision::PromptImage>>) -> Result<()> {
        bail!("images are not supported by this backend")
    }
    /// Checkpoints for the next `generate` call: once the prefill has consumed `ids[..at]`, save the recurrent state
    /// (no KV rows) as `name`, for each (at, name). Err: not supported.
    fn set_checkpoints(&mut self, _at: Vec<(usize, String)>) -> Result<()> {
        bail!("checkpoints are not supported by this backend")
    }
    /// The checkpoints the last `generate` saved: (name, host bytes). `drop_slot` frees them.
    fn take_checkpoints(&mut self) -> Vec<(String, u64)> {
        Vec::new()
    }
    /// Replace live with checkpoint `name` over the KV rows of `kv`.
    fn load_checkpoint(&mut self, _name: &str, _kv: KvSource) -> Result<()> {
        bail!("checkpoints are not supported by this backend")
    }
    /// A flag that stops a running `generate` early (prefill or decode) when set: `generate` then returns
    /// `EndReason::Cancelled` with the state invariant intact (live = ids + generated[..-1]; if nothing was
    /// generated the state is unknown). The engine worker clears it before each job. None = no cancel support.
    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        None
    }
    /// The prompt tokens of the running pass that are through, when the engine counts them inside a pass (a pass of 2048
    /// tokens takes seconds, so the status shows them moving between the `Progress` events).
    fn pass_progress(&self) -> Option<Arc<std::sync::atomic::AtomicUsize>> {
        None
    }
    /// Changes the KV capacity to `tokens` (rounded up to a multiple of 2048) without reloading, keeping live (its
    /// tokens must fit); slots, checkpoints and snap with more tokens than the new capacity are dropped (the caller
    /// drops them first: `StateCache::resize`). On an error the old capacity stays.
    fn resize(&mut self, _tokens: usize) -> Result<Resized> {
        bail!("this backend cannot change its context size")
    }
    /// Sequences (conversations held at once, each with its own live / snap).
    fn sequences(&self) -> usize {
        1
    }
    /// `start` / `run` are supported.
    fn stepwise(&self) -> bool {
        false
    }
    /// The ids that end a generation (`Dialect::eos`), for an engine that does not know them (Muse Glimmer); the others
    /// keep their own.
    fn set_end_tokens(&mut self, _ids: Vec<u32>) {}
    /// The token the model reads for each image key of a prompt (`crate::vision::prompt`): the family's image pad.
    fn set_image_pad(&mut self, _pad: u32) {}
    /// The sequence the other calls act on.
    fn select(&mut self, seq: usize) -> Result<()> {
        if seq == 0 {
            Ok(())
        } else {
            bail!("this backend has one sequence")
        }
    }
    /// As `generate`, without doing the work: `run` does it (the mask and checkpoints set before are taken).
    fn start(&mut self, _from: From, _ids: &[u32], _max_new: u32, _sampling: &Sampling) -> Result<()> {
        bail!("this backend has no stepwise generation")
    }
    /// Hint, before the calls that prepare the next generation (`save`, `load_checkpoint`, `reset`, ... `start`): it
    /// will prefill `ids` after the tokens `before`, in chunks of `rows` rows (0: the backend's). A backend that reads
    /// rows of the prompt from the SSD starts now. Never changes an output.
    fn prefill_soon(&mut self, _before: &[u32], _ids: &[u32], _rows: usize) {}
    /// Work units of sequence `seq`'s generation within `quota`.
    fn run(&mut self, _seq: usize, _quota: Quota, _on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        bail!("this backend has no stepwise generation")
    }
    /// Makes the selected sequence's KV hold `tokens` rows; false: no room in the KV pool.
    fn reserve(&mut self, _tokens: usize) -> Result<bool> {
        Ok(true)
    }
    /// Frees the selected sequence's KV (live = snap = empty).
    fn release(&mut self) -> Result<()> {
        self.reset()
    }
    /// Hook for SSD-tiered KV (track E): moves the selected sequence's KV out of the pool (to the SSD) keeping its
    /// state, so its conversation continues without a prefill once it is brought back (by the backend, on the next
    /// `reserve` / `start` of the sequence). Its pool rows must be free afterwards (`pool` reports 0 for it). Ok(false):
    /// not supported (the scheduler then calls `release`).
    fn swap_out(&mut self) -> Result<bool> {
        Ok(false)
    }
    /// The backend's setting that changes the last digits of its results ("": it has none): a conversation saved under
    /// another one is not restored.
    fn arithmetic(&self) -> &str {
        ""
    }
    /// Persistent prefix cache: saves the selected sequence's conversation (KV rows + state) under `path` (files
    /// `path.*`). Ok(None): not supported or nothing to save.
    fn persist(&mut self, _path: &std::path::Path) -> Result<Option<u64>> {
        Ok(None)
    }
    /// Loads a conversation saved by `persist` into the selected sequence: its position, or None (not supported,
    /// no room, or saved by another configuration).
    fn load_persisted(&mut self, _path: &std::path::Path) -> Result<Option<usize>> {
        Ok(None)
    }
    /// KV pool occupancy (None: not reported).
    fn pool(&self) -> Option<PoolStatus> {
        None
    }
    /// Merged decode passes (`run_merged`) are supported.
    fn merged(&self) -> bool {
        false
    }
    /// Most decoding sequences in one merged pass (the Metal engine: 4, engine/multi.rs; the CUDA engine: up to its
    /// rows per batched pass).
    fn merged_rows(&self) -> usize {
        4
    }
    /// One merged decode pass over the generations of `seqs` (2..=`merged_rows`, each decoding, not constrained): every sequence
    /// gets one token, as its own decode step would give it. Per sequence: Yield / Blocked / Done.
    fn run_merged(&mut self, _seqs: &[usize], _on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        bail!("this backend has no merged passes")
    }
}

// ---------------------------------------------------------------------------------------------------------------

/// The native engine of this platform.
#[cfg(target_os = "macos")]
pub type NativeEngine = MetalEngine;
#[cfg(not(target_os = "macos"))]
pub type NativeEngine = CudaEngine;

/// The native Rust Metal engine (micrinf-engine) in-process.
#[cfg(target_os = "macos")]
pub struct MetalEngine(micrinf_engine::backend::MetalBackend, Option<Box<dyn TokenMask>>, CheckpointState);

/// Checkpoints requested for the next generate / saved by the last one.
#[derive(Default)]
struct CheckpointState {
    /// the images of the next generation's prompt (`Backend::set_images`)
    #[cfg(target_os = "macos")]
    images: Vec<Arc<crate::vision::PromptImage>>,
    /// the token the keys of the images stand for
    #[cfg(target_os = "macos")]
    pad: u32,
    next: Vec<(usize, String)>,
    saved: Vec<(String, u64)>,
    /// selected sequence, and the checkpoints each sequence's running generation may save (freed if it fails)
    sel: usize,
    running: std::collections::HashMap<usize, Vec<String>>,
}

#[cfg(target_os = "macos")]
impl MetalEngine {
    /// The ids the engine gets: the image keys turned into the pad token, and the images of this prompt handed on:
    /// those whose pads are in `ids` (a cached prefix holds the rest), each with the ordinal of its first pad there.
    fn give_images(&mut self, ids: &[u32]) -> Result<Vec<u32>> {
        let images = std::mem::take(&mut self.2.images);
        if images.is_empty() {
            return Ok(crate::vision::prompt::real_ids(ids, self.2.pad).into_owned());
        }
        let mut used = Vec::new();
        let mut i = 0;
        while i < ids.len() {
            if !crate::vision::prompt::is_key(ids[i]) {
                i += 1;
                continue;
            }
            let run = ids[i..].iter().take_while(|&&t| crate::vision::prompt::is_key(t)).count();
            let (img, first) = images
                .iter()
                .find_map(|im| im.keys.iter().position(|&k| k == ids[i]).map(|p| (im, p)))
                .ok_or_else(|| anyhow!("an image key of the prompt belongs to no image"))?;
            if img.keys[first..first + run.min(img.keys.len() - first)] != ids[i..i + run] || first + run != img.pads()
            {
                bail!("the pads of an image in the prompt do not match its keys");
            }
            used.push((img.source(), first));
            i += run;
        }
        self.0.set_images(used);
        Ok(crate::vision::prompt::real_ids(ids, self.2.pad).into_owned())
    }

    /// Loads the model (expert banks, dense arena, n-gram tiers) on the engine thread; returns when ready.
    pub fn spawn(opts: micrinf_engine::engine::EngineOpts) -> Result<Self> {
        let b = micrinf_engine::backend::MetalBackend::spawn(opts).map_err(|e| anyhow!("metal engine: {e}"))?;
        Ok(MetalEngine(b, None, CheckpointState { pad: micrinf_engine_common::model::IMAGE_PAD, ..Default::default() }))
    }
}

#[cfg(target_os = "macos")]
impl Backend for MetalEngine {
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        use micrinf_engine::backend as mb;
        let cps = std::mem::take(&mut self.2.next);
        self.2.saved.clear();
        let names: Vec<String> = cps.iter().map(|c| c.1.clone()).collect();
        let ids = self.give_images(ids)?;
        let ids = &ids[..];
        let r = self.0.generate_with(mb_from(from), ids, max_new, &mb_sampling(s), self.1.take(), cps, &mut |ev| {
            on_event(match ev {
                mb::GenEvent::Token(t) => GenEvent::Token(t),
                mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
                mb::GenEvent::Checkpoint(n, b) => GenEvent::Checkpoint(n, b),
            })
        });
        let e = match r {
            Ok(e) => e,
            Err(err) => {
                // checkpoints saved before the failure are not reported: free them
                for n in names {
                    let _ = self.0.drop_slot(&n);
                }
                return Err(anyhow!("metal engine: {err}"));
            }
        };
        self.2.saved = e.checkpoints.clone();
        Ok(end_of(e))
    }
    fn save(&mut self, n: &str) -> Result<()> {
        self.0.save(n).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn load(&mut self, n: &str) -> Result<()> {
        self.0.load(n).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn drop_slot(&mut self, n: &str) -> Result<()> {
        self.0.drop_slot(n).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn reset(&mut self) -> Result<()> {
        self.0.reset().map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn set_mask(&mut self, mask: Box<dyn TokenMask>) -> Result<()> {
        self.1 = Some(mask);
        Ok(())
    }
    fn set_checkpoints(&mut self, at: Vec<(usize, String)>) -> Result<()> {
        self.2.next = at;
        Ok(())
    }
    fn take_checkpoints(&mut self) -> Vec<(String, u64)> {
        std::mem::take(&mut self.2.saved)
    }
    fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        use micrinf_engine::backend::KvSource as K;
        let kv = match kv {
            KvSource::Live => K::Live,
            KvSource::Slot(n) => K::Slot(n),
            KvSource::Snap => K::Snap,
            KvSource::Seq(n) => K::Seq(n),
        };
        self.0.load_checkpoint(name, kv).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(self.0.cancel_handle())
    }
    fn pass_progress(&self) -> Option<Arc<std::sync::atomic::AtomicUsize>> {
        Some(self.0.progress_handle())
    }
    fn resize(&mut self, tokens: usize) -> Result<Resized> {
        let r = self.0.resize(tokens).map_err(|e| anyhow!("metal engine: {e}"))?;
        Ok(Resized { capacity: r.capacity, kept: r.kept, seconds: r.seconds })
    }
    fn sequences(&self) -> usize {
        self.0.seqs()
    }
    fn stepwise(&self) -> bool {
        self.0.stepwise()
    }
    fn set_end_tokens(&mut self, ids: Vec<u32>) {
        self.0.set_end_tokens(ids);
    }
    fn set_image_pad(&mut self, pad: u32) {
        self.2.pad = pad;
    }
    fn select(&mut self, seq: usize) -> Result<()> {
        self.0.select(seq).map_err(|e| anyhow!("metal engine: {e}"))?;
        self.2.sel = seq;
        Ok(())
    }
    fn start(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling) -> Result<()> {
        let cps = std::mem::take(&mut self.2.next);
        self.2.saved.clear();
        self.2.running.insert(self.2.sel, cps.iter().map(|c| c.1.clone()).collect());
        let ids = self.give_images(ids)?;
        self.0
            .start(mb_from(from), &ids, max_new, &mb_sampling(s), self.1.take(), cps)
            .map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn prefill_soon(&mut self, before: &[u32], ids: &[u32], rows: usize) {
        use crate::vision::prompt::real_ids;
        let pad = self.2.pad;
        self.0.prefill_soon(&real_ids(before, pad), &real_ids(ids, pad), rows)
    }
    fn set_images(&mut self, images: Vec<Arc<crate::vision::PromptImage>>) -> Result<()> {
        self.2.images = images;
        Ok(())
    }
    fn run(&mut self, seq: usize, quota: Quota, on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        use micrinf_engine::backend as mb;
        let r = self.0.run(seq, quota, &mut |ev| {
            on_event(match ev {
                mb::GenEvent::Token(t) => GenEvent::Token(t),
                mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
                mb::GenEvent::Checkpoint(n, b) => GenEvent::Checkpoint(n, b),
            })
        });
        let r = match r {
            Ok(r) => r,
            Err(err) => {
                // checkpoints saved before the failure are not reported: free them
                for n in self.2.running.remove(&seq).unwrap_or_default() {
                    let _ = self.0.drop_slot(&n);
                }
                return Err(anyhow!("metal engine: {err}"));
            }
        };
        Ok(match r {
            mb::RunOut::Yield => RunOut::Yield,
            mb::RunOut::Blocked { need } => RunOut::Blocked { need },
            mb::RunOut::Done(e) => {
                self.2.running.remove(&seq);
                self.2.saved = e.checkpoints.clone();
                RunOut::Done(end_of(e))
            }
        })
    }
    fn reserve(&mut self, tokens: usize) -> Result<bool> {
        self.0.reserve(tokens).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn release(&mut self) -> Result<()> {
        self.0.release().map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn swap_out(&mut self) -> Result<bool> {
        self.0.swap_out().map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn arithmetic(&self) -> &str {
        self.0.arithmetic()
    }
    fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        self.0.persist(path).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        self.0.load_persisted(path).map_err(|e| anyhow!("metal engine: {e}"))
    }
    fn merged(&self) -> bool {
        // MICRINF_MERGED=0: interleaved single-sequence steps only (A/B measurements)
        std::env::var("MICRINF_MERGED").map_or(true, |v| v != "0")
    }
    fn run_merged(&mut self, seqs: &[usize], on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        use micrinf_engine::backend as mb;
        let r = self.0.run_merged(seqs, &mut |q, ev| {
            on_event(
                q,
                match ev {
                    mb::GenEvent::Token(t) => GenEvent::Token(t),
                    mb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
                    mb::GenEvent::Checkpoint(n, b) => GenEvent::Checkpoint(n, b),
                },
            )
        });
        let r = match r {
            Ok(r) => r,
            Err(err) => {
                for q in seqs {
                    for n in self.2.running.remove(q).unwrap_or_default() {
                        let _ = self.0.drop_slot(&n);
                    }
                }
                return Err(anyhow!("metal engine: {err}"));
            }
        };
        Ok(seqs
            .iter()
            .zip(r)
            .map(|(q, o)| match o {
                mb::RunOut::Yield => RunOut::Yield,
                mb::RunOut::Blocked { need } => RunOut::Blocked { need },
                mb::RunOut::Done(e) => {
                    self.2.running.remove(q);
                    self.2.saved = e.checkpoints.clone();
                    RunOut::Done(end_of(e))
                }
            })
            .collect())
    }
    fn pool(&self) -> Option<PoolStatus> {
        let p = self.0.pool().ok()?;
        Some(PoolStatus {
            capacity: p.capacity,
            seqs: p.seqs.iter().map(|(r, u)| (r.len, *u)).collect(),
            free: Some(p.free_rows),
            shared: p.shared_rows,
            long: p.long,
            long_max: p.long_max,
            cold: p.cold,
        })
    }
}

#[cfg(target_os = "macos")]
fn mb_from(from: From) -> micrinf_engine::backend::From {
    match from {
        From::Live => micrinf_engine::backend::From::Live,
        From::Snap => micrinf_engine::backend::From::Snap,
    }
}

#[cfg(target_os = "macos")]
fn mb_sampling(s: &Sampling) -> micrinf_engine::backend::Sampling {
    micrinf_engine::backend::Sampling {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        presence_penalty: s.presence_penalty,
        script_penalty: s.script_penalty,
        foreign: s.foreign,
        ban: s.ban.clone(),
        repeat: s.repeat,
        seed: s.seed,
    }
}

#[cfg(target_os = "macos")]
fn end_of(e: micrinf_engine::backend::End) -> End {
    use micrinf_engine::backend as mb;
    let reason = match e.reason {
        mb::EndReason::Eos => EndReason::Eos,
        mb::EndReason::Length => EndReason::Length,
        mb::EndReason::Cancelled => EndReason::Cancelled,
        mb::EndReason::Loop => EndReason::Loop,
    };
    End {
        reason,
        n_prompt: e.n_prompt,
        n_gen: e.n_gen,
        prefill_s: e.prefill_s,
        decode_s: e.decode_s,
        context: e.context,
        timing: None,
    }
}

// ---------------------------------------------------------------------------------------------------------------

/// The Rust CUDA engine (micrinf-cuda) in-process: a stepwise backend with `EngineOpts::seqs` sequences (the
/// scheduler interleaves their work units and merges their decode steps; `--max-concurrency 32` serves 32 requests
/// at once, which replaced the former batch worker of `--max-batch`). Idle sequences' KV is swapped to the disk when
/// the pool is short, and conversations persist across restarts (engine_swap.rs). Light checkpoints as on the Mac (the
/// prefix cache restores them over a sequence's own rows or over another sequence's KV pages). No constrained
/// decoding yet: `set_mask` keeps the trait's default (structured-output requests fail).
#[cfg(not(target_os = "macos"))]
pub struct CudaEngine(micrinf_engine_cuda::backend::CudaBackend, CheckpointState);

#[cfg(not(target_os = "macos"))]
impl CudaEngine {
    /// Loads the model (expert records, dense arena, n-gram tiers) on the engine thread with `opts.seqs` sequences
    /// (0: by the strategy); returns when ready.
    pub fn spawn(opts: micrinf_engine_cuda::engine::EngineOpts) -> Result<Self> {
        let b = micrinf_engine_cuda::backend::CudaBackend::spawn(opts).map_err(|e| anyhow!("cuda engine: {e}"))?;
        Ok(CudaEngine(b, CheckpointState::default()))
    }
}

#[cfg(not(target_os = "macos"))]
fn cb_from(from: From) -> micrinf_engine_cuda::backend::From {
    match from {
        From::Live => micrinf_engine_cuda::backend::From::Live,
        From::Snap => micrinf_engine_cuda::backend::From::Snap,
    }
}

#[cfg(not(target_os = "macos"))]
fn cb_sampling(s: &Sampling) -> micrinf_engine_cuda::backend::Sampling {
    micrinf_engine_cuda::backend::Sampling {
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        presence_penalty: s.presence_penalty,
        script_penalty: s.script_penalty,
        foreign: s.foreign,
        ban: s.ban.clone(),
        repeat: s.repeat,
        seed: s.seed,
    }
}

#[cfg(not(target_os = "macos"))]
fn cb_event(ev: micrinf_engine_cuda::backend::GenEvent) -> GenEvent {
    use micrinf_engine_cuda::backend as cb;
    match ev {
        cb::GenEvent::Token(t) => GenEvent::Token(t),
        cb::GenEvent::Progress(a, b) => GenEvent::Progress(a, b),
        cb::GenEvent::Checkpoint(n, b) => GenEvent::Checkpoint(n, b),
    }
}

#[cfg(not(target_os = "macos"))]
fn cb_end(e: micrinf_engine_cuda::backend::End) -> End {
    use micrinf_engine_cuda::backend as cb;
    End {
        reason: match e.reason {
            cb::EndReason::Eos => EndReason::Eos,
            cb::EndReason::Length => EndReason::Length,
            cb::EndReason::Cancelled => EndReason::Cancelled,
            cb::EndReason::Loop => EndReason::Loop,
        },
        n_prompt: e.n_prompt,
        n_gen: e.n_gen,
        prefill_s: e.prefill_s,
        decode_s: e.decode_s,
        context: e.context,
        timing: None,
    }
}

#[cfg(not(target_os = "macos"))]
fn cb_out(o: micrinf_engine_cuda::backend::RunOut) -> RunOut {
    use micrinf_engine_cuda::backend as cb;
    match o {
        cb::RunOut::Yield => RunOut::Yield,
        cb::RunOut::Blocked { need } => RunOut::Blocked { need },
        cb::RunOut::Done(e) => RunOut::Done(cb_end(e)),
    }
}

#[cfg(not(target_os = "macos"))]
impl Backend for CudaEngine {
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        on_event: &mut dyn FnMut(GenEvent),
    ) -> Result<End> {
        let cps = std::mem::take(&mut self.1.next);
        self.1.saved.clear();
        let names: Vec<String> = cps.iter().map(|c| c.1.clone()).collect();
        let r =
            self.0.generate_with(cb_from(from), ids, max_new, &cb_sampling(s), cps, &mut |ev| on_event(cb_event(ev)));
        let e = match r {
            Ok(e) => e,
            Err(err) => {
                // checkpoints saved before the failure are not reported: free them
                for n in names {
                    let _ = self.0.drop_slot(&n);
                }
                return Err(anyhow!("cuda engine: {err}"));
            }
        };
        self.1.saved = e.checkpoints.clone();
        Ok(cb_end(e))
    }
    fn save(&mut self, n: &str) -> Result<()> {
        self.0.save(n).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn load(&mut self, n: &str) -> Result<()> {
        self.0.load(n).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn drop_slot(&mut self, n: &str) -> Result<()> {
        self.0.drop_slot(n).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn reset(&mut self) -> Result<()> {
        self.0.reset().map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn set_checkpoints(&mut self, at: Vec<(usize, String)>) -> Result<()> {
        self.1.next = at;
        Ok(())
    }
    fn take_checkpoints(&mut self) -> Vec<(String, u64)> {
        std::mem::take(&mut self.1.saved)
    }
    fn load_checkpoint(&mut self, name: &str, kv: KvSource) -> Result<()> {
        use micrinf_engine_cuda::backend::KvSource as K;
        let kv = match kv {
            KvSource::Live => K::Live,
            KvSource::Slot(n) => K::Slot(n),
            KvSource::Snap => K::Snap,
            KvSource::Seq(n) => K::Seq(n),
        };
        self.0.load_checkpoint(name, kv).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn cancel_handle(&self) -> Option<Arc<AtomicBool>> {
        Some(self.0.cancel_handle())
    }
    fn resize(&mut self, tokens: usize) -> Result<Resized> {
        let r = self.0.resize(tokens).map_err(|e| anyhow!("cuda engine: {e}"))?;
        Ok(Resized { capacity: r.capacity, kept: r.kept, seconds: r.seconds })
    }
    fn sequences(&self) -> usize {
        self.0.seqs()
    }
    fn stepwise(&self) -> bool {
        true
    }
    fn select(&mut self, seq: usize) -> Result<()> {
        self.0.select(seq).map_err(|e| anyhow!("cuda engine: {e}"))?;
        self.1.sel = seq;
        Ok(())
    }
    fn start(&mut self, from: From, ids: &[u32], max_new: u32, s: &Sampling) -> Result<()> {
        let cps = std::mem::take(&mut self.1.next);
        self.1.saved.clear();
        self.1.running.insert(self.1.sel, cps.iter().map(|c| c.1.clone()).collect());
        self.0.start(cb_from(from), ids, max_new, &cb_sampling(s), cps).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn run(&mut self, seq: usize, quota: Quota, on_event: &mut dyn FnMut(GenEvent)) -> Result<RunOut> {
        let q = micrinf_engine_cuda::backend::Quota {
            units: quota.units,
            prefill_rows: quota.prefill_rows,
            yield_flag: quota.yield_flag,
            cancel: quota.cancel,
        };
        let r = match self.0.run(seq, q, &mut |ev| on_event(cb_event(ev))) {
            Ok(r) => r,
            Err(err) => {
                // checkpoints saved before the failure are not reported: free them
                for n in self.1.running.remove(&seq).unwrap_or_default() {
                    let _ = self.0.drop_slot(&n);
                }
                return Err(anyhow!("cuda engine: {err}"));
            }
        };
        if let micrinf_engine_cuda::backend::RunOut::Done(e) = &r {
            self.1.running.remove(&seq);
            self.1.saved = e.checkpoints.clone();
        }
        Ok(cb_out(r))
    }
    fn reserve(&mut self, tokens: usize) -> Result<bool> {
        self.0.reserve(tokens).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn release(&mut self) -> Result<()> {
        self.0.release().map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn swap_out(&mut self) -> Result<bool> {
        self.0.swap_out().map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn persist(&mut self, path: &std::path::Path) -> Result<Option<u64>> {
        // (the scheduler keeps the token history in its index)
        self.0.persist(path, &[]).map_err(|e| anyhow!("cuda engine: {e}"))
    }
    fn load_persisted(&mut self, path: &std::path::Path) -> Result<Option<usize>> {
        Ok(self.0.load_persisted(path).map_err(|e| anyhow!("cuda engine: {e}"))?.map(|p| p.pos))
    }
    fn pool(&self) -> Option<PoolStatus> {
        let p = self.0.pool().ok()?;
        Some(PoolStatus {
            capacity: p.capacity,
            seqs: p.seqs,
            free: Some(p.free_rows),
            shared: p.shared_rows,
            long: None,
            long_max: 0,
            cold: Vec::new(),
        })
    }
    fn merged(&self) -> bool {
        // MICRINF_MERGED=0: interleaved single-sequence steps only (A/B measurements)
        self.0.merged() && std::env::var("MICRINF_MERGED").map_or(true, |v| v != "0")
    }
    fn merged_rows(&self) -> usize {
        // MICRINF_MERGED_ROWS: most sequences per merged pass (default: every sequence, up to the engine's rows)
        let all = self.0.seqs().min(micrinf_engine_cuda::engine::BM);
        std::env::var("MICRINF_MERGED_ROWS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(all)
            .clamp(2, all.max(2))
    }
    fn run_merged(&mut self, seqs: &[usize], on_event: &mut dyn FnMut(usize, GenEvent)) -> Result<Vec<RunOut>> {
        let r = match self.0.run_merged(seqs, &mut |q, ev| on_event(q, cb_event(ev))) {
            Ok(r) => r,
            Err(err) => {
                for q in seqs {
                    for n in self.1.running.remove(q).unwrap_or_default() {
                        let _ = self.0.drop_slot(&n);
                    }
                }
                return Err(anyhow!("cuda engine: {err}"));
            }
        };
        for (q, o) in seqs.iter().zip(&r) {
            if let micrinf_engine_cuda::backend::RunOut::Done(e) = o {
                self.1.running.remove(q);
                self.1.saved = e.checkpoints.clone();
            }
        }
        Ok(r.into_iter().map(cb_out).collect())
    }
}
