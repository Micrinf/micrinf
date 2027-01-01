//! Muse Glimmer's part of the engine thread ([`crate::backend`]): the commands of the shared handle on [`Engine`].
//!
//! Supported: `generate` (progress inside a prefill pass through [`MetalBackend::progress_handle`], cancel in the
//! prefill and the decode), up to four sequences with generations in work units (`start` / `run`: a prefill pass or a
//! decode cycle each) and merged passes over the sequences that decode ([`crate::muse::merged`]), the live state,
//! `snap`, named slots (a full copy of the cache), checkpoints at given prompt positions (the sliding layers' rings and
//! the length; the global rows stay in the cache), `reset`, `resize`, images. Answered "not supported": MTP; the SSD
//! tier (swap, persist) answers "not done", so the server releases or prefills instead.
//!
//! [`MetalBackend::progress_handle`]: crate::backend::MetalBackend::progress_handle
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use crate::backend::idle::{guard, KeepWarm};
use crate::backend::serve::Worker;
use crate::backend::{Cmd, End, EndReason, Ev, From, GenEvent, KvSource, Quota, Resized, RunOut, Sampling, TokenMask};
use crate::device::gpu::{Gpu, Result};
use crate::muse::draft::Draft;
use crate::muse::engine::{Engine, Event, Reason, Rows, Stats, ADAPTIVE};
use crate::muse::sample::{SampleOpts, Sampler};
use crate::muse::task::{Step, Task};
use crate::muse::vision::{ImageRows, Precision, Tower};
use crate::muse::{Inject, Model};
use crate::qwen4::run::{EngineOpts, TokenBytes};
use micrinf_engine_common::vision::{muse_image::MusePatches, ImageSource};

/// Images whose rows are kept (the same picture asked about again is not computed again), and their size.
const KEPT_IMAGES: usize = 8;
const KEPT_BYTES: usize = 256 << 20;

/// A generation in work units, and the checkpoints its prefill saved so far.
struct Job {
    task: Task,
    saved: Vec<(String, u64)>,
}

pub struct MuseWorker {
    engine: Engine,
    tower: Option<Tower>,
    /// where the image part's file (`vision-codes.safetensors`) is: `vision/` of the model folder
    vision_dir: std::path::PathBuf,
    /// the rows of the last pictures by digest, most recent last
    kept: Vec<([u8; 32], ImageRows)>,
    /// drafts per cycle: 0 none, [`ADAPTIVE`], or a fixed number
    drafts: usize,
    texts: Option<TokenBytes>,
    /// the generation of each sequence (`start` / `run`)
    jobs: Vec<Option<Job>>,
}

/// The setting of the sums a conversation was computed with (the Neural Engine and the GPU round differently, a
/// conversation is not continued across them).
pub fn arithmetic() -> &'static str {
    "muse"
}

/// Loads the model of `opts.model_dir` (and the DFlash2 draft of `opts.dflash`, when given and present).
pub fn open(opts: &EngineOpts, progress: Arc<AtomicUsize>) -> Result<MuseWorker> {
    let mut model = Model::load_with_kv(&opts.model_dir, opts.kv_cache.into())?;
    model.progress = progress;
    let mut drafts = 0;
    let draft = match &opts.dflash {
        Some(o) if o.dir.join("config.json").is_file() => {
            drafts = if o.drafts == 0 { ADAPTIVE } else { o.drafts };
            Some(Draft::load(&o.dir, &model)?)
        }
        _ => None,
    };
    let seqs = opts.seqs.clamp(1, crate::muse::seqs::MAX_SEQS);
    let mut engine = Engine::with_seqs(model, draft, opts.capacity, seqs)?;
    engine.warm_up(drafts)?;
    // (what each prompt length is read with: measured once on this Mac, with the GPU warm, before the first request)
    engine.model.tune_ane(opts.cache_dir.as_deref(), &opts.model_dir);
    let vision_dir = std::env::var_os("MICRINF_MUSE_VISION_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| opts.model_dir.join("vision"));
    let jobs = (0..seqs).map(|_| None).collect();
    Ok(MuseWorker { engine, tower: None, vision_dir, kept: Vec::new(), drafts, texts: opts.token_bytes.clone(), jobs })
}

impl Worker for MuseWorker {
    fn gpu(&self) -> &Gpu {
        &self.engine.model.gpu
    }

    fn is_idle(&self) -> bool {
        self.jobs.iter().all(Option::is_none)
    }

    fn uses_gpu(cmd: &Cmd, _cancel: &AtomicBool) -> bool {
        matches!(
            cmd,
            Cmd::Gen { .. }
                | Cmd::Start { .. }
                | Cmd::Run { .. }
                | Cmd::RunMerged { .. }
                | Cmd::Save(..)
                | Cmd::Load(..)
                | Cmd::LoadCheckpoint(..)
                | Cmd::Resize(..)
                | Cmd::Reserve(..)
        )
    }

    fn command(&mut self, cmd: Cmd, warm: &mut KeepWarm, cancel: &AtomicBool) -> bool {
        let work = Self::uses_gpu(&cmd, cancel);
        match cmd {
            Cmd::Gen { from, ids, max_new, sampling, mask, checkpoints, images, end, events } => {
                // A late cancel for the previous generation must not cancel this one.
                cancel.store(false, Ordering::SeqCst);
                warm.active();
                let seq = self.engine.selected();
                self.jobs[seq] = None;
                let r = guard(|| {
                    let Some(pictures) = self.pictures(&ids, &images, cancel, &events)? else {
                        // cancelled while the pictures were made: nothing of the prompt was read
                        let st = Stats { context: self.engine.len(), ..Default::default() };
                        return Ok(end_of(Reason::Cancelled, st, Vec::new()));
                    };
                    self.generate(from, &ids, max_new, &sampling, mask, &checkpoints, &pictures, &end, cancel, &events)
                });
                let _ = events.send(Ev::Done(r));
                warm.active();
            }
            Cmd::Start { from, ids, max_new, sampling, mask, checkpoints, images, end, reply: tx } => {
                warm.active();
                let seq = self.engine.selected();
                self.jobs[seq] = None;
                let r = guard(|| {
                    // (the pictures are made now, whole: no other sequence runs meanwhile)
                    let (sink, _) = std::sync::mpsc::channel();
                    let pictures = self.pictures(&ids, &images, &AtomicBool::new(false), &sink)?.unwrap_or_default();
                    let (sampler, drafts) = self.sampler(&sampling, mask);
                    let task = self.engine.start(
                        from == From::Snap,
                        &ids,
                        max_new as usize,
                        drafts,
                        &end,
                        &checkpoints,
                        &pictures,
                        sampler,
                    )?;
                    self.jobs[seq] = Some(Job { task, saved: Vec::new() });
                    Ok(())
                });
                reply(tx, r);
            }
            Cmd::Run { seq, quota, events } => {
                warm.active();
                let r = guard(|| self.run(seq, &quota, &events));
                if r.is_err() {
                    if let Some(j) = self.jobs.get_mut(seq) {
                        *j = None;
                    }
                }
                let _ = events.send(Ev::Run(r));
            }
            Cmd::RunMerged { seqs, events } => {
                warm.active();
                let r = guard(|| self.run_merged(&seqs, &events));
                if r.is_err() {
                    for &q in &seqs {
                        if let Some(j) = self.jobs.get_mut(q) {
                            *j = None;
                        }
                    }
                }
                let _ = events.send(Ev::Merged(r));
            }
            Cmd::Save(n, tx) => reply(tx, guard(|| self.engine.save(&n).map(|_| ()))),
            Cmd::SlotBytes(n, tx) => {
                let _ = tx.send(Ok(self.engine.slot_bytes(&n)));
            }
            Cmd::Load(n, tx) => reply(tx, guard(|| self.engine.load(&n))),
            Cmd::Drop(n, tx) => {
                self.engine.drop_slot(&n);
                reply(tx, Ok(()));
            }
            Cmd::LoadCheckpoint(n, kv, tx) => {
                let r = guard(|| match kv {
                    // (the rows are still in the cache; a snapshot's too)
                    KvSource::Live | KvSource::Snap => self.engine.load_checkpoint_over(&n, Rows::Live),
                    KvSource::Slot(s) => self.engine.load_checkpoint_over(&n, Rows::Slot(&s)),
                    KvSource::Seq(q) => self.engine.load_checkpoint_over(&n, Rows::Seq(q)),
                });
                reply(tx, r);
            }
            Cmd::Reset(tx) => {
                self.engine.reset();
                reply(tx, Ok(()));
            }
            Cmd::Resize(cap, tx) => {
                if self.tower.take().is_some() {
                    self.gpu().sync_residency();
                }
                let t = Instant::now();
                let kept = self.engine.len();
                let r = guard(|| self.engine.resize(cap)).map(|(capacity, dropped)| Resized {
                    capacity,
                    kept,
                    dropped,
                    seconds: t.elapsed().as_secs_f64(),
                });
                let _ = tx.send(r);
            }
            Cmd::Select(seq, tx) => reply(tx, guard(|| self.engine.select(seq))),
            Cmd::Reserve(tokens, tx) => {
                let _ = tx.send(guard(|| self.engine.reserve(tokens)));
            }
            Cmd::Release(tx) => {
                let seq = self.engine.selected();
                self.jobs[seq] = None;
                reply(tx, guard(|| self.engine.release()));
            }
            Cmd::PrefillSoon { .. } => {} // (a hint for the SSD tier)
            Cmd::Pool(tx) => {
                let _ = tx.send(self.engine.pool());
            }
            // (no SSD tier: the server releases the sequence instead, or prefills the conversation again)
            Cmd::SwapOut(tx) => {
                let _ = tx.send(Ok(false));
            }
            Cmd::Persist(_, tx) => {
                let _ = tx.send(Ok(None));
            }
            Cmd::LoadPersisted(_, tx) => {
                let _ = tx.send(Ok(None));
            }
        }
        work
    }
}

#[test]
fn only_gpu_work_resumes_locks() {
    use std::sync::mpsc::channel;
    let flag = AtomicBool::new(false);
    let work = |cmd: &Cmd| MuseWorker::uses_gpu(cmd, &flag);
    assert!(!work(&Cmd::Reset(channel().0)));
    assert!(!work(&Cmd::SlotBytes("s".into(), channel().0)));
    assert!(!work(&Cmd::Pool(channel().0)));
    assert!(work(&Cmd::Resize(1024, channel().0)));
    assert!(work(&Cmd::Load("s".into(), channel().0)));
    let generate = Cmd::Gen {
        from: From::Live,
        ids: vec![1],
        max_new: 1,
        sampling: Sampling {
            temperature: 0.,
            top_p: 1.,
            top_k: 0,
            presence_penalty: 0.,
            script_penalty: 0.,
            foreign: Default::default(),
            ban: Default::default(),
            repeat: Default::default(),
            seed: None,
        },
        mask: None,
        checkpoints: vec![],
        images: vec![],
        end: vec![],
        events: channel().0,
    };
    assert!(work(&generate));
    flag.store(true, Ordering::SeqCst);
    assert!(work(&generate));
}

fn reply(tx: Sender<Result<()>>, r: Result<()>) {
    let _ = tx.send(r);
}

/// An event of the engine as the handle's; a checkpoint is also noted in `saved`.
fn gen_event(ev: Event, saved: &mut Vec<(String, u64)>) -> GenEvent {
    match ev {
        Event::Token(t) => GenEvent::Token(t),
        Event::Progress(a, b) => GenEvent::Progress(a, b),
        Event::Checkpoint(n, b) => {
            saved.push((n.clone(), b));
            GenEvent::Checkpoint(n, b)
        }
    }
}

/// What a generation ended with, as the handle reports it (the draft's counters are printed).
fn end_of(reason: Reason, st: Stats, saved: Vec<(String, u64)>) -> End {
    if st.cycles > 0 {
        let n = st.cycles as f64;
        eprintln!(
            "muse drafts: {} passes, {:.2} accepted per pass, {} with a lookup chain, per pass {:.1} ms draft, {:.1} ms verify, {:.1} ms context; {:.1} ms per token",
            st.cycles,
            st.accepted as f64 / n,
            st.chained,
            st.draft_s / n * 1e3,
            st.verify_s / n * 1e3,
            st.context_s / n * 1e3,
            st.decode_s / st.generated.max(1) as f64 * 1e3
        );
    }
    let reason = match reason {
        Reason::Eos => EndReason::Eos,
        Reason::Length => EndReason::Length,
        Reason::Loop => EndReason::Loop,
        Reason::Cancelled => EndReason::Cancelled,
    };
    End {
        reason,
        n_prompt: st.prompt,
        n_gen: st.generated,
        prefill_s: st.prefill_s,
        decode_s: st.decode_s,
        context: st.context,
        mtp_cycles: st.cycles,
        mtp_drafted: 0,
        mtp_accepted: st.accepted,
        checkpoints: saved,
    }
}

impl MuseWorker {
    /// The sampler of a request, and the drafts per cycle it runs with.
    fn sampler(&self, s: &Sampling, mask: Option<Box<dyn TokenMask>>) -> (Sampler, usize) {
        let opts = SampleOpts {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            presence_penalty: s.presence_penalty,
            seed: s.seed,
            ban: s.ban.ids.clone(),
            ban_once: s.ban.once,
            repeat: s.repeat,
        };
        let sampler = Sampler::new(opts).with_mask(mask).with_texts(self.texts.clone());
        // (only a mask makes the generation plain decode steps: the repetition guard, bans and the presence penalty judge each row of
        // a verify pass with the history of its own branch)
        let drafts = if sampler.plain() { 0 } else { self.drafts };
        (sampler, drafts)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate(
        &mut self,
        from: From,
        ids: &[u32],
        max_new: u32,
        s: &Sampling,
        mask: Option<Box<dyn TokenMask>>,
        checkpoints: &[(usize, String)],
        pictures: &[Inject],
        end: &[u32],
        cancel: &AtomicBool,
        events: &Sender<Ev>,
    ) -> Result<End> {
        let (mut sampler, drafts) = self.sampler(s, mask);
        let mut saved = Vec::new();
        let (reason, st) = self.engine.generate(
            from == From::Snap,
            ids,
            max_new as usize,
            drafts,
            end,
            checkpoints,
            pictures,
            &mut sampler,
            cancel,
            &mut |ev| {
                let _ = events.send(Ev::E(gen_event(ev, &mut saved)));
            },
        )?;
        if reason == Reason::Cancelled {
            cancel.store(false, Ordering::SeqCst);
        }
        Ok(end_of(reason, st, saved))
    }

    /// Work units of sequence `seq`'s generation within `quota` (its `prefill_rows` is not used: a prompt is read in
    /// the passes the model plans, so that its numbers do not depend on the turns).
    fn run(&mut self, seq: usize, quota: &Quota, events: &Sender<Ev>) -> Result<RunOut> {
        self.engine.select(seq)?;
        let mut job = self.jobs[seq]
            .take()
            .ok_or_else(|| crate::device::gpu::Error(format!("no generation on sequence {seq}")))?;
        let mut units = 0;
        let out = loop {
            if quota.cancel {
                break RunOut::Done(self.end(&mut job));
            }
            let Job { task, saved } = &mut job;
            let step = self.engine.unit(task, &mut |ev| {
                let _ = events.send(Ev::E(gen_event(ev, saved)));
            });
            match step {
                Ok(Step::More) => {}
                Ok(Step::Done(_)) => break RunOut::Done(self.end(&mut job)),
                Ok(Step::Blocked(need)) => break RunOut::Blocked { need },
                Err(e) => return Err(e),
            }
            units += 1;
            if (quota.units > 0 && units >= quota.units)
                || quota.yield_flag.as_ref().is_some_and(|f| f.load(Ordering::Relaxed))
            {
                break RunOut::Yield;
            }
        };
        if !matches!(out, RunOut::Done(_)) {
            self.jobs[seq] = Some(job);
        }
        Ok(out)
    }

    /// One merged pass over the generations of `seqs` (see [`crate::backend::MetalBackend::run_merged`]).
    fn run_merged(&mut self, seqs: &[usize], events: &Sender<Ev>) -> Result<Vec<RunOut>> {
        let mut jobs = Vec::with_capacity(seqs.len());
        for &q in seqs {
            let j = self.jobs.get_mut(q).and_then(Option::take);
            let j = j.ok_or_else(|| crate::device::gpu::Error(format!("no generation on sequence {q}")));
            match j {
                Ok(j) => jobs.push(j),
                Err(e) => {
                    // (the others go back as they were)
                    for (&q, j) in seqs.iter().zip(jobs) {
                        self.jobs[q] = Some(j);
                    }
                    return Err(e);
                }
            }
        }
        let steps = {
            let mut parts: Vec<(usize, &mut Task)> =
                seqs.iter().copied().zip(jobs.iter_mut().map(|j| &mut j.task)).collect();
            self.engine.merged(&mut parts, &mut |q, ev| {
                let _ = events.send(Ev::Seq(q, gen_event(ev, &mut Vec::new())));
            })?
        };
        let mut out = Vec::with_capacity(seqs.len());
        for ((&q, mut job), step) in seqs.iter().zip(jobs).zip(steps) {
            out.push(match step {
                Step::More => RunOut::Yield,
                Step::Blocked(need) => RunOut::Blocked { need },
                Step::Done(_) => {
                    self.engine.select(q)?;
                    RunOut::Done(self.end(&mut job))
                }
            });
            if matches!(out.last(), Some(RunOut::Yield | RunOut::Blocked { .. })) {
                self.jobs[q] = Some(job);
            }
        }
        Ok(out)
    }

    /// The end of a generation of the selected sequence (cancelled when it had not ended).
    fn end(&mut self, job: &mut Job) -> End {
        let (reason, st) = self.engine.finish(&mut job.task);
        end_of(reason, st, std::mem::take(&mut job.saved))
    }

    /// The rows of the pictures of a prompt, placed at their runs of the image token in `ids`. The tower is opened for the pictures
    /// that are not kept and retained only on large Macs with room to spare. `cancel` stops between
    /// and inside pictures (None). Progress counts the pictures' tokens.
    fn pictures(
        &mut self,
        ids: &[u32],
        images: &[(Arc<ImageSource>, usize)],
        cancel: &AtomicBool,
        events: &Sender<Ev>,
    ) -> Result<Option<Vec<Inject>>> {
        if images.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let token = self.engine.model.cfg.image_token;
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for (i, &t) in ids.iter().enumerate() {
            match runs.last_mut() {
                Some((a, n)) if t == token && *a + *n == i => *n += 1,
                _ if t == token => runs.push((i, 1)),
                _ => {}
            }
        }
        let want: Vec<usize> =
            images.iter().map(|(im, ord)| (im.grid.h * im.grid.w / 4).saturating_sub(*ord)).collect();
        if runs.iter().map(|r| r.1).collect::<Vec<_>>() != want {
            return Err(crate::device::gpu::Error(format!(
                "the prompt's runs of the image token ({:?}) do not match the images ({want:?} rows)",
                runs.iter().map(|r| r.1).collect::<Vec<_>>()
            )));
        }
        let total: usize = images.iter().map(|(im, _)| im.grid.h * im.grid.w / 4).sum();
        let (mut done, mut tower, mut out) = (0usize, self.tower.take(), Vec::new());
        let progress = self.engine.model.progress.clone();
        for ((im, ord), &(at, count)) in images.iter().zip(&runs) {
            let tokens = im.grid.h * im.grid.w / 4;
            let rows = match self.kept.iter().position(|k| k.0 == im.digest) {
                Some(i) => {
                    let k = self.kept.remove(i);
                    self.kept.push(k.clone());
                    k.1
                }
                None => {
                    let t = Instant::now();
                    if tower.is_none() {
                        let gpu = self.engine.model.gpu.share();
                        tower = Some(Tower::open(&gpu, &self.vision_dir, Precision::Codes)?);
                    }
                    let patches = MusePatches::from_source_patches(&im.patches()?)?;
                    let (before, sender) = (done, events.clone());
                    let mut step = |blocks: usize, all: usize| {
                        let now = before + tokens * blocks / all;
                        progress.store(now, Ordering::Relaxed);
                        let _ = sender.send(Ev::E(GenEvent::Progress(now, total)));
                    };
                    let Some(rows) = tower.as_ref().expect("opened above").run_steps(&patches, cancel, &mut step)?
                    else {
                        progress.store(0, Ordering::Relaxed);
                        drop(tower.take());
                        self.engine.model.gpu.sync_residency();
                        return Ok(None);
                    };
                    eprintln!("image part: {tokens} tokens in {:.2} s", t.elapsed().as_secs_f64());
                    self.kept.push((im.digest, rows.clone()));
                    while self.kept.len() > KEPT_IMAGES
                        || self.kept.iter().map(|k| k.1.rows * 6656 * 2).sum::<usize>() > KEPT_BYTES
                            && self.kept.len() > 1
                    {
                        self.kept.remove(0);
                    }
                    rows
                }
            };
            done += tokens;
            out.push(Inject { rows: rows.buf, at, src: *ord, count });
        }
        progress.store(0, Ordering::Relaxed);
        if tower.is_some() {
            let gpu = self.gpu();
            if keep_tower(
                crate::device::mlock::sysctl_u64("hw.memsize"),
                crate::device::gpu::recommended_working_set(),
                gpu.allocated_bytes(),
            ) {
                self.tower = tower;
            } else {
                drop(tower);
            }
            self.gpu().sync_residency();
        }
        Ok(Some(out))
    }
}

/// Allocated bytes already include the tower. Leave room for scratch and text passes.
fn keep_tower(physical: Option<u64>, working_set: Option<u64>, allocated: u64) -> bool {
    physical.is_some_and(|p| p >= 48 << 30)
        && working_set.is_some_and(|w| w.saturating_sub(allocated) >= crate::device::mlock::HEADROOM)
}

#[test]
fn tower_requires_large_memory_and_metal_headroom() {
    let keep = |gb, used| keep_tower(Some(gb << 30), Some(38 << 30), used << 30);
    for gb in [24u64, 32, 36] {
        assert!(!keep(gb, 16u64));
    }
    for gb in [48, 64, 128] {
        assert!(keep(gb, 35));
        assert!(!keep(gb, 36));
    }
    assert!(!keep_tower(None, Some(38 << 30), 0));
    assert!(!keep_tower(Some(64 << 30), None, 0));
}
