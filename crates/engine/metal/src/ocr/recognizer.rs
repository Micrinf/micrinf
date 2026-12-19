//! The recognizer: images and prompts in, token ids out. Each job's image goes through the tower and projector, its
//! prompt (with one pad token per image row, ids made by the caller's tokenizer) through the language model's
//! prefill into a cache slot, and the jobs in the slots decode together, one row each, until each ends or is cut; a
//! slot that is free takes the next job (continuous batching, the largest images first).
use std::path::Path;
use std::time::Instant;

use micrinf_engine_common::{
    ocr::{positions, EOS_ID, IMAGE_PAD_ID, LM_H},
    vision::Patches,
};

use super::{
    lm::{DecodeRow, LmWeights, PAGE},
    trace::Trace,
    Lm, VisionTower,
};
use crate::device::gpu::{Error, Gpu, Result};
use crate::vision::TowerPending;
use crate::weights::npy::f16_to_f32;

/// The largest prompt: an image of the model's limit (1,280 rows) and its text.
pub const MAX_PROMPT: usize = 1536;

/// One recognition: the patches of an image and the prompt's token ids (`ocr::prompt_text` tokenized: the image's rows
/// are as many `IMAGE_PAD_ID` as the patches make).
pub struct Job<'a> {
    pub patches: &'a Patches,
    pub prompt: Vec<u32>,
}

/// What the job cost (wall clock of this process; the GPU may be shared, so treat as rough).
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub image_tokens: usize,
    pub tower_ms: f64,
    pub prefill_ms: f64,
    pub new_tokens: usize,
}

pub struct Answer {
    /// the generated ids without the end token
    pub tokens: Vec<u32>,
    /// the answer ended at the token limit, not at the end token
    pub cut: bool,
    pub stats: Stats,
}

pub struct Recognizer {
    tower: VisionTower,
    lm: Lm,
    slots: usize,
    max_new: usize,
    draft: usize,
    /// the image towers of the next jobs run on a queue of their own while the others decode (on by default; `MICRINF_OCR_OVERLAP=0` turns it off)
    overlap: bool,
    /// how many jobs' towers run ahead (`MICRINF_OCR_AHEAD`, default 2)
    ahead: usize,
    /// a handle on the device, to read its allocation (`--stats`)
    gpu: Gpu,
    /// the most bytes the device had allocated at the points of a run where buffers are added (`--stats`)
    peak: std::cell::Cell<u64>,
    /// the tests: a folder that gets the language model's input of every job (see `set_prefill_dump`)
    dump: Option<(std::path::PathBuf, usize)>,
}

/// Rows of one decode step that speculation fills up to: the few-rows kernels cost the same for 1 to 4 rows (7 to 8 ms a
/// step) and twice that for 5 to 16, so a longer draft costs more than it saves. The numbers of a row do not depend on
/// the kernel's size, so the text is that of plain decoding at any number of sequences.
const STEP_ROWS: usize = 4;
/// Tokens of the sequence's own text that must match before the text after them is proposed.
const MATCH: [usize; 2] = [3, 2];
/// The default longest draft per sequence and step: a step stays at `ROWS` rows (one sequence: the draft is 3).
pub const DRAFT: usize = 3;

/// Time of the decode steps of the last [`Recognizer::recognize`] call.
#[derive(Clone, Copy, Debug, Default)]
pub struct DecodeStats {
    pub steps: usize,
    pub ms: f64,
    /// tokens proposed from the text so far, and those the model confirmed
    pub drafted: usize,
    pub accepted: usize,
    /// steps in which a sequence waited for a free cache page, jobs started over because all waited, and answers
    /// ended early because one job alone needs more than the whole pool (an answer then differs: tell the user)
    pub waits: usize,
    pub restarts: usize,
    pub pool_cuts: usize,
}

/// The tokens that followed the last earlier occurrence of the text's end (the last 3, else the last 2 tokens), at most
/// `want` of them: tables and lists repeat their own words.
pub fn propose(text: &[u32], want: usize) -> Vec<u32> {
    for n in MATCH {
        if want == 0 || text.len() <= n {
            continue;
        }
        let key = &text[text.len() - n..];
        if let Some(at) = (0..text.len() - n).rev().find(|&i| &text[i..i + n] == key) {
            let from = at + n;
            return text[from..text.len().min(from + want)].to_vec();
        }
    }
    Vec::new()
}

impl Recognizer {
    /// Opens the model folder `dir`; up to `slots` jobs decode together, each answer up to `max_new` tokens. The
    /// jobs' caches share `cache_pages` pages of 128 positions (2.3 MB each, all layers); a job starts when its
    /// prompt fits, a sequence that finds no page when it grows waits for one (if all wait, the youngest starts over), and
    /// a job that alone needs more than the pool ends cut (counted in `DecodeStats::pool_cuts`).
    pub fn open(gpu: &Gpu, dir: &Path, slots: usize, max_new: usize, cache_pages: usize) -> Result<Recognizer> {
        Recognizer::open_with(gpu, dir, slots, max_new, cache_pages, false, false)
    }

    /// As [`Recognizer::open`]; `int8`: the language model's linears are 8-bit (see [`Lm::open_with`]); `tower_int8`: the
    /// image tower's products run as INT8 x INT8 (see [`VisionTower::open_with`]).
    pub fn open_with(
        gpu: &Gpu,
        dir: &Path,
        slots: usize,
        max_new: usize,
        cache_pages: usize,
        int8: bool,
        tower_int8: bool,
    ) -> Result<Recognizer> {
        let mode = if int8 { LmWeights::Int8 } else { LmWeights::Fp16 };
        Recognizer::open_mode(gpu, dir, slots, max_new, cache_pages, mode, tower_int8)
    }

    /// As [`Recognizer::open`] with the choice of the language model's weights ([`LmWeights`]); `tower_int8`: the image
    /// tower's products run as INT8 x INT8 (see [`VisionTower::open_with`]).
    pub fn open_mode(
        gpu: &Gpu,
        dir: &Path,
        slots: usize,
        max_new: usize,
        cache_pages: usize,
        mode: LmWeights,
        tower_int8: bool,
    ) -> Result<Recognizer> {
        let overlap = std::env::var("MICRINF_OCR_OVERLAP").as_deref() != Ok("0");
        let ahead = std::env::var("MICRINF_OCR_AHEAD").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let tower_gpu = if overlap { gpu.share_new_queue()? } else { gpu.share() };
        let tower = VisionTower::open_with(&tower_gpu, dir, tower_int8)?;
        let lm = Lm::open_mode(gpu, dir, slots, MAX_PROMPT + max_new, MAX_PROMPT, cache_pages, mode)?;
        Ok(Recognizer {
            tower,
            lm,
            slots,
            max_new,
            draft: DRAFT,
            overlap,
            ahead,
            gpu: gpu.share(),
            peak: std::cell::Cell::new(0),
            dump: None,
        })
    }

    /// The most bytes the device had allocated while this recognizer read (sampled before each step and after the towers
    /// are committed ahead; the towers' scratch is allocated when they are submitted).
    pub fn peak_allocated_bytes(&self) -> u64 {
        self.sample();
        self.peak.get()
    }

    fn sample(&self) {
        self.peak.set(self.peak.get().max(self.gpu.allocated_bytes()));
    }

    /// For the tests: writes the language model's input of every job to `dir` as `<n>.bin` (rows as u32, then the rows'
    /// 1,024 floats each, then 3 positions as i32 each), to run other weights on the same prompts.
    pub fn set_prefill_dump(&mut self, dir: Option<std::path::PathBuf>) {
        self.dump = dir.map(|d| (d, 0));
    }

    /// For measuring the 8-bit model: `legacy` makes prefills copy each matrix to FP16 and steps of 5 to 16 rows use the
    /// ALU few-rows kernel (how it was before the NAX products).
    pub fn set_int8_legacy(&self, legacy: bool) {
        self.lm.set_int8_direct(!legacy);
        self.lm.set_int8_wide(!legacy);
    }

    /// The longest draft per sequence and step (0: plain decoding). A draft is checked by the same step that decodes: its
    /// tokens are extra rows of the sequence at the next positions, and the answer is the one plain greedy decoding gives.
    pub fn set_draft(&mut self, tokens: usize) {
        self.draft = tokens;
    }

    /// Runs `jobs` and returns their answers in order with the time of the decode steps. At most `slots` jobs decode
    /// together; whenever one ends its slot takes the next waiting job (the largest image first, whose answer is
    /// likely the longest), so the step's rows stay full until the queue is empty.
    pub fn recognize(&mut self, jobs: &[Job]) -> Result<(Vec<Answer>, DecodeStats)> {
        struct Live {
            job: usize,
            out: Vec<u32>,
            n: usize,
            delta: i32,
            done: bool,
            cut: bool,
            /// the order of starting: a restarted job is the youngest
            age: usize,
            stats: Stats,
        }
        // (a call that ended with an error left its sequences' pages in their slots)
        (0..self.slots).for_each(|s| self.lm.release(s));
        let mut order: Vec<usize> = (0..jobs.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(jobs[i].prompt.len()));
        let mut queue: std::collections::VecDeque<usize> = order.into();
        let (mut age, mut waiting) = (0usize, false);
        let mut answers: Vec<Option<Answer>> = (0..jobs.len()).map(|_| None).collect();
        let mut dec = DecodeStats::default();
        let mut slots: Vec<Option<Live>> = (0..self.slots).map(|_| None).collect();
        let mut trace = Trace::from_env();
        // towers committed ahead for the first jobs of the queue, in its order (overlap mode)
        let mut ahead: std::collections::VecDeque<TowerPending> = std::collections::VecDeque::new();
        loop {
            self.sample();
            // fill the free slots, unless a sequence waits for a page: the pages that come free are its
            for (slot, cell) in slots.iter_mut().enumerate() {
                if cell.is_none() && !waiting {
                    let Some(&i) = queue.front() else { break };
                    // the prompt's pages and one more must be free; if others hold the pages, wait for them
                    let need = jobs[i].prompt.len().div_ceil(PAGE) + 1;
                    if self.lm.free_pages() < need {
                        if self.lm.free_pages() + 1 >= self.lm.total_pages() {
                            return Err(Error(format!(
                                "cache: {} pages cannot hold a prompt of {}",
                                need - 1,
                                jobs[i].prompt.len()
                            )));
                        }
                        break;
                    }
                    // a restarted job (pushed behind the others) has no tower ahead: `ahead` covers the front only
                    let pre = if self.overlap {
                        self.top_up(&mut ahead, jobs, &queue, &mut trace)?;
                        ahead.pop_front()
                    } else {
                        None
                    };
                    queue.pop_front();
                    if self.overlap {
                        self.top_up(&mut ahead, jobs, &queue, &mut trace)?;
                    }
                    age += 1;
                    let (tok, n, delta, stats) = self.start(slot, &jobs[i], pre, &mut trace)?;
                    let done = tok == EOS_ID;
                    *cell = Some(Live {
                        job: i,
                        out: if done { vec![] } else { vec![tok] },
                        n,
                        delta,
                        done,
                        cut: false,
                        age,
                        stats,
                    });
                }
            }
            // retire the ended
            for (slot, cell) in slots.iter_mut().enumerate() {
                if let Some(l) = cell {
                    if !l.done && l.out.len() >= self.max_new {
                        l.done = true;
                        l.cut = true;
                    }
                    if l.done {
                        self.lm.release(slot);
                        let mut l = cell.take().unwrap();
                        l.stats.new_tokens = l.out.len();
                        answers[l.job] = Some(Answer { tokens: l.out, cut: l.cut, stats: l.stats });
                    }
                }
            }
            let active: Vec<usize> = (0..slots.len()).filter(|&i| slots[i].is_some()).collect();
            if active.is_empty() {
                if queue.is_empty() {
                    break;
                }
                // (nothing holds a page any more: the next job may start)
                waiting = false;
                continue;
            }
            // the pages this step's first rows need, given to the oldest sequences first; a sequence that finds
            // none waits (keeps its pages, sits out the step) and no job starts meanwhile
            let base_of = |l: &Live| l.n + l.out.len() - 1;
            let need_of = |q: usize, l: &Live| (base_of(l) + 1).div_ceil(PAGE).saturating_sub(self.lm.held_pages(q));
            let mut by_age = active.clone();
            by_age.sort_by_key(|&q| slots[q].as_ref().unwrap().age);
            let mut free = self.lm.free_pages();
            let mut run = Vec::new();
            let mut base_need = Vec::new();
            for &q in &by_age {
                let need = need_of(q, slots[q].as_ref().unwrap());
                if need <= free {
                    free -= need;
                    run.push(q);
                    base_need.push(need);
                }
            }
            waiting = run.len() < active.len();
            if waiting {
                dec.waits += 1;
            }
            if run.is_empty() {
                if active.len() == 1 {
                    // alone and still without a page: it needs more than the whole pool
                    let l = slots[active[0]].as_mut().unwrap();
                    l.done = true;
                    l.cut = true;
                    dec.pool_cuts += 1;
                } else {
                    // all wait for each other: the youngest starts over later with the pages it gives back
                    let q = *by_age.last().unwrap();
                    let l = slots[q].take().unwrap();
                    self.lm.release(q);
                    queue.push_back(l.job);
                    dec.restarts += 1;
                }
                continue;
            }
            let active = run;
            let mut spare = free;
            // one row per sequence, and while the step has room, the proposed tokens as more rows of it
            let mut room = STEP_ROWS.saturating_sub(active.len());
            let mut rows: Vec<DecodeRow> = Vec::new();
            let mut drafts: Vec<Vec<u32>> = vec![Vec::new(); slots.len()];
            for (k, &seq) in active.iter().enumerate() {
                let l = slots[seq].as_ref().unwrap();
                let share = room / (active.len() - k);
                let left = self.max_new.saturating_sub(l.out.len() + 1);
                let mut d = propose(&l.out, self.draft.min(share).min(left));
                d.truncate((self.lm.maxlen() - 1).saturating_sub(l.n + l.out.len() - 1));
                let base = base_of(l);
                let held = self.lm.held_pages(seq);
                let extra = |d: &Vec<u32>| (base + 1 + d.len()).div_ceil(PAGE).saturating_sub(held) - base_need[k];
                while extra(&d) > spare {
                    d.pop();
                }
                spare -= extra(&d);
                room -= d.len();
                for (i, token) in std::iter::once(*l.out.last().unwrap()).chain(d.iter().copied()).enumerate() {
                    let cache_pos = base + i;
                    rows.push(DecodeRow { seq, token, cache_pos, rope_pos: cache_pos as i32 + l.delta });
                }
                drafts[seq] = d;
            }
            if self.overlap {
                self.top_up(&mut ahead, jobs, &queue, &mut trace)?;
            }
            let t = Instant::now();
            let next = self.lm.decode(&rows)?;
            dec.ms += t.elapsed().as_secs_f64() * 1e3;
            if let Some(tr) = &mut trace {
                tr.add('D', t, Instant::now(), self.lm.last_gpu_ms());
            }
            dec.steps += 1;
            let mut at = 0;
            for &seq in &active {
                let d = &drafts[seq];
                let l = slots[seq].as_mut().unwrap();
                dec.drafted += d.len();
                let mut j = 0;
                loop {
                    let tok = next[at + j].0;
                    if tok == EOS_ID {
                        l.done = true;
                        break;
                    }
                    l.out.push(tok);
                    if l.out.len() >= self.max_new || j >= d.len() || d[j] != tok {
                        break;
                    }
                    dec.accepted += 1;
                    j += 1;
                }
                at += d.len() + 1;
            }
        }
        if let Some(tr) = &trace {
            tr.write();
        }
        Ok((answers.into_iter().map(|a| a.expect("every job has an answer")).collect(), dec))
    }

    /// Tower, projector and prefill of one job into cache slot `slot`: the first token, the prompt length, the rope
    /// offset of the text after the image, and the costs so far.
    fn start(
        &mut self,
        slot: usize,
        job: &Job,
        pre: Option<TowerPending>,
        trace: &mut Option<Trace>,
    ) -> Result<(u32, usize, i32, Stats)> {
        let mut stats = Stats { prompt_tokens: job.prompt.len(), ..Stats::default() };
        let t = Instant::now();
        let rows = match pre {
            Some(p) => {
                let (rows, gpu) = self.tower.finish(p)?;
                stats.tower_ms = gpu * 1e3;
                if let Some(tr) = trace {
                    tr.add('W', t, Instant::now(), gpu * 1e3);
                }
                rows
            }
            None => {
                let rows = self.tower.run(job.patches)?;
                stats.tower_ms = t.elapsed().as_secs_f64() * 1e3;
                if let Some(tr) = trace {
                    tr.add('T', t, Instant::now(), stats.tower_ms);
                }
                rows
            }
        };
        let t_host = Instant::now();
        stats.image_tokens = rows.rows;
        let pads = job.prompt.iter().filter(|&&t| t == IMAGE_PAD_ID).count();
        let first =
            job.prompt.iter().position(|&t| t == IMAGE_PAD_ID).ok_or_else(|| Error("prompt: no image pads".into()))?;
        if pads != rows.rows || job.prompt[first..first + pads].iter().any(|&t| t != IMAGE_PAD_ID) {
            return Err(Error(format!("prompt: {pads} pads for an image of {} rows", rows.rows)));
        }
        if job.prompt.len() > MAX_PROMPT {
            return Err(Error(format!("prompt: {} tokens (at most {MAX_PROMPT})", job.prompt.len())));
        }
        let img = rows.buf.to_vec::<u16>();
        let mut embeds = Vec::with_capacity(job.prompt.len() * LM_H);
        let mut k = 0;
        for &t in &job.prompt {
            if t == IMAGE_PAD_ID {
                embeds.extend(img[k * LM_H..][..LM_H].iter().map(|&h| f16_to_f32(h)));
                k += 1;
            } else {
                embeds.extend(self.lm.embedding(t));
            }
        }
        let (h, w) = job.patches.grid.merged();
        let pos = positions(first, h, w, job.prompt.len() - first - pads);
        if let Some((dir, n)) = &mut self.dump {
            let mut bytes = (job.prompt.len() as u32).to_le_bytes().to_vec();
            bytes.extend(embeds.iter().flat_map(|v| v.to_le_bytes()));
            bytes.extend(pos.pos.iter().flatten().flat_map(|v| v.to_le_bytes()));
            std::fs::create_dir_all(&*dir)?;
            std::fs::write(dir.join(format!("{n}.bin")), bytes)?;
            *n += 1;
        }
        let t = Instant::now();
        if let Some(tr) = trace {
            tr.add('H', t_host, t, 0.0);
        }
        let (tok, _) = self.lm.prefill(slot, &embeds, &pos.pos)?;
        stats.prefill_ms = t.elapsed().as_secs_f64() * 1e3;
        if let Some(tr) = trace {
            tr.add('P', t, Instant::now(), self.lm.last_gpu_ms());
        }
        Ok((tok, job.prompt.len(), pos.rope_delta, stats))
    }

    /// Commits the towers of the next jobs of `queue` (at most `self.ahead` of them) on the tower's own queue.
    fn top_up(
        &self,
        ahead: &mut std::collections::VecDeque<TowerPending>,
        jobs: &[Job],
        queue: &std::collections::VecDeque<usize>,
        trace: &mut Option<Trace>,
    ) -> Result<()> {
        while ahead.len() < self.ahead && ahead.len() < queue.len() {
            let t = Instant::now();
            ahead.push_back(self.tower.submit(jobs[queue[ahead.len()]].patches)?);
            self.sample();
            if let Some(tr) = trace {
                tr.add('S', t, Instant::now(), 0.0);
            }
        }
        Ok(())
    }
}
