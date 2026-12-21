//! Sampling from the engine's logits on the CPU: temperature, top-k, top-p, presence penalty, banned tokens, and the
//! acceptance rule of speculative sampling for a deterministic draft.

use crate::backend::TokenMask;
use crate::qwen4::run::repeat::{History, Repeat};
use crate::qwen4::run::TokenBytes;

#[derive(Debug, Clone, PartialEq)]
pub struct SampleOpts {
    /// 0 = greedy
    pub temperature: f32,
    pub top_p: f32,
    /// 0 = off
    pub top_k: u32,
    pub presence_penalty: f32,
    pub seed: Option<u64>,
    /// never produced (EOS is never banned by the caller)
    pub ban: Vec<u32>,
    /// allowed until it is generated, banned after (the end of the reasoning)
    pub ban_once: Option<u32>,
    /// repetition guard (DRY penalty, loop stop); needs the token texts to see anything
    pub repeat: Repeat,
}

impl Default for SampleOpts {
    fn default() -> Self {
        SampleOpts {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            seed: None,
            ban: vec![],
            ban_once: None,
            repeat: Repeat::default(),
        }
    }
}

pub struct Sampler {
    pub opts: SampleOpts,
    rng: u64,
    seen: std::collections::HashSet<u32>,
    /// constrained decoding: the bitmap of the tokens allowed next (taken from the mask after each token)
    mask: Option<Box<dyn TokenMask>>,
    allowed: Option<Vec<u32>>,
    /// repetition guard: the response so far, the token texts, and the DRY penalties of the next token
    history: Option<History>,
    texts: Option<TokenBytes>,
}

/// A filtered distribution: (token, probability), most probable first, summing to 1.
pub type Dist = Vec<(u32, f32)>;

impl Sampler {
    pub fn new(opts: SampleOpts) -> Sampler {
        let rng = opts.seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
        });
        let history = opts.repeat.on().then(History::default);
        Sampler { opts, rng, seen: Default::default(), mask: None, allowed: None, history, texts: None }
    }

    /// Constrains the tokens to those the mask allows (it sees every token generated: [`Sampler::note`]).
    pub fn with_mask(mut self, mask: Option<Box<dyn TokenMask>>) -> Sampler {
        self.mask = mask;
        self.refresh();
        self
    }

    /// The text of every token id, for the repetition guard.
    pub fn with_texts(mut self, texts: Option<TokenBytes>) -> Sampler {
        self.texts = texts;
        self
    }

    /// A mask allows tokens by what was generated, one at a time, and a draft's rows cannot know that: only a
    /// constrained generation runs plain decode steps. The repetition guard, bans and the presence penalty judge a row
    /// with the history of its own path ([`Sampler::pick_after`]), so drafts work with them.
    pub fn plain(&self) -> bool {
        self.mask.is_some()
    }

    /// The response ended in a loop ([`Repeat::loop_stop`]).
    pub fn looped(&self) -> bool {
        let r = &self.opts.repeat;
        r.loop_stop > 0 && self.history.as_ref().is_some_and(|h| h.looped(r.loop_stop).is_some())
    }

    fn refresh(&mut self) {
        self.allowed = self.mask.as_mut().and_then(|m| m.allowed().map(|a| a.to_vec()));
    }

    pub fn greedy(&self) -> bool {
        self.opts.temperature <= 0.0
    }

    /// The token was emitted (presence penalty).
    pub fn note(&mut self, tok: u32) {
        if self.opts.presence_penalty != 0.0 {
            self.seen.insert(tok);
        }
        if self.opts.ban_once == Some(tok) {
            self.opts.ban.push(tok);
            self.opts.ban_once = None;
        }
        if let Some(m) = self.mask.as_mut() {
            m.push(tok);
        }
        if let Some(h) = self.history.as_mut() {
            let text: &[u8] = self.texts.as_ref().and_then(|t| t.0.get(tok as usize)).map_or(&[], |v| v.as_slice());
            h.push(tok, text);
        }
        self.refresh();
    }

    /// A uniform number in [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    fn text(&self, tok: u32) -> &[u8] {
        self.texts.as_ref().and_then(|t| t.0.get(tok as usize)).map_or(&[], |v| v.as_slice())
    }

    /// The logits of the row after the response so far and the tokens of `path` (a draft's branch: the tokens before the row
    /// that are not generated yet, the anchor excluded as it is in the history): bans, the presence penalty and the DRY
    /// penalty as plain decoding would apply them with those tokens generated.
    fn adjusted_for(&self, logits: &[f32], path: &[u32]) -> Vec<f32> {
        let mut l = logits.to_vec();
        if let Some(a) = &self.allowed {
            for (t, x) in l.iter_mut().enumerate() {
                if a.get(t / 32).is_none_or(|w| w >> (t % 32) & 1 == 0) {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        if let Some(h) = &self.history {
            let drafts: Vec<(u32, &[u8])> = path.iter().map(|&t| (t, self.text(t))).collect();
            for (t, p) in h.penalties(&self.opts.repeat, &drafts) {
                if let Some(x) = l.get_mut(t as usize) {
                    *x -= p;
                }
            }
        }
        for &b in self.opts.ban.iter().chain(self.opts.ban_once.filter(|o| path.contains(o)).iter()) {
            if let Some(x) = l.get_mut(b as usize) {
                *x = f32::NEG_INFINITY;
            }
        }
        if self.opts.presence_penalty != 0.0 {
            let mut all: std::collections::HashSet<u32> = self.seen.clone();
            all.extend(path);
            for t in all {
                l[t as usize] -= self.opts.presence_penalty;
            }
        }
        l
    }

    /// The next token: the argmax (greedy) or a sample.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        self.pick_after(logits, &[])
    }

    /// The token of a row of a verify pass whose branch holds the not yet generated tokens `path` before it.
    pub fn pick_after(&mut self, logits: &[f32], path: &[u32]) -> u32 {
        if self.greedy() {
            let l = self.adjusted_for(logits, path);
            let mut best = 0;
            for (i, &x) in l.iter().enumerate() {
                if x > l[best] {
                    best = i;
                }
            }
            return best as u32;
        }
        let d = self.dist_after(logits, path);
        self.draw(&d)
    }

    /// The sampling distribution of a row (temperature, top-k, then top-p).
    pub fn dist(&self, logits: &[f32]) -> Dist {
        self.dist_after(logits, &[])
    }

    /// The distribution of a row of a verify pass after the branch `path` (see [`Sampler::pick_after`]).
    pub fn dist_after(&self, logits: &[f32], path: &[u32]) -> Dist {
        let l = self.adjusted_for(logits, path);
        let t = self.opts.temperature.max(1e-4);
        let k = if self.opts.top_k == 0 { 256 } else { (self.opts.top_k as usize).min(l.len()) };
        // the k best, by a threshold pass (cheap: one scan, a small sorted list)
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        let mut floor = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > floor || best.len() < k {
                let at = best.partition_point(|&(_, b)| b >= v);
                best.insert(at, (i as u32, v));
                if best.len() > k {
                    best.pop();
                }
                if best.len() == k {
                    floor = best[k - 1].1;
                }
            }
        }
        let max = best[0].1;
        let mut p: Vec<(u32, f32)> = best.iter().map(|&(i, v)| (i, ((v - max) / t).exp())).collect();
        let z: f32 = p.iter().map(|x| x.1).sum();
        p.iter_mut().for_each(|x| x.1 /= z);
        if self.opts.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = p.len();
            for (j, x) in p.iter().enumerate() {
                acc += x.1;
                if acc >= self.opts.top_p {
                    keep = j + 1;
                    break;
                }
            }
            p.truncate(keep);
            let z: f32 = p.iter().map(|x| x.1).sum();
            p.iter_mut().for_each(|x| x.1 /= z);
        }
        p
    }

    pub fn draw(&mut self, d: &Dist) -> u32 {
        let mut u = self.next_f32();
        for &(t, p) in d {
            if u < p {
                return t;
            }
            u -= p;
        }
        d[d.len() - 1].0
    }

    /// Speculative sampling of one draft token `d` against the target's distribution of its row: Ok when the draft is
    /// accepted (probability p(d)), else the token drawn from p with `d` removed.
    pub fn verify(&mut self, dist: &Dist, d: u32) -> Result<(), u32> {
        let p = dist.iter().find(|x| x.0 == d).map_or(0.0, |x| x.1);
        if self.next_f32() < p {
            return Ok(());
        }
        let mut rest: Dist = dist.iter().copied().filter(|x| x.0 != d).collect();
        let z: f32 = rest.iter().map(|x| x.1).sum();
        if rest.is_empty() || z <= 0.0 {
            return Err(dist[0].0);
        }
        rest.iter_mut().for_each(|x| x.1 /= z);
        Err(self.draw(&rest))
    }
}
