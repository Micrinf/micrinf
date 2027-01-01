//! Sampling from the logits on the CPU: temperature, top-k, top-p, presence penalty, banned tokens, the repetition guard.
//! The Metal engine's muse/sample.rs, without token masks (the CUDA engine has no constrained decoding).
//!
//! Greedy generations without a presence penalty or a DRY penalty pick on the GPU ([`Sampler::on_gpu`]): the argmax of
//! the logits after the banned tokens' are set to -inf, the same token the CPU would pick. The others pick from the rows'
//! logits on the CPU; with the draft, a verify pass's rows are judged with the history of their own branch
//! ([`Sampler::pick_after`], [`Sampler::dist_after`]), so speculative decoding works for them too.
use crate::backend::Sampling;
use crate::run::repeat::{History, Repeat};
use crate::run::TokenBytes;

/// Most banned tokens the GPU applies (more: the CPU picks).
pub const BANS: usize = 1024;

pub struct Sampler {
    temperature: f32,
    top_p: f32,
    top_k: u32,
    presence: f32,
    repeat: Repeat,
    ban: Vec<u32>,
    ban_once: Option<u32>,
    rng: u64,
    seen: std::collections::HashSet<u32>,
    history: Option<History>,
    texts: Option<TokenBytes>,
    /// the ban list changed since the GPU's copy was written
    pub ban_changed: bool,
}

/// A filtered distribution: (token, probability), most probable first, summing to 1.
type Dist = Vec<(u32, f32)>;

impl Sampler {
    pub fn new(s: &Sampling, texts: Option<TokenBytes>) -> Sampler {
        let rng = s.seed.unwrap_or_else(|| {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(1, |d| d.as_nanos() as u64)
        });
        Sampler {
            temperature: s.temperature,
            top_p: s.top_p,
            top_k: s.top_k,
            presence: s.presence_penalty,
            repeat: s.repeat,
            ban: s.ban.ids.clone(),
            ban_once: s.ban.once,
            rng,
            seen: Default::default(),
            history: s.repeat.on().then(History::default),
            texts,
            ban_changed: true,
        }
    }

    pub fn greedy(&self) -> bool {
        self.temperature <= 0.0
    }

    /// Whether the GPU's argmax after the bans is this sampler's pick for the next token (a loop stop alone does not change
    /// the logits; the GPU applies at most [`BANS`] banned tokens).
    pub fn on_gpu(&self) -> bool {
        self.greedy() && self.presence == 0.0 && !self.repeat.dry() && self.ban.len() <= BANS
    }

    /// Whether the GPU's picks are this sampler's for every row of a verify pass whose rows hold `drafted` below the
    /// root: [`Sampler::on_gpu`], and the token banned once generated is not drafted (a row below it would ban it, the
    /// GPU's list does not).
    pub fn on_gpu_rows(&self, drafted: &[u32]) -> bool {
        self.on_gpu() && self.ban_once.is_none_or(|o| !drafted.contains(&o))
    }

    /// The tokens banned now (the GPU's list).
    pub fn banned(&self) -> &[u32] {
        &self.ban
    }

    /// The response ended in a loop ([`Repeat::loop_stop`]).
    pub fn looped(&self) -> bool {
        let r = &self.repeat;
        r.loop_stop > 0 && self.history.as_ref().is_some_and(|h| h.looped(r.loop_stop).is_some())
    }

    fn text(&self, tok: u32) -> &[u8] {
        self.texts.as_ref().and_then(|t| t.0.get(tok as usize)).map_or(&[], |v| v.as_slice())
    }

    /// The token was emitted.
    pub fn note(&mut self, tok: u32) {
        if self.presence != 0.0 {
            self.seen.insert(tok);
        }
        if self.ban_once == Some(tok) {
            self.ban.push(tok);
            self.ban_once = None;
            self.ban_changed = true;
        }
        if self.history.is_some() {
            let text = self.text(tok).to_vec();
            if let Some(h) = self.history.as_mut() {
                h.push(tok, &text);
            }
        }
    }

    /// The logits of a row after the response so far and the not yet generated tokens `path` of its branch: bans, the
    /// presence penalty and the DRY penalty as plain decoding would apply them with those tokens generated.
    fn adjusted(&self, logits: &[f32], path: &[u32]) -> Vec<f32> {
        let mut l = logits.to_vec();
        if let (Some(h), true) = (&self.history, self.repeat.dry()) {
            let drafts: Vec<(u32, &[u8])> = path.iter().map(|&t| (t, self.text(t))).collect();
            for (t, p) in h.penalties(&self.repeat, &drafts) {
                if let Some(x) = l.get_mut(t as usize) {
                    *x -= p;
                }
            }
        }
        for &b in self.ban.iter().chain(self.ban_once.filter(|o| path.contains(o)).iter()) {
            if let Some(x) = l.get_mut(b as usize) {
                *x = f32::NEG_INFINITY;
            }
        }
        if self.presence != 0.0 {
            let mut all = self.seen.clone();
            all.extend(path);
            for t in all {
                l[t as usize] -= self.presence;
            }
        }
        l
    }

    /// The next token from a row of logits: the argmax (greedy) or a sample.
    pub fn pick(&mut self, logits: &[f32]) -> u32 {
        self.pick_after(logits, &[])
    }

    /// The token of a row of a verify pass whose branch holds the not yet generated tokens `path` before it.
    pub fn pick_after(&mut self, logits: &[f32], path: &[u32]) -> u32 {
        let l = self.adjusted(logits, path);
        if self.greedy() {
            let mut best = 0;
            for (i, &x) in l.iter().enumerate() {
                if x > l[best] {
                    best = i;
                }
            }
            return best as u32;
        }
        let d = self.dist(&l);
        self.draw(&d)
    }

    /// The sampling distribution of a row of a verify pass after the branch `path`.
    pub fn dist_after(&self, logits: &[f32], path: &[u32]) -> Vec<(u32, f64)> {
        self.dist(&self.adjusted(logits, path)).into_iter().map(|(t, p)| (t, p as f64)).collect()
    }

    /// A uniform number in [0, 1) of the sampler's stream.
    pub fn uniform(&mut self) -> f64 {
        self.next_f32() as f64
    }

    /// The sampling distribution of adjusted logits (temperature, top-k, then top-p).
    fn dist(&self, l: &[f32]) -> Dist {
        let t = self.temperature.max(1e-4);
        let k = if self.top_k == 0 { 256 } else { (self.top_k as usize).min(l.len()) };
        // the k best, by a threshold pass (one scan, a small sorted list)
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
        if self.top_p < 1.0 {
            let mut acc = 0.0;
            let mut keep = p.len();
            for (j, x) in p.iter().enumerate() {
                acc += x.1;
                if acc >= self.top_p {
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

    fn next_f32(&mut self) -> f32 {
        // splitmix64
        self.rng = self.rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.rng;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    fn draw(&mut self, d: &Dist) -> u32 {
        let mut u = self.next_f32();
        for &(t, p) in d {
            if u < p {
                return t;
            }
            u -= p;
        }
        d[d.len() - 1].0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Ban;

    fn sampling(temperature: f32) -> Sampling {
        Sampling {
            temperature,
            top_p: 1.0,
            top_k: 0,
            presence_penalty: 0.0,
            script_penalty: 0.0,
            foreign: Default::default(),
            ban: Ban { ids: vec![2], once: Some(1) },
            repeat: Default::default(),
            seed: Some(7),
        }
    }

    #[test]
    fn greedy_respects_bans_and_the_once_ban() {
        let mut s = Sampler::new(&sampling(0.0), None);
        assert!(s.on_gpu());
        let l = [0.0, 3.0, 5.0, 1.0];
        assert_eq!(s.pick(&l), 1, "token 2 is banned");
        s.note(1);
        assert!(s.ban_changed && s.banned().contains(&1));
        assert_eq!(s.pick(&l), 3, "token 1 is banned once generated");
    }

    #[test]
    fn the_gpu_picks_only_what_the_cpu_would() {
        let s = Sampler::new(&sampling(0.0), None);
        assert!(s.on_gpu_rows(&[5, 6]));
        assert!(!s.on_gpu_rows(&[5, 1]), "a drafted once-banned token bans it below");
        let many = Sampling { ban: Ban { ids: (0..BANS as u32 + 1).collect(), once: None }, ..sampling(0.0) };
        assert!(!Sampler::new(&many, None).on_gpu(), "more bans than the GPU list holds");
    }

    #[test]
    fn sampling_draws_from_the_top() {
        let mut s = Sampler::new(&Sampling { top_k: 2, ..sampling(1.0) }, None);
        assert!(!s.on_gpu());
        for _ in 0..50 {
            let t = s.pick(&[9.0, 8.0, 0.0, 8.5]);
            assert!(t == 0 || t == 3);
        }
    }
}
