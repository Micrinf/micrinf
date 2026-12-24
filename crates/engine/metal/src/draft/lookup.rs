//! Prompt lookup for tree drafts ([`Lookup`]): the tokens that followed an earlier occurrence of the end of the context.
use std::collections::HashMap;

/// Tokens of an earlier occurrence that must match the end of the context.
const MIN_MATCH: usize = 8;
/// Earlier occurrences compared, the latest first, and the tokens compared of each.
const PLACES: usize = 32;
const COMPARED: usize = 64;
const NONE: u32 = u32::MAX;

/// The limit in use (None: off).
pub fn min_match() -> Option<usize> {
    match std::env::var("MICRINF_TREE_LOOKUP").ok().and_then(|v| v.parse().ok()) {
        Some(0) => None,
        Some(n) if n >= 3 => Some(n),
        _ => Some(MIN_MATCH),
    }
}

/// Prompt lookup for tree drafts: the tokens that followed an earlier occurrence of the end of the context (prompt and
/// generated text), offered to the tree builder (tree.rs) as a chain next to the draft's candidates. Its rows are
/// estimated by their own acceptance statistics (tree::AcceptModel) and verified like any other row: the output stays
/// the model's. Only an occurrence where at least [`MIN_MATCH`] tokens match is offered: with three, the next token is
/// right about half the time in a summary. Of several the longest match counts: code repeats short pieces everywhere,
/// and the latest place is often another line. MICRINF_TREE_LOOKUP: 0 turns the lookup off, n >= 3 sets the limit.
///
/// The context's tokens and, for every position, the latest earlier one whose last `min` tokens are the same.
#[derive(Clone, Debug, Default)]
pub struct Lookup {
    hist: Vec<u32>,
    /// hash of `min` tokens -> the position of the last of them, the latest time
    last: HashMap<u64, u32>,
    /// the position before that with the same hash ([`NONE`]: none)
    before: Vec<u32>,
    min: usize,
}

impl Lookup {
    /// `min`: tokens that must match.
    pub fn new(context: &[u32], min: usize) -> Lookup {
        let mut l = Lookup { min, ..Lookup::default() };
        context.iter().for_each(|&t| l.push(t));
        l
    }

    /// Appends a token of the context.
    pub fn push(&mut self, tok: u32) {
        self.hist.push(tok);
        let n = self.hist.len();
        let before = if n >= self.min {
            let key = self.hist[n - self.min..]
                .iter()
                .fold(0u64, |h, &t| (h.rotate_left(5) ^ t as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            self.last.insert(key, n as u32 - 1)
        } else {
            None
        };
        self.before.push(before.unwrap_or(NONE));
    }

    /// Up to `max` tokens predicted after the context: the continuation of the earlier occurrence of its end with the
    /// longest match (ties: the latest), empty without one of `min` tokens.
    pub fn chain(&self, max: usize) -> Vec<u32> {
        let n = self.hist.len();
        let matching = |end: usize| {
            let same = |&k: &usize| self.hist[end - k] == self.hist[n - 1 - k];
            (0..COMPARED.min(end + 1)).take_while(same).count()
        };
        let (mut best, mut from) = (0, 0);
        let mut at = self.before.last().copied().unwrap_or(NONE);
        for _ in 0..PLACES {
            if at == NONE || best == COMPARED {
                break;
            }
            let m = matching(at as usize);
            // (the hash only finds the place)
            if m >= self.min.min(COMPARED) && m > best {
                (best, from) = (m, at as usize + 1);
            }
            at = self.before[at as usize];
        }
        let mut out = Vec::with_capacity(max);
        // (a copy that reaches the end of the context goes on with its own tokens: a repeated pattern)
        while best > 0 && out.len() < max {
            let i = from + out.len();
            out.push(if i < n { self.hist[i] } else { out[i - n] });
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_continues_an_earlier_occurrence() {
        // 1 2 3 4 5 ... 1 2 3 9 ... 1 2 3: the latest earlier "1 2 3" was followed by 9 7
        let l = Lookup::new(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 9, 7, 1, 2, 3], 3);
        assert_eq!(l.chain(2), vec![9, 7]);
        // past the end of the context it goes on with itself
        assert_eq!(l.chain(7), vec![9, 7, 1, 2, 3, 9, 7]);
        assert_eq!(Lookup::new(&[5, 6, 5, 6, 5, 6], 3).chain(4), vec![5, 6, 5, 6]);
        // no earlier occurrence
        assert!(Lookup::new(&[1, 2, 3, 8], 3).chain(4).is_empty());
        assert!(Lookup::new(&[5], 3).chain(4).is_empty());
        assert!(Lookup::new(&[], 3).chain(4).is_empty());
    }

    #[test]
    fn only_long_matches_are_offered() {
        // 1 .. 7 match, the tokens before them (9 and 8) do not
        let c = [9, 1, 2, 3, 4, 5, 6, 7, 50, 51, 8, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(Lookup::new(&c, 7).chain(2), vec![50, 51]);
        assert!(Lookup::new(&c, 8).chain(2).is_empty());
        // a match that reaches the start of the context
        let c = [1, 2, 3, 4, 60, 1, 2, 3, 4];
        assert_eq!(Lookup::new(&c, 4).chain(1), vec![60]);
        assert!(Lookup::new(&c, 5).chain(1).is_empty());
    }

    #[test]
    fn the_longest_match_wins() {
        // "3 4 5" three times before: the first with 1 2 ahead of it, as at the end
        let c = [1, 2, 3, 4, 5, 70, 0, 3, 4, 5, 80, 9, 3, 4, 5, 90, 1, 2, 3, 4, 5];
        assert_eq!(Lookup::new(&c, 3).chain(1), vec![70]);
        // equally long ones: the latest
        assert_eq!(Lookup::new(&c[2..], 3).chain(1), vec![90]);
    }
}
