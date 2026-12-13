//! Prompt lookup for tree drafts: the tokens that followed the latest earlier occurrence of the context's last three
//! tokens (prompt and generated text), offered to the tree builder (tree.rs) as a chain next to the draft's
//! candidates. Its rows are estimated by their own acceptance statistics (tree::AcceptModel, by depth) and verified
//! like any other row: the output stays the model's.
use std::collections::HashMap;

/// The context's tokens and where each trigram ended last (and before that).
#[derive(Clone, Debug, Default)]
pub struct Lookup {
    hist: Vec<u32>,
    ends: HashMap<[u32; 3], (usize, Option<usize>)>,
}

impl Lookup {
    pub fn new(context: &[u32]) -> Lookup {
        let mut l = Lookup::default();
        for &t in context {
            l.push(t);
        }
        l
    }

    /// Appends a token of the context.
    pub fn push(&mut self, tok: u32) {
        self.hist.push(tok);
        let n = self.hist.len();
        if n >= 3 {
            let key = [self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]];
            let e = self.ends.entry(key).or_insert((n - 1, None));
            if e.0 != n - 1 {
                *e = (n - 1, Some(e.0));
            }
        }
    }

    /// Up to `max` tokens predicted after `cur`, the token at the context's next position (or its last token, if
    /// the context already ends with it): the continuation of the latest earlier occurrence of the last three tokens.
    pub fn chain(&self, cur: u32, max: usize) -> Vec<u32> {
        let n = self.hist.len();
        // the position of `cur` and the trigram ending there
        let (pos, key) = if self.hist.last() == Some(&cur) {
            if n < 3 {
                return Vec::new();
            }
            (n - 1, [self.hist[n - 3], self.hist[n - 2], cur])
        } else {
            if n < 2 {
                return Vec::new();
            }
            (n, [self.hist[n - 2], self.hist[n - 1], cur])
        };
        let Some(&(last, prev)) = self.ends.get(&key) else { return Vec::new() };
        let end = if last < pos {
            last
        } else if let Some(p) = prev {
            p
        } else {
            return Vec::new();
        };
        // the continuation, from the history and (where it runs into the current position) from itself
        let mut out = Vec::with_capacity(max);
        let mut i = end + 1;
        while out.len() < max && i < pos {
            out.push(self.hist[i]);
            i += 1;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chain_continues_the_latest_earlier_occurrence() {
        // 1 2 3 4 5 ... 1 2 3 9 ... 1 2 | cur 3: the latest earlier "1 2 3" was followed by 9 7
        let mut l = Lookup::new(&[1, 2, 3, 4, 5, 6, 1, 2, 3, 9, 7, 1, 2]);
        assert_eq!(l.chain(3, 4), vec![9, 7, 1, 2]);
        // once 3 is in the context it is the current position: the same earlier occurrence
        l.push(3);
        assert_eq!(l.chain(3, 2), vec![9, 7]);
        // no earlier occurrence
        assert!(l.chain(8, 4).is_empty());
        assert!(Lookup::new(&[5]).chain(5, 4).is_empty());
    }
}
