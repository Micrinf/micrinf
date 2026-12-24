//! A merged pass: the rows of several sequences (conversations), each with its own cache, in one pass over the weights.
//! Decoding reads every weight once per pass whatever the rows (up to 16), so four conversations decoding together cost
//! about what one costs alone. The products, norms, activation and head take all rows at once; the cache writes and the
//! attention run per sequence, on its rows against its own cache. A row gets the bits it gets in a pass of its own
//! sequence: the products give a row the same result for any number of rows up to a tile ([`Linear::apply_rotated`]) and
//! the attention of a row does not depend on the rows beside it ([`crate::muse::attention::RUNS`]). A sequence's rows may be
//! a tree of drafts ([`Model::forward_merged_trees`]): its attention then sees what its own tree pass sees.
use super::*;

impl Model {
    /// Runs `ids[j]` at the positions `kvs[j].len..` of sequence j, for every j, in one pass of at most [`MAX_ROWS`] rows
    /// in all (no tree, no images), and appends each sequence's K/V to its own cache. Leaves the logits and the captured
    /// features of every row, the sequences' rows one after the other: row `r` of sequence `j` is row
    /// `ids[..j]` (their lengths summed) `+ r`.
    pub fn forward_merged(&mut self, kvs: &mut [&mut Kv], ids: &[&[u32]]) -> Result<()> {
        self.forward_merged_trees(kvs, ids, &vec![None; ids.len()])
    }

    /// [`Model::forward_merged`] where the rows of sequence j may be a tree of drafts, `trees[j]` (as in
    /// [`Model::forward_tree`]: per row its position and the rows of its own tree it sees, bit i for its row i). Its cache and
    /// features hold its rows in the order given: [`Model::keep_path_at`] afterwards, from its first row in the pass.
    pub fn forward_merged_trees(
        &mut self,
        kvs: &mut [&mut Kv],
        ids: &[&[u32]],
        trees: &[Option<&[[u32; 2]]>],
    ) -> Result<()> {
        let t: usize = ids.iter().map(|x| x.len()).sum();
        let n = ids.len();
        if kvs.len() != n || n == 0 || t > MAX_ROWS || ids.iter().any(|x| x.is_empty()) || self.tree.is_some() {
            return Err(Error(format!("a merged pass of {t} rows in {n} sequences ({} caches)", kvs.len())));
        }
        let tree_ok = |(x, r): (&&[u32], &Option<&[[u32; 2]]>)| r.is_none_or(|r| r.len() == x.len());
        if trees.len() != n
            || !ids.iter().zip(trees).all(tree_ok)
            || (trees.iter().any(Option::is_some) && !self.trees())
        {
            return Err(Error(format!("the trees of a merged pass of {n} sequences")));
        }
        for (kv, x) in kvs.iter().zip(ids) {
            if kv.len + x.len() > kv.capacity {
                return Err(Error(format!(
                    "context of {} tokens exceeds the capacity {}",
                    kv.len + x.len(),
                    kv.capacity
                )));
            }
        }
        self.reserve_merged(n)?;
        let flat = ids.concat();
        // SAFETY: the GPU is idle (every pass is waited for before it returns); no other view of the buffer
        unsafe { self.tokens.as_mut_slice::<u32>()[..t].copy_from_slice(&flat) };
        self.params.reset();
        let h = self.cfg.hidden;
        let embed = (self.params.u32s(&[t as u32, 0, h as u32, 0])?, self.params.f32s(&[self.cfg.rms_eps])?);
        self.inject_now.clear();
        // per layer: the parameters of all rows (their dimensions; the attention's, made with the first cache's position,
        // are never read: no check of room in them), then each sequence's
        let layers = self.cfg.layers;
        let (mut all, mut own) = (Vec::with_capacity(layers), Vec::with_capacity(layers * n));
        // (a sequence's own slots are made with its tree as the pass's tree; the slots of all rows with none)
        let made = (|| {
            for i in 0..layers {
                all.push(self.layer_params(kvs[0], i, t, kvs[0].len)?);
                for ((kv, x), tree) in kvs.iter().zip(ids).zip(trees) {
                    self.tree = tree.map(<[[u32; 2]]>::to_vec);
                    let p = self.layer_params(kv, i, x.len(), kv.len);
                    self.tree = None;
                    own.push(p?);
                }
            }
            Ok::<(), Error>(())
        })();
        self.tree = None;
        made?;
        let head = self.head_params(t, t)?;
        let starts: Vec<usize> = ids.iter().scan(0, |at, x| Some(std::mem::replace(at, *at + x.len()))).collect();
        let per = layers.div_ceil(LAUNCHES);
        let mut pending = Vec::new();
        {
            let kvs: &[&mut Kv] = kvs;
            for first in (0..layers).step_by(per) {
                pending.push(
                    self.gpu
                        .submit_concurrent(|enc| {
                            if first == 0 {
                                self.encode_embed(enc, t, embed)?;
                            }
                            for i in first..(first + per).min(layers) {
                                let seqs: Vec<SeqRows> = (0..n)
                                    .map(|j| SeqRows {
                                        kv: kvs[j],
                                        lp: &own[i * n + j],
                                        row: starts[j],
                                        rows: ids[j].len(),
                                        part: if j == 0 { &self.s.part } else { &self.merged_parts[j - 1] },
                                    })
                                    .collect();
                                self.encode_layer_of(enc, i, t, &all[i], &seqs)?;
                            }
                            if first + per >= layers {
                                self.encode_head(enc, t, head)?;
                            }
                            Ok(())
                        })
                        .map_err(|e| Error(e.0))?,
                );
            }
        }
        for p in pending {
            self.gpu_seconds += p.wait().map_err(|e| Error(e.0))?.seconds;
        }
        for (kv, x) in kvs.iter_mut().zip(ids) {
            kv.len += x.len();
        }
        Ok(())
    }

    /// Makes the attention scratch of merged passes of up to `n` sequences now (not at the first such pass).
    pub fn reserve_merged(&mut self, n: usize) -> Result<()> {
        while self.merged_parts.len() + 1 < n {
            let part = crate::muse::attention::partial_buffer(&self.gpu, self.cfg.heads)?;
            // SAFETY: a new buffer no pass uses yet; no other view
            unsafe { part.as_mut_slice::<u8>().fill(0) };
            self.merged_parts.push(part);
        }
        Ok(())
    }

    /// Bytes of one row of the captured features ([`Model::features`]): the offset of row `r` is `r` times this.
    pub fn feature_row_bytes(&self) -> usize {
        self.capture.as_ref().map_or(0, |(ids, _)| ids.len() * self.cfg.hidden * 2)
    }
}
