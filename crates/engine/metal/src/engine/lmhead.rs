//! Where the 4-bit lm_head copy (lm4) comes from: the model's file, the cache or a GPU build.

use super::*;

impl Engine {
    /// lm4 = MLX quantize(dequantize(lm_head 8-bit), 128, 4), in row chunks (kDeq8 + kQuant4, bit-exact with MLX).
    pub(super) fn build_lm4(&mut self) -> Result<()> {
        let rows = 8192;
        let tmp = self.gpu.buffer(rows * H * 2)?;
        let n = self.vocab_a;
        let (lm8, k) = (self.lm8, H);
        let deq = self.pipe("kDeq8", &[("FMA", b(false))]);
        let qnt = self.pipe("kQuant4", &[]);
        let mut r0 = 0;
        while r0 < n {
            let r = rows.min(n - r0);
            self.gpu.run(|enc| {
                let a = [
                    Arg { buf: &self.arena.buf, offset: lm8.w + r0 * k },
                    Arg { buf: &self.arena.buf, offset: lm8.s + r0 * (k / 128) * 2 },
                    Arg { buf: &self.arena.buf, offset: lm8.b + r0 * (k / 128) * 2 },
                    Arg::from(&tmp),
                ];
                enc.dispatch(deq, &a, [r * k, 1, 1], [256, 1, 1])?;
                let q = [
                    Arg::from(&tmp),
                    Arg { buf: &self.lm4[0], offset: r0 * k / 2 },
                    Arg { buf: &self.lm4[1], offset: r0 * (k / 128) * 2 },
                    Arg { buf: &self.lm4[2], offset: r0 * (k / 128) * 2 },
                ];
                enc.dispatch(qnt, &q, [r * k / 4, 1, 1], [1024, 1, 1])
            })?;
            r0 += r;
        }
        self.gpu.unpin(&tmp);
        Ok(())
    }

    /// [`crate::loader::hash64`] and size of the INT8 lm_head (weight, scales, biases) in the arena.
    pub(super) fn lm8_hash(&self) -> (u64, u64) {
        // SAFETY: the GPU does not write the arena
        let a = unsafe { self.arena.buf.as_slice::<u8>() };
        let parts: Vec<&[u8]> = ["weight", "scales", "biases"]
            .iter()
            .map(|f| {
                let (o, n, _) = &self.arena.map[&format!("lm_head.{f}")];
                &a[*o..*o + *n]
            })
            .collect();
        (crate::loader::hash64(&parts), parts.iter().map(|p| p.len() as u64).sum())
    }

    /// Builds lm4 on the GPU and writes it with a header to `path` (the model directory's [`lm4::FILE`]); returns
    /// whether the GPU-built copy is bit-identical to the lm4 the engine was using (loaded from a file or built).
    pub fn write_lm4_file(&mut self, path: &std::path::Path) -> Result<bool> {
        if self.has_trellis_lm() {
            // (lm4 is a placeholder then: the trellis stage-1 tensor replaces it, and there is no INT8 lm_head)
            return Err(Error("the model's lm_head is trellis: it has no 4-bit copy (lm4) to write".into()));
        }
        // SAFETY: GPU idle between steps
        let before: Vec<Vec<u8>> = self.lm4.iter().map(|b| unsafe { b.as_slice::<u8>() }.to_vec()).collect();
        self.build_lm4()?;
        // SAFETY: build_lm4 waited for the GPU
        let now: Vec<&[u8]> = self.lm4.iter().map(|b| unsafe { b.as_slice::<u8>() }).collect();
        let same = before.iter().zip(&now).all(|(a, b)| a[..] == b[..]);
        let (src_hash, src_bytes) = self.lm8_hash();
        let h = lm4::Header {
            rows: self.vocab_a as u64,
            cols: H as u64,
            sizes: [now[0].len() as u64, now[1].len() as u64, now[2].len() as u64],
            src_hash,
            src_bytes,
        };
        lm4::write(path, &h, &now)?;
        Ok(same)
    }

    /// Reads the lm4 buffers from a cache file written by [`Engine::save_lm4`]; false when absent / wrong size.
    pub(super) fn load_lm4(&self, path: &std::path::Path) -> Result<bool> {
        use std::os::unix::fs::FileExt;
        let Ok(f) = std::fs::File::open(path) else { return Ok(false) };
        let total: usize = self.lm4.iter().map(|b| b.len()).sum();
        if f.metadata()?.len() != total as u64 {
            return Ok(false);
        }
        ngram::set_nocache(&f);
        let mut off = 0u64;
        for b in &self.lm4 {
            // SAFETY: the GPU does not use lm4 yet
            f.read_exact_at(unsafe { b.as_mut_slice::<u8>() }, off)?;
            off += b.len() as u64;
        }
        Ok(true)
    }

    /// Writes the lm4 buffers (4-bit copy of lm_head, built on the GPU) to `path` (atomically: temp file + rename).
    pub(super) fn save_lm4(&self, path: &std::path::Path) -> Result<()> {
        use std::io::Write;
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let tmp = path.with_extension("tmp");
        let mut f = std::fs::File::create(&tmp)?;
        for b in &self.lm4 {
            // SAFETY: GPU idle (build_lm4 waited)
            f.write_all(unsafe { b.as_slice::<u8>() })?;
        }
        f.sync_all()?;
        std::fs::rename(&tmp, path)?;
        Ok(())
    }
}

/// Where lm4 is read from during the load.
#[derive(Clone, Copy, Debug)]
pub(super) enum Lm4Src {
    /// `lm_head-q4.bin` of the model directory (used if the INT8 lm_head hash matches)
    Model(lm4::Header),
    /// the cache file
    Cache,
    /// nothing to read: built on the GPU
    None,
}

/// Adds the read of lm4 to `plan`: from the model directory's [`lm4::FILE`] when its header fits the buffers, else
/// from the cache file when it has the right size.
pub(super) fn plan_lm4(o: &EngineOpts, wd: &std::path::Path, lm4: &[Buffer; 3], plan: &mut Plan) -> Result<Lm4Src> {
    let sizes: Vec<u64> = lm4.iter().map(|b| b.len() as u64).collect();
    let total: u64 = sizes.iter().sum();
    let add = |plan: &mut Plan, path: &std::path::Path, base: u64| -> Result<()> {
        let f = plan.open(path)?;
        let mut off = base;
        for b in lm4 {
            // SAFETY: fresh buffers, not used before the plan ran
            unsafe { plan.add(f, off, b.raw_ptr(), b.len())? };
            off += b.len() as u64;
        }
        Ok(())
    };
    let mf = wd.join(lm4::FILE);
    if let Some(h) = lm4::Header::read(&mf) {
        if h.rows as usize * H == lm4[0].len() * 2 && h.cols as usize == H && h.sizes[..] == sizes[..] {
            add(plan, &mf, lm4::HEADER as u64)?;
            return Ok(Lm4Src::Model(h));
        }
        eprintln!("warning: {} does not fit this model; not used", mf.display());
    }
    if let Some(p) = lm4_cache_path(o, wd)? {
        if std::fs::metadata(&p).map(|m| m.len() == total).unwrap_or(false) {
            add(plan, &p, 0)?;
            return Ok(Lm4Src::Cache);
        }
    }
    Ok(Lm4Src::None)
}

/// lm4 cache file (`cache_dir`/lm4-<size>-<mtime>.bin, keyed by dense-remote.safetensors); None without a cache dir.
/// The output vocabulary ("vocabulary A") is whatever the dense file holds: `vocab_map` [V] (logits index -> token id)
/// and lm_head [V, ...]. The lm_head GEMVs (kQmv / kMtpQmv, MLX qmv_fast) compute 4 rows per simdgroup without a tail,
/// so V must be a multiple of 4; the block top-k kernels need TOPK real rows in a partial last block; the penalty
/// bitmap and argmax take any V.
pub(crate) fn check_vocab_a(vocab_a: usize, lm_rows: usize) -> Result<()> {
    if vocab_a != lm_rows {
        return Err(Error(format!("vocab_map has {vocab_a} entries but lm_head has {lm_rows} rows")));
    }
    if vocab_a == 0 || !vocab_a.is_multiple_of(4) {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: must be a positive multiple of 4 (lm_head GEMV)"
        )));
    }
    // the stage-1 top-k (kBlockTopkR / kPenTopk) takes TOPK candidates per block of BLOCK rows: a last block with
    // fewer real rows would rank its padding among them
    let tail = vocab_a % BLOCK;
    if tail != 0 && tail < TOPK {
        return Err(Error(format!(
            "output vocabulary of {vocab_a} rows: its last block of {tail} rows is below {TOPK} (lm_head top-k)"
        )));
    }
    Ok(())
}

pub(super) fn lm4_cache_path(o: &EngineOpts, wd: &std::path::Path) -> Result<Option<PathBuf>> {
    let Some(dir) = &o.cache_dir else {
        return Ok(None);
    };
    let md = std::fs::metadata(wd.join("dense-remote.safetensors"))?;
    let mt =
        md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    Ok(Some(dir.join(format!("lm4-{}-{mt}.bin", md.len()))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_vocabularies() {
        // the model's heads: a (148,104 rows; last block 648) and full (248,320; last block 512)
        assert!(check_vocab_a(148_104, 148_104).is_ok());
        assert!(check_vocab_a(248_320, 248_320).is_ok());
        assert!(check_vocab_a(4096, 4096).is_ok());
        assert!(check_vocab_a(148_104, 148_100).is_err());
        assert!(check_vocab_a(4098, 4098).is_err(), "not a multiple of 4");
        assert!(check_vocab_a(4096 + 60, 4096 + 60).is_err(), "a last block of 60 rows");
        assert!(check_vocab_a(4096 + 64, 4096 + 64).is_ok());
    }
}
