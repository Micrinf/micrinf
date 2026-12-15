//! The CPU inputs of a prefill chunk (its tokens' embedding rows and n-gram rows) read from the SSD on their own thread,
//! so that the GPU does not wait for them: the chunk after the running one, and the first chunk of a generation that is
//! about to start ([`Engine::prefill_soon`]).
//!
//! The embedding rows come first and alone (a few hundred reads, ~3 ms): the first layers need only them. The n-gram
//! rows (~15,000 reads, ~60 ms for 2,048 tokens) are planned meanwhile and read after them.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::thread::JoinHandle;

use super::ngram::NGramTable;
use super::verify::EmbTable;
use super::H;
use crate::gpu::{Error, Result};
use crate::mtp::Embeddings;

/// Where the rows are read from.
#[derive(Clone)]
pub(crate) struct Source {
    pub(super) emb: Arc<EmbTable>,
    /// None: no layer takes n-gram rows
    pub(super) ngram: Option<Arc<NGramTable>>,
}

impl Source {
    fn embeddings(&self, tokens: &[u32]) -> Result<Vec<u16>> {
        let mut v = vec![0u16; tokens.len() * H];
        self.emb.embed_rows(tokens, &mut v)?;
        Ok(v)
    }
}

/// The inputs of the chunk `tokens` that follows the n-gram context `ctx`, being read. They depend on nothing else, so
/// a reading serves exactly that chunk (or a shorter one) at any time. Dropped, it stops reading.
pub(crate) struct Reading {
    src: Source,
    tokens: Vec<u32>,
    ctx: Vec<i64>,
    emb: Receiver<Result<Vec<u16>>>,
    ng: Receiver<Result<Vec<u16>>>,
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Reading {
    pub(super) fn start(src: Source, tokens: &[u32], ctx: &[i64]) -> Result<Reading> {
        let (etx, emb) = channel();
        let (ntx, ng) = channel();
        let stop = Arc::new(AtomicBool::new(false));
        let (s, t, c, st) = (src.clone(), tokens.to_vec(), ctx.to_vec(), stop.clone());
        // (a closed channel: the reading was dropped, or its user has had enough of it)
        let work = move || {
            let Some(g) = &s.ngram else {
                let _ = etx.send(s.embeddings(&t));
                return;
            };
            let mut out = vec![0u16; t.len() * g.width()];
            let miss = std::thread::scope(|sc| {
                let plan = sc.spawn(|| g.plan(&c, &t, &mut out));
                let _ = etx.send(s.embeddings(&t));
                plan.join()
            });
            if let Ok(miss) = miss {
                let r = g.fill_misses(&miss, &mut out, &st);
                let _ = ntx.send(r.map(|()| out));
            }
        };
        let thread = std::thread::Builder::new()
            .name("micrinf-inputs".into())
            .spawn(work)
            .map_err(|e| Error(format!("chunk input thread: {e}")))?;
        Ok(Reading { src, tokens: tokens.to_vec(), ctx: ctx.to_vec(), emb, ng, stop, thread: Some(thread) })
    }

    /// Whether these are the inputs of the chunk `tokens` (or of a longer one that starts with it) after `ctx`.
    pub(super) fn serves(&self, tokens: &[u32], ctx: &[i64]) -> bool {
        self.ctx == ctx && self.tokens.starts_with(tokens)
    }

    /// The embedding rows (fp16 bits [tokens, H]), waited for; once. A failed read is tried again here.
    pub(super) fn embeddings(&self) -> Result<Vec<u16>> {
        match self.emb.recv() {
            Ok(Ok(v)) => Ok(v),
            _ => self.src.embeddings(&self.tokens),
        }
    }

    /// The n-gram rows (fp16 bits [tokens, width]), waited for; once. None: the model takes none.
    pub(super) fn ngram(&self) -> Result<Option<Vec<u16>>> {
        let Some(g) = &self.src.ngram else { return Ok(None) };
        match self.ng.recv() {
            Ok(Ok(v)) => Ok(Some(v)),
            _ => {
                let mut v = vec![0u16; self.tokens.len() * g.width()];
                let miss = g.plan(&self.ctx, &self.tokens, &mut v);
                g.fill_misses(&miss, &mut v, &AtomicBool::new(false))?;
                Ok(Some(v))
            }
        }
    }
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
