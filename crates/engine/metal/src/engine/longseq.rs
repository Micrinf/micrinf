//! Beyond-RAM contexts (v0.3, opt-in): one sequence whose attention K / V live in a file on the SSD, with the KV
//! region of the engine as a RAM pool of 16-token pages (slots) and the decode in the relaxed tiered mode
//! (engine/tiered.rs: each layer's top-512 is taken among the resident pages; the pages the exact selection wanted
//! are read after the step, for the next steps).
//!
//! - File: `<dir>/micrinf-long-<pid>-<n>.kv`, layer-major pages of [K h0 | K h1 | V h0 | V h1] x P rows (one pread
//!   per page), F_NOCACHE (no second copy in the unified buffer cache), sparse, deleted when the sequence ends (drop).
//!   Refused when the disk would keep less than `min_free` free; checked again before every prefill chunk.
//! - Prefill (exact): per chunk and attention layer, the layer's rows [0, off) are read from the file into a window
//!   holding one layer's whole K / V ([NKV][lcap][row]), the chunk's attention runs on the window as usual, and the
//!   chunk's new rows are written back. The group keys of the whole context stay in RAM (64 bytes per token per layer,
//!   all of them are scored every step).
//! - Decode: page table per layer (page -> slot), CLOCK over the unpinned slots (pinned: the first 256 tokens and the
//!   newest 4096), reference bits from the GPU's actual selection; after each step the exact top (512 + 512 margin)
//!   groups of every layer (CPU, from the raw scores) are made resident. Completed pages are written back once.
//! - Before the first decode step after a prefill, one probe step (rolled back) warms the pool with what the step
//!   wants.
use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use super::tiered::ATTN_LAYERS;
use super::*;

/// Pinned: the first SINK and the newest RECENT tokens of every layer.
pub const SINK: usize = 256;
pub const RECENT: usize = 4096;
/// Groups below the top-512 cut that are made resident too (they are the likeliest newcomers of the next steps).
pub const MARGIN: usize = 512;

#[derive(Clone, Debug)]
pub struct LongOpts {
    /// directory of the sequence file (state dir or $TMPDIR)
    pub dir: PathBuf,
    /// logical capacity (tokens)
    pub lcap: usize,
    /// tokens per page
    pub page: usize,
    /// prefill rows per chunk (the score matrix is rows x lcap / 4 floats)
    pub pf_rows: usize,
    /// I/O threads
    pub workers: usize,
    /// free disk space to keep (bytes)
    pub min_free: u64,
    /// read the pages a step wanted while the NEXT step runs (published for the one after it) instead of before it
    /// (`MICRINF_LONG_OVERLAP=1`)
    pub overlap: bool,
}

impl LongOpts {
    pub fn new(dir: PathBuf, lcap: usize) -> LongOpts {
        LongOpts {
            dir,
            lcap,
            page: 16,
            pf_rows: if lcap > 524_288 { 1024 } else { 2048 },
            workers: 16,
            min_free: 3 << 30,
            overlap: std::env::var("MICRINF_LONG_OVERLAP").is_ok_and(|v| v == "1"),
        }
    }
}

/// File bytes of a beyond-RAM sequence of `tokens` tokens (INT8 or fp16 rows of `row_bytes`).
pub fn file_bytes(tokens: usize, row_bytes: usize) -> u64 {
    (ATTN_LAYERS * tokens.div_ceil(16) * 16 * 4 * row_bytes) as u64
}

#[derive(Clone, Debug, Default)]
pub struct LongStats {
    pub steps: u64,
    /// decode: pages read, time in the synchronous reads after a step, time planning (top-k), share of the exact
    /// top-512 groups that were not resident at their step (summed over steps; divide by `steps`)
    pub loads: u64,
    pub load_s: f64,
    pub plan_s: f64,
    pub dropped: f64,
    pub written_pages: u64,
    /// prefill: window reads / write-backs (bytes, seconds) and GPU seconds
    pub pf_read: u64,
    pub pf_read_s: f64,
    pub pf_write: u64,
    pub pf_write_s: f64,
    pub pf_gpu_s: f64,
}

/// The prefill window: one layer's whole K and V, and the normal score matrix / prefill capacity kept aside.
pub struct Window {
    pub(super) kc: Buffer,
    pub(super) vc: Buffer,
    saved_lsc: Option<Buffer>,
    saved_cap: usize,
}

#[derive(Clone, Copy)]
struct Ptr(usize);

pub struct LongSeq {
    pub o: LongOpts,
    p: usize,
    pages: usize,
    row: usize,
    piece: usize,
    page_bytes: usize,
    file: File,
    path: PathBuf,
    /// pool: slots of the region, the pool buffers' K / V base pointers per attention layer, their head stride (rows)
    /// and the region's first row
    nslots: usize,
    kc: Vec<Ptr>,
    vc: Vec<Ptr>,
    /// bytes behind each of `kc` / `vc` (0 while the pool is freed for a long prefill: the pointers dangle then)
    pool_len: usize,
    cap: usize,
    base: usize,
    /// the GPU page table ([layer][page] -> slot), written in place between steps
    ptab: Ptr,
    page_of: Vec<Vec<i32>>,
    slot_of: Vec<Vec<i32>>,
    rbit: Vec<Vec<bool>>,
    hand: Vec<usize>,
    /// pages [0, on_ssd) are complete and in the file
    on_ssd: usize,
    /// the next decode step is the first after a prefill or a restore (probe)
    cold: bool,
    /// the pool is to be filled before the next decode step (after a prefill)
    fill: bool,
    /// decode steps wrote rows of the current (incomplete) page that the file does not have yet
    tail_dirty: bool,
    /// overlap mode: (layer, page, slot) reserved after a step, read during the next one, mapped after it
    pending: Vec<(usize, usize, usize)>,
    pub stats: LongStats,
}

impl Drop for LongSeq {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn free_bytes(dir: &Path) -> Option<u64> {
    let c = std::ffi::CString::new(dir.as_os_str().as_encoded_bytes()).ok()?;
    // SAFETY: statvfs on a valid C string into a zeroed struct
    unsafe {
        let mut s: libc::statvfs = std::mem::zeroed();
        (libc::statvfs(c.as_ptr(), &mut s) == 0).then(|| s.f_bavail as u64 * s.f_frsize as u64)
    }
}

static FILE_SEQ: AtomicUsize = AtomicUsize::new(0);

/// Removes sequence files left by processes that no longer run (a crash) in `dir`.
pub fn sweep_stale(dir: &Path) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    for e in rd.flatten() {
        let n = e.file_name().to_string_lossy().to_string();
        let Some(rest) = n.strip_prefix("micrinf-long-") else { continue };
        let Some(pid) = rest.split('-').next().and_then(|p| p.parse::<i32>().ok()) else { continue };
        // SAFETY: kill with signal 0 only checks that the process exists
        let alive = pid == std::process::id() as i32 || unsafe { libc::kill(pid, 0) } == 0;
        if !alive {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

impl LongSeq {
    /// Slots [0, ring) hold the pages of the recent window, page pg in slot pg % ring in EVERY layer (the new token's
    /// K / V row is one prm for all layers); slots [ring, nslots) are CLOCK-managed.
    fn ring(&self) -> usize {
        RECENT / self.p + 2
    }

    fn recent(&self, pg: usize, pos: usize) -> bool {
        (pg + 1) * self.p + RECENT > pos
    }

    fn pinned(&self, pg: usize, pos: usize) -> bool {
        pg < SINK / self.p || self.recent(pg, pos)
    }

    fn set_map(&mut self, l: usize, pg: usize, slot: i32) {
        self.slot_of[l][pg] = slot;
        // SAFETY: `ptab` is the tier's page table (ATTN_LAYERS x pages i32), alive while the tier is, which outlives
        // this LongSeq (disable_tier runs only after `long` is cleared); l < ATTN_LAYERS and pg < pages (the
        // `slot_of[l][pg]` index above is bounds checked); written between steps only (the GPU reads it in steps)
        unsafe { *(self.ptab.0 as *mut i32).add(l * self.pages + pg) = slot };
    }

    /// A free slot of layer `l` (CLOCK eviction of an unpinned page whose reference bit is clear).
    fn take_slot(&mut self, l: usize, pos: usize) -> Result<usize> {
        let (r, n) = (self.ring(), self.nslots);
        let m = n - r;
        for _ in 0..2 * m + 1 {
            let s = r + self.hand[l] % m;
            self.hand[l] = self.hand[l] % m + 1;
            let pg = self.page_of[l][s];
            if pg < 0 {
                return Ok(s);
            }
            let pg = pg as usize;
            if self.pinned(pg, pos) {
                continue;
            }
            if self.rbit[l][s] {
                self.rbit[l][s] = false;
                continue;
            }
            self.set_map(l, pg, -1);
            self.page_of[l][s] = -1;
            return Ok(s);
        }
        Err(Error(format!("long context: no evictable slot in layer {l} ({m} slots)")))
    }

    /// Maps page `pg` of layer `l` to a slot (no I/O); returns the slot and whether it was newly mapped.
    fn map(&mut self, l: usize, pg: usize, pos: usize) -> Result<(usize, bool)> {
        let s = self.slot_of[l][pg];
        if s >= 0 {
            if !self.recent(pg, pos) || s as usize == pg % self.ring() {
                return Ok((s as usize, false));
            }
            // a recent page in a CLOCK slot (the position moved back to it): it moves to its ring slot
            self.page_of[l][s as usize] = -1;
            self.rbit[l][s as usize] = false;
            self.set_map(l, pg, -1);
        }
        let s = if self.recent(pg, pos) {
            let s = pg % self.ring();
            let old = self.page_of[l][s];
            if old >= 0 {
                // the page left the recent window (written back when it completed): it moves to a CLOCK slot (a copy
                // of its rows) rather than being dropped, so it stays resident like any page the pool can hold
                let old = old as usize;
                self.set_map(l, old, -1);
                self.page_of[l][s] = -1;
                if !self.recent(old, pos) {
                    if let Ok(c) = self.take_slot(l, pos) {
                        for q in 0..4 {
                            // SAFETY: two distinct slots (s != c: c was free or evicted, s is the ring slot) of the
                            // pool buffer, bounds checked by slot_piece; GPU idle between steps
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    self.slot_piece(l, s, q),
                                    self.slot_piece(l, c, q),
                                    self.piece,
                                )
                            };
                        }
                        self.page_of[l][c] = old as i32;
                        self.rbit[l][c] = true;
                        self.set_map(l, old, c as i32);
                    }
                }
            }
            s
        } else {
            self.take_slot(l, pos)?
        };
        self.page_of[l][s] = pg as i32;
        self.rbit[l][s] = false;
        self.set_map(l, pg, s as i32);
        Ok((s, true))
    }

    fn file_off(&self, l: usize, pg: usize) -> u64 {
        ((l * self.pages + pg) * self.page_bytes) as u64
    }

    /// Pool address of piece q (K h0, K h1, V h0, V h1) of slot `s` in layer `l` (`self.piece` bytes from it lie
    /// inside the pool buffer: checked).
    fn slot_piece(&self, l: usize, s: usize, q: usize) -> *mut u8 {
        let b = if q < 2 { self.kc[l].0 } else { self.vc[l].0 };
        let off = ((q % 2) * self.cap + self.base + s * self.p) * self.row;
        assert!(s < self.nslots && off + self.piece <= self.pool_len, "long context: slot {s} outside the pool");
        (b + off) as *mut u8
    }

    /// Reads the pages `jobs` ((layer, page, slot)) from the file into their slots, on the I/O threads.
    fn read_pages(&self, jobs: &[(usize, usize, usize)]) -> Result<()> {
        if jobs.is_empty() {
            return Ok(());
        }
        let next = AtomicUsize::new(0);
        let nt = self.o.workers.min(jobs.len()).max(1);
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..nt {
                sc.spawn(|| {
                    let mut buf = vec![0u8; self.page_bytes];
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(&(l, pg, s)) = jobs.get(i) else { break };
                        if let Err(e) = self.file.read_exact_at(&mut buf, self.file_off(l, pg)) {
                            *err.lock().unwrap() = Some(format!("long context read: {e}"));
                            break;
                        }
                        for q in 0..4 {
                            // SAFETY: slot rows of the pool buffer (bounds checked by slot_piece); jobs name distinct
                            // slots (one page per slot, duplicates removed), so the threads write disjoint ranges; the GPU is idle, or (overlap mode, during a
                            // step) the slot is in no page-table entry of the running step, so the GPU does not read it
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    buf[q * self.piece..].as_ptr(),
                                    self.slot_piece(l, s, q),
                                    self.piece,
                                )
                            };
                        }
                    }
                });
            }
        });
        match err.into_inner().unwrap() {
            Some(e) => Err(Error(e)),
            None => Ok(()),
        }
    }

    /// Writes page `pg` of every layer from its slot to the file.
    fn write_page(&self, pg: usize) -> Result<()> {
        let mut buf = vec![0u8; self.page_bytes];
        for l in 0..ATTN_LAYERS {
            let s = self.slot_of[l][pg];
            if s < 0 {
                return Err(Error(format!("long context: page {pg} of layer {l} not resident at write-back")));
            }
            for q in 0..4 {
                // SAFETY: a complete page's slot rows (bounds checked by slot_piece): the GPU only reads them (a step
                // writes the newest page's row only), and this copy only reads them too
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        self.slot_piece(l, s as usize, q),
                        buf[q * self.piece..].as_mut_ptr(),
                        self.piece,
                    )
                };
            }
            self.file
                .write_all_at(&buf, self.file_off(l, pg))
                .map_err(|e| Error(format!("long context write: {e}")))?;
        }
        Ok(())
    }

    /// Window rows [0, n) of layer `l` from the file (whole pages; parallel block reads, scattered into the head-major
    /// window).
    fn window_load(&self, w: &Window, lcap: usize, l: usize, n: usize) -> Result<u64> {
        let pages = n.div_ceil(self.p);
        if pages == 0 {
            return Ok(0);
        }
        const BLK: usize = 256; // pages per read (4.4 MB)
        let nblk = pages.div_ceil(BLK);
        let next = AtomicUsize::new(0);
        let (wk, wv) = (Ptr(w.kc.raw_ptr() as usize), Ptr(w.vc.raw_ptr() as usize));
        let wlen = w.kc.len().min(w.vc.len());
        assert!(((pages - 1) * self.p + lcap) * self.row + self.piece <= wlen, "long context: window too small");
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..self.o.workers.min(nblk).max(1) {
                sc.spawn(|| {
                    let mut buf = vec![0u8; BLK * self.page_bytes];
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= nblk {
                            break;
                        }
                        let p0 = b * BLK;
                        let np = BLK.min(pages - p0);
                        let bytes = &mut buf[..np * self.page_bytes];
                        if let Err(e) = self.file.read_exact_at(bytes, self.file_off(l, p0)) {
                            *err.lock().unwrap() = Some(format!("long context window read: {e}"));
                            break;
                        }
                        for k in 0..np {
                            for q in 0..4 {
                                let dst =
                                    if q < 2 { wk.0 } else { wv.0 } + ((q % 2) * lcap + (p0 + k) * self.p) * self.row;
                                // SAFETY: window rows of page p0 + k, inside the window (asserted above); blocks are
                                // disjoint between threads; the GPU is idle (between the chunk's command buffers)
                                unsafe {
                                    std::ptr::copy_nonoverlapping(
                                        bytes[k * self.page_bytes + q * self.piece..].as_ptr(),
                                        dst as *mut u8,
                                        self.piece,
                                    )
                                };
                            }
                        }
                    }
                });
            }
        });
        match err.into_inner().unwrap() {
            Some(e) => Err(Error(e)),
            None => Ok((pages * self.page_bytes) as u64),
        }
    }

    /// Window rows [off, off + s) of layer `l` to the file (the whole pages that hold them).
    fn window_store(&self, w: &Window, lcap: usize, l: usize, off: usize, s: usize) -> Result<u64> {
        let (p0, p1) = (off / self.p, (off + s).div_ceil(self.p));
        let mut buf = vec![0u8; (p1 - p0) * self.page_bytes];
        let (wk, wv) = (w.kc.raw_ptr() as usize, w.vc.raw_ptr() as usize);
        let wlen = w.kc.len().min(w.vc.len());
        assert!(
            p1 == p0 || ((p1 - 1) * self.p + lcap) * self.row + self.piece <= wlen,
            "long context: window too small"
        );
        for pg in p0..p1 {
            for q in 0..4 {
                let src = if q < 2 { wk } else { wv } + ((q % 2) * lcap + pg * self.p) * self.row;
                // SAFETY: window rows inside the window (asserted above); GPU idle (between command buffers)
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        src as *const u8,
                        buf[(pg - p0) * self.page_bytes + q * self.piece..].as_mut_ptr(),
                        self.piece,
                    )
                };
            }
        }
        self.file
            .write_all_at(&buf, self.file_off(l, p0))
            .map_err(|e| Error(format!("long context window write: {e}")))?;
        Ok(buf.len() as u64)
    }

    /// The pages of the exact top (KG + MARGIN) groups of each layer from the raw scores (parallel over layers).
    /// (pages in score order, how many of them hold the top-KG groups)
    fn plan(raws: &[&[f32]], p: usize) -> Vec<(Vec<usize>, usize)> {
        std::thread::scope(|sc| {
            let hs: Vec<_> = raws
                .iter()
                .map(|raw| {
                    sc.spawn(move || {
                        let ng = raw.len();
                        let k = (KG + MARGIN).min(ng);
                        let mut idx: Vec<u32> = (0..ng as u32).collect();
                        let cmp = |a: &u32, b: &u32| raw[*b as usize].total_cmp(&raw[*a as usize]).then(a.cmp(b));
                        if k < ng {
                            idx.select_nth_unstable_by(k, cmp);
                            idx.truncate(k);
                        }
                        idx.sort_unstable_by(cmp);
                        let mut pages: Vec<usize> = Vec::with_capacity(k);
                        let mut seen = std::collections::HashSet::with_capacity(k);
                        let mut top = 0;
                        for (r, g) in idx.into_iter().enumerate() {
                            let pg = g as usize * 4 / p;
                            if seen.insert(pg) {
                                pages.push(pg);
                            }
                            if r + 1 == KG.min(k) {
                                top = pages.len();
                            }
                        }
                        (pages, top)
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        })
    }
}

/// The page reads to do for jobs (layer, page, slot) planned in one pass: a slot given to several pages in turn is
/// read once, for the page it holds now (a page that left a slot and came back to it is listed twice), so that no two
/// I/O threads of `read_pages` write the same slot.
fn final_jobs(mut jobs: Vec<(usize, usize, usize)>, page_of: &[Vec<i32>]) -> Vec<(usize, usize, usize)> {
    jobs.retain(|&(l, pg, s)| page_of[l][s] == pg as i32);
    jobs.sort_unstable();
    jobs.dedup();
    jobs
}

/// Bytes of the smallest K / V pool buffer of the attention layers `ai`.
fn pool_len(e: &Engine, ai: &[usize]) -> usize {
    ai.iter()
        .flat_map(|&li| [&e.state[li].kc, &e.state[li].vc])
        .map(|b| b.as_ref().map_or(0, |b| b.len()))
        .min()
        .unwrap_or(0)
}

fn attn_states(e: &Engine) -> Vec<usize> {
    e.layers.iter().enumerate().filter(|(_, l)| matches!(l.mixer, Mixer::Attn(_))).map(|(i, _)| i).collect()
}

impl Engine {
    /// Turns the selected (empty) sequence into a beyond-RAM sequence of up to `o.lcap` tokens: its KV region becomes
    /// the RAM page pool, the K / V go to a file in `o.dir`. With several sequences only while no other one holds KV
    /// pages: the sequence then maps the whole pool in order, and no other sequence can be selected until it ends.
    pub fn long_begin(&mut self, o: LongOpts) -> Result<()> {
        if self.pos != 0 {
            return Err(Error("long context: the sequence must be empty".into()));
        }
        self.long_begin_from_live(o)
    }

    /// As [`Engine::long_begin`], keeping the live context: its K / V rows and group keys move to the file and the
    /// sequence's own buffers (the pool is refilled before the next decode step).
    pub fn long_begin_from_live(&mut self, o: LongOpts) -> Result<()> {
        if self.long.is_some() {
            return Err(Error("long context: already on".into()));
        }
        self.settle()?;
        if self.pf.is_none() {
            return Err(Error("long context: needs chunked prefill".into()));
        }
        // several sequences: only while no other one holds KV pages (checked by identity_pages below)
        if (0..self.seqs()).any(|i| i != self.slot && self.mapped(i) > 0) {
            return Err(Error("long context: other sequences hold KV pages (they must be released first)".into()));
        }
        let p = o.page;
        let lcap = o.lcap.div_ceil(BLOCK) * BLOCK;
        let pool_rows = self.kvp.refc.len() << self.kvp.lp;
        if lcap <= pool_rows {
            return Err(Error(format!("long context: {lcap} tokens fit the KV pool ({pool_rows}): not needed")));
        }
        let row = self.kv.row_bytes();
        let fbytes = file_bytes(lcap, row);
        std::fs::create_dir_all(&o.dir).map_err(|e| Error(format!("long context: {}: {e}", o.dir.display())))?;
        sweep_stale(&o.dir);
        let free = free_bytes(&o.dir).unwrap_or(0);
        if free < fbytes + o.min_free {
            return Err(Error(format!(
                "long context: {:.1} GB free on the disk, {:.1} GB needed ({:.1} GB file + {:.1} GB floor)",
                free as f64 / 1e9,
                (fbytes + o.min_free) as f64 / 1e9,
                fbytes as f64 / 1e9,
                o.min_free as f64 / 1e9
            )));
        }
        let path =
            o.dir.join(format!("micrinf-long-{}-{}.kv", std::process::id(), FILE_SEQ.fetch_add(1, Ordering::Relaxed)));
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .map_err(|e| Error(format!("long context: {}: {e}", path.display())))?;
        // SAFETY: fcntls on an open descriptor
        unsafe {
            libc::fcntl(file.as_raw_fd(), libc::F_NOCACHE, 1);
            libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
        }
        file.set_len(fbytes).map_err(|e| Error(format!("long context: {e}")))?;
        // the region is the whole pool in order (a single sequence's layout): the live rows moved into place
        self.identity_pages(self.pos)?;
        let region = self.region();
        self.enable_tier(p, lcap, true)?;
        let pages = lcap.div_ceil(p);
        let nslots = region.len / p;
        let ai = attn_states(self);
        let kc = ai.iter().map(|&li| Ptr(self.state[li].kc.as_ref().unwrap().raw_ptr() as usize)).collect();
        let vc = ai.iter().map(|&li| Ptr(self.state[li].vc.as_ref().unwrap().raw_ptr() as usize)).collect();
        let pool_len = pool_len(self, &ai);
        // SAFETY: GPU idle (settled by enable_tier); only the address is kept: see set_map
        let ptab = Ptr(unsafe { self.tier_ptab() }.as_mut_ptr() as usize);
        self.long = Some(LongSeq {
            p,
            pages,
            row,
            piece: p * row,
            page_bytes: 4 * p * row,
            file,
            path,
            nslots,
            kc,
            vc,
            pool_len,
            cap: self.capacity,
            base: region.base,
            ptab,
            page_of: vec![vec![-1; nslots]; ATTN_LAYERS],
            slot_of: vec![vec![-1; pages]; ATTN_LAYERS],
            rbit: vec![vec![false; nslots]; ATTN_LAYERS],
            hand: vec![0; ATTN_LAYERS],
            on_ssd: 0,
            cold: true,
            fill: false,
            tail_dirty: false,
            pending: Vec::new(),
            stats: LongStats::default(),
            o: LongOpts { lcap, ..o },
        });
        let pos = self.pos;
        if pos > 0 {
            if let Err(e) = self.long_migrate(pos) {
                self.long = None;
                self.disable_tier();
                return Err(e);
            }
        }
        Ok(())
    }

    /// The live rows [0, pos) (identity layout in the region) to the file, the group keys to the own buffers.
    fn long_migrate(&mut self, pos: usize) -> Result<()> {
        let ai = attn_states(self);
        let og = self.region().base / 4 * 256;
        for (l, &li) in ai.iter().enumerate() {
            let src = self.state[li].kg.as_ref().unwrap();
            let dst = self.tier_kg(l).unwrap();
            let n = pos / 4 * 256;
            // SAFETY: GPU idle (settled); two distinct buffers (the sequence's and the tier's own group keys);
            // bounds checked by the slicing
            unsafe { dst.as_mut_slice::<u8>()[..n].copy_from_slice(&src.as_slice::<u8>()[og..og + n]) };
        }
        let ls = self.long.as_mut().unwrap();
        let pages = pos.div_ceil(ls.p);
        let mut buf = vec![0u8; 256 * ls.page_bytes];
        for l in 0..ATTN_LAYERS {
            let mut p0 = 0;
            while p0 < pages {
                let np = 256.min(pages - p0);
                for k in 0..np {
                    for q in 0..4 {
                        // identity layout: page pg is slot pg of the region
                        let src = ls.slot_piece(l, p0 + k, q);
                        // SAFETY: region rows (bounds checked by slot_piece); GPU idle (settled)
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                src,
                                buf[k * ls.page_bytes + q * ls.piece..].as_mut_ptr(),
                                ls.piece,
                            )
                        };
                    }
                }
                ls.file
                    .write_all_at(&buf[..np * ls.page_bytes], ls.file_off(l, p0))
                    .map_err(|e| Error(format!("long context write: {e}")))?;
                p0 += np;
            }
        }
        ls.on_ssd = pos / ls.p;
        ls.fill = true;
        ls.cold = true;
        Ok(())
    }

    /// Ends the beyond-RAM sequence: file deleted, tier off, the sequence empty.
    pub fn long_end(&mut self) {
        self.long_pf_end();
        self.long = None;
        self.disable_tier();
        self.reset();
        // several sequences: the pool goes back to the free list (single sequence: it keeps the identity table)
        self.unmap_all();
    }

    pub fn long(&self) -> Option<&LongSeq> {
        self.long.as_ref()
    }

    fn long_pf_begin(&mut self, rows: usize) -> Result<()> {
        if self.long_pf.is_some() {
            return Ok(());
        }
        // the prefill reads the context from the file: the rows decode steps wrote into the incomplete page first
        let pos = self.pos;
        if let Some(ls) = self.long.as_mut().filter(|l| l.tail_dirty) {
            ls.write_page(pos.saturating_sub(1) / ls.p)?; // the page of the last row written
            ls.tail_dirty = false;
        }
        self.long_pool_drop()?;
        let lcap = self.long.as_ref().unwrap().o.lcap;
        let row = self.kv.row_bytes();
        let g = &self.gpu;
        let kc = g.buffer(2 * lcap * row)?;
        let vc = g.buffer(2 * lcap * row)?;
        let pf = self.pf.as_mut().unwrap();
        let saved_cap = pf.pre.cap;
        pf.pre.set_capacity(g, lcap)?;
        let lsc = g.buffer_prio(rows.min(pf.c.rows) * (lcap / 4) * 4, crate::mlock::Prio::State)?;
        let old = std::mem::replace(&mut pf.c.lsc, lsc);
        g.unpin(&old);
        drop(old);
        g.sync_residency();
        self.long_pf = Some(Window { kc, vc, saved_lsc: None, saved_cap });
        Ok(())
    }

    fn long_pf_end(&mut self) {
        if let Some(w) = self.long_pf.take() {
            let _ = self.settle();
            let g = &self.gpu;
            let pf = self.pf.as_mut().unwrap();
            let _ = pf.pre.set_capacity(g, w.saved_cap);
            let lsc = match w.saved_lsc {
                Some(b) => b,
                None => g.buffer_prio(pf.c.rows * (w.saved_cap / 4) * 4, crate::mlock::Prio::State).expect("lsc"),
            };
            let big = std::mem::replace(&mut pf.c.lsc, lsc);
            g.unpin(&big);
            g.unpin(&w.kc);
            g.unpin(&w.vc);
            drop((big, w.kc, w.vc));
            g.sync_residency();
            if let Err(e) = self.long_pool_back() {
                panic!("long context: the KV pool could not be allocated again: {e}");
            }
        }
    }

    /// While a long prefill runs the pool's K / V buffers are freed (everything is in the file, the pool is refilled
    /// from it before the next decode step): the window and the score matrix take their place, so the pool can be as
    /// large as the decode allows. Every recorded list that binds them is dropped.
    fn long_pool_drop(&mut self) -> Result<()> {
        self.settle()?;
        self.lists.clear();
        self.icbs.clear();
        self.verify_drop_lists();
        for li in attn_states(self) {
            let st = &mut self.state[li];
            for b in [&mut st.kc, &mut st.vc] {
                if let Some(old) = b.replace(self.gpu.buffer(16)?) {
                    self.gpu.unpin(&old);
                }
            }
        }
        self.gpu.sync_residency();
        let ls = self.long.as_mut().unwrap();
        for l in 0..ATTN_LAYERS {
            for s in 0..ls.nslots {
                let pg = ls.page_of[l][s];
                if pg >= 0 {
                    ls.set_map(l, pg as usize, -1);
                    ls.page_of[l][s] = -1;
                }
                ls.rbit[l][s] = false;
            }
        }
        ls.fill = true;
        ls.pending.clear();
        // the pool buffers are gone: slot_piece refuses every slot until long_pool_back
        ls.pool_len = 0;
        Ok(())
    }

    fn long_pool_back(&mut self) -> Result<()> {
        let bytes = 2 * self.capacity * self.kv.row_bytes();
        let ai = attn_states(self);
        for &li in &ai {
            let st = &mut self.state[li];
            for b in [&mut st.kc, &mut st.vc] {
                *b = Some(self.gpu.buffer_prio(bytes, crate::mlock::Prio::State)?);
            }
        }
        self.gpu.sync_residency();
        let kc: Vec<Ptr> = ai.iter().map(|&li| Ptr(self.state[li].kc.as_ref().unwrap().raw_ptr() as usize)).collect();
        let vc: Vec<Ptr> = ai.iter().map(|&li| Ptr(self.state[li].vc.as_ref().unwrap().raw_ptr() as usize)).collect();
        let pool_len = pool_len(self, &ai);
        let ls = self.long.as_mut().unwrap();
        ls.kc = kc;
        ls.vc = vc;
        ls.pool_len = pool_len;
        Ok(())
    }

    /// Prefill of a beyond-RAM sequence (exact attention, the KV streamed through the window).
    pub fn long_prefill(&mut self, tokens: &[u32], progress: &mut dyn FnMut(usize, usize)) -> Result<PrefillStats> {
        Ok(self.long_prefill_cancellable(tokens, progress, &|| false)?.0)
    }

    /// As [`Engine::long_prefill`], polling `cancel` before every chunk; returns the tokens consumed. The prefill
    /// window stays allocated until the next decode step (consecutive prefill calls reuse it).
    pub fn long_prefill_cancellable(
        &mut self,
        tokens: &[u32],
        progress: &mut dyn FnMut(usize, usize),
        cancel: &dyn Fn() -> bool,
    ) -> Result<(PrefillStats, usize)> {
        let lcap = self.long.as_ref().ok_or_else(|| Error("long context off".into()))?.o.lcap;
        if self.pos + tokens.len() > lcap {
            return Err(Error(format!("context full ({} + {} > {lcap})", self.pos, tokens.len())));
        }
        let rows = self.long.as_ref().unwrap().o.pf_rows.min(self.pf.as_ref().unwrap().c.rows);
        self.long_pf_begin(rows)?;
        if let Some(l) = self.long.as_mut() {
            l.cold = true;
            l.fill = true;
        }
        self.long_prefill_inner(tokens, rows, progress, cancel)
    }

    fn long_prefill_inner(
        &mut self,
        tokens: &[u32],
        rows: usize,
        progress: &mut dyn FnMut(usize, usize),
        cancel: &dyn Fn() -> bool,
    ) -> Result<(PrefillStats, usize)> {
        let t0 = Instant::now();
        if self.ngram.ctx.is_empty() {
            self.ngram.ctx = vec![self.cfg.eos; self.cfg.ngram - 1];
        }
        let mut stats = PrefillStats {
            step: Step { token: 0, index: 0, gpu_s: 0.0, wall_s: 0.0 },
            gpu_s: 0.0,
            cpu_s: 0.0,
            chunks: 0,
        };
        // chunks of >= 5 rows (a last chunk of 1-4 rows would take the decode route in the normal prefill: here the
        // remainder joins the previous chunk when possible)
        let mut chunks = Vec::new();
        let mut done = 0;
        while done < tokens.len() {
            let mut n = (tokens.len() - done).min(rows);
            let rest = tokens.len() - done - n;
            if rest > 0 && rest <= 4 {
                n -= 16 - rest.min(16) + rest; // leave >= 5 rows for the last chunk
                n = n.max(1);
            }
            chunks.push((done, n));
            done += n;
        }
        let dir = self.long.as_ref().unwrap().o.dir.clone();
        let min_free = self.long.as_ref().unwrap().o.min_free;
        for (ci, &(c0, n)) in chunks.iter().enumerate() {
            if cancel() {
                stats.step.wall_s = t0.elapsed().as_secs_f64();
                return Ok((stats, c0));
            }
            if free_bytes(&dir).unwrap_or(0) < min_free {
                return Err(Error(format!("long context: less than {:.1} GB free on the disk", min_free as f64 / 1e9)));
            }
            let last = ci + 1 == chunks.len();
            let g = self.long_chunk(&tokens[c0..c0 + n], last)?;
            stats.gpu_s += g;
            stats.chunks += 1;
            progress(c0 + n, tokens.len());
        }
        let out = self.act.out.to_vec::<i32>();
        stats.step.token = out[1] as u32;
        stats.step.index = out[0] as u32;
        stats.step.wall_s = t0.elapsed().as_secs_f64();
        Ok((stats, tokens.len()))
    }

    /// One prefill chunk of a beyond-RAM sequence: command buffers cut after every attention layer's mixer; before
    /// it the layer's rows [0, pos) are read into the window, after it the chunk's rows are written back.
    fn long_chunk(&mut self, chunk: &[u32], head: bool) -> Result<f64> {
        let s = chunk.len();
        let pos = self.pos;
        if head && !self.pf.as_ref().unwrap().head.contains_key(&self.slot) {
            let rec = Recorder::default();
            self.enc_lm(&rec)?;
            let cmds = rec.finish();
            self.pf.as_mut().unwrap().head.insert(self.slot, cmds);
        }
        let inp = self.chunk_inputs(chunk, true)?;
        let new_groups = (pos / 4, (pos + s) / 4);
        {
            let pf = self.pf.as_ref().unwrap();
            let c = &pf.c;
            // SAFETY: the GPU is idle between chunks
            unsafe {
                c.write_bus(&inp.emb);
                if let Some(v) = &inp.ng {
                    c.emb.as_mut_slice::<u16>()[..v.len()].copy_from_slice(v);
                }
            }
            pf.pre.set_params(c, s, pos, new_groups);
        }
        let lcap = self.long.as_ref().unwrap().o.lcap;
        let nl = self.layers.len();
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut gpu_s = 0.0;
        let run = |e: &Engine, parts: &[(usize, usize)], fin: bool| -> Result<f64> {
            let pf = e.pf.as_ref().unwrap();
            let host = prefill::Host { e, par: e.par };
            let tm = e.gpu.run_concurrent(|enc: &crate::gpu::Encoder| {
                for &(i, part) in parts {
                    pf.pre.encode_layer_part(enc, &host, i, part, s, pos, new_groups, &pf.c)?;
                }
                if fin && head {
                    pf.pre.encode_final(enc, &host, s, &pf.c)?;
                    pf.pre.copy_last_row(enc, &pf.c, Arg::from(&e.act.mixed))?;
                    enc.barrier();
                    enc.replay(&pf.head[&e.slot]);
                }
                Ok(())
            })?;
            Ok(tm.seconds)
        };
        let mut ai = 0;
        for i in 0..nl {
            let attn = matches!(self.layers[i].mixer, Mixer::Attn(_));
            parts.push((i, 0));
            parts.push((i, 1));
            if attn {
                let (ls, w) = (self.long.as_ref().unwrap(), self.long_pf.as_ref().unwrap());
                let t = Instant::now();
                let rb = ls.window_load(w, lcap, ai, pos)?;
                let rd_s = t.elapsed().as_secs_f64();
                gpu_s += run(self, &parts, false)?;
                parts.clear();
                let (ls, w) = (self.long.as_ref().unwrap(), self.long_pf.as_ref().unwrap());
                let t = Instant::now();
                let wb = ls.window_store(w, lcap, ai, pos, s)?;
                let wr_s = t.elapsed().as_secs_f64();
                let st = &mut self.long.as_mut().unwrap().stats;
                st.pf_read += rb;
                st.pf_read_s += rd_s;
                st.pf_write += wb;
                st.pf_write_s += wr_s;
                ai += 1;
            }
            parts.push((i, 2));
            parts.push((i, 3));
        }
        gpu_s += run(self, &parts, true)?;
        self.pos += s;
        self.par ^= 1;
        let ls = self.long.as_mut().unwrap();
        ls.stats.pf_gpu_s += gpu_s;
        ls.on_ssd = self.pos / ls.p;
        Ok(gpu_s)
    }

    /// After a prefill: every layer's pool holds the sink, then the newest pages (read from the file).
    fn long_fill_pool(&mut self) -> Result<()> {
        let pos = self.pos;
        let ls = self.long.as_mut().unwrap();
        let p = ls.p;
        let last = pos.div_ceil(p); // pages holding rows [0, pos)
                                    // the CLOCK region filled up to a headroom of one step's worst-case loads
        let clock = ls.nslots - ls.ring();
        let keep = clock - (KG + MARGIN + 64).min(clock / 4);
        let mut jobs = Vec::new();
        for l in 0..ATTN_LAYERS {
            let mut want: Vec<usize> = (0..(SINK / p).min(last)).collect();
            let mut pg = last;
            let mut older = 0;
            while pg > SINK / p && older < keep {
                pg -= 1;
                if !ls.recent(pg, pos) {
                    older += 1;
                }
                want.push(pg);
            }
            for pg in want {
                let (s, new) = ls.map(l, pg, pos)?;
                if new {
                    jobs.push((l, pg, s));
                }
            }
        }
        // (a small pool: a slot given to a page and then to another one is read once, for its final page)
        let jobs = final_jobs(jobs, &ls.page_of);
        let t = Instant::now();
        ls.read_pages(&jobs)?;
        ls.stats.loads += jobs.len() as u64;
        ls.stats.load_s += t.elapsed().as_secs_f64();
        Ok(())
    }

    /// One decode step of the beyond-RAM sequence (relaxed tier), with the page I/O around it.
    pub fn long_step(&mut self, token: u32) -> Result<Step> {
        if self.long_pf.is_some() {
            self.long_pf_end();
        }
        if self.long.as_ref().is_some_and(|l| l.fill) {
            // pool: the pinned and newest pages of every layer
            self.long.as_mut().unwrap().fill = false;
            self.long_fill_pool()?;
        }
        if self.long.as_ref().is_some_and(|l| l.cold) {
            // probe: one step from a checkpoint, make what it selects resident, roll back
            self.long.as_mut().unwrap().cold = false;
            let cp = self.snapshot_state();
            self.long_step_inner(token)?;
            self.restore_state(&cp, None)?;
            let ls = self.long.as_mut().unwrap();
            ls.cold = false; // (restore_state marks it cold)
                             // overlap mode: what the probe wanted must be resident for the first real step (the answer's first
                             // tokens are where the document is read: tested, a probe whose pages arrive one step late is no probe)
            let pending = std::mem::take(&mut ls.pending);
            ls.read_pages(&pending)?;
            for &(l, pg, s) in &pending {
                if ls.page_of[l][s] == pg as i32 {
                    ls.set_map(l, pg, s as i32);
                }
            }
        }
        self.long_step_inner(token)
    }

    fn long_step_inner(&mut self, token: u32) -> Result<Step> {
        let pos = self.pos;
        let mut ls = self.long.take().ok_or_else(|| Error("long context off".into()))?;
        let r = (|| -> Result<Step> {
            let p = ls.p;
            let pg = pos / p;
            let mut jobs = Vec::new();
            for l in 0..ATTN_LAYERS {
                let (s, new) = ls.map(l, pg, pos)?;
                if s != pg % ls.ring() {
                    return Err(Error(format!("long context: page {pg} of layer {l} outside the recent ring")));
                }
                if new && pg * p < pos {
                    jobs.push((l, pg, s)); // a partly written page (the prefill's last one)
                }
            }
            ls.read_pages(&jobs)?;
            let wrow = (pg % ls.ring()) * p + pos % p;
            // write-back of the page completed by the previous step, overlapping this step's GPU work
            let wb = (pos > 0 && pos.is_multiple_of(p) && pos / p > ls.on_ssd).then(|| pos / p - 1);
            let mut wr = Ok(());
            let mut rd = Ok(());
            let pending = std::mem::take(&mut ls.pending);
            let lsr = &ls;
            let st = self.step_tiered(token, wrow, &mut || {
                if let Some(pg) = wb {
                    wr = lsr.write_page(pg);
                }
                // overlap mode: the slots reserved after the previous step are not in this step's table
                rd = lsr.read_pages(&pending);
            })?;
            wr?;
            rd?;
            for &(l, pg, s) in &pending {
                if ls.page_of[l][s] == pg as i32 {
                    ls.set_map(l, pg, s as i32);
                }
            }
            ls.stats.loads += pending.len() as u64; // (read while the GPU ran: no time on the critical path)
            if let Some(pg) = wb {
                ls.on_ssd = ls.on_ssd.max(pg + 1);
                ls.stats.written_pages += 1;
            }
            ls.tail_dirty = true;
            // selection feedback: reference bits of the selected pages; plan + read the exact top (KG + MARGIN)
            let tp = Instant::now();
            let npos = self.pos;
            let mut raws: Vec<&[f32]> = Vec::with_capacity(ATTN_LAYERS);
            let mut dropped = 0usize;
            let mut total = 0usize;
            for l in 0..ATTN_LAYERS {
                let (sel, raw) = self.tier_layer(l);
                for &t in sel {
                    let s = ls.slot_of[l][t as usize / p];
                    if s >= 0 {
                        ls.rbit[l][s as usize] = true;
                    }
                }
                raws.push(raw);
            }
            let plan = LongSeq::plan(&raws, p);
            for (l, (pages, top)) in plan.iter().enumerate() {
                for &pg in &pages[..*top] {
                    total += 1;
                    if ls.slot_of[l][pg] < 0 {
                        dropped += 1;
                    }
                }
            }
            ls.stats.plan_s += tp.elapsed().as_secs_f64();
            let tl = Instant::now();
            let mut jobs = Vec::new();
            // at most half the CLOCK slots per step (small pools: the margin would evict what was just read)
            let limit = (ls.nslots - ls.ring()) / 2;
            for (l, (pages, top)) in plan.iter().enumerate() {
                for (k, &pg) in pages.iter().enumerate().take(limit) {
                    if pg >= ls.on_ssd {
                        continue; // newest page: pinned, already resident
                    }
                    if ls.o.overlap && !ls.recent(pg, npos) {
                        // reserve a slot now (evicted from the table), read it during the next step
                        if ls.slot_of[l][pg] == -1 {
                            let s = ls.take_slot(l, npos)?;
                            ls.page_of[l][s] = pg as i32;
                            ls.rbit[l][s] = true;
                            ls.slot_of[l][pg] = -2; // pending (the GPU table keeps -1)
                            ls.pending.push((l, pg, s));
                        }
                        continue;
                    }
                    let (s, new) = ls.map(l, pg, npos)?;
                    if new {
                        jobs.push((l, pg, s));
                    }
                    if k < *top {
                        ls.rbit[l][s] = true; // the exact top-KG pages count as referenced
                    }
                }
            }
            // a slot loaded and then given to another page in the same pass: only its final page is read
            let jobs = final_jobs(jobs, &ls.page_of);
            let lsp = &mut ls.pending;
            let po = &ls.page_of;
            lsp.retain(|&(l, pg, s)| po[l][s] == pg as i32);
            ls.read_pages(&jobs)?;
            ls.stats.loads += jobs.len() as u64;
            ls.stats.load_s += tl.elapsed().as_secs_f64();
            ls.stats.dropped += dropped as f64 / total.max(1) as f64;
            ls.stats.steps += 1;
            Ok(st)
        })();
        self.long = Some(ls);
        r
    }
}

impl Engine {
    /// After `restore_state` to position `pos` of the long sequence: pages from the position on are rewritten; the
    /// next step probes again.
    pub(super) fn long_restored(&mut self, pos: usize) {
        if let Some(l) = self.long.as_mut() {
            l.on_ssd = l.on_ssd.min(pos / l.p);
            l.cold = true;
            // the page at the position: its decode-written rows are in its slot if it is still mapped, else in the
            // file (it was completed and written back)
            let pg = pos.saturating_sub(1) / l.p;
            l.tail_dirty = l.tail_dirty && (0..ATTN_LAYERS).all(|a| l.slot_of[a].get(pg).is_some_and(|&s| s >= 0));
        }
    }
}

const LONG_MAGIC: &[u8; 8] = b"MILONG01";

/// Bytes of group keys per attention layer in a saved `.kg` file of a long sequence at `pos` (logical capacity
/// `lcap`), checked against the file's length `kg_len` (a truncated or foreign file was copied out of bounds before).
fn resume_kg_per_layer(pos: usize, lcap: usize, kg_len: usize) -> Result<usize> {
    if pos > lcap {
        return Err(Error(format!("long resume: position {pos} beyond the capacity {lcap}")));
    }
    let per = pos / 4 * 256;
    if kg_len != ATTN_LAYERS * per {
        return Err(Error(format!("long resume: group keys of {kg_len} bytes, {} expected", ATTN_LAYERS * per)));
    }
    Ok(per)
}

impl Engine {
    /// Saves the long sequence (between steps / prefill calls) to `<path>.kv` (an APFS clone of the sequence file),
    /// `<path>.kg` (group keys) and `<path>.lstate` (position, recurrent state). Resumable with [`Engine::long_resume`].
    pub fn long_save(&mut self, path: &Path) -> Result<()> {
        self.settle()?;
        let pos = self.pos;
        // the rows decode steps wrote into the incomplete page go to the file first
        if let Some(ls) = self.long.as_mut().filter(|l| l.tail_dirty) {
            ls.write_page(pos.saturating_sub(1) / ls.p)?; // the page of the last row written
            ls.tail_dirty = false;
        }
        let ls = self.long.as_ref().ok_or_else(|| Error("long context off".into()))?;
        super::swap::clone_file(&ls.path, &path.with_extension("kv")).map_err(|e| Error(format!("long save: {e}")))?;
        let mut kg = Vec::with_capacity(ATTN_LAYERS * pos / 4 * 256);
        for l in 0..ATTN_LAYERS {
            let b = self.tier_kg(l).unwrap();
            // SAFETY: GPU idle (settled above; no command buffer in flight between steps)
            kg.extend_from_slice(&unsafe { b.as_slice::<u8>() }[..pos / 4 * 256]);
        }
        std::fs::write(path.with_extension("kg"), &kg).map_err(|e| Error(format!("long save: {e}")))?;
        let cp = self.snapshot_state();
        let mut b = LONG_MAGIC.to_vec();
        for v in [pos as u64, ls.on_ssd as u64, ls.o.lcap as u64, ls.p as u64, cp.ctx.len() as u64] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        for c in &cp.ctx {
            b.extend_from_slice(&(*c as u64).to_le_bytes());
        }
        b.extend_from_slice(&(cp.bufs.len() as u64).to_le_bytes());
        for x in &cp.bufs {
            b.extend_from_slice(&(x.len() as u64).to_le_bytes());
            b.extend_from_slice(x);
        }
        std::fs::write(path.with_extension("lstate"), &b).map_err(|e| Error(format!("long save: {e}")))?;
        Ok(())
    }

    /// Restores a long sequence saved by [`Engine::long_save`] into this (empty) engine: `o` as for
    /// [`Engine::long_begin`] (same page size and logical capacity). Returns the position.
    pub fn long_resume(&mut self, o: LongOpts, path: &Path) -> Result<usize> {
        let b = std::fs::read(path.with_extension("lstate")).map_err(|e| Error(format!("long resume: {e}")))?;
        if b.get(..8) != Some(&LONG_MAGIC[..]) {
            return Err(Error("long resume: not a saved long sequence".into()));
        }
        let off = std::cell::Cell::new(8usize);
        let rd = || -> Result<u64> {
            let o = off.get();
            let v = b.get(o..o + 8).ok_or_else(|| Error("long resume: truncated".into()))?;
            off.set(o + 8);
            Ok(u64::from_le_bytes(v.try_into().unwrap()))
        };
        let (pos, on_ssd, lcap, p, nc) =
            (rd()? as usize, rd()? as usize, rd()? as usize, rd()? as usize, rd()? as usize);
        let mut ctx = Vec::with_capacity(nc);
        for _ in 0..nc {
            ctx.push(rd()? as i64);
        }
        let nb = rd()? as usize;
        let mut bufs = Vec::with_capacity(nb);
        for _ in 0..nb {
            let n = rd()? as usize;
            let o = off.get();
            let v = b.get(o..o + n).ok_or_else(|| Error("long resume: truncated".into()))?.to_vec();
            off.set(o + n);
            bufs.push(crate::mlock::LockedBytes::new(v, crate::mlock::Kind::Snapshot));
        }
        if p != o.page || lcap != o.lcap.div_ceil(BLOCK) * BLOCK {
            return Err(Error("long resume: different page size or capacity".into()));
        }
        let kg = std::fs::read(path.with_extension("kg")).map_err(|e| Error(format!("long resume: {e}")))?;
        let per = resume_kg_per_layer(pos, lcap, kg.len())?;
        self.reset();
        self.long_begin(o)?;
        // the saved file replaces the new one
        {
            let ls = self.long.as_mut().unwrap();
            super::swap::clone_file(&path.with_extension("kv"), &ls.path)
                .map_err(|e| Error(format!("long resume: {e}")))?;
            let f = std::fs::OpenOptions::new()
                .read(true)
                .write(true)
                .open(&ls.path)
                .map_err(|e| Error(format!("long resume: {e}")))?;
            // SAFETY: fcntls on an open descriptor
            unsafe {
                libc::fcntl(f.as_raw_fd(), libc::F_NOCACHE, 1);
                libc::fcntl(f.as_raw_fd(), libc::F_RDAHEAD, 0);
            }
            ls.file = f;
            ls.on_ssd = on_ssd;
            ls.fill = true;
            ls.cold = true;
        }
        for l in 0..ATTN_LAYERS {
            let d = self.tier_kg(l).unwrap();
            // SAFETY: GPU idle (long_begin settled; nothing was submitted since); bounds checked by the slicing
            unsafe { d.as_mut_slice::<u8>()[..per].copy_from_slice(&kg[l * per..(l + 1) * per]) };
        }
        let cp = Snapshot { pos, ctx, bufs, kv: false };
        self.restore_state(&cp, None)?;
        // restore_state lowered on_ssd to pos / p: the saved value is the same or lower
        Ok(pos)
    }
}

impl Engine {
    /// Overlapped page reads on / off for the long sequence (see [`LongOpts::overlap`]).
    pub fn long_set_overlap(&mut self, on: bool) {
        if let Some(l) = self.long.as_mut() {
            l.o.overlap = on;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A saved long sequence's group keys must match its position (truncated / foreign files were copied out of
    /// bounds into the tier buffers)
    /// no two page reads of a pass target the same slot
    #[test]
    fn page_reads_one_per_slot() {
        // layer 0: slot 3 went to page 7, then page 9, then page 7 again; slot 4 holds page 2
        let page_of = vec![vec![-1, -1, -1, 7, 2]];
        let jobs = vec![(0, 7, 3), (0, 9, 3), (0, 2, 4), (0, 7, 3)];
        assert_eq!(final_jobs(jobs, &page_of), vec![(0, 2, 4), (0, 7, 3)]);
    }

    #[test]
    fn resume_checks_the_group_keys() {
        let per = 4096 / 4 * 256;
        assert_eq!(resume_kg_per_layer(4096, 65536, ATTN_LAYERS * per).unwrap(), per);
        assert!(resume_kg_per_layer(4096, 65536, ATTN_LAYERS * per - 1).is_err());
        assert!(resume_kg_per_layer(4096, 65536, 0).is_err());
        assert!(resume_kg_per_layer(70000, 65536, ATTN_LAYERS * (70000 / 4 * 256)).is_err());
        assert_eq!(resume_kg_per_layer(0, 65536, 0).unwrap(), 0);
    }
}
