// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Offload strategy (discrete GPUs whose VRAM is smaller than the expert store, e.g. RTX 3080 10 GB): the expert
//! records stay in pinned, device-mapped host memory, each layer keeps LRU pools of VRAM slots per record format, and
//! the CPU computes part of the misses (cpu_experts.rs). Residency lives on the device and changes only in kernels
//! (offload.cuh `off_plan`), so a decode step is still one CUDA graph.
//!
//! - Host store: experts.bin read once, sequentially (a FIFO works: the store can be streamed from another machine),
//!   into 1 GiB chunks of mapped pinned memory.
//! - Slots: the VRAM left after the dense weights, KV cache and buffers (or MICRINF_OFFLOAD_VRAM_GB) is split evenly
//!   over the layers; each layer's share goes to its records in file order (the store writes the hottest first), so
//!   the pools hold as many slots per format as those records need. FP16 records are copied to VRAM for good.
use std::io::Read;
use std::path::Path;

use crate::cuda::{DevBuf, HostBuf};
use crate::params::{OffJob, OffLayer, OFF_MAX_PAIRS};
use crate::store::{self, IndexEntry, LayerExperts, NFMT};
use crate::util::{Error, Result};

const EXPERTS: usize = 256;
const CHUNK: usize = 1 << 30;

/// Options (environment): MICRINF_OFFLOAD_VRAM_GB (slot budget; default: free VRAM minus MICRINF_OFFLOAD_RESERVE_MB,
/// 640), MICRINF_OFFLOAD_CPU_THREADS (physical cores - 1, 1..12), MICRINF_OFFLOAD_CPU_EXPERTS (CPU experts per pass, 8),
/// MICRINF_OFFLOAD_CPU_GBPS (22), MICRINF_OFFLOAD_PCIE_GBPS (12.5), MICRINF_OFFLOAD_TRELLIS_RATE (CPU trellis
/// throughput relative to INT8, 0.8), MICRINF_OFFLOAD_STATS=1 (counters at exit).
#[derive(Clone, Debug)]
pub struct OffloadOpts {
    pub vram_gb: Option<f64>,
    pub reserve_mb: usize,
    pub cpu_threads: usize,
    pub cpu_budget: usize,
    /// CPU experts per multi-row pass (MICRINF_OFFLOAD_CPU_EXPERTS_PASS, 16)
    pub cpu_budget_pass: usize,
    pub cpu_gbps: f32,
    pub pcie_gbps: f32,
    pub trellis_rate: f32,
    pub stats: bool,
}

impl OffloadOpts {
    pub fn from_env() -> OffloadOpts {
        fn env<T: std::str::FromStr>(k: &str) -> Option<T> {
            std::env::var(k).ok().and_then(|v| v.parse().ok())
        }
        OffloadOpts {
            vram_gb: env("MICRINF_OFFLOAD_VRAM_GB"),
            reserve_mb: env("MICRINF_OFFLOAD_RESERVE_MB").unwrap_or(640),
            cpu_threads: env("MICRINF_OFFLOAD_CPU_THREADS")
                .unwrap_or_else(|| crate::hw::default_cpu_threads(&crate::hw::detect_cpu())),
            cpu_budget: env("MICRINF_OFFLOAD_CPU_EXPERTS").unwrap_or(8),
            cpu_budget_pass: env("MICRINF_OFFLOAD_CPU_EXPERTS_PASS").unwrap_or(16),
            cpu_gbps: env("MICRINF_OFFLOAD_CPU_GBPS").unwrap_or(22.0),
            pcie_gbps: env("MICRINF_OFFLOAD_PCIE_GBPS").unwrap_or(12.5),
            trellis_rate: env("MICRINF_OFFLOAD_TRELLIS_RATE").unwrap_or(0.8),
            stats: std::env::var("MICRINF_OFFLOAD_STATS").map(|v| v == "1").unwrap_or(false),
        }
    }
}

/// Every record of the store in mapped pinned host memory.
pub struct HostStore {
    _chunks: Vec<HostBuf>,
    /// [layer * 256 + expert]: (host address, device address)
    pub rec: Vec<(u64, u64)>,
    pub fmt: Vec<i32>,
    pub bytes: usize,
    /// records left in the file (memory-mapped, CPU only)
    pub cold_bytes: usize,
}

impl HostStore {
    /// Reads experts.bin of `dir` in file order (sequential reads only) into at most `ram` bytes of pinned memory (the
    /// hottest records; the rest stays in the file, memory-mapped, for the CPU). The pages read are dropped from the
    /// page cache behind the reads (the pinned copy is all the engine uses).
    pub fn load(dir: &Path, index: &[IndexEntry], layers: usize, ram: usize) -> Result<HostStore> {
        let t0 = std::time::Instant::now();
        let mut order: Vec<&IndexEntry> = index.iter().filter(|e| (e.layer as usize) < layers).collect();
        order.sort_by_key(|e| e.offset);
        let mut rec = vec![(0u64, 0u64); layers * EXPERTS];
        let mut fmt = vec![-1i32; layers * EXPERTS];
        // pinned budget (policy::pinned_budget; MICRINF_OFFLOAD_RAM_GB overrides). Records past it (the coldest: the
        // store writes the hottest first) stay in the file, memory-mapped: the CPU computes them from the page cache
        // (they have no device view).
        let mut pinned_n = 0usize;
        let mut acc = 0usize;
        for e in &order {
            if acc + e.size as usize > ram {
                break;
            }
            acc += e.size as usize;
            pinned_n += 1;
        }
        let (order, cold) = order.split_at(pinned_n);
        let cold_bytes: usize = cold.iter().map(|e| e.size as usize).sum();
        if !cold.is_empty() {
            let path = dir.join("experts.bin");
            let file = std::fs::File::open(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
            let len = file.metadata()?.len() as usize;
            // SAFETY: read-only shared mapping of the store file, not modified while the engine runs
            let p = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_SHARED,
                    std::os::unix::io::AsRawFd::as_raw_fd(&file),
                    0,
                )
            };
            if p == libc::MAP_FAILED {
                return Err(Error(
                    "experts.bin: mmap failed (a store larger than MICRINF_OFFLOAD_RAM_GB must be a regular file)"
                        .into(),
                ));
            }
            for e in cold {
                let i = e.layer as usize * EXPERTS + e.expert as usize;
                rec[i] = (p as u64 + e.offset, 0);
                fmt[i] = e.format;
            }
            let cb: u64 = cold.iter().map(|e| e.size).sum();
            eprintln!(
                "expert store: {} coldest records ({:.2} GB) left in the file (CPU only)",
                cold.len(),
                cb as f64 / 1e9
            );
        }
        // chunk plan: records packed in file order, a chunk never splits a record
        let mut sizes = Vec::new();
        let mut cur = 0usize;
        for e in order {
            if cur + e.size as usize > CHUNK && cur > 0 {
                sizes.push(cur);
                cur = 0;
            }
            cur += e.size as usize;
        }
        if cur > 0 {
            sizes.push(cur);
        }
        let mut chunks = Vec::with_capacity(sizes.len());
        for &n in &sizes {
            chunks.push(HostBuf::mapped(n, false)?);
        }
        let path = dir.join("experts.bin");
        let raw = std::fs::File::open(&path).map_err(|e| Error(format!("{}: {e}", path.display())))?;
        let regular = raw.metadata().map(|m| m.is_file()).unwrap_or(false);
        let fadv = raw.try_clone()?;
        // SAFETY: advisory call on an open descriptor
        unsafe { libc::posix_fadvise(std::os::unix::io::AsRawFd::as_raw_fd(&raw), 0, 0, libc::POSIX_FADV_SEQUENTIAL) };
        let mut f = std::io::BufReader::with_capacity(8 << 20, raw);
        let mut dropped = 0u64;
        let mut pos = 0u64;
        let (mut ci, mut co) = (0usize, 0usize);
        let mut skip = vec![0u8; 1 << 20];
        let total: usize = sizes.iter().sum();
        let mut done = 0usize;
        for e in order {
            let n = e.size as usize;
            if co + n > sizes[ci] {
                ci += 1;
                co = 0;
            }
            if e.offset < pos {
                return Err(Error("experts.bin: overlapping records".into()));
            }
            let mut gap = e.offset - pos;
            while gap > 0 {
                let m = gap.min(skip.len() as u64) as usize;
                f.read_exact(&mut skip[..m])?;
                gap -= m as u64;
            }
            let c = &chunks[ci];
            // SAFETY: in range of the chunk (planned above)
            let dst = unsafe { std::slice::from_raw_parts_mut(c.ptr.add(co), n) };
            f.read_exact(dst).map_err(|er| Error(format!("experts.bin at {}: {er}", e.offset)))?;
            let i = e.layer as usize * EXPERTS + e.expert as usize;
            rec[i] = (c.ptr as u64 + co as u64, c.dev + co as u64);
            fmt[i] = e.format;
            co += n;
            pos = e.offset + n as u64;
            done += n;
            // the copy is pinned: drop the file pages read so far (every 256 MB) so the page cache does not push
            // other memory to swap while the store loads
            if regular && pos - dropped >= 256 << 20 {
                crate::ngram::drop_cache(&fadv, dropped, pos - dropped);
                dropped = pos;
            }
            if done % (4 << 30) < n {
                eprintln!(
                    "expert store: {:.1} / {:.1} GB in pinned memory ({:.0} MB/s)",
                    done as f64 / 1e9,
                    total as f64 / 1e9,
                    done as f64 / 1e6 / t0.elapsed().as_secs_f64()
                );
            }
        }
        if regular {
            crate::ngram::drop_cache(&fadv, dropped, 0);
        }
        if fmt.iter().any(|&f| f < 0) {
            return Err(Error("expert store: records missing".into()));
        }
        eprintln!(
            "expert store: {:.2} GB in pinned host memory in {:.1} s",
            total as f64 / 1e9,
            t0.elapsed().as_secs_f64()
        );
        Ok(HostStore { _chunks: chunks, rec, fmt, bytes: total, cold_bytes })
    }
}

/// One layer's residency state on the device.
pub struct OffLayerState {
    _arrays: DevBuf,
    /// (format, slot arena)
    pub pools: Vec<(usize, crate::cuda::VmmArena)>,
    /// slots in use per format (host copy; device copy read by off_plan)
    pub active: [i32; NFMT],
    pub active_dev: DevBuf,
    _lru: DevBuf,
    _resident: Vec<DevBuf>,
    pub param: OffLayer,
}

/// Shared buffers of the CPU path (host-mapped) and the pass outputs of `off_plan`.
pub struct OffShared {
    pub job: HostBuf,
    pub hidden: HostBuf,
    pub cpu_out: HostBuf,
    pub done: HostBuf,
    /// device: src u64 [32], dst u64 [32], cpu i32 [32], seq, expected, stats u64 [6]
    pub dev: DevBuf,
}

impl OffShared {
    pub fn new() -> Result<OffShared> {
        Ok(OffShared {
            job: HostBuf::mapped(std::mem::size_of::<OffJob>(), true)?,
            hidden: HostBuf::mapped(4 * 2048 * 2, true)?,
            cpu_out: HostBuf::mapped(OFF_MAX_PAIRS * 2048 * 2, true)?,
            done: HostBuf::mapped(64, true)?,
            dev: DevBuf::zeroed(OFF_MAX_PAIRS * 20 + 64 + 6 * 8)?,
        })
    }
    pub fn src(&self) -> u64 {
        self.dev.ptr
    }
    pub fn dst(&self) -> u64 {
        self.dev.at(OFF_MAX_PAIRS * 8)
    }
    pub fn cpu(&self) -> u64 {
        self.dev.at(OFF_MAX_PAIRS * 16)
    }
    pub fn seq(&self) -> u64 {
        self.dev.at(OFF_MAX_PAIRS * 20)
    }
    pub fn expected(&self) -> u64 {
        self.dev.at(OFF_MAX_PAIRS * 20 + 4)
    }
    pub fn stats(&self) -> u64 {
        self.dev.at(OFF_MAX_PAIRS * 20 + 64)
    }
}

/// The experts table of an offloaded layer (base addresses = host records; FP16 records copied to VRAM) and the
/// layer's gate_up input signs.
pub fn layer_experts(host: &HostStore, layer: usize) -> Result<(LayerExperts, Vec<DevBuf>)> {
    let mut ptrs = vec![0u64; EXPERTS];
    let mut fmts = vec![0i32; EXPERTS];
    let mut resident = Vec::new();
    let mut counts = [0usize; NFMT];
    let mut sign: Option<Vec<u8>> = None;
    for e in 0..EXPERTS {
        let i = layer * EXPERTS + e;
        let f = host.fmt[i];
        fmts[e] = f;
        let n = store::record_bytes(f).ok_or_else(|| Error(format!("L{layer} E{e}: unknown record format {f}")))?;
        counts[f as usize] += 1;
        if f == 0 {
            // FP16: few, kept in VRAM
            let d = DevBuf::new(n)?;
            // SAFETY: host record of n bytes
            crate::cuda::copy_h2d(d.ptr, unsafe { std::slice::from_raw_parts(host.rec[i].0 as *const u8, n) })?;
            ptrs[e] = d.ptr;
            resident.push(d);
        } else {
            ptrs[e] = host.rec[i].1;
        }
        if let Some(so) = store::trellis_sign_offset(f) {
            // SAFETY: inside the host record
            let s = unsafe { std::slice::from_raw_parts((host.rec[i].0 + so) as *const u8, 2048) }.to_vec();
            match &sign {
                None => sign = Some(s),
                Some(x) if *x != s => return Err(Error(format!("L{layer} E{e}: gate_up input signs differ"))),
                _ => {}
            }
        }
    }
    let mut tb = Vec::with_capacity(EXPERTS * 12);
    for p in &ptrs {
        tb.extend_from_slice(&p.to_le_bytes());
    }
    for f in &fmts {
        tb.extend_from_slice(&f.to_le_bytes());
    }
    Ok((
        LayerExperts {
            buf: DevBuf::new(256)?,
            table: DevBuf::from_slice(&tb)?,
            sign: DevBuf::from_slice(&sign.unwrap_or_else(|| vec![0u8; 2048]))?,
            counts,
        },
        resident,
    ))
}

/// Slot pools of one layer (`share` bytes of VRAM) and its device residency state.
pub fn layer_state(
    host: &HostStore,
    ex: &LayerExperts,
    layer: usize,
    share: usize,
    o: &OffloadOpts,
    cpu_trellis: bool,
    dev: i32,
) -> Result<OffLayerState> {
    // slots per format: the layer's records in file order (hottest first) until the share is used
    let mut slots = [0usize; NFMT];
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by_key(|&e| host.rec[layer * EXPERTS + e].0);
    let mut used = 0usize;
    for &e in &order {
        let f = host.fmt[layer * EXPERTS + e] as usize;
        if f == 0 {
            continue;
        }
        let n = store::record_bytes(f as i32).unwrap().div_ceil(256) * 256;
        if used + n > share {
            break;
        }
        used += n;
        slots[f] += 1;
    }
    let mut pools = Vec::new();
    let mut param = OffLayer { base: ex.table.ptr, fmt: ex.table.ptr + 2048, ..Default::default() };
    for f in 1..NFMT {
        let sb = store::record_bytes(f as i32).unwrap().div_ceil(256) * 256;
        param.slot_bytes[f] = sb as i64;
        if slots[f] > 0 {
            // VMM arena: tail slots can be released for the KV cache and taken back (elastic VRAM)
            let mut a = crate::cuda::VmmArena::reserve(dev, slots[f] * sb)?;
            a.back(0, slots[f] * sb)?;
            param.pool[f] = a.ptr;
            param.slots[f] = slots[f] as i32;
            pools.push((f, a));
        }
        param.cpu_rate[f] = if store::trellis_bits(f as i32).is_some() { o.trellis_rate } else { 1.0 };
    }
    // arrays: host [256] u64, hrec [256] u64, slot [256] i32, freq [256] u32, clock
    let mut a: Vec<u8> = Vec::with_capacity(EXPERTS * 24 + 16);
    for e in 0..EXPERTS {
        a.extend_from_slice(&host.rec[layer * EXPERTS + e].1.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let f = host.fmt[layer * EXPERTS + e];
        // CPU-capable records: INT8, INT4, and trellis when the CPU has AVX2 (FP16 is resident)
        let cpu = f == 1 || f == 4 || (store::trellis_bits(f).is_some() && cpu_trellis);
        let h = if cpu { host.rec[layer * EXPERTS + e].0 } else { 0 };
        a.extend_from_slice(&h.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let s: i32 = if host.fmt[layer * EXPERTS + e] == 0 { -2 } else { -1 };
        a.extend_from_slice(&s.to_le_bytes());
    }
    a.extend(std::iter::repeat(0u8).take(EXPERTS * 4 + 16));
    let arrays = DevBuf::from_slice(&a)?;
    param.host = arrays.ptr;
    param.hrec = arrays.at(EXPERTS * 8);
    param.slot = arrays.at(EXPERTS * 16);
    param.freq = arrays.at(EXPERTS * 20);
    param.clock = arrays.at(EXPERTS * 24);
    // LRU: owner i32 [slots] (-1), stamp u32 [slots] per format
    let total: usize = slots.iter().sum();
    let mut l = Vec::with_capacity(total * 8 + 8);
    for f in 0..NFMT {
        for _ in 0..slots[f] {
            l.extend_from_slice(&(-1i32).to_le_bytes());
        }
    }
    l.extend(std::iter::repeat(0u8).take(total * 4 + 8));
    let lru = DevBuf::from_slice(&l)?;
    let (mut oo, mut so) = (0usize, total * 4);
    for f in 0..NFMT {
        if slots[f] > 0 {
            param.owner[f] = lru.at(oo);
            param.stamp[f] = lru.at(so);
            oo += slots[f] * 4;
            so += slots[f] * 4;
        }
    }
    let active: Vec<i32> = (0..8).map(|f| if f < NFMT { slots[f] as i32 } else { 0 }).collect();
    let active_dev = DevBuf::from_slice(&active)?;
    param.active = active_dev.ptr;
    Ok(OffLayerState {
        _arrays: arrays,
        pools,
        _lru: lru,
        _resident: Vec::new(),
        active: active[..NFMT].try_into().unwrap(),
        active_dev,
        param,
    })
}

impl OffLayerState {
    /// Bytes the layer would free by releasing `n` more slots of its largest pool (0 when it has none to give).
    pub fn largest(&self) -> Option<usize> {
        (1..NFMT).filter(|&f| self.active[f] > 0).max_by_key(|&f| self.active[f] as i64 * self.param.slot_bytes[f])
    }
    /// Sets the active slot count of format `f` (the evictions are done by the caller's kernel first) and releases
    /// or backs the arena chunks accordingly; returns (bytes released, bytes backed).
    pub fn set_active(&mut self, f: usize, n: i32) -> Result<(usize, usize)> {
        let sb = self.param.slot_bytes[f] as usize;
        let n = n.clamp(0, self.param.slots[f]);
        let mut r = (0, 0);
        if let Some((_, a)) = self.pools.iter_mut().find(|(g, _)| *g == f) {
            if n < self.active[f] {
                r.0 = a.trim_range(n as usize * sb, a.len)?;
            } else {
                r.1 = a.back(0, n as usize * sb)?;
            }
        }
        self.active[f] = n;
        let mut v = [0i32; 8];
        v[..NFMT].copy_from_slice(&self.active);
        self.active_dev.write(0, crate::util::as_bytes(&v))?;
        Ok(r)
    }
    pub fn keep(&mut self, resident: Vec<DevBuf>) {
        self._resident = resident;
    }
    pub fn slots(&self) -> [i32; NFMT] {
        self.param.slots
    }
}
