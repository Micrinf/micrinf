// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Offload strategy (discrete GPUs whose VRAM is smaller than the expert store, e.g. RTX 3080 10 GB): the expert
//! records stay in pinned, device-mapped host memory, each layer keeps LRU pools of VRAM slots per record format, and
//! the CPU computes part of the misses (cpu_experts.rs). Residency lives on the device and changes only in kernels
//! (offload.cuh `off_plan`), so a decode step is still one CUDA graph.
//!
//! - Host store: experts.bin read once, sequentially (a FIFO works: the store can be streamed from another machine),
//!   into 1 GiB chunks of mapped pinned memory.
//! - Slots: the VRAM left after the dense weights, KV cache and buffers (or MICRINF_OFFLOAD_VRAM_GB) is split evenly
//!   over the layers; each layer's share starts out split over its formats as its records come in file order, then
//!   follows the routing: [`OffLayerState::rebalance`] gives each format as many slots as the most often routed
//!   experts of the layer need (the stores are written in expert order, and the hot experts are mostly the
//!   higher-bit ones: a 3.6-bit store's 6-bit records are 9 % of the store and 30 % of the routed pairs). Each pool
//!   reserves address space for every record of its format, so the split changes without moving any pool. FP16
//!   records are copied to VRAM for good.
use std::io::Read;
use std::path::Path;

use crate::cuda::{DevBuf, HostBuf};
use crate::params::{OffJob, OffLayer, OFF_MAX_PAIRS};
use crate::store::{self, IndexEntry, LayerExperts, NCODES, NFMT};
use crate::util::{Error, Result};

const EXPERTS: usize = 256;
const CHUNK: usize = 1 << 30;

/// Options (environment): MICRINF_OFFLOAD_VRAM_GB (slot budget; default: free VRAM minus MICRINF_OFFLOAD_RESERVE_MB,
/// 640), MICRINF_OFFLOAD_CPU_THREADS (physical cores - 1, 1..12), MICRINF_OFFLOAD_CPU_EXPERTS (CPU experts per pass, 8),
/// MICRINF_OFFLOAD_CPU_GBPS (22), MICRINF_OFFLOAD_PCIE_GBPS (12.5), MICRINF_OFFLOAD_TRELLIS_RATE (CPU 4-bit trellis
/// throughput relative to INT8, 0.8), MICRINF_OFFLOAD_STATS=1 (counters at exit), MICRINF_OFFLOAD_CPU_CALIBRATE=0
/// (the built-in CPU rates instead of the start-up measurement: run to run identical, for exact-digest tests).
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
    /// slot victim: 0 least recently used, 1 least frequently routed (default; MICRINF_OFFLOAD_LFU)
    pub lfu: i32,
    pub trellis_rate: f32,
    pub stats: bool,
    /// time the CPU experts of every record class at the start instead of the built-in rates (cpu_gbps,
    /// trellis_rate, cpu_time)
    pub calibrate: bool,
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
            lfu: env("MICRINF_OFFLOAD_LFU").unwrap_or(1),
            trellis_rate: env("MICRINF_OFFLOAD_TRELLIS_RATE").unwrap_or(0.8),
            stats: std::env::var("MICRINF_OFFLOAD_STATS").map(|v| v == "1").unwrap_or(false),
            calibrate: std::env::var("MICRINF_OFFLOAD_CPU_CALIBRATE").map(|v| v != "0").unwrap_or(true),
        }
    }
}

/// CPU throughput of a K-bit trellis record relative to a 4-bit one, in record bytes per second (the planners charge
/// bytes / rate). The AVX2 kernels decode every weight whatever K, so a record's CPU time hardly follows its size:
/// per routed pair (one thread, i7-8700) k2 359 us, k3 373, k4 418, k6 505, while the bytes are 0.53 / 0.77 / 1 /
/// 1.47 times k4's. Without this the planners sent the 2- and 3-bit misses to the CPU as if they were 2x / 1.3x
/// cheaper than they are, and kept the 6-bit ones off it.
pub fn cpu_trellis_rate(k: usize, slot_bytes: usize) -> f32 {
    let k4 = store::record_bytes(2).unwrap().div_ceil(256) * 256;
    (slot_bytes as f64 / k4 as f64 / cpu_time(k as f64)) as f32
}

/// CPU time of a trellis projection at `bpw` bits per weight relative to 4 bits (measured at 2 / 3 / 4 / 6, linear in
/// between and flat outside).
fn cpu_time(bpw: f64) -> f64 {
    const PTS: [(f64, f64); 4] = [(2.0, 0.86), (3.0, 0.89), (4.0, 1.0), (6.0, 1.21)];
    if bpw <= PTS[0].0 {
        return PTS[0].1;
    }
    for w in PTS.windows(2) {
        if bpw <= w[1].0 {
            return w[0].1 + (w[1].1 - w[0].1) * (bpw - w[0].0) / (w[1].0 - w[0].0);
        }
    }
    PTS[3].1
}

/// cpu_rate of a trellis record format with slots of `slot_bytes`: [`cpu_trellis_rate`] for formats 2 / 3 / 5 / 6;
/// fmt2 records by their parts' rates (gate_up 2/3 of the weights, down 1/3).
pub fn cpu_record_rate(format: i32, slot_bytes: usize) -> Option<f32> {
    let g = store::part_bpw(format, false)?;
    let d = store::part_bpw(format, true)?;
    let k4 = store::record_bytes(2).unwrap().div_ceil(256) * 256;
    Some((slot_bytes as f64 / k4 as f64 / (2.0 / 3.0 * cpu_time(g) + 1.0 / 3.0 * cpu_time(d))) as f32)
}

/// Every record of the store in mapped pinned host memory.
pub struct HostStore {
    _chunks: Vec<HostBuf>,
    /// [layer * 256 + expert]: (host address, device address)
    pub rec: Vec<(u64, u64)>,
    /// record format of each record
    pub fmt: Vec<i32>,
    /// slot class of each record (store::classes), and per class its record bytes and a format of it
    pub cls: Vec<i32>,
    pub class_bytes: [usize; NFMT],
    pub class_fmt: [i32; NFMT],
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
        let (of, class_bytes, class_fmt) = store::classes(fmt.iter().copied())?;
        let cls = fmt.iter().map(|&f| if f >= 0 && (f as usize) < NCODES { of[f as usize] } else { -1 }).collect();
        Ok(HostStore { _chunks: chunks, rec, fmt, cls, class_bytes, class_fmt, bytes: total, cold_bytes })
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
    /// slots each format's pool can grow to (its reserved address space and LRU arrays)
    pub cap: [i32; NFMT],
    /// allocation chunks the planned slots of the layer back (the budget of a rebalance)
    pub chunks_planned: usize,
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
    let mut counts = [0usize; NCODES];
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
    // slots per class (formats 0..6, fmt2 sizes: store::classes): the layer's records in file order until the share is
    // used (then rebalanced by use, Engine::slots_rebalance)
    // A pool is backed in whole VMM chunks (gran, 2 MiB): an fmt2 class is charged its rounded-up bytes, since a layer
    // can hold some 25 of them (a chunk each of rounding would take ~2 GB over 40 layers, more than the reserve, and
    // leave no VRAM for CUDA graphs); formats 0..6 keep the v0.2 rule (record bytes; at most 6 pools of rounding).
    let gran = crate::cuda::VmmArena::granularity(dev)?;
    let mut slots = [0usize; NFMT];
    let mut backed = [0usize; NFMT];
    let mut order: Vec<usize> = (0..EXPERTS).collect();
    order.sort_by_key(|&e| host.rec[layer * EXPERTS + e].0);
    let mut used = 0usize;
    for &e in &order {
        let f = host.cls[layer * EXPERTS + e] as usize;
        if f == 0 {
            continue;
        }
        let n = host.class_bytes[f].div_ceil(256) * 256;
        let add = if f >= store::FMT2_CLASS0 { ((slots[f] + 1) * n).div_ceil(gran) * gran - backed[f] } else { n };
        if used + add > share {
            break;
        }
        used += add;
        backed[f] += add;
        slots[f] += 1;
    }
    // capacity per format: every record of the format in the layer, at most what the share holds (rebalance)
    let mut count = [0usize; NFMT];
    for e in 0..EXPERTS {
        count[host.cls[layer * EXPERTS + e] as usize] += 1;
    }
    let mut cap = [0i32; NFMT];
    let mut chunks_planned = 0usize;
    let mut pools = Vec::new();
    let mut param = OffLayer { base: ex.table.ptr, fmt: ex.table.ptr + 2048, ..Default::default() };
    for f in 1..NFMT {
        let sb = host.class_bytes[f].div_ceil(256) * 256;
        if sb == 0 {
            continue;
        }
        param.slot_bytes[f] = sb as i64;
        cap[f] = count[f].min((share + 7 * gran) / sb).max(slots[f]) as i32;
        if cap[f] > 0 {
            // VMM arena: tail slots can be released for the KV cache and taken back (elastic VRAM); reserved for the
            // capacity, backed for the slots
            let mut a = crate::cuda::VmmArena::reserve(dev, cap[f] as usize * sb)?;
            a.back(0, slots[f] * sb)?;
            chunks_planned += (slots[f] * sb).div_ceil(gran);
            param.pool[f] = a.ptr;
            param.slots[f] = slots[f] as i32;
            pools.push((f, a));
        }
        let cf = host.class_fmt[f];
        param.cpu_rate[f] = match (store::trellis_bits(cf), cpu_record_rate(cf, sb)) {
            (Some(k), _) => o.trellis_rate * cpu_trellis_rate(k, sb),
            (None, Some(r)) => o.trellis_rate * r,
            _ => 1.0,
        };
    }
    // arrays: host [256] u64, hrec [256] u64, slot [256] i32, freq [256] u32, clock
    let mut a: Vec<u8> = Vec::with_capacity(EXPERTS * 24 + 16);
    for e in 0..EXPERTS {
        a.extend_from_slice(&host.rec[layer * EXPERTS + e].1.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let f = host.fmt[layer * EXPERTS + e];
        // CPU-capable records: INT8, INT4, and trellis when the CPU has AVX2 (FP16 is resident)
        let cpu = f == 1 || f == 4 || (store::is_trellis(f) && cpu_trellis);
        let h = if cpu { host.rec[layer * EXPERTS + e].0 } else { 0 };
        a.extend_from_slice(&h.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let s: i32 = if host.fmt[layer * EXPERTS + e] == 0 { -2 } else { -1 };
        a.extend_from_slice(&s.to_le_bytes());
    }
    a.extend(std::iter::repeat(0u8).take(EXPERTS * 4 + 16));
    for e in 0..EXPERTS {
        a.extend_from_slice(&host.cls[layer * EXPERTS + e].to_le_bytes());
    }
    // the record's own bytes (the next-layer prefetch copies exactly them: a slot of the class can be larger)
    for e in 0..EXPERTS {
        let f = host.fmt[layer * EXPERTS + e];
        let b = store::record_bytes(f).unwrap_or(host.class_bytes[host.cls[layer * EXPERTS + e] as usize]) as u32;
        a.extend_from_slice(&b.to_le_bytes());
    }
    let arrays = DevBuf::from_slice(&a)?;
    param.host = arrays.ptr;
    param.hrec = arrays.at(EXPERTS * 8);
    param.slot = arrays.at(EXPERTS * 16);
    param.freq = arrays.at(EXPERTS * 20);
    param.clock = arrays.at(EXPERTS * 24);
    param.cls = arrays.at(EXPERTS * 24 + 16);
    // LRU: owner i32 [cap] (-1), stamp u32 [cap] per format
    let total: usize = cap.iter().map(|&c| c as usize).sum();
    let mut l = Vec::with_capacity(total * 8 + 8);
    for f in 0..NFMT {
        for _ in 0..cap[f] {
            l.extend_from_slice(&(-1i32).to_le_bytes());
        }
    }
    l.extend(std::iter::repeat(0u8).take(total * 4 + 8));
    let lru = DevBuf::from_slice(&l)?;
    let (mut oo, mut so) = (0usize, total * 4);
    for f in 0..NFMT {
        if cap[f] > 0 {
            param.owner[f] = lru.at(oo);
            param.stamp[f] = lru.at(so);
            oo += cap[f] as usize * 4;
            so += cap[f] as usize * 4;
        }
    }
    let active: Vec<i32> = (0..NFMT).map(|f| slots[f] as i32).collect();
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
        cap,
        chunks_planned,
    })
}

/// Slots per format that hold a layer's most often routed experts: experts by routing count (most first; ties in
/// expert order), each taking a slot of its format while its pool has capacity and the pools' backing stays within
/// `chunks` allocation chunks of `gran` bytes (a slot that does not fit is skipped: a smaller one may). FP16 records
/// (format 0) are resident and take none.
pub fn fill_slots(
    fmt: &[i32],
    count: &[u64],
    slot_bytes: &[i64; NFMT],
    cap: &[i32; NFMT],
    chunks: usize,
    gran: usize,
) -> [i32; NFMT] {
    let mut order: Vec<usize> = (0..fmt.len()).filter(|&e| fmt[e] > 0).collect();
    order.sort_by(|&a, &b| count[b].cmp(&count[a]).then(a.cmp(&b)));
    let mut n = [0i32; NFMT];
    let backed =
        |n: &[i32; NFMT]| (1..NFMT).map(|f| (n[f] as usize * slot_bytes[f] as usize).div_ceil(gran)).sum::<usize>();
    for e in order {
        let f = fmt[e] as usize;
        if n[f] >= cap[f] {
            continue;
        }
        n[f] += 1;
        if backed(&n) > chunks {
            n[f] -= 1;
        }
    }
    n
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
        self.active_dev.write(0, crate::util::as_bytes(&self.active))?;
        Ok(r)
    }
    /// Allocation chunks backing the active slots.
    pub fn chunks_active(&self, gran: usize) -> usize {
        (1..NFMT).map(|f| (self.active[f] as usize * self.param.slot_bytes[f] as usize).div_ceil(gran)).sum()
    }
    pub fn keep(&mut self, resident: Vec<DevBuf>) {
        self._resident = resident;
    }
    pub fn slots(&self) -> [i32; NFMT] {
        self.param.slots
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fill_slots_takes_the_hot_experts_within_the_chunks() {
        const G: usize = 1 << 21;
        let mut sb = [0i64; NFMT];
        sb[2] = 1_686_016; // k4
        sb[3] = 2_472_448; // k6
        sb[6] = 899_584; // k2
        let mut cap = [0i32; NFMT];
        (cap[2], cap[3], cap[6]) = (4, 4, 4);
        // experts 0..4 k2 (cold), 4..8 k6 (hot), 8..12 k4 (warm), 12 FP16 (resident, never a slot)
        let fmt = [6, 6, 6, 6, 3, 3, 3, 3, 2, 2, 2, 2, 0];
        let count = [1, 0, 0, 0, 90, 80, 70, 60, 50, 40, 30, 20, 1000];
        // 4 k6 slots take 5 chunks (9.9 MB), 2 k4 slots the other 2 (3.4 MB); a third k4 or any k2 needs an 8th
        let n = fill_slots(&fmt, &count, &sb, &cap, 7, G);
        assert_eq!((n[3], n[2], n[6]), (4, 2, 0));
        // the hottest go first: with 2 chunks one k6 (2 chunks), nothing else
        let n = fill_slots(&fmt, &count, &sb, &cap, 2, G);
        assert_eq!((n[3], n[2], n[6]), (1, 0, 0));
        // a slot that does not fit is skipped, a smaller one may: in 1 chunk no k6, but one k4
        let n = fill_slots(&fmt, &count, &sb, &cap, 1, G);
        assert_eq!((n[3], n[2], n[6]), (0, 1, 0));
        // capacity bounds a format
        let n = fill_slots(&fmt, &count, &sb, &cap, 1000, G);
        assert_eq!((n[2], n[3], n[6]), (4, 4, 4));
    }

    #[test]
    fn cpu_time_per_trellis_record_follows_the_measured_ratios() {
        // bytes / rate = CPU time; relative to the 4-bit record's
        let t = |f: i32| {
            let sb = store::record_bytes(f).unwrap().div_ceil(256) * 256;
            sb as f64 / cpu_trellis_rate(store::trellis_bits(f).unwrap(), sb) as f64
        };
        let k4 = t(2);
        for (f, r) in [(6, 0.86), (5, 0.89), (2, 1.0), (3, 1.21)] {
            assert!((t(f) / k4 - r).abs() < 1e-3, "format {f}: {}", t(f) / k4);
        }
    }
}
