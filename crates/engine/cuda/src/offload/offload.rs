// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Offload strategy (discrete GPUs whose VRAM is smaller than the expert store, e.g. RTX 3080 10 GB): the expert
//! records stay in pinned, device-mapped host memory, each layer keeps LRU pools of VRAM slots per record format, and
//! the CPU computes part of the misses (offload/cpu_experts.rs). Residency lives on the device and changes only in kernels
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

use crate::device::cuda::{DevBuf, HostBuf};
use crate::params::{OffJob, OffLayer, OFF_MAX_PAIRS};
use crate::run::*;
use crate::util::{Error, Result};
use crate::weights::store::{self, IndexEntry, LayerExperts, NCODES, NFMT};

const EXPERTS: usize = 256;
const CHUNK: usize = 1 << 30;

/// Options (environment): MICRINF_OFFLOAD_VRAM_GB (slot budget; default: free VRAM minus MICRINF_OFFLOAD_RESERVE_MB,
/// 640), MICRINF_OFFLOAD_CPU_THREADS (physical cores - 1, 1..12), MICRINF_OFFLOAD_CPU_EXPERTS (CPU experts per pass, 8),
/// MICRINF_OFFLOAD_CPU_GBPS (22), MICRINF_OFFLOAD_PCIE_GBPS (12.5), MICRINF_OFFLOAD_TRELLIS_RATE (CPU trellis
/// throughput, 0.8), MICRINF_OFFLOAD_STATS=1 (counters at exit), MICRINF_OFFLOAD_CPU_CALIBRATE=0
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
                .unwrap_or_else(|| crate::device::hw::default_cpu_threads(&crate::device::hw::detect_cpu())),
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

/// Bytes of the 4-bit trellis record (1 686 016, a multiple of 256) that the CPU cost model measures against: the
/// planners charge record bytes / rate, and the AVX2 kernels decode every weight whatever the rate, so a record's CPU
/// time hardly follows its size (per routed pair, one thread, i7-8700: 2 bits 359 us, 3 bits 373, 4 bits 418, 6 bits
/// 505, while the bytes are 0.53 / 0.77 / 1 / 1.47 times the 4-bit record's).
const K4_RECORD_BYTES: usize = 1_686_016;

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

/// cpu_rate of a trellis record format with slots of `slot_bytes`: fmt2 records by their parts' rates (gate_up 2/3 of
/// the weights, down 1/3).
pub fn cpu_record_rate(format: i32, slot_bytes: usize) -> Option<f32> {
    let g = store::part_bpw(format, false)?;
    let d = store::part_bpw(format, true)?;
    let k4 = K4_RECORD_BYTES;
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
                crate::weights::ngram::drop_cache(&fadv, dropped, pos - dropped);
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
            crate::weights::ngram::drop_cache(&fadv, dropped, 0);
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
    pub pools: Vec<(usize, crate::device::cuda::VmmArena)>,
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
            crate::device::cuda::copy_h2d(d.ptr, unsafe { std::slice::from_raw_parts(host.rec[i].0 as *const u8, n) })?;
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
    // slots per class (format 0, fmt2 sizes: store::classes): the layer's records in file order until the share is
    // used (then rebalanced by use, Engine::slots_rebalance)
    // A pool is backed in whole VMM chunks (gran, 2 MiB): an fmt2 class is charged its rounded-up bytes, since a layer
    // can hold some 25 of them (a chunk each of rounding would take ~2 GB over 40 layers, more than the reserve, and
    // leave no VRAM for CUDA graphs).
    let gran = crate::device::cuda::VmmArena::granularity(dev)?;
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
        let add = ((slots[f] + 1) * n).div_ceil(gran) * gran - backed[f];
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
            let mut a = crate::device::cuda::VmmArena::reserve(dev, cap[f] as usize * sb)?;
            a.back(0, slots[f] * sb)?;
            chunks_planned += (slots[f] * sb).div_ceil(gran);
            param.pool[f] = a.ptr;
            param.slots[f] = slots[f] as i32;
            pools.push((f, a));
        }
        let cf = host.class_fmt[f];
        param.cpu_rate[f] = match cpu_record_rate(cf, sb) {
            Some(r) => o.trellis_rate * r,
            None => 1.0,
        };
    }
    // arrays: host [256] u64, hrec [256] u64, slot [256] i32, freq [256] u32, clock
    let mut a: Vec<u8> = Vec::with_capacity(EXPERTS * 24 + 16);
    for e in 0..EXPERTS {
        a.extend_from_slice(&host.rec[layer * EXPERTS + e].1.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let f = host.fmt[layer * EXPERTS + e];
        // CPU-capable records: trellis when the CPU has AVX2 (FP16 is resident)
        let cpu = store::is_trellis(f) && cpu_trellis;
        let h = if cpu { host.rec[layer * EXPERTS + e].0 } else { 0 };
        a.extend_from_slice(&h.to_le_bytes());
    }
    for e in 0..EXPERTS {
        let s: i32 = if host.fmt[layer * EXPERTS + e] == 0 { -2 } else { -1 };
        a.extend_from_slice(&s.to_le_bytes());
    }
    a.extend(std::iter::repeat_n(0u8, EXPERTS * 4 + 16));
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
    l.extend(std::iter::repeat_n(0u8, total * 4 + 8));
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

// ---- the engine side of the Offload strategy: start-up, the slot pools that follow the routing, statistics

/// Routed pairs a prefill layer may compute on the CPU.
pub(crate) const PF_CPU_MAX: usize = 256;

/// Offload: least rows of an interleaved prefill unit (`Engine::prefill_unit_rows`).
pub(crate) const OFFLOAD_UNIT_ROWS: usize = 2048;

/// Offload: rows routed before the slot pools first follow the routing, and the longest interval between two
/// rebalances (the interval doubles from the first up to this one).
pub(crate) const REBALANCE_FIRST: usize = 256;

pub(crate) const REBALANCE_MAX: usize = 8192;

impl Drop for Off {
    fn drop(&mut self) {
        // the CPU threads read the host-mapped job: stop them before the buffers go
        self._cpu = None;
    }
}

/// Offload strategy state (offload/offload.rs, offload/cpu_experts.rs).
pub(crate) struct Off {
    pub(crate) _host: crate::offload::offload::HostStore,
    pub(crate) layers: Vec<crate::offload::offload::OffLayerState>,
    pub(crate) shared: crate::offload::offload::OffShared,
    pub(crate) _cpu: Option<crate::offload::cpu_experts::CpuRunner>,
    pub(crate) opts: crate::offload::offload::OffloadOpts,
    /// slot bytes released to the KV cache since the last reclaim
    pub(crate) yielded: usize,
    pub(crate) yield_peak: usize,
    /// FP16 records kept in VRAM, per layer (until the layer states own them)
    pub(crate) resident: Vec<Vec<DevBuf>>,
    /// prefill: staging slots for the misses of a chunk (DMA from the host store) and the per-round expert table
    pub(crate) staging: DevBuf,
    pub(crate) staging_rec: usize,
    pub(crate) staging_slots: usize,
    pub(crate) round_table: DevBuf,
    /// prefill: copy stream and per-half events (copied, released) of the double-buffered staging
    pub(crate) pf_copy:
        Option<(crate::device::cuda::Stream, [crate::device::cuda::Event; 2], [crate::device::cuda::Event; 2])>,
    /// prefill CPU experts: mapped output rows [PF_CPU_MAX][H] fp16, then their pair indices i32 [PF_CPU_MAX]
    pub(crate) pf_cpu: Option<crate::device::cuda::HostBuf>,
    /// routed pairs per [layer * 256 + expert] of the prefill chunks (decode passes count on the device, `freq`)
    pub(crate) pf_freq: std::cell::RefCell<Vec<u32>>,
    /// rows routed so far, and at how many the slot pools are rebalanced next (`slots_tick`)
    pub(crate) routed: usize,
    pub(crate) next_rebalance: usize,
    /// rebalances that changed a layer's pools, and the slot bytes they moved between formats
    pub(crate) rebalanced: (usize, usize),
}

impl Engine {
    // ------------------------------------------------------------------------------------------------- offload
    /// Slot pools (the VRAM left after every other allocation, minus a reserve) and the CPU workers.
    pub(crate) fn offload_init(&mut self) -> Result<()> {
        let off = self.off.as_mut().unwrap();
        // prefill staging (MICRINF_OFFLOAD_STAGING_MB, default 256): slots of the largest record format
        if self.pf.is_some() {
            let rec = (0..store::NCODES as i32)
                .filter(|f| off._host.fmt.contains(f))
                .filter_map(store::record_bytes)
                .max()
                .unwrap_or(1 << 21)
                .div_ceil(256)
                * 256;
            let mb: usize =
                std::env::var("MICRINF_OFFLOAD_STAGING_MB").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
            off.staging_slots = ((mb << 20) / rec).max(1);
            off.staging_rec = rec;
            off.staging = DevBuf::new(off.staging_slots * rec)?;
            // one routing table per round, written before the rounds are queued
            off.round_table = DevBuf::zeroed((2 + 256usize.div_ceil((off.staging_slots / 2).max(1))) * 256 * 8)?;
            off.pf_cpu = Some(crate::device::cuda::HostBuf::mapped(PF_CPU_MAX * (H * 2 + 4), true)?);
            if std::env::var("MICRINF_OFFLOAD_PF_OVERLAP").map(|v| v != "0").unwrap_or(true) {
                let (ev, fr) = (
                    [crate::device::cuda::Event::new()?, crate::device::cuda::Event::new()?],
                    [crate::device::cuda::Event::new()?, crate::device::cuda::Event::new()?],
                );
                // the released events start completed (nothing uses the halves yet)
                fr[0].record(&self.cuda.stream)?;
                fr[1].record(&self.cuda.stream)?;
                off.pf_copy = Some((crate::device::cuda::Stream::new()?, ev, fr));
            }
        }
        // (MICRINF_VRAM_GB: as if the GPU had that much memory)
        let free = self
            .hw
            .gpu
            .as_ref()
            .map(|g| g.free(self.cuda.mem_info().map(|m| m.0 as u64).unwrap_or(0)) as usize)
            .unwrap_or(0);
        let budget = match off.opts.vram_gb {
            Some(g) => (g * 1e9) as usize,
            None => free.saturating_sub(off.opts.reserve_mb << 20),
        };
        let nl = self.layers.len();
        let cpu_trellis = crate::offload::cpu_experts::trellis_supported();
        let host = &off._host;
        let mut slots = [0usize; store::NFMT];
        for li in 0..nl {
            let mut st = crate::offload::offload::layer_state(
                host,
                &self.layers[li].moe.ex,
                li,
                budget / nl,
                &off.opts,
                cpu_trellis,
                self.cuda.dev,
            )?;
            st.keep(std::mem::take(&mut off.resident[li]));
            for (a, b) in slots.iter_mut().zip(st.slots()) {
                *a += b as usize;
            }
            off.layers.push(st);
        }
        let sh = &off.shared;
        let mut cpu_note = String::new();
        if off.opts.cpu_budget > 0 && off.opts.cpu_threads > 0 {
            let runner = crate::offload::cpu_experts::CpuRunner::start(
                sh.job.ptr as *mut OffJob,
                sh.hidden.ptr as *const u16,
                sh.cpu_out.ptr as *mut u16,
                sh.done.ptr as *mut i32,
                off.opts.cpu_threads,
            );
            // the CPU cost of each record class measured on this machine (its threads, its AVX2): a pair of one
            // record of the class; CPU experts are left off when no class beats reading its record over PCIe
            let mut keep = true;
            if off.opts.calibrate && cpu_trellis {
                let t0 = Instant::now();
                let host = &off._host;
                let (mut lo, mut hi, mut wins, mut n) = (f64::MAX, 0f64, 0, 0);
                let mut rate = [0f32; store::NFMT];
                for f in 1..store::NFMT {
                    let sb = host.class_bytes[f].div_ceil(256) * 256;
                    // a record of the class's most common format (a class can hold several formats of one size,
                    // mul1 and 3INST ones among them)
                    let mut count = vec![0usize; store::NCODES];
                    for e in 0..host.cls.len() {
                        if host.cls[e] == f as i32 && host.rec[e].1 != 0 {
                            count[host.fmt[e] as usize] += 1;
                        }
                    }
                    let Some(top) = (0..store::NCODES).filter(|&c| count[c] > 0).max_by_key(|&c| count[c]) else {
                        continue;
                    };
                    let e = (0..host.cls.len()).find(|&e| host.fmt[e] == top as i32 && host.rec[e].1 != 0).unwrap();
                    if sb == 0 {
                        continue;
                    }
                    let t = runner.time_pair(host.rec[e].0, host.fmt[e]);
                    rate[f] = (sb as f64 / (t * off.opts.cpu_gbps as f64 * 1e9)) as f32;
                    (lo, hi, n) = (lo.min(t), hi.max(t), n + 1);
                    wins += usize::from(t < sb as f64 / (off.opts.pcie_gbps as f64 * 1e9));
                }
                if n > 0 {
                    for st in off.layers.iter_mut() {
                        for f in 1..store::NFMT {
                            if rate[f] > 0.0 {
                                st.param.cpu_rate[f] = rate[f];
                            }
                        }
                    }
                    keep = wins > 0;
                    cpu_note = format!(
                        "; CPU measured: {:.0}-{:.0} us per routed pair on {} threads, faster than PCIe for {wins} of {n} \
                         record classes ({:.2} s){}",
                        lo * 1e6,
                        hi * 1e6,
                        off.opts.cpu_threads,
                        t0.elapsed().as_secs_f64(),
                        if keep { "" } else { ": CPU experts off" }
                    );
                }
            }
            if keep {
                off._cpu = Some(runner);
            }
        }
        let (free2, _) = self.cuda.mem_info()?;
        eprintln!(
            "offload: {:.2} GB of VRAM slots (fmt2 {} over {nl} layers), {:.2} GB free; CPU experts: {} per pass on {} threads{}{cpu_note}",
            budget as f64 / 1e9,
            slots[7..].iter().sum::<usize>(),
            free2 as f64 / 1e9,
            if off._cpu.is_some() { off.opts.cpu_budget } else { 0 },
            off.opts.cpu_threads,
            if cpu_trellis { " (trellis on the CPU: AVX2)" } else { " (trellis on the GPU only)" }
        );
        Ok(())
    }

    /// Offload: counts `rows` routed rows; once enough have been routed since the last time (REBALANCE_FIRST, then
    /// doubling up to REBALANCE_MAX), the slot pools are rebalanced (MICRINF_OFFLOAD_REBALANCE=0: never).
    pub(crate) fn slots_tick(&mut self, rows: usize) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        off.routed += rows;
        if off.routed < off.next_rebalance || off.next_rebalance == usize::MAX {
            return Ok(());
        }
        if std::env::var("MICRINF_OFFLOAD_REBALANCE").is_ok_and(|v| v == "0") {
            off.next_rebalance = usize::MAX;
            return Ok(());
        }
        off.next_rebalance = off.routed + off.routed.clamp(REBALANCE_FIRST, REBALANCE_MAX);
        self.slots_rebalance()
    }

    /// Offload: each layer's slots go to its most often routed experts (offload::fill_slots over the decode counts
    /// `freq` and the prefill counts), within the allocation chunks its pools back now (and, for the planned counts
    /// the elastic pools grow back to, within the chunks planned at load). A layer changes only when at least two
    /// chunks of slots move between formats; the slots a pool gives up are its tail ones (their experts go back to
    /// host memory). The counts are halved afterwards, so recent routing weighs more.
    pub(crate) fn slots_rebalance(&mut self) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        self.cuda.stream.sync()?;
        let gran = crate::device::cuda::VmmArena::granularity(self.cuda.dev)?;
        let mut pf = off.pf_freq.borrow_mut();
        for li in 0..off.layers.len() {
            let st = &mut off.layers[li];
            let dev: Vec<u32> = DevBuf::read_at(st.param.freq, 256 * 4)?
                .chunks(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let pl = &mut pf[li * 256..(li + 1) * 256];
            let count: Vec<u64> = dev.iter().zip(pl.iter()).map(|(&d, &p)| d as u64 + p as u64).collect();
            let half: Vec<u32> = dev.iter().map(|&d| d / 2).collect();
            crate::device::cuda::copy_h2d(st.param.freq, crate::util::as_bytes(&half))?;
            pl.iter_mut().for_each(|p| *p /= 2);
            let fmt = &off._host.cls[li * 256..(li + 1) * 256];
            let sb = st.param.slot_bytes;
            let act = crate::offload::offload::fill_slots(fmt, &count, &sb, &st.cap, st.chunks_active(gran), gran);
            let moved: usize =
                (1..store::NFMT).map(|f| (act[f] - st.active[f]).unsigned_abs() as usize * sb[f] as usize).sum();
            if moved < 2 * gran {
                continue;
            }
            let mut planned = crate::offload::offload::fill_slots(fmt, &count, &sb, &st.cap, st.chunks_planned, gran);
            if (1..store::NFMT).any(|f| planned[f] < act[f]) {
                planned = act;
            }
            for f in 1..store::NFMT {
                if act[f] < st.active[f] {
                    let p = OffEvictP { l: st.param, f: f as i32, from: act[f], to: st.active[f] };
                    launch(self.cuda.func("off_evict")?, [1, 1, 1], [256, 1, 1], 0, &self.cuda.stream, &p)?;
                }
            }
            self.cuda.stream.sync()?;
            st.param.slots = planned;
            // the shrinking pools release their chunks before the growing ones back theirs
            let old = st.active;
            for f in (1..store::NFMT).filter(|&f| act[f] < old[f]) {
                st.set_active(f, act[f])?;
            }
            for f in (1..store::NFMT).filter(|&f| act[f] > old[f]) {
                st.set_active(f, act[f])?;
            }
            off.rebalanced.0 += 1;
            off.rebalanced.1 += moved;
        }
        Ok(())
    }

    /// Releases at least `bytes` of expert slots (tail slots, spread over the layers; their experts go back to host
    /// memory first).
    pub(crate) fn slots_yield(&mut self, bytes: usize) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        self.cuda.stream.sync()?;
        let mut freed = 0usize;
        let nl = off.layers.len();
        let mut li = 0usize;
        let mut idle = 0;
        while freed < bytes && idle < nl {
            let st = &mut off.layers[li];
            li = (li + 1) % nl;
            let Some(f) = st.largest() else {
                idle += 1;
                continue;
            };
            idle = 0;
            // release whole chunks: enough slots to cross a 2 MiB boundary
            let sb = st.param.slot_bytes[f] as usize;
            let k = (2usize << 20).div_ceil(sb).max(1) as i32;
            let (old, new) = (st.active[f], (st.active[f] - k).max(0));
            let p = OffEvictP { l: st.param, f: f as i32, from: new, to: old };
            launch(self.cuda.func("off_evict")?, [1, 1, 1], [256, 1, 1], 0, &self.cuda.stream, &p)?;
            self.cuda.stream.sync()?;
            freed += st.set_active(f, new)?.0;
        }
        off.yielded += freed;
        off.yield_peak = off.yield_peak.max(off.yielded);
        Ok(())
    }

    /// Gives released expert slots back their VRAM while more than the reserve stays free (2 MiB steps, round robin
    /// over the layers).
    pub(crate) fn slots_regrow(&mut self) -> Result<()> {
        let Some(off) = self.off.as_mut() else { return Ok(()) };
        let reserve = off.opts.reserve_mb << 20;
        let (mut free, _) = self.cuda.mem_info()?;
        let nl = off.layers.len();
        let mut idle = 0;
        let mut li = 0;
        while free > reserve + (4 << 20) && idle < nl {
            let st = &mut off.layers[li];
            li = (li + 1) % nl;
            let Some(f) = (1..store::NFMT).find(|&f| st.active[f] < st.param.slots[f]) else {
                idle += 1;
                continue;
            };
            idle = 0;
            let sb = st.param.slot_bytes[f] as usize;
            let k = (2usize << 20).div_ceil(sb).max(1) as i32;
            let n = (st.active[f] + k).min(st.param.slots[f]);
            let (_, backed) = st.set_active(f, n)?;
            free = free.saturating_sub(backed);
            off.yielded = off.yielded.saturating_sub(backed);
        }
        Ok(())
    }

    /// Rows of one prefill work unit of the stepwise backend, `asked` by the scheduler (0: no limit). Offload: every
    /// chunk streams its missed experts over PCIe again, so a chunk of 512 rows stalls the other sequences almost as
    /// long as one of 2048 (RTX 3080, D4++2: 0.94 s vs 1.73 s) while the prompt takes 2-3x longer (33K tokens: 60 s
    /// at 512 rows, 28 s at 2048, 20 s at 4096). So no limit means the largest chunk (as a prompt running alone, same
    /// chunk boundaries and numerics), and a limit is raised to MICRINF_OFFLOAD_UNIT_ROWS (2048). Resident: `asked`,
    /// else the base chunk.
    pub fn prefill_unit_rows(&self, asked: usize) -> usize {
        let base = self.pf_rows().max(1);
        if self.off.is_none() {
            return if asked > 0 { asked } else { base };
        }
        let max = self.pf.as_ref().map_or(base, |p| p.max_rows).max(base);
        if asked == 0 {
            return max;
        }
        let floor: usize =
            std::env::var("MICRINF_OFFLOAD_UNIT_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(OFFLOAD_UNIT_ROWS);
        asked.max(floor.min(max))
    }

    /// Releases at least `bytes` of expert slots for state that is not KV (a further sequence's recurrent state and
    /// group keys), keeping the free VRAM at the slot pool's reserve.
    pub(crate) fn slots_make_room(&mut self, bytes: usize) -> Result<()> {
        let Some(off) = self.off.as_ref() else { return Ok(()) };
        let reserve = off.opts.reserve_mb << 20;
        let (free, _) = self.cuda.mem_info()?;
        let want = bytes + reserve;
        if free < want {
            self.slots_yield(want - free)?;
        }
        Ok(())
    }

    /// Offload counters since the start (MICRINF_OFFLOAD_STATS=1): passes, routed pairs, CPU pairs, PCIe reads
    /// admitted into a slot, PCIe reads without a slot, PCIe bytes.
    pub fn offload_stats(&self) -> Option<String> {
        let off = self.off.as_ref()?;
        let b = off.shared.dev.bytes(OFF_MAX_PAIRS * 20 + 64, 48).ok()?;
        let v: Vec<u64> = b.chunks(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
        let pairs = v[1].max(1) as f64;
        Some(format!(
            "offload: {} passes, {} routed pairs: VRAM hits {:.1} %, CPU {:.1} %, PCIe {:.1} % ({:.1} % admitted), {:.2} GB over PCIe",
            v[0],
            v[1],
            100.0 * (v[1] - v[2] - v[3] - v[4]) as f64 / pairs,
            100.0 * v[2] as f64 / pairs,
            100.0 * (v[3] + v[4]) as f64 / pairs,
            100.0 * v[3] as f64 / (v[3] + v[4]).max(1) as f64,
            v[5] as f64 / 1e9
        ) + &{
            let c = *prefill::PF_CPU_STATS.lock().unwrap();
            let kv = self.kv_el.as_ref().map(|k| k.peak).unwrap_or((0, 0));
            format!(
                "; prefill: {} pairs ({} experts) on the CPU, {} misses copied ({} into free slots); KV backed up to {} positions ({:.2} GB), up to {:.2} GB of slots yielded; slot pools of {} layers rebalanced ({:.2} GB moved between formats)",
                c.0,
                c.1,
                c.2,
                prefill::PF_ADMITTED.load(std::sync::atomic::Ordering::Relaxed),
                kv.0,
                kv.1 as f64 / 1e9,
                off.yield_peak as f64 / 1e9,
                off.rebalanced.0,
                off.rebalanced.1 as f64 / 1e9
            ) + if off._cpu.is_none() { "; CPU experts off" } else { "" }
        })
    }
}

/// Offload: prompts of up to this many tokens run as multi-row decode passes (MICRINF_OFFLOAD_PASS_MAX, default 0:
/// the chunked prefill with expert rounds was faster even for 31-51-token prompts).
pub(crate) fn offload_pass_max() -> usize {
    std::env::var("MICRINF_OFFLOAD_PASS_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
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
    fn cpu_time_follows_the_measured_ratios() {
        // CPU time of a trellis projection relative to 4 bits, at the measured points (bits per weight)
        for (bpw, r) in [(2.0, 0.86), (3.0, 0.89), (4.0, 1.0), (6.0, 1.21)] {
            assert!((cpu_time(bpw) - r).abs() < 1e-9, "{bpw} bits: {}", cpu_time(bpw));
        }
        // linear in between and flat outside
        assert!((cpu_time(5.0) - 1.105).abs() < 1e-9 && cpu_time(1.5) == 0.86 && cpu_time(8.0) == 1.21);
    }
}
