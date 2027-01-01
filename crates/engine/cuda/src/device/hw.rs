// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Hardware detection (Linux) and the memory the engine may use.
//!
//! - CPU: model, physical / logical cores (in this process's CPU set), AVX2 / FMA / F16C (the CPU expert kernels).
//! - Host memory: MemTotal / MemAvailable / swap from /proc/meminfo, the cgroup v2 / v1 memory limit of the process
//!   (containers: `docker --memory`), RLIMIT_MEMLOCK.
//! - GPU: name, VRAM, integrated (Jetson), PCIe link (sysfs, from the CUDA device's PCI address).
//!
//! [`effective_available`] is what the budgets start from: min(MemAvailable, cgroup limit - cgroup usage that is not
//! reclaimable page cache). Overrides for testing: `MICRINF_MEM_LIMIT_GB` (behave as if the process ran in a container
//! of that size: the limit minus what the system lost since the first query), `MICRINF_CPU_NO_AVX2=1` (as if the CPU
//! had no AVX2: trellis experts on the GPU only), `MICRINF_VRAM_GB` (as if the
//! GPU had that much device memory: the free memory is reduced by the difference).
//!
//! The engine records what it detected and chose (strategy, budgets, the reason) with [`set_info`]; the server shows
//! [`info`] in `/engine/v1/status` and the TUI in `/stats` (micrinf-server `model::engine_info_text`).
use std::sync::{Mutex, OnceLock};

use serde_json::{json, Map, Value};

const GB: f64 = 1e9;

fn env_f64(k: &str) -> Option<f64> {
    std::env::var(k).ok().and_then(|v| v.trim().parse().ok())
}

fn read(p: &str) -> Option<String> {
    std::fs::read_to_string(p).ok()
}

/// A field of /proc/meminfo in bytes.
pub fn meminfo(field: &str) -> Option<u64> {
    let m = read("/proc/meminfo")?;
    let l = m.lines().find(|l| l.starts_with(field) && l[field.len()..].starts_with(':'))?;
    l.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb * 1024)
}

// ------------------------------------------------------------------------------------------------------------- CPU

#[derive(Clone, Debug, Default)]
pub struct Cpu {
    pub model: String,
    pub physical_cores: usize,
    pub logical_cores: usize,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
}

impl Cpu {
    /// AVX2 + FMA + F16C (what the CPU expert kernels need); false with MICRINF_CPU_NO_AVX2=1.
    pub fn expert_kernels(&self) -> bool {
        self.avx2 && self.fma && self.f16c && !no_avx2_override()
    }
}

/// MICRINF_CPU_NO_AVX2=1: behave as on a CPU without AVX2 (test of the scalar / GPU-only paths).
pub fn no_avx2_override() -> bool {
    std::env::var("MICRINF_CPU_NO_AVX2").map(|v| v == "1").unwrap_or(false)
}

fn affinity() -> Vec<usize> {
    // SAFETY: cpu_set_t is plain data; sched_getaffinity writes at most its size
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return vec![];
        }
        (0..libc::CPU_SETSIZE as usize).filter(|&c| libc::CPU_ISSET(c, &set)).collect()
    }
}

/// Arm core name of a /proc/cpuinfo "CPU part" (the common server / Jetson cores).
fn arm_part(p: &str) -> String {
    let name = match p.to_ascii_lowercase().as_str() {
        "0xd41" => "Cortex-A78",
        "0xd42" => "Cortex-A78AE",
        "0xd0c" => "Neoverse N1",
        "0xd40" => "Neoverse V1",
        "0xd49" => "Neoverse N2",
        "0xd4f" => "Neoverse V2",
        "0xd8e" => "Neoverse N3",
        "0xd84" => "Neoverse V3",
        "0xd83" => "Neoverse V3AE",
        _ => return format!("{} CPU part {p}", std::env::consts::ARCH),
    };
    format!("Arm {name}")
}

pub fn detect_cpu() -> Cpu {
    let info = read("/proc/cpuinfo").unwrap_or_default();
    let field = |k: &str| {
        info.lines()
            .find(|l| l.starts_with(k))
            .and_then(|l| l.split_once(':'))
            .map(|(_, v)| v.trim().to_string())
            .filter(|v| !v.is_empty())
    };
    let model = field("model name")
        .or_else(|| {
            read("/proc/device-tree/model")
                .map(|s| s.trim_end_matches('\0').trim().to_string())
                .filter(|s| !s.is_empty())
        })
        .or_else(|| field("CPU part").map(|p| arm_part(&p)))
        .unwrap_or_else(|| std::env::consts::ARCH.to_string());
    let cpus = affinity();
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(cpus.len().max(1));
    // physical cores: distinct sibling sets (core_cpus_list / thread_siblings_list) of the CPUs this process may use
    let mut cores = std::collections::HashSet::new();
    for c in &cpus {
        let t = format!("/sys/devices/system/cpu/cpu{c}/topology/");
        match read(&format!("{t}core_cpus_list")).or_else(|| read(&format!("{t}thread_siblings_list"))) {
            Some(s) => cores.insert(s.trim().to_string()),
            None => cores.insert(format!("cpu{c}")),
        };
    }
    let physical = if cores.is_empty() { logical } else { cores.len().min(logical) };
    #[cfg(target_arch = "x86_64")]
    let (avx2, fma, f16c) = (
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
        std::arch::is_x86_feature_detected!("f16c"),
    );
    #[cfg(not(target_arch = "x86_64"))]
    let (avx2, fma, f16c) = (false, false, false);
    Cpu { model, physical_cores: physical.max(1), logical_cores: logical.max(1), avx2, fma, f16c }
}

/// CPU expert threads when MICRINF_OFFLOAD_CPU_THREADS is unset: physical cores - 1 (one core polls the GPU and
/// feeds it), at least 1, at most 12.
pub fn default_cpu_threads(c: &Cpu) -> usize {
    c.physical_cores.saturating_sub(1).clamp(1, 12)
}

// ---------------------------------------------------------------------------------------------------------- memory

#[derive(Clone, Debug, Default)]
pub struct Memory {
    pub total: u64,
    pub available: u64,
    pub swap_total: u64,
    pub swap_free: u64,
    /// cgroup memory limit (None: unlimited / not in a memory cgroup)
    pub cgroup_limit: Option<u64>,
    /// cgroup usage without reclaimable page cache
    pub cgroup_used: Option<u64>,
    /// RLIMIT_MEMLOCK (None: unlimited)
    pub memlock: Option<u64>,
    /// MICRINF_MEM_LIMIT_GB (simulated container limit)
    pub sim_limit: Option<u64>,
}

fn kv_stat(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let mut it = l.split_whitespace();
        (it.next()? == key).then(|| it.next()?.parse().ok()).flatten()
    })
}

/// (limit, usage without reclaimable file pages) of this process's memory cgroup: the smallest limit on the path to
/// the root (v2), or the v1 memory controller's.
fn cgroup() -> Option<(u64, u64)> {
    let own = read("/proc/self/cgroup")?;
    // v2: "0::/path"
    if let Some(p) = own.lines().find_map(|l| l.strip_prefix("0::")) {
        let mut dir = std::path::PathBuf::from("/sys/fs/cgroup").join(p.trim_start_matches('/'));
        let mut best: Option<(u64, std::path::PathBuf)> = None;
        loop {
            if let Some(v) = read(&dir.join("memory.max").to_string_lossy()) {
                if let Ok(l) = v.trim().parse::<u64>() {
                    if best.as_ref().map(|b| l < b.0).unwrap_or(true) {
                        best = Some((l, dir.clone()));
                    }
                }
            }
            if dir == std::path::Path::new("/sys/fs/cgroup") || !dir.pop() {
                break;
            }
        }
        if let Some((limit, d)) = best {
            let cur: u64 =
                read(&d.join("memory.current").to_string_lossy()).and_then(|v| v.trim().parse().ok()).unwrap_or(0);
            let st = read(&d.join("memory.stat").to_string_lossy()).unwrap_or_default();
            let file = kv_stat(&st, "inactive_file").unwrap_or(0) + kv_stat(&st, "active_file").unwrap_or(0);
            return Some((limit, cur.saturating_sub(file)));
        }
    }
    // v1
    let limit: u64 = read("/sys/fs/cgroup/memory/memory.limit_in_bytes")?.trim().parse().ok()?;
    if limit >= (1u64 << 60) {
        return None;
    }
    let cur: u64 = read("/sys/fs/cgroup/memory/memory.usage_in_bytes").and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    let st = read("/sys/fs/cgroup/memory/memory.stat").unwrap_or_default();
    let file = kv_stat(&st, "total_inactive_file").unwrap_or(0) + kv_stat(&st, "total_active_file").unwrap_or(0);
    Some((limit, cur.saturating_sub(file)))
}

fn memlock_limit() -> Option<u64> {
    // SAFETY: plain query
    unsafe {
        let mut r: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut r) != 0 || r.rlim_cur == libc::RLIM_INFINITY {
            return None;
        }
        Some(r.rlim_cur as u64)
    }
}

/// MemAvailable at the first query (MICRINF_MEM_LIMIT_GB: what the process used since = the drop from it).
static AVAIL0: OnceLock<u64> = OnceLock::new();

pub fn detect_memory() -> Memory {
    let available = meminfo("MemAvailable").unwrap_or(0);
    AVAIL0.get_or_init(|| available);
    let cg = cgroup();
    Memory {
        total: meminfo("MemTotal").unwrap_or(0),
        available,
        swap_total: meminfo("SwapTotal").unwrap_or(0),
        swap_free: meminfo("SwapFree").unwrap_or(0),
        cgroup_limit: cg.map(|c| c.0),
        cgroup_used: cg.map(|c| c.1),
        memlock: memlock_limit(),
        sim_limit: env_f64("MICRINF_MEM_LIMIT_GB").map(|g| (g * GB) as u64),
    }
}

impl Memory {
    /// Memory the engine can still take: min(MemAvailable, cgroup limit - usage, simulated limit - what the
    /// process took since start).
    pub fn effective_available(&self) -> u64 {
        let mut a = self.available;
        if let (Some(l), Some(u)) = (self.cgroup_limit, self.cgroup_used) {
            a = a.min(l.saturating_sub(u));
        }
        if let Some(l) = self.sim_limit {
            let used = AVAIL0.get().copied().unwrap_or(self.available).saturating_sub(self.available);
            a = a.min(l.saturating_sub(used));
        }
        a
    }
    /// The size of the machine as the engine sees it (the smallest of MemTotal, the cgroup and the simulated limit).
    pub fn effective_total(&self) -> u64 {
        [Some(self.total), self.cgroup_limit, self.sim_limit].into_iter().flatten().min().unwrap_or(self.total)
    }
}

/// [`Memory::effective_available`] now.
pub fn effective_available() -> u64 {
    detect_memory().effective_available()
}

// ------------------------------------------------------------------------------------------------------------- GPU

#[derive(Clone, Debug, Default)]
pub struct Gpu {
    pub name: String,
    pub sm: (i32, i32),
    pub vram_total: u64,
    pub vram_free: u64,
    pub integrated: bool,
    /// MICRINF_VRAM_GB (emulated device memory size)
    pub vram_sim: Option<u64>,
    /// (current gen, current width, max gen, max width), from sysfs
    pub pcie: Option<(u32, u32, u32, u32)>,
}

impl Gpu {
    pub fn from_cuda(c: &crate::device::cuda::Cuda) -> Gpu {
        let (free, total) = c.mem_info().unwrap_or((0, 0));
        let sim = env_f64("MICRINF_VRAM_GB").map(|g| (g * GB) as u64).filter(|&s| s < total as u64);
        Gpu {
            name: c.name.clone(),
            sm: c.sm,
            vram_total: total as u64,
            vram_free: free as u64,
            integrated: c.integrated,
            vram_sim: sim,
            pcie: if c.integrated { None } else { c.pci.and_then(pcie_link) },
        }
    }
    /// Free device memory as the policy sees it (MICRINF_VRAM_GB: minus the emulated shortfall). Unified memory
    /// (Jetson): the driver's free count leaves out the page cache, which allocations reclaim (with 29 GB of cache
    /// on Thor it said 25.6 GB free, MemAvailable 83 GB), so the larger of it and the RAM available now.
    pub fn free(&self, free_now: u64) -> u64 {
        let free_now = if self.integrated { free_now.max(effective_available()) } else { free_now };
        match self.vram_sim {
            Some(s) => free_now.saturating_sub(self.vram_total - s),
            None => free_now,
        }
    }
    pub fn total(&self) -> u64 {
        self.vram_sim.unwrap_or(self.vram_total)
    }
}

fn gen_of(speed: &str) -> u32 {
    // "8.0 GT/s PCIe" -> 3
    let gts: f64 = speed.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    match gts {
        x if x >= 60.0 => 6,
        x if x >= 30.0 => 5,
        x if x >= 15.0 => 4,
        x if x >= 7.5 => 3,
        x if x >= 4.5 => 2,
        x if x > 0.0 => 1,
        _ => 0,
    }
}

/// PCIe link of the device at (domain, bus, device): (current gen, current width, max gen, max width).
fn pcie_link((dom, bus, dev): (i32, i32, i32)) -> Option<(u32, u32, u32, u32)> {
    let d = format!("/sys/bus/pci/devices/{dom:04x}:{bus:02x}:{dev:02x}.0/");
    let r = |f: &str| read(&format!("{d}{f}")).map(|s| s.trim().to_string());
    let w = |f: &str| r(f).and_then(|s| s.parse::<u32>().ok()).unwrap_or(0);
    Some((
        gen_of(&r("current_link_speed")?),
        w("current_link_width"),
        gen_of(&r("max_link_speed").unwrap_or_default()),
        w("max_link_width"),
    ))
}

// ------------------------------------------------------------------------------------------------------- reporting

/// Everything detected (the GPU when a context exists).
#[derive(Clone, Debug, Default)]
pub struct Hardware {
    pub cpu: Cpu,
    pub mem: Memory,
    pub gpu: Option<Gpu>,
}

pub fn detect(cuda: Option<&crate::device::cuda::Cuda>) -> Hardware {
    Hardware { cpu: detect_cpu(), mem: detect_memory(), gpu: cuda.map(Gpu::from_cuda) }
}

fn gb(b: u64) -> String {
    format!("{:.1} GB", b as f64 / GB)
}

impl Hardware {
    /// One log line.
    pub fn summary(&self) -> String {
        let c = &self.cpu;
        let m = &self.mem;
        let mut s = format!(
            "hardware: CPU {} ({} cores / {} threads, {}); RAM {} ({} available",
            c.model,
            c.physical_cores,
            c.logical_cores,
            if c.expert_kernels() {
                "AVX2+FMA+F16C".to_string()
            } else if no_avx2_override() {
                "AVX2 off by MICRINF_CPU_NO_AVX2".to_string()
            } else {
                "no AVX2".to_string()
            },
            gb(m.total),
            gb(m.available)
        );
        if let Some(l) = m.cgroup_limit {
            s += &format!(", cgroup limit {} with {} used", gb(l), gb(m.cgroup_used.unwrap_or(0)));
        }
        if let Some(l) = m.sim_limit {
            s += &format!(", MICRINF_MEM_LIMIT_GB {}", gb(l));
        }
        s += &format!("), swap {} ({} free)", gb(m.swap_total), gb(m.swap_free));
        s += &match m.memlock {
            None => ", memlock unlimited".to_string(),
            Some(l) => format!(", memlock {:.0} MB", l as f64 / 1e6),
        };
        if let Some(g) = &self.gpu {
            if g.integrated {
                s += &format!(
                    "; GPU {} (sm_{}{}, integrated: unified memory, {} visible to CUDA",
                    g.name,
                    g.sm.0,
                    g.sm.1,
                    gb(g.vram_total)
                );
            } else {
                s += &format!(
                    "; GPU {} (sm_{}{}, {} VRAM, {} free",
                    g.name,
                    g.sm.0,
                    g.sm.1,
                    gb(g.vram_total),
                    gb(g.vram_free)
                );
            }
            if let Some(v) = g.vram_sim {
                s += &format!(", MICRINF_VRAM_GB {}", gb(v));
            }
            s += ")";
            if let Some((cg, cw, mg, mw)) = g.pcie {
                s += &format!(" PCIe gen{cg} x{cw} now, gen{mg} x{mw} max");
            }
        }
        s
    }

    pub fn to_json(&self) -> Value {
        let c = &self.cpu;
        let m = &self.mem;
        let mut v = json!({
            "cpu": {
                "model": c.model, "physical_cores": c.physical_cores, "logical_cores": c.logical_cores,
                "avx2": c.avx2, "fma": c.fma, "f16c": c.f16c, "expert_kernels": c.expert_kernels(),
                "no_avx2_override": no_avx2_override(),
            },
            "memory": {
                "total_bytes": m.total, "available_bytes": m.available, "effective_available_bytes": m.effective_available(),
                "swap_total_bytes": m.swap_total, "swap_free_bytes": m.swap_free,
                "cgroup_limit_bytes": m.cgroup_limit, "cgroup_used_bytes": m.cgroup_used,
                "memlock_limit_bytes": m.memlock, "simulated_limit_bytes": m.sim_limit,
            },
        });
        if let Some(g) = &self.gpu {
            v["gpu"] = json!({
                "name": g.name, "sm": format!("{}{}", g.sm.0, g.sm.1), "vram_total_bytes": g.vram_total,
                "vram_free_bytes": g.vram_free, "integrated": g.integrated, "simulated_vram_bytes": g.vram_sim,
                "pcie": g.pcie.map(|(cg, cw, mg, mw)| json!({"gen": cg, "width": cw, "max_gen": mg, "max_width": mw})),
            });
        }
        v
    }
}

static INFO: Mutex<Option<Map<String, Value>>> = Mutex::new(None);

/// Records `key` in the engine info ([`info`]).
pub fn set_info(key: &str, v: Value) {
    INFO.lock().unwrap().get_or_insert_with(Map::new).insert(key.to_string(), v);
}

/// The engine info: "hardware" (detected at load; the host part now when no engine loaded yet) and what the engine
/// chose ("plan": strategy, budgets, reasons).
pub fn info() -> Value {
    let mut m = INFO.lock().unwrap().clone().unwrap_or_default();
    if !m.contains_key("hardware") {
        m.insert("hardware".into(), detect(None).to_json());
    }
    Value::Object(m)
}

/// RAM the Offload strategy needs at least besides the pinned store share (bytes): the dense host copies and n-gram
/// resident tiers the engine reads into RAM, a KV snapshot of `kv_snapshot` bytes, the minimum pinned share and the
/// OS headroom.
pub fn offload_min_ram(dense_ram: u64, ngram_ram: u64, kv_snapshot: u64) -> u64 {
    dense_ram + ngram_ram + kv_snapshot + MIN_PINNED + OS_HEADROOM
}

/// RAM left to the OS and other processes (MICRINF_RAM_RESERVE_GB overrides).
pub const OS_HEADROOM: u64 = 2_000_000_000;
/// Smallest pinned store share worth running with (the hottest records).
pub const MIN_PINNED: u64 = 2_000_000_000;

pub fn os_headroom() -> u64 {
    env_f64("MICRINF_RAM_RESERVE_GB").map(|g| (g * GB) as u64).unwrap_or(OS_HEADROOM)
}

/// Start-up checks of the server and CLI (`micrinf_server::model::check_all` on Linux): AVX2 for the CPU experts, with
/// the model directory the RAM the Offload strategy needs at least (from the file sizes), and a CUDA device with at
/// least `min_memory_gb` GiB. Returns (the hardware summary line, errors, warnings).
pub fn system_check(model_dir: Option<&std::path::Path>, min_memory_gb: u64) -> (String, Vec<String>, Vec<String>) {
    use crate::offload::policy;
    let (mut errors, mut warnings) = (Vec::new(), Vec::new());
    let h = detect(None);
    if !h.cpu.expert_kernels() {
        warnings.push(format!(
            "the CPU ({}) has no AVX2/FMA/F16C{}: with the Offload strategy the trellis experts run on the GPU only \
             (slower), and the expert store must fit in RAM whole",
            h.cpu.model,
            if no_avx2_override() { " (MICRINF_CPU_NO_AVX2=1)" } else { "" }
        ));
    }
    // the driver, the GPU and the kernels of this build (driver version, SM in the fatbin or reachable through PTX)
    let cuda = crate::device::cuda::Cuda::new().map_err(|e| errors.push(e.0)).ok();
    if let Some(c) = &cuda {
        if c.ptx_jit() {
            warnings.push(format!(
                "{} (sm_{}{}) has no precompiled kernels in this build: the driver compiles them at start-up (once; \
                 slower start)",
                c.name, c.sm.0, c.sm.1
            ));
        }
    }
    let blas = crate::device::cublas::probe();
    let summary = format!(
        "{}; driver CUDA {}; kernels {} (CUDA {}.{}); {}",
        h.summary(),
        crate::device::cuda::driver_version().map(|(a, b)| format!("{a}.{b}")).unwrap_or_else(|| "-".into()),
        crate::device::kernels::ARCHS.join(","),
        crate::device::kernels::CUDA_VERSION.0,
        crate::device::kernels::CUDA_VERSION.1,
        blas.as_deref().unwrap_or("no cuBLAS")
    );
    // (Muse Glimmer's kernels do not use cuBLAS)
    let muse = model_dir.is_some_and(crate::muse::is_muse);
    if let (Err(e), false) = (blas, muse) {
        let pip = if crate::device::kernels::CUDA_VERSION.0 >= 13 { "nvidia-cublas" } else { "nvidia-cublas-cu12" };
        warnings.push(format!(
            "cuBLAS not found ({e}): prompts are processed one token at a time (slow prefill). Install cuBLAS: the \
             CUDA toolkit (JetPack on Jetson), `pip install {pip}`, or install.sh (puts it in ~/.micrinf/lib)"
        ));
    }
    if let Some(dir) = model_dir {
        if let Ok(s) = policy::Sizes::from_model(dir, None, crate::weights::dense::lm_head_full_env()) {
            if let Some(c) = &cuda {
                let g = Gpu::from_cuda(c);
                // Offload only (a discrete GPU that cannot hold the store): the host RAM holds the store
                if !g.integrated && g.free(g.vram_free) < s.store_dev + s.dense_dev {
                    if let Some(l) = h.mem.memlock.filter(|&l| l < 1 << 30) {
                        warnings.push(format!(
                            "the memlock limit is {:.0} MB: the n-gram rows cannot be locked in RAM (slower after idling); \
                             raise it (docker run --ulimit memlock=-1, or ulimit -l unlimited)",
                            l as f64 / 1e6
                        ));
                    }
                    let embed = if std::env::var("MICRINF_EMBED_RAM").is_ok_and(|v| v == "1") { s.embed } else { 0 };
                    let ngram =
                        if std::env::var("MICRINF_NGRAM_MMAP").is_ok_and(|v| v == "1") { 0 } else { s.ngram_resident };
                    let kv = s.kv(crate::context::pages::KvCache::Int8, policy::DEFAULT_CONTEXT, false);
                    let need = offload_min_ram(embed, ngram, kv);
                    let total = h.mem.effective_total();
                    let gb = |b: u64| b as f64 / 1e9;
                    if total < need {
                        errors.push(format!(
                            "this machine has {:.1} GB of RAM{}; the Offload strategy needs at least {:.1} GB (dense copy {:.1} + \
                             n-gram tiers {:.1} + KV snapshot {:.1} + pinned store share {:.1} + OS {:.1}; the store is {:.1} GB, \
                             records beyond the pinned share are read from the SSD)",
                            gb(total),
                            if h.mem.cgroup_limit.is_some() || h.mem.sim_limit.is_some() { " (container limit)" } else { "" },
                            gb(need),
                            gb(embed),
                            gb(ngram),
                            gb(kv),
                            gb(MIN_PINNED),
                            gb(os_headroom()),
                            gb(s.store)
                        ));
                    } else if total < need + s.store - MIN_PINNED {
                        warnings.push(format!(
                            "{:.1} GB of RAM cannot pin the whole expert store ({:.1} GB): the coldest records are read from \
                             the SSD (slower)",
                            gb(total),
                            gb(s.store)
                        ));
                    }
                }
            }
        }
    }
    if cuda.is_some() {
        if let Some(b) = crate::gpu::recommended_working_set().filter(|&b| b < min_memory_gb << 30) {
            errors.push(format!(
                "the GPU and RAM have {:.0} GB of memory; at least {min_memory_gb} GB is required",
                b as f64 / (1u64 << 30) as f64
            ));
        }
    }
    (summary, errors, warnings)
}

/// Human-readable lines of the engine info ([`info`]: `hardware` and `plan`, as in `/engine/v1/status`).
pub fn info_text(v: &Value) -> String {
    let gb = |b: u64| format!("{:.1} GB", b as f64 / 1e9);
    let mut out = Vec::new();
    let h = &v["hardware"];
    if let Some(c) = h.get("cpu") {
        out.push(format!(
            "CPU {} · {} cores / {} threads · {}",
            c["model"].as_str().unwrap_or("?"),
            c["physical_cores"],
            c["logical_cores"],
            if c["expert_kernels"].as_bool().unwrap_or(false) {
                "AVX2"
            } else {
                "no AVX2 (trellis experts on the GPU only)"
            }
        ));
    }
    let g = |x: &Value| x.as_u64().map(gb).unwrap_or_else(|| "–".into());
    if let Some(m) = h.get("memory") {
        let mut s = format!("RAM {} · {} available", g(&m["total_bytes"]), g(&m["available_bytes"]));
        if m["cgroup_limit_bytes"].is_u64() {
            s += &format!(" · cgroup limit {}", g(&m["cgroup_limit_bytes"]));
        }
        s += &format!(" · swap {} ({} free)", g(&m["swap_total_bytes"]), g(&m["swap_free_bytes"]));
        out.push(s);
    }
    if let Some(x) = h.get("gpu").filter(|x| x.is_object()) {
        let mut s = format!(
            "GPU {} · {} VRAM{}",
            x["name"].as_str().unwrap_or("?"),
            g(&x["vram_total_bytes"]),
            if x["integrated"].as_bool().unwrap_or(false) { " (unified)" } else { "" }
        );
        if let Some(p) = x.get("pcie").filter(|p| p.is_object()) {
            s += &format!(" · PCIe gen{} x{} (max gen{} x{})", p["gen"], p["width"], p["max_gen"], p["max_width"]);
        }
        out.push(s);
    }
    if let Some(p) = v.get("plan").filter(|p| p.is_object()) {
        if let Some(s) = p["summary"].as_str() {
            out.push(s.to_string());
        }
        if let Some(r) = p["reason"].as_str() {
            out.push(format!("why: {r}"));
        }
    }
    out.join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_something() {
        let h = detect(None);
        assert!(h.cpu.logical_cores >= 1 && h.cpu.physical_cores >= 1 && h.cpu.physical_cores <= h.cpu.logical_cores);
        assert!(h.mem.total > 0 && h.mem.effective_available() <= h.mem.available);
        assert!(!h.summary().is_empty());
        assert!(h.to_json()["memory"]["total_bytes"].as_u64().unwrap() > 0);
        assert_eq!(gen_of("8.0 GT/s PCIe"), 3);
        assert_eq!(gen_of("2.5 GT/s PCIe"), 1);
        assert_eq!(gen_of("16.0 GT/s PCIe"), 4);
        assert_eq!(default_cpu_threads(&Cpu { physical_cores: 6, ..Default::default() }), 5);
        assert_eq!(default_cpu_threads(&Cpu { physical_cores: 1, ..Default::default() }), 1);
        assert_eq!(default_cpu_threads(&Cpu { physical_cores: 64, ..Default::default() }), 12);
    }
}
