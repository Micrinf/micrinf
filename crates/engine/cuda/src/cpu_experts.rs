// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! CPU experts of the Offload strategy: a poller thread watches the host-mapped job that `off_plan` publishes (its
//! sequence number is written last) and computes each routed pair y = down(SwiGLU(gate_up(x))) from the expert's
//! host record with a pool of worker threads, then writes the FP16 rows and the job's sequence to `done`, which the
//! combine kernel waits for. INT8 (g128 symmetric) and INT4 (g64 asymmetric) records run plain FP32 dot products
//! (memory-bound); trellis records run the AVX2 kernels of csrc/trellis_cpu.cpp (int8 activations, the mul1 byte-sum
//! formulation of ExLlamaV3's CPU kernel; see that file).
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;

use crate::params::{OffJob, OFF_MAX_PAIRS};

const H: usize = 2048;
const I: usize = 512;
const SLOT_WORDS: usize = 128 * 8;
const GU_UNIT: usize = 32; // gate_up rows per work unit (a routed pair: 32 units, balanced over 5 threads)
const DN_UNIT: usize = 64; // down rows per work unit

#[repr(C)]
#[derive(Clone, Copy)]
struct Slot {
    xd: *const i32,
    q: f32,
    sum: i32,
    row: i32,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Prepared {
    slots: i32,
    slot: [Slot; 8],
}
#[repr(C, align(32))]
#[derive(Clone, Copy)]
struct SlotWords([i32; SLOT_WORDS]);

extern "C" {
    fn micrinf_trellis_supported() -> i32;
    fn micrinf_trellis_prepare_row(x: *const f32, cols: i32, out_row: i32, storage: *mut i32, out: *mut Slot) -> i32;
    fn micrinf_trellis_gemv(
        values: *const u32,
        scales: *const f32,
        bits: i32,
        cols: i32,
        prepared: *const Prepared,
        row_begin: i32,
        row_end: i32,
        out: *mut f32,
        out_stride: i32,
    );
    fn micrinf_trellis_rotate(v: *mut f32, sign: *const i8, n: i32);
    fn micrinf_trellis_set_inst3(consts: *const u32);
    fn micrinf_dots_avx2() -> i32;
    fn micrinf_int8_dot(q: *const i8, scales: *const u16, x: *const f32, cols: i32) -> f32;
    fn micrinf_int4_dot(
        q: *const u8,
        params: *const u16,
        xe: *const f32,
        xo: *const f32,
        gs: *const f32,
        cols: i32,
    ) -> f32;
}

/// INT4 activation split: even / odd elements and the sums of 64-element groups.
fn split4(x: &[f32], e: &mut [f32], o: &mut [f32], g: &mut [f32]) {
    for i in 0..x.len() / 2 {
        e[i] = x[2 * i];
        o[i] = x[2 * i + 1];
    }
    for (k, s) in g.iter_mut().enumerate() {
        *s = x[k * 64..(k + 1) * 64].iter().sum();
    }
}

/// Trellis records can run on this CPU (x86_64 with AVX2, FMA, F16C; not with MICRINF_CPU_NO_AVX2=1).
pub fn trellis_supported() -> bool {
    // SAFETY: pure query
    unsafe { micrinf_trellis_supported() != 0 && !crate::hw::no_avx2_override() }
}

/// Byte offsets (gate_up values, gate_up scales, down values, down scales) per record format (as rec_layout).
fn layout(f: i32) -> (usize, usize, usize, usize) {
    let l = crate::store::record_layout(f).expect("CPU expert: unknown record format");
    (l[0], l[1], l[2], l[3])
}
/// Whether a record is trellis-coded (0: plain formats).
fn tbits(f: i32) -> i32 {
    crate::store::is_trellis(f) as i32
}
/// The CPU gemv's `bits` for one part of a trellis record (store::part_bits: 2 / 3 / 4 / 6, or fmt2's bits per
/// segment; + INST_BITS for a 3INST part).
fn pbits(f: i32, down: bool) -> i32 {
    crate::store::part_bits(f, down).unwrap_or(0) as i32 + if crate::store::part_inst(f, down) { INST_BITS } else { 0 }
}
/// trellis_cpu.h kINST: added to the segment bits of a 3INST part
const INST_BITS: i32 = 0x1000;

/// The CPU experts' 3INST constants (store.json inst3, per rate code).
pub fn set_inst3(t: &crate::store::Inst3) {
    let flat: Vec<u32> = t.consts.iter().flatten().copied().collect();
    // SAFETY: 32 words, copied by the callee
    unsafe { micrinf_trellis_set_inst3(flat.as_ptr()) };
}

fn f16(h: u16) -> f32 {
    crate::util::f16_to_f32(h)
}

/// Work of one job, shared by the threads.
struct Work {
    items: Vec<(u64, i32, usize, usize)>, // record, format, token, pair
    x: Vec<f32>,                          // [tokens][H]
    xs: Vec<f32>,                         // INT4 split of x: [tokens][H / 2 even, H / 2 odd, H / 64 sums]
    as_: Vec<f32>,                        // INT4 split of act: [items][I / 2, I / 2, I / 64]
    avx2: bool,
    gu: Vec<f32>,           // [items][2 I]
    act: Vec<f32>,          // [items][I]
    down: Vec<f32>,         // [items][H]
    xslots: Vec<SlotWords>, // trellis gate_up input: [items][2]
    xprep: Vec<Prepared>,
    aslots: Vec<SlotWords>, // trellis down input: [items][2]
    aprep: Vec<Prepared>,
}

struct Shared {
    stop: AtomicBool,
    /// generation (high 32 bits) and next unit (low 32 bits) of the current phase: a unit is claimed by a CAS that
    /// keeps the generation, so a thread still holding an older generation can never claim a unit of a newer phase
    ticket: AtomicU64,
    /// (phase, units) of generation g in slot g & 1
    slots: [(AtomicI32, AtomicUsize); 2],
    finished: AtomicUsize,
    gen: AtomicU64,
    work: std::cell::UnsafeCell<Work>,
}
// SAFETY: the work buffers are written by distinct units (disjoint ranges) between phase barriers
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct CpuRunner {
    shared: Arc<Shared>,
    threads: Vec<JoinHandle<()>>,
}

#[derive(Clone, Copy)]
struct Ptrs {
    job: usize,
    hidden: usize,
    out: usize,
    done: usize,
}

impl CpuRunner {
    /// Starts the poller and `threads - 1` workers on the host-mapped buffers (job, hidden [4][H] fp16,
    /// out [32][H] fp16, done i32).
    pub fn start(job: *mut OffJob, hidden: *const u16, out: *mut u16, done: *mut i32, threads: usize) -> CpuRunner {
        let w = Work {
            items: Vec::new(),
            x: vec![0.0; 4 * H],
            xs: vec![0.0; 4 * (H + H / 64)],
            as_: vec![0.0; OFF_MAX_PAIRS * (I + I / 64)],
            // SAFETY: pure query
            avx2: unsafe { micrinf_dots_avx2() } != 0 && !crate::hw::no_avx2_override(),
            gu: vec![0.0; OFF_MAX_PAIRS * 2 * I],
            act: vec![0.0; OFF_MAX_PAIRS * I],
            down: vec![0.0; OFF_MAX_PAIRS * H],
            xslots: vec![SlotWords([0; SLOT_WORDS]); OFF_MAX_PAIRS * 2],
            xprep: vec![
                Prepared { slots: 0, slot: [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 8] };
                OFF_MAX_PAIRS
            ],
            aslots: vec![SlotWords([0; SLOT_WORDS]); OFF_MAX_PAIRS * 2],
            aprep: vec![
                Prepared { slots: 0, slot: [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 8] };
                OFF_MAX_PAIRS
            ],
        };
        let shared = Arc::new(Shared {
            stop: AtomicBool::new(false),
            ticket: AtomicU64::new(0),
            slots: [(AtomicI32::new(0), AtomicUsize::new(0)), (AtomicI32::new(0), AtomicUsize::new(0))],
            finished: AtomicUsize::new(0),
            gen: AtomicU64::new(0),
            work: std::cell::UnsafeCell::new(w),
        });
        let p = Ptrs { job: job as usize, hidden: hidden as usize, out: out as usize, done: done as usize };
        let mut ts = Vec::new();
        for _ in 1..threads.max(1) {
            let s = shared.clone();
            ts.push(std::thread::spawn(move || worker(&s)));
        }
        let s = shared.clone();
        ts.push(std::thread::spawn(move || poller(&s, p)));
        CpuRunner { shared, threads: ts }
    }
}

impl Work {
    /// Buffers for `items` routed pairs over `tokens` input rows.
    fn fit(&mut self, items: usize, tokens: usize) {
        let grow = |v: &mut Vec<f32>, n: usize| {
            if v.len() < n {
                v.resize(n, 0.0);
            }
        };
        grow(&mut self.x, tokens * H);
        grow(&mut self.xs, tokens * (H + H / 64));
        grow(&mut self.as_, items * (I + I / 64));
        grow(&mut self.gu, items * 2 * I);
        grow(&mut self.act, items * I);
        grow(&mut self.down, items * H);
        if self.xslots.len() < items * 2 {
            self.xslots.resize(items * 2, SlotWords([0; SLOT_WORDS]));
            self.aslots.resize(items * 2, SlotWords([0; SLOT_WORDS]));
            let e = Prepared { slots: 0, slot: [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 8] };
            self.xprep.resize(items, e);
            self.aprep.resize(items, e);
        }
    }
}

impl CpuRunner {
    /// Prefill: computes `items` (record, format, input row, output row) on the worker threads (this thread
    /// included) from the fp16 input rows `x` ([rows][H]) and writes fp16(fp16(y) w) of item i into row `items[i].3`
    /// of `out` ([..][H] fp16). Must not overlap a decode job (the GPU publishes none during a prefill).
    pub fn run_batch(&self, items: &[(u64, i32, usize, usize)], x: &[u16], w: &[f32], out: *mut u16) {
        let s = &*self.shared;
        // SAFETY: the poller is idle (no decode job during a prefill)
        let wk = unsafe { &mut *s.work.get() };
        let tokens = x.len() / H;
        wk.fit(items.len(), tokens);
        for (d, &h) in wk.x.iter_mut().zip(x) {
            *d = f16(h);
        }
        wk.items.clear();
        wk.items.extend_from_slice(items);
        let n = items.len();
        phase(s, 0, n);
        phase(s, 1, n * (2 * I / GU_UNIT));
        phase(s, 2, n);
        phase(s, 3, n * (H / DN_UNIT));
        for (t, it) in wk.items.iter().enumerate() {
            let wt = crate::util::f16_to_f32(crate::util::f32_to_f16(w[t]));
            for r in 0..H {
                let y = crate::util::f16_to_f32(crate::util::f32_to_f16(wk.down[t * H + r]));
                // SAFETY: row it.3 of the caller's output buffer
                unsafe { std::ptr::write_volatile(out.add(it.3 * H + r), crate::util::f32_to_f16(y * wt)) };
            }
        }
    }
}

impl CpuRunner {
    /// Seconds one routed pair of `record` (host address, format) takes on the workers (fastest of three, after a
    /// warm-up): the CPU cost of its record class on this machine. Only while no decode job runs (at the start).
    pub fn time_pair(&self, record: u64, format: i32) -> f64 {
        let x: Vec<u16> = (0..H).map(|i| crate::util::f32_to_f16(((i * 37 % 101) as f32 / 50.0 - 1.0) * 0.5)).collect();
        let mut out = vec![0u16; H];
        let item = [(record, format, 0usize, 0usize)];
        let mut best = f64::MAX;
        for rep in 0..4 {
            let t = std::time::Instant::now();
            self.run_batch(&item, &x, &[1.0], out.as_mut_ptr());
            if rep > 0 {
                best = best.min(t.elapsed().as_secs_f64());
            }
        }
        best
    }
}

impl Drop for CpuRunner {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
    }
}

fn cpu_yield() -> bool {
    static G: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *G.get_or_init(|| std::env::var("MICRINF_CPU_YIELD").map(|v| v != "0").unwrap_or(true))
}

fn worker(s: &Shared) {
    let mut seen = 0u64;
    let mut spins = 0u32;
    let mut idle = std::time::Instant::now();
    while !s.stop.load(Ordering::Relaxed) {
        let g = s.ticket.load(Ordering::Acquire) >> 32;
        if g == seen {
            std::hint::spin_loop();
            // (MICRINF_CPU_YIELD=0 off) give the core to a runnable thread now and then: the n-gram reader threads wake on it
            spins = spins.wrapping_add(1);
            if spins & 127 == 0 && cpu_yield() {
                std::thread::yield_now();
            }
            if idle.elapsed().as_millis() > 50 {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            continue;
        }
        seen = g;
        run_units(s, g);
        idle = std::time::Instant::now();
    }
}

fn run_units(s: &Shared, g: u64) {
    let slot = &s.slots[(g & 1) as usize];
    let (phase, n) = (slot.0.load(Ordering::Acquire), slot.1.load(Ordering::Acquire));
    loop {
        let t = s.ticket.load(Ordering::Acquire);
        if t >> 32 != g || (t & 0xffff_ffff) as usize >= n {
            break;
        }
        if s.ticket.compare_exchange_weak(t, t + 1, Ordering::AcqRel, Ordering::Relaxed).is_err() {
            continue;
        }
        // SAFETY: units of a phase write disjoint ranges
        unsafe { unit(&mut *s.work.get(), phase, (t & 0xffff_ffff) as usize) };
        s.finished.fetch_add(1, Ordering::AcqRel);
    }
}

/// Runs one phase on all threads (the poller included) and waits for it.
fn phase(s: &Shared, ph: i32, units: usize) {
    if units == 0 {
        return;
    }
    let g = s.gen.fetch_add(1, Ordering::AcqRel) + 1;
    let slot = &s.slots[(g & 1) as usize];
    slot.0.store(ph, Ordering::Release);
    slot.1.store(units, Ordering::Release);
    s.finished.store(0, Ordering::Release);
    s.ticket.store(g << 32, Ordering::Release);
    run_units(s, g);
    while s.finished.load(Ordering::Acquire) < units {
        std::hint::spin_loop();
    }
}

fn poller(s: &Shared, p: Ptrs) {
    let job = p.job as *const OffJob;
    // SAFETY: host-mapped job written by the GPU; sequence read volatile
    let seqp = unsafe { std::ptr::addr_of!((*job).sequence) };
    let mut seen = unsafe { std::ptr::read_volatile(seqp) };
    let mut pspins = 0u32;
    let mut idle = std::time::Instant::now();
    while !s.stop.load(Ordering::Relaxed) {
        let cur = unsafe { std::ptr::read_volatile(seqp) };
        if cur == seen {
            std::hint::spin_loop();
            pspins = pspins.wrapping_add(1);
            if pspins & 127 == 0 && cpu_yield() {
                std::thread::yield_now();
            }
            if idle.elapsed().as_millis() > 50 {
                std::thread::sleep(std::time::Duration::from_micros(50));
            }
            continue;
        }
        seen = cur;
        std::sync::atomic::fence(Ordering::Acquire);
        // SAFETY: the GPU wrote count, items and hidden before the sequence (system fence)
        let w = unsafe { &mut *s.work.get() };
        let count = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*job).count)) } as usize;
        w.items.clear();
        let mut tokens = 0usize;
        for i in 0..count.min(OFF_MAX_PAIRS) {
            let it = unsafe { std::ptr::read_volatile(std::ptr::addr_of!((*job).items[i])) };
            w.items.push((it.record, it.format, it.token as usize, it.pair as usize));
            tokens = tokens.max(it.token as usize + 1);
        }
        // SAFETY: the job names `tokens` rows of H fp16 values at p.hidden, which the GPU wrote before it posted the job
        let hid = unsafe { std::slice::from_raw_parts(p.hidden as *const u16, tokens * H) };
        for (d, &h) in w.x.iter_mut().zip(hid) {
            *d = f16(h);
        }
        let n = w.items.len();
        phase(s, 0, n); // trellis gate_up input slots
        phase(s, 1, n * (2 * I / GU_UNIT)); // gate_up
        phase(s, 2, n); // SwiGLU (+ trellis down input slots)
        phase(s, 3, n * (H / DN_UNIT)); // down
        let out = p.out as *mut u16;
        for (t, it) in w.items.iter().enumerate() {
            for r in 0..H {
                // SAFETY: row `pair` of the [32][H] host-mapped output
                unsafe { std::ptr::write_volatile(out.add(it.3 * H + r), crate::util::f32_to_f16(w.down[t * H + r])) };
            }
        }
        std::sync::atomic::fence(Ordering::Release);
        unsafe { std::ptr::write_volatile(p.done as *mut i32, cur) };
        idle = std::time::Instant::now();
    }
}

/// # Safety
/// `w` is shared between threads; each unit of a phase touches disjoint ranges of the output buffers.
unsafe fn unit(w: &mut Work, phase: i32, u: usize) {
    match phase {
        0 => {
            let (rec, f, tok, _) = w.items[u];
            if f == 4 {
                // (two items of one token may split it concurrently: they write the same values)
                let x = w.x[tok * H..(tok + 1) * H].to_vec();
                let s = &mut w.xs[tok * (H + H / 64)..(tok + 1) * (H + H / 64)];
                let (e, rest) = s.split_at_mut(H / 2);
                let (o, g) = rest.split_at_mut(H / 2);
                split4(&x, e, o, g);
            }
            if tbits(f) != 0 {
                let (_, gus, _, _) = layout(f);
                let mut v = w.x[tok * H..(tok + 1) * H].to_vec();
                micrinf_trellis_rotate(v.as_mut_ptr(), (rec as usize + gus + 4096) as *const i8, H as i32);
                let mut sl = [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 2];
                let k = micrinf_trellis_prepare_row(
                    v.as_ptr(),
                    H as i32,
                    0,
                    w.xslots[2 * u].0.as_mut_ptr(),
                    sl.as_mut_ptr(),
                );
                // the two storage halves are consecutive (2 * SLOT_WORDS words)
                w.xprep[u].slots = k;
                w.xprep[u].slot[..k as usize].copy_from_slice(&sl[..k as usize]);
            }
        }
        1 => {
            let per = 2 * I / GU_UNIT;
            let (t, r0) = (u / per, (u % per) * GU_UNIT);
            let (rec, f, tok, _) = w.items[t];
            let (guv, gus, _, _) = layout(f);
            let out = &mut w.gu[t * 2 * I..(t + 1) * 2 * I];
            if tbits(f) != 0 {
                out[r0..r0 + GU_UNIT].fill(0.0);
                micrinf_trellis_gemv(
                    (rec as usize + guv) as *const u32,
                    (rec as usize + gus) as *const f32,
                    pbits(f, false),
                    H as i32,
                    &w.xprep[t],
                    r0 as i32,
                    (r0 + GU_UNIT) as i32,
                    out.as_mut_ptr(),
                    (2 * I) as i32,
                );
            } else {
                let x = &w.x[tok * H..(tok + 1) * H];
                let xs = &w.xs[tok * (H + H / 64)..(tok + 1) * (H + H / 64)];
                for r in r0..r0 + GU_UNIT {
                    out[r] = dot(w.avx2, f, rec as usize + guv, rec as usize + gus, r, H, x, xs);
                }
            }
        }
        2 => {
            let (rec, f, _, _) = w.items[u];
            let g = &w.gu[u * 2 * I..(u + 1) * 2 * I];
            let a = &mut w.act[u * I..(u + 1) * I];
            for i in 0..I {
                let gate = g[i];
                a[i] = gate / (1.0 + (-gate).exp()) * g[I + i];
            }
            if f == 4 {
                let av = a.to_vec();
                let s = &mut w.as_[u * (I + I / 64)..(u + 1) * (I + I / 64)];
                let (e, rest) = s.split_at_mut(I / 2);
                let (o, g) = rest.split_at_mut(I / 2);
                split4(&av, e, o, g);
            }
            if tbits(f) != 0 {
                let (_, _, _, dns) = layout(f);
                let mut v = a.to_vec();
                micrinf_trellis_rotate(v.as_mut_ptr(), (rec as usize + dns + 4 * H) as *const i8, I as i32);
                let mut sl = [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 2];
                let k = micrinf_trellis_prepare_row(
                    v.as_ptr(),
                    I as i32,
                    0,
                    w.aslots[2 * u].0.as_mut_ptr(),
                    sl.as_mut_ptr(),
                );
                w.aprep[u].slots = k;
                w.aprep[u].slot[..k as usize].copy_from_slice(&sl[..k as usize]);
            }
        }
        _ => {
            let per = H / DN_UNIT;
            let (t, r0) = (u / per, (u % per) * DN_UNIT);
            let (rec, f, _, _) = w.items[t];
            let (_, _, dnv, dns) = layout(f);
            let out = &mut w.down[t * H..(t + 1) * H];
            if tbits(f) != 0 {
                out[r0..r0 + DN_UNIT].fill(0.0);
                micrinf_trellis_gemv(
                    (rec as usize + dnv) as *const u32,
                    (rec as usize + dns) as *const f32,
                    pbits(f, true),
                    I as i32,
                    &w.aprep[t],
                    r0 as i32,
                    (r0 + DN_UNIT) as i32,
                    out.as_mut_ptr(),
                    H as i32,
                );
            } else {
                let a = &w.act[t * I..(t + 1) * I];
                let as_ = &w.as_[t * (I + I / 64)..(t + 1) * (I + I / 64)];
                for r in r0..r0 + DN_UNIT {
                    out[r] = dot(w.avx2, f, rec as usize + dnv, rec as usize + dns, r, I, a, as_);
                }
            }
        }
    }
}

/// Row `r` of an INT8 (g128 symmetric, fp16 scales) or INT4 (g64 asymmetric, fp16 scale + min per group, two values
/// per byte) projection with `cols` inputs, dotted with x.
#[allow(clippy::too_many_arguments)]
fn dot(avx2: bool, f: i32, values: usize, scales: usize, r: usize, cols: usize, x: &[f32], xs: &[f32]) -> f32 {
    // SAFETY: record parts of the host record (sizes from the record layout)
    unsafe {
        if avx2 {
            return if f == 1 {
                micrinf_int8_dot(
                    (values + r * cols) as *const i8,
                    (scales + r * (cols / 128) * 2) as *const u16,
                    x.as_ptr(),
                    cols as i32,
                )
            } else {
                let (e, rest) = xs.split_at(cols / 2);
                let (o, g) = rest.split_at(cols / 2);
                micrinf_int4_dot(
                    (values + r * (cols / 2)) as *const u8,
                    (scales + r * (cols / 64) * 4) as *const u16,
                    e.as_ptr(),
                    o.as_ptr(),
                    g.as_ptr(),
                    cols as i32,
                )
            };
        }
        if f == 1 {
            let q = std::slice::from_raw_parts((values + r * cols) as *const i8, cols);
            let sc = std::slice::from_raw_parts((scales + r * (cols / 128) * 2) as *const u16, cols / 128);
            let mut acc = 0.0f32;
            for g in 0..cols / 128 {
                let mut d = [0.0f32; 8];
                for j in 0..16 {
                    for l in 0..8 {
                        let i = g * 128 + j * 8 + l;
                        d[l] += q[i] as f32 * x[i];
                    }
                }
                acc += f16(sc[g]) * d.iter().sum::<f32>();
            }
            acc
        } else {
            let q = std::slice::from_raw_parts((values + r * (cols / 2)) as *const u8, cols / 2);
            let pm = std::slice::from_raw_parts((scales + r * (cols / 64) * 4) as *const u16, cols / 64 * 2);
            let mut acc = 0.0f32;
            for g in 0..cols / 64 {
                let (mut d, mut sx) = ([0.0f32; 8], [0.0f32; 8]);
                for j in 0..4 {
                    for l in 0..8 {
                        let b = q[g * 32 + j * 8 + l];
                        let i = g * 64 + 2 * (j * 8 + l);
                        d[l] += (b & 15) as f32 * x[i] + (b >> 4) as f32 * x[i + 1];
                        sx[l] += x[i] + x[i + 1];
                    }
                }
                acc += f16(pm[2 * g]) * d.iter().sum::<f32>() + f16(pm[2 * g + 1]) * sx.iter().sum::<f32>();
            }
            acc
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// fmt2 states of a tail-biting segment of n bits (the format's reference decode)
    fn tb_states(seg: &[u32], n: usize) -> Vec<u32> {
        let bit = |i: usize| (seg[(i % n) >> 5] >> (i % n & 31)) & 1;
        (0..128).map(|t| (0..16).map(|j| bit(((t + 1) * n) / 128 - n / 128 + j) << j).sum()).collect()
    }
    fn mul1(s: u32) -> f64 {
        let x = s.wrapping_mul(0x83DC_D12D);
        let b = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + (x >> 24);
        crate::util::f16_to_f32(crate::util::f32_to_f16(
            (1024.0 + b as f32) * crate::util::f16_to_f32(0x1EEE) + crate::util::f16_to_f32(0xC931),
        )) as f64
    }

    /// The AVX2 GEMV on fmt2 matrices of every rate (gate_up shape 1024 x 2048 and down 2048 x 512, rows4 words) against
    /// the dense reference decode: random activations (the int8 activation rounding: relative error < 1 %) and
    /// one-hot ones at the wrapping columns (each output is one weight: < 0.2 %).
    #[test]
    fn trellis_gemv_fmt2() {
        if !trellis_supported() {
            eprintln!("no AVX2: skipped");
            return;
        }
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // mul1 at every rate, then 3INST at every rate: QTIP's constants at codes 0..4, the final C5 constants at 5..7
        // (the CPU table only: codes 5..7 are not 3INST in the default table, so no other test reads them)
        const C5: [u32; 4] = [936_265_119, 888_060_807, 0x8FFF_9FFF, 0x30E5_2248];
        let mut table = crate::store::Inst3::QTIP;
        for c in 5..8 {
            table.consts[c] = C5;
        }
        set_inst3(&table);
        let cases: Vec<(usize, usize, bool)> = crate::store::TB_BITS
            .iter()
            .enumerate()
            .map(|(c, &n)| (c, n, false))
            // 3INST on the CPU exists for rate codes 0..7 only (codes 8 / 9 are mul1 on the CPU)
            .chain(crate::store::TB_BITS.iter().enumerate().take(8).map(|(c, &n)| (c, n, true)))
            .collect();
        for (c, n, inst) in cases {
            for (rows, cols) in [(1024usize, 2048usize), (2048, 512)] {
                let (segs, nw) = (cols / 128, n / 32);
                let words: Vec<u32> = (0..rows * segs * nw).map(|_| rnd() as u32).collect();
                let scales: Vec<f32> = (0..rows).map(|r| 1e-3 * (1.0 + (r % 7) as f32)).collect();
                let dense = |r: usize, j: usize| -> f64 {
                    let (s, t) = (j / 128, j % 128);
                    let seg: Vec<u32> =
                        (0..nw).map(|w| words[(((r >> 2) * nw + w) * 4 + (r & 3)) * segs + s]).collect();
                    let st = tb_states(&seg, n)[t];
                    let v = if inst { crate::store::cb_3inst_with(st, table.consts[c]) as f64 } else { mul1(st) };
                    v * scales[r] as f64 * (cols as f64).sqrt()
                };
                let mut xs: Vec<Vec<f32>> = vec![(0..cols).map(|_| (rnd() % 2001) as f32 / 1000.0 - 1.0).collect()];
                for j in [0, 1, 126, 127, cols - 1] {
                    let mut x = vec![0f32; cols];
                    x[j] = 1.0;
                    xs.push(x);
                }
                for (xi, x) in xs.iter().enumerate() {
                    let mut storage = vec![SlotWords([0; SLOT_WORDS]); 2];
                    let mut p = Prepared { slots: 0, slot: [Slot { xd: std::ptr::null(), q: 0.0, sum: 0, row: 0 }; 8] };
                    // SAFETY: storage holds two slots of SLOT_WORDS words; the record buffers outlive the calls
                    unsafe {
                        p.slots = micrinf_trellis_prepare_row(
                            x.as_ptr(),
                            cols as i32,
                            0,
                            storage[0].0.as_mut_ptr(),
                            p.slot.as_mut_ptr(),
                        );
                    }
                    let mut out = vec![0f32; rows];
                    // SAFETY: words / scales cover `rows` rows of the projection; out has `rows` floats
                    unsafe {
                        micrinf_trellis_gemv(
                            words.as_ptr(),
                            scales.as_ptr(),
                            n as i32 + if inst { INST_BITS } else { 0 },
                            cols as i32,
                            &p,
                            0,
                            rows as i32,
                            out.as_mut_ptr(),
                            rows as i32,
                        );
                    }
                    for r in (0..rows).step_by(37).chain([rows - 1]) {
                        let want: f64 = (0..cols).filter(|&j| x[j] != 0.0).map(|j| dense(r, j) * x[j] as f64).sum();
                        let norm: f64 = if xi == 0 {
                            (0..cols).map(|j| (dense(r, j) * x[j] as f64).abs()).sum::<f64>()
                        } else {
                            want.abs()
                        };
                        let tol = if xi == 0 { 1e-2 } else { 2e-3 };
                        assert!(
                            (out[r] as f64 - want).abs() <= tol * norm + 1e-9,
                            "rate {c} 3inst {inst} {rows}x{cols} input {xi} row {r}: {} vs {want}",
                            out[r]
                        );
                    }
                }
            }
        }
        set_inst3(&crate::store::Inst3::QTIP);
    }
}
