//! Paged KV addressing in the attention kernels (template `LP`, kernels/engine_header.metal `kv_row` / `kv_grp`): with
//! the pages of a cache scattered by a random page table, every reader gives the bits of the contiguous kernel
//! (`LP = 0`) on the contiguous cache: kSdpa dense and sparse, kIdxScore, kPfAttn (causal NAX, INT8 and fp16 caches),
//! kLcPfGatherAttn, kMtpSdpa. Also times each pair (the cost of the indirection) at pages of 16, 64 and 256 tokens.
//! Random data; needs neither the model nor reference files. GPU: under the bench lock.
//!   MICRINF_GPU_TESTS=1 cargo test --release -p micrinf-engine-metal --test paged_kernels -- --nocapture
mod common;

use micrinf_engine_metal::gpu::{Arg, Buffer, Gpu, Pipeline};
use micrinf_engine_metal::longctx::GATHER_NSG;
use micrinf_engine_metal::mtp::specs as ms;
use micrinf_engine_metal::npy::f32_to_f16 as h;
use micrinf_engine_metal::prefill::kernels::{self as pk, PF_ATTN, PF_LC_GATHER_ATTN};
use micrinf_engine_metal::specs::{self, b, i, spec};

const NH: usize = 16;
const NKV: usize = 2;
const D: usize = 256;
const KQ: usize = 32;
const ROW8: usize = D + 2 * (D / KQ);

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn sym(&mut self) -> f32 {
        ((self.u() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn f16s(&mut self, n: usize, s: f32) -> Vec<u16> {
        (0..n).map(|_| h(self.sym() * s)).collect()
    }
}

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

/// INT8 cache rows (values in [-127, 127], fp16 scales ~0.01-0.03): `blocks` x `rows` rows of ROW8 bytes.
fn int8_rows(r: &mut Rng, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n * ROW8];
    for row in v.chunks_mut(ROW8) {
        for x in row[..D].iter_mut() {
            *x = ((r.u() % 255) as i32 - 127) as i8 as u8;
        }
        for g in 0..D / KQ {
            let s = h(0.01 + 0.02 * (r.u() % 1000) as f32 / 1000.0).to_le_bytes();
            row[D + 2 * g..D + 2 * g + 2].copy_from_slice(&s);
        }
    }
    v
}

/// The same `[blocks][rows][rb]` cache with logical page l (of `ppr` rows) at physical page perm[l].
fn scatter(c: &[u8], blocks: usize, rows: usize, rb: usize, ppr: usize, perm: &[i32]) -> Vec<u8> {
    let mut o = vec![0u8; c.len()];
    for k in 0..blocks {
        for (l, &p) in perm.iter().enumerate() {
            let src = (k * rows + l * ppr) * rb;
            let dst = (k * rows + p as usize * ppr) * rb;
            o[dst..dst + ppr * rb].copy_from_slice(&c[src..src + ppr * rb]);
        }
    }
    o
}

fn perm(r: &mut Rng, n: usize) -> Vec<i32> {
    let mut p: Vec<i32> = (0..n as i32).collect();
    for k in (1..n).rev() {
        let j = (r.u() % (k as u64 + 1)) as usize;
        p.swap(k, j);
    }
    p
}

/// GPU time (ms) per dispatch of `f`: median over `n` command buffers of 8 dispatches each.
fn time(
    gpu: &Gpu,
    n: usize,
    f: &dyn Fn(&micrinf_engine_metal::gpu::Encoder) -> micrinf_engine_metal::gpu::Result<()>,
) -> f64 {
    let mut t: Vec<f64> = (0..n)
        .map(|_| {
            gpu.run(|e| {
                for _ in 0..8 {
                    f(e)?;
                }
                Ok(())
            })
            .unwrap()
            .seconds
                * 1e3
                / 8.0
        })
        .collect();
    t.sort_by(|x, y| x.partial_cmp(y).unwrap());
    t[n / 2]
}

/// Contiguous and paged timings, alternated `rounds` times (thermal drift hits both); medians.
fn pair(
    gpu: &Gpu,
    n: usize,
    f0: &dyn Fn(&micrinf_engine_metal::gpu::Encoder) -> micrinf_engine_metal::gpu::Result<()>,
    f1: &dyn Fn(&micrinf_engine_metal::gpu::Encoder) -> micrinf_engine_metal::gpu::Result<()>,
) -> (f64, f64) {
    let (mut a, mut b) = (Vec::new(), Vec::new());
    for _ in 0..5 {
        a.push(time(gpu, n, f0));
        b.push(time(gpu, n, f1));
    }
    a.sort_by(|x, y| x.partial_cmp(y).unwrap());
    b.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (a[2], b[2])
}

struct Case {
    name: &'static str,
    /// contiguous ms, paged ms per page size
    res: Vec<(usize, f64, f64)>,
}

#[test]
fn paged_kernels_match_contiguous() {
    let Some(gpu) = common::gpu() else { return };
    let cap = 32768usize;
    let t = cap; // context: every row valid
    let reps = 5;
    let mut r = Rng(0x5eed_1234_9876_abcd);
    let kc = int8_rows(&mut r, NKV * cap);
    let vc = int8_rows(&mut r, NKV * cap);
    let kc16: Vec<u16> = r.f16s(NKV * cap * D, 1.0);
    let vc16: Vec<u16> = r.f16s(NKV * cap * D, 1.0);
    let kg: Vec<u16> = r.f16s(cap / 4 * 128, 1.0);
    let buf8 = |v: &[u8]| gpu.buffer_from(v).unwrap();
    let buf16 = |v: &[u16]| gpu.buffer_from(v).unwrap();
    let bufi = |v: &[i32]| gpu.buffer_from(v).unwrap();
    let (kcb, vcb, kc16b, vc16b, kgb) = (buf8(&kc), buf8(&vc), buf16(&kc16), buf16(&vc16), buf16(&kg));
    let sc = gpu.buffer_from(&[1.0f32 / 16.0]).unwrap();
    let isq = gpu.buffer_from(&[(128f32).sqrt()]).unwrap();
    let dummy_pt = bufi(&[0; 4]);
    let mut cases: Vec<Case> = Vec::new();
    let mut bad = Vec::new();
    for lp in [4usize, 6, 8] {
        let p = 1usize << lp;
        let pm = perm(&mut r, cap / p);
        let ptb = bufi(&pm);
        // the identity table (a lone sequence's pages are allocated in order): locality as the contiguous cache
        let idb = bufi(&(0..(cap / p) as i32).collect::<Vec<i32>>());
        let kcp = buf8(&scatter(&kc, NKV, cap, ROW8, p, &pm));
        let vcp = buf8(&scatter(&vc, NKV, cap, ROW8, p, &pm));
        let kc16p = buf8(&scatter(bytemuck_u16(&kc16), NKV, cap, 2 * D, p, &pm));
        let vc16p = buf8(&scatter(bytemuck_u16(&vc16), NKV, cap, 2 * D, p, &pm));
        let kgp = buf8(&scatter(bytemuck_u16(&kg), 1, cap / 4, 256, p / 4, &pm));
        let mut check = |name: &'static str, x: Vec<u16>, y: Vec<u16>, tc: f64, tp: f64| {
            if x != y || x.iter().all(|&v| v == 0) {
                bad.push(format!("{name} P {p}"));
            }
            match cases.iter_mut().find(|c| c.name == name) {
                Some(c) => c.res.push((p, tc, tp)),
                None => cases.push(Case { name, res: vec![(p, tc, tp)] }),
            }
        };

        // ---- kSdpa dense (N = t) and sparse (2051 tokens)
        for sparse in [false, true] {
            let ts = |l: usize| {
                vec![
                    ("NH", i(NH as i64)),
                    ("NKV", i(NKV as i64)),
                    ("D", i(D as i64)),
                    ("CAP", i(cap as i64)),
                    ("SPARSE", b(sparse)),
                    ("KQ", i(KQ as i64)),
                    ("LP", i(l as i64)),
                ]
            };
            let pp = specs::build(&gpu, &[spec("kSdpa").instance(&ts(0), &[]), spec("kSdpa").instance(&ts(lp), &[])])
                .unwrap();
            let n = if sparse { 2051 } else { t };
            let toks: Vec<i32> = (0..n).map(|k| if sparse { (r.u() % t as u64) as i32 } else { k as i32 }).collect();
            let (q, qg, tok) = (buf16(&r.f16s(NH * D, 1.0)), buf16(&r.f16s(NH * 2 * D, 1.0)), bufi(&toks));
            // (sparse: kIdxTopk hands kSdpa physical rows)
            let ptoks: Vec<i32> = if sparse {
                toks.iter().map(|&x| (pm[x as usize >> lp] << lp) | (x & (p as i32 - 1))).collect()
            } else {
                toks.clone()
            };
            let ptok = bufi(&ptoks);
            let prm = bufi(&[n as i32, n as i32, 0, 0, 0, 0, 0, 0]);
            let (o0, o1) = (gpu.buffer(NH * D * 2).unwrap(), gpu.buffer(NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $tk:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a($tk), a(&prm), a(&sc), a($pt), a($o)],
                            [NH * 1024, 1, 1],
                            [1024, 1, 1],
                        )
                    }
                };
            }
            let (tc, tp) = pair(
                &gpu,
                reps,
                run!(&pp[0], &kcb, &vcb, &tok, &dummy_pt, &o0),
                run!(&pp[1], &kcp, &vcp, &ptok, &ptb, &o1),
            );
            if !sparse {
                let (ta, tb) = pair(
                    &gpu,
                    reps,
                    run!(&pp[0], &kcb, &vcb, &tok, &dummy_pt, &o0),
                    run!(&pp[1], &kcb, &vcb, &tok, &idb, &o1),
                );
                check("kSdpa dense 32K, identity table", o0.to_vec(), o1.to_vec(), ta, tb);
            }
            check(
                if sparse { "kSdpa sparse 2051 of 32K" } else { "kSdpa dense 32K" },
                o0.to_vec(),
                o1.to_vec(),
                tc,
                tp,
            );
        }

        // ---- kIdxScore over all groups
        {
            let tsc = |l: usize| vec![("ID", i(128)), ("IH", i(4)), ("LP", i(l as i64))];
            let pp = specs::build(
                &gpu,
                &[spec("kIdxScore").instance(&tsc(0), &[]), spec("kIdxScore").instance(&tsc(lp), &[])],
            )
            .unwrap();
            let ng = t / 4;
            let iq = buf16(&r.f16s(4 * 128, 1.0));
            let prm = bufi(&[t as i32 - 1, t as i32, -1, ng as i32, t as i32, 0, 0, 0]);
            let (o0, o1) = (gpu.buffer(ng * 4).unwrap(), gpu.buffer(ng * 4).unwrap());
            macro_rules! run {
                ($pl:expr, $kgx:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&iq), a($kgx), a(&prm), a(&isq), a($pt), a($o)],
                            [ng.div_ceil(8) * 256, 1, 1],
                            [256, 1, 1],
                        )
                    }
                };
            }
            let (tc, tp) = pair(&gpu, reps, run!(&pp[0], &kgb, &dummy_pt, &o0), run!(&pp[1], &kgp, &ptb, &o1));
            let (x, y): (Vec<u32>, Vec<u32>) = (o0.to_vec(), o1.to_vec());
            let halves = |w: Vec<u32>| w.iter().flat_map(|&v| [v as u16, (v >> 16) as u16]).collect::<Vec<u16>>();
            check("kIdxScore 8K groups", halves(x), halves(y), tc, tp);
        }

        // ---- kPfAttn causal (the dense prefill attention: chunks up to 2048 tokens of context), a 2048-row chunk
        // at offset 0 and a 1024-row one at 1024 (INT8 and fp16 caches)
        for (kq, s, off) in [(KQ, 2048usize, 0usize), (KQ, 1024, 1024), (0, 2048, 0)] {
            let tp_ = |l: usize| [NH as i64, NKV as i64, D as i64, cap as i64, 64, 32, 4, 2, 1, 0, kq as i64, l as i64];
            let pp = pk::build(&gpu, &[PF_ATTN.instance(&tp_(0)), PF_ATTN.instance(&tp_(lp))]).unwrap();
            let q = buf16(&r.f16s(s * NH * D, 1.0));
            let qg = buf16(&r.f16s(s * NH * 2 * D, 1.0));
            let mask = gpu.buffer(16).unwrap();
            let prm = bufi(&[s as i32, (off + s) as i32, off as i32, cap as i32]);
            let (o0, o1) = (gpu.buffer(s * NH * D * 2).unwrap(), gpu.buffer(s * NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a(&mask), a(&prm), a(&sc), a($pt), a($o)],
                            [s.div_ceil(64) * 8 * 32, NH, 1],
                            [256, 1, 1],
                        )
                    }
                };
            }
            let (kk, vv, kp, vp) = if kq == 0 { (&kc16b, &vc16b, &kc16p, &vc16p) } else { (&kcb, &vcb, &kcp, &vcp) };
            let (tc, tpg) = pair(&gpu, 5, run!(&pp[0], kk, vv, &dummy_pt, &o0), run!(&pp[1], kp, vp, &ptb, &o1));
            let name = match (kq, off) {
                (0, _) => "kPfAttn 2048 rows at 0 (fp16)",
                (_, 0) => "kPfAttn 2048 rows at 0 (INT8)",
                _ => "kPfAttn 1024 rows at 1024 (INT8)",
            };
            check(name, o0.to_vec(), o1.to_vec(), tc, tpg);
        }

        // ---- kLcPfGatherAttn: 256 rows at the end, each with its own 512 groups
        {
            let (s, kgn) = (256usize, 512usize);
            let off = t - s;
            let ng = t / 4;
            let tg = |l: usize| [kgn as i64, GATHER_NSG as i64, KQ as i64, 1, 1, l as i64];
            let pp =
                pk::build(&gpu, &[PF_LC_GATHER_ATTN.instance(&tg(0)), PF_LC_GATHER_ATTN.instance(&tg(lp))]).unwrap();
            let mut rsel = Vec::with_capacity(s * kgn);
            for row in 0..s {
                let nv = ((off + row + 1) / 4).min(ng);
                let mut g: Vec<i32> = Vec::with_capacity(kgn);
                let mut seen = std::collections::HashSet::new();
                while g.len() < kgn {
                    let x = (r.u() % nv as u64) as i32;
                    if seen.insert(x) {
                        g.push(x);
                    }
                }
                g.sort_unstable();
                rsel.extend(g);
            }
            let rs = bufi(&rsel);
            let mut lpv = [0i32; 16];
            lpv[0] = t as i32;
            lpv[1] = ng as i32;
            lpv[2] = cap as i32;
            lpv[8] = s as i32;
            lpv[9] = off as i32;
            let lpb = bufi(&lpv);
            let q = buf16(&r.f16s(s * NH * D, 1.0));
            let qg = buf16(&r.f16s(s * NH * 2 * D, 1.0));
            let (o0, o1) = (gpu.buffer(s * NH * D * 2).unwrap(), gpu.buffer(s * NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a(&rs), a(&lpb), a($pt), a($o)],
                            [s * GATHER_NSG * 32, NKV, 1],
                            [GATHER_NSG * 32, 1, 1],
                        )
                    }
                };
            }
            let (tc, tpg) =
                pair(&gpu, 9, run!(&pp[0], &kcb, &vcb, &dummy_pt, &o0), run!(&pp[1], &kcp, &vcp, &ptb, &o1));
            check("kLcPfGatherAttn 256 rows x 2048 tokens", o0.to_vec(), o1.to_vec(), tc, tpg);
        }

        // ---- kMtpSdpa: 2 query rows over the whole MTP cache
        {
            let tm = |l: usize| {
                vec![
                    ("NH", i(NH as i64)),
                    ("NKV", i(NKV as i64)),
                    ("D", i(D as i64)),
                    ("CAP", i(cap as i64)),
                    ("KQ", i(KQ as i64)),
                    ("LP", i(l as i64)),
                ]
            };
            let insts = [ms::spec("kMtpSdpa").instance(&tm(0)), ms::spec("kMtpSdpa").instance(&tm(lp))];
            let k = ms::Kernels::build(&gpu, &insts).unwrap();
            let pl = |n: usize| -> &Pipeline { k.pipeline_by_host(&insts[n].host_name).unwrap() };
            let rr = 2usize;
            let q = buf16(&r.f16s(rr * NH * D, 1.0));
            let qg = buf16(&r.f16s(rr * NH * 2 * D, 1.0));
            let n0 = bufi(&[t as i32 - rr as i32]);
            let (o0, o1) = (gpu.buffer(rr * NH * D * 2).unwrap(), gpu.buffer(rr * NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a(&n0), a(&sc), a($pt), a($o)],
                            [NH * 1024, rr, 1],
                            [1024, 1, 1],
                        )
                    }
                };
            }
            let (tc, tpg) =
                pair(&gpu, reps, run!(pl(0), &kcb, &vcb, &dummy_pt, &o0), run!(pl(1), &kcp, &vcp, &ptb, &o1));
            let (ta, tb) =
                pair(&gpu, reps, run!(pl(0), &kcb, &vcb, &dummy_pt, &o0), run!(pl(1), &kcb, &vcb, &idb, &o1));
            check("kMtpSdpa 2 rows over 32K, identity table", o0.to_vec(), o1.to_vec(), ta, tb);
            check("kMtpSdpa 2 rows over 32K", o0.to_vec(), o1.to_vec(), tc, tpg);
        }
    }
    eprintln!("kernel | P = 16 | P = 64 | P = 256 (contiguous ms -> paged ms per dispatch, change)");
    for c in &cases {
        let mut line = c.name.to_string();
        for (_, tc, tp) in &c.res {
            line += &format!(" | {tc:.3} -> {tp:.3} ({:+.1} %)", (tp / tc - 1.0) * 100.0);
        }
        eprintln!("{line}");
    }
    assert!(bad.is_empty(), "paged != contiguous: {bad:?}");
}

fn bytemuck_u16(v: &[u16]) -> &[u8] {
    // SAFETY: u16 slice viewed as bytes
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }
}
