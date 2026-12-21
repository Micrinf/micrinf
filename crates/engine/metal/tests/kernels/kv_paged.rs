//! Paged KV addressing in the attention kernels.
//!
//! Paged KV addressing in the attention kernels (template `LP`, kernels/engine.metal `kv_row` / `kv_grp`): with
//! the pages of a cache scattered by a random page table, every reader gives the bits of the contiguous kernel
//! (`LP = 0`) on the contiguous cache: attention_keys_nax dense and sparse, attention_indexer_scores_nax, attention_split_dim_prefill_nax (causal NAX, INT8 and fp16 caches),
//! attention_per_query_gather_prefill, draft_mtp_attention, at pages of 16, 64 and 256 tokens. Random data; needs
//! neither the model nor reference files.
//!
//! Paged sparse decode attention for the SSD-tiered KV (engine/longseq.rs): attention_page_map (selection -> slot pool rows) + the
//! unchanged attention_keys_nax over a page-contiguous slot pool (CAP = P, K at the pool, V at pool + 2 P rows)
//! with the pages in shuffled slots equals attention_keys_nax over the contiguous cache, bit for bit (fp16 and INT8 caches). Random data; needs neither the model nor reference files.
use crate::a;
use crate::common;
use crate::common::XorShift;
use micrinf_engine_metal::device::gpu::{Arg, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::mtp as ms;
use micrinf_engine_metal::qwen4::specs::prefill::longctx::GATHER_NSG;
use micrinf_engine_metal::qwen4::specs::prefill::{
    self as pk, ATTENTION_PER_QUERY_GATHER_PREFILL, ATTENTION_SPLIT_DIM_PREFILL_NAX,
};
use micrinf_engine_metal::qwen4::specs::{self, i, spec};
use micrinf_engine_metal::weights::npy::f32_to_f16 as h;

const NH: usize = 16;

const NKV: usize = 2;

const D: usize = 256;

const KQ: usize = 32;

const ROW8: usize = D + 2 * (D / KQ);

/// INT8 cache rows (values in [-127, 127], fp16 scales ~0.01-0.03): `blocks` x `rows` rows of ROW8 bytes.
fn int8_rows(r: &mut XorShift, n: usize) -> Vec<u8> {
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

fn perm(r: &mut XorShift, n: usize) -> Vec<i32> {
    let mut p: Vec<i32> = (0..n as i32).collect();
    for k in (1..n).rev() {
        let j = (r.u() % (k as u64 + 1)) as usize;
        p.swap(k, j);
    }
    p
}

type Run<'a> = &'a dyn Fn(&micrinf_engine_metal::device::gpu::Encoder) -> micrinf_engine_metal::device::gpu::Result<()>;

/// Runs the contiguous kernel `f0`, then the paged one `f1` (each in a command buffer of its own).
fn both(gpu: &Gpu, f0: Run, f1: Run) {
    gpu.run(f0).unwrap();
    gpu.run(f1).unwrap();
}

#[test]
fn paged_kernels_match_contiguous() {
    let Some(gpu) = common::gpu() else { return };
    let cap = 32768usize;
    let t = cap; // context: every row valid
    let mut r = XorShift(0x5eed_1234_9876_abcd);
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
        let mut check = |name: &'static str, x: Vec<u16>, y: Vec<u16>| {
            if x != y || x.iter().all(|&v| v == 0) {
                bad.push(format!("{name} P {p}"));
            }
        };

        // ---- attention_keys_nax dense (N = t) and sparse (2051 tokens)
        for sparse in [false, true] {
            let pp = [0, lp].map(|l| common::attn::Attn::new(&gpu, cap, sparse, KQ, l));
            let n = if sparse { 2051 } else { t };
            let toks: Vec<i32> = (0..n).map(|k| if sparse { (r.u() % t as u64) as i32 } else { k as i32 }).collect();
            let (q, qg, tok) = (buf16(&r.f16s(NH * D, 1.0)), buf16(&r.f16s(NH * 2 * D, 1.0)), bufi(&toks));
            // (sparse: attention_indexer_select hands attention_keys_nax physical rows)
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
                    &|e: &micrinf_engine_metal::device::gpu::Encoder| {
                        $pl.run(e, [a(&q), a($k), a($v), a($tk), a(&prm), a(&sc), a($pt)], a(&qg), a($o))
                    }
                };
            }
            both(&gpu, run!(pp[0], &kcb, &vcb, &tok, &dummy_pt, &o0), run!(pp[1], &kcp, &vcp, &ptok, &ptb, &o1));
            if !sparse {
                both(&gpu, run!(pp[0], &kcb, &vcb, &tok, &dummy_pt, &o0), run!(pp[1], &kcb, &vcb, &tok, &idb, &o1));
                check("attention_keys_nax dense 32K, identity table", o0.to_vec(), o1.to_vec());
            }
            check(
                if sparse { "attention_keys_nax sparse 2051 of 32K" } else { "attention_keys_nax dense 32K" },
                o0.to_vec(),
                o1.to_vec(),
            );
        }

        // ---- attention_indexer_scores_nax over all groups
        {
            let ng = t / 4;
            let pp = [0, lp].map(|l| common::scores::Scores::new(&gpu, ng, 8, l, false));
            let iq = buf16(&r.f16s(8 * 4 * 128, 1.0));
            let prm = bufi(&[t as i32 - 1, t as i32, -1, ng as i32, t as i32, 0, 0, 0]);
            let (o0, o1) = (gpu.buffer(ng * 4).unwrap(), gpu.buffer(ng * 4).unwrap());
            both(
                &gpu,
                &|e| pp[0].run(e, 1, a(&iq), [a(&kgb), a(&kgb), a(&dummy_pt)], a(&prm), a(&isq), a(&o0)),
                &|e| pp[1].run(e, 1, a(&iq), [a(&kgp), a(&kgp), a(&ptb)], a(&prm), a(&isq), a(&o1)),
            );
            let (x, y): (Vec<u32>, Vec<u32>) = (o0.to_vec(), o1.to_vec());
            let halves = |w: Vec<u32>| w.iter().flat_map(|&v| [v as u16, (v >> 16) as u16]).collect::<Vec<u16>>();
            check("attention_indexer_scores_nax 8K groups", halves(x), halves(y));
        }

        // ---- attention_split_dim_prefill_nax causal (the dense prefill attention: chunks up to 2048 tokens of
        // context), a 2048-row chunk at offset 0 and a 1024-row one at 1024 (INT8 and fp16 caches)
        for (kq, s, off) in [(KQ, 2048usize, 0usize), (KQ, 1024, 1024), (0, 2048, 0)] {
            let tp_ = |l: usize| [NH as i64, NKV as i64, D as i64, cap as i64, 64, 32, 4, 2, 1, 0, kq as i64, l as i64];
            let pp = pk::build(
                &gpu,
                &[
                    ATTENTION_SPLIT_DIM_PREFILL_NAX.instance(&tp_(0)),
                    ATTENTION_SPLIT_DIM_PREFILL_NAX.instance(&tp_(lp)),
                ],
            )
            .unwrap();
            let q = buf16(&r.f16s(s * NH * D, 1.0));
            let qg = buf16(&r.f16s(s * NH * 2 * D, 1.0));
            let mask = gpu.buffer(16).unwrap();
            let prm = bufi(&[s as i32, (off + s) as i32, off as i32, cap as i32]);
            let (o0, o1) = (gpu.buffer(s * NH * D * 2).unwrap(), gpu.buffer(s * NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::device::gpu::Encoder| {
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
            both(&gpu, run!(&pp[0], kk, vv, &dummy_pt, &o0), run!(&pp[1], kp, vp, &ptb, &o1));
            let name = match (kq, off) {
                (0, _) => "attention_split_dim_prefill_nax 2048 rows at 0 (fp16)",
                (_, 0) => "attention_split_dim_prefill_nax 2048 rows at 0 (INT8)",
                _ => "attention_split_dim_prefill_nax 1024 rows at 1024 (INT8)",
            };
            check(name, o0.to_vec(), o1.to_vec());
        }

        // ---- attention_per_query_gather_prefill: 256 rows at the end, each with its own 512 groups
        {
            let (s, kgn) = (256usize, 512usize);
            let off = t - s;
            let ng = t / 4;
            let tg = |l: usize| [kgn as i64, GATHER_NSG as i64, KQ as i64, 1, 1, l as i64];
            let pp = pk::build(
                &gpu,
                &[
                    ATTENTION_PER_QUERY_GATHER_PREFILL.instance(&tg(0)),
                    ATTENTION_PER_QUERY_GATHER_PREFILL.instance(&tg(lp)),
                ],
            )
            .unwrap();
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
                    &|e: &micrinf_engine_metal::device::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a(&rs), a(&lpb), a($pt), a($o)],
                            [s * GATHER_NSG * 32, NKV, 1],
                            [GATHER_NSG * 32, 1, 1],
                        )
                    }
                };
            }
            both(&gpu, run!(&pp[0], &kcb, &vcb, &dummy_pt, &o0), run!(&pp[1], &kcp, &vcp, &ptb, &o1));
            check("attention_per_query_gather_prefill 256 rows x 2048 tokens", o0.to_vec(), o1.to_vec());
        }

        // ---- draft_mtp_attention: 2 query rows over the whole MTP cache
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
            let insts =
                [ms::spec("draft_mtp_attention").instance(&tm(0)), ms::spec("draft_mtp_attention").instance(&tm(lp))];
            let k = ms::Kernels::build(&gpu, &insts).unwrap();
            let pl = |n: usize| -> &Pipeline { k.pipeline_by_host(&insts[n].host_name).unwrap() };
            let rr = 2usize;
            let q = buf16(&r.f16s(rr * NH * D, 1.0));
            let qg = buf16(&r.f16s(rr * NH * 2 * D, 1.0));
            let n0 = bufi(&[t as i32 - rr as i32]);
            let (o0, o1) = (gpu.buffer(rr * NH * D * 2).unwrap(), gpu.buffer(rr * NH * D * 2).unwrap());
            macro_rules! run {
                ($pl:expr, $k:expr, $v:expr, $pt:expr, $o:expr) => {
                    &|e: &micrinf_engine_metal::device::gpu::Encoder| {
                        e.dispatch(
                            $pl,
                            &[a(&q), a($k), a($v), a(&qg), a(&n0), a(&sc), a($pt), a($o)],
                            [NH * 1024, rr, 1],
                            [1024, 1, 1],
                        )
                    }
                };
            }
            both(&gpu, run!(pl(0), &kcb, &vcb, &dummy_pt, &o0), run!(pl(1), &kcp, &vcp, &ptb, &o1));
            both(&gpu, run!(pl(0), &kcb, &vcb, &dummy_pt, &o0), run!(pl(1), &kcb, &vcb, &idb, &o1));
            check("draft_mtp_attention 2 rows over 32K, identity table", o0.to_vec(), o1.to_vec());
            check("draft_mtp_attention 2 rows over 32K", o0.to_vec(), o1.to_vec());
        }
    }
    assert!(bad.is_empty(), "paged != contiguous: {bad:?}");
}

fn bytemuck_u16(v: &[u16]) -> &[u8] {
    micrinf_engine_metal::device::gpu::bytes_of(v)
}

const P: usize = 64;

#[test]
fn paged_sparse_attention_matches_contiguous() {
    let Some(gpu) = common::gpu() else { return };
    let cap = 8192usize;
    let pages = cap / P;
    let slots = pages + 37; // pool with spare slots
    for kq in [0usize, 32] {
        let row = if kq == 0 { 2 * D } else { D + 2 * (D / kq) };
        let insts = [spec("attention_page_map").instance(&[("P", i(P as i64)), ("SR", i(4 * P as i64))], &[])];
        let p = specs::build(&gpu, &insts).unwrap();
        // (contiguous addressing, LP = 0: this pool's own page layout goes through attention_page_map)
        let (whole, paged) =
            (common::attn::Attn::new(&gpu, cap, true, kq, 0), common::attn::Attn::new(&gpu, P, true, kq, 0));
        let mut r = XorShift(0xfeed_beef_1234_5678 + kq as u64);
        // cache bytes [NKV][cap][row]: fp16 values, or INT8 values + fp16 scales
        let mut cache = vec![0u8; NKV * cap * row];
        for rr in cache.chunks_mut(row) {
            if kq == 0 {
                for v in rr.chunks_mut(2) {
                    v.copy_from_slice(&h(r.sym(1.0)).to_le_bytes());
                }
            } else {
                for v in rr[..D].iter_mut() {
                    *v = ((r.u() % 255) as i32 - 127) as i8 as u8;
                }
                for v in rr[D..].chunks_mut(2) {
                    v.copy_from_slice(&h(0.002 + 0.01 * r.sym(1.0).abs()).to_le_bytes());
                }
            }
        }
        let vcache: Vec<u8> = cache.iter().rev().copied().collect::<Vec<_>>();
        let vcache: Vec<u8> = if kq == 0 {
            vcache
        } else {
            // keep the INT8 layout valid: values from the reversed bytes, scales copied
            let mut v = cache.clone();
            for (k, rr) in v.chunks_mut(row).enumerate() {
                for j in 0..D {
                    rr[j] = vcache[k * row + j];
                }
            }
            v
        };
        // permutation page -> slot
        let mut perm: Vec<i32> = (0..slots as i32).collect();
        for k in (1..slots).rev() {
            perm.swap(k, (r.u() % (k as u64 + 1)) as usize);
        }
        let perm = &perm[..pages];
        // page-contiguous pool: slot s = [K h0 | K h1 | V h0 | V h1], P rows each
        let pool = {
            let mut out = vec![0u8; slots * 4 * P * row];
            for (piece, (src, hh)) in [(&cache, 0), (&cache, 1), (&vcache, 0), (&vcache, 1)].into_iter().enumerate() {
                for pg in 0..pages {
                    let s = perm[pg] as usize;
                    let a = (hh * cap + pg * P) * row;
                    let z = ((s * 4 + piece) * P) * row;
                    out[z..z + P * row].copy_from_slice(&src[a..a + P * row]);
                }
            }
            out
        };
        let n = 2048 + 3;
        let toks: Vec<i32> = (0..n).map(|_| (r.u() % cap as u64) as i32).collect();
        let q: Vec<u16> = (0..NH * D).map(|_| h(r.sym(1.0))).collect();
        let qg: Vec<u16> = (0..NH * 2 * D).map(|_| h(r.sym(1.0))).collect();
        let prm = [cap as i32 - 1, n as i32, -1, (cap / 4) as i32, cap as i32, 0, 0, 0];
        let sc = [1.0f32 / (D as f32).sqrt()];
        let (qb, qgb, tb, pb, scb) = (
            gpu.buffer_from(&q).unwrap(),
            gpu.buffer_from(&qg).unwrap(),
            gpu.buffer_from(&toks).unwrap(),
            gpu.buffer_from(&prm).unwrap(),
            gpu.buffer_from(&sc).unwrap(),
        );
        let (kc, vc) = (gpu.buffer_from(&cache).unwrap(), gpu.buffer_from(&vcache).unwrap());
        let poolb = gpu.buffer_from(&pool).unwrap();
        let ptab = gpu.buffer_from(perm).unwrap();
        let phys = gpu.buffer(n * 4).unwrap();
        let (o1, o2) = (gpu.buffer(NH * D * 2).unwrap(), gpu.buffer(NH * D * 2).unwrap());
        let [qa, ta, pa, sa, pt] = [&qb, &tb, &pb, &scb, &ptab].map(Arg::from);
        gpu.run(|e| {
            whole.run(e, [qa, Arg::from(&kc), Arg::from(&vc), ta, pa, sa, pt], Arg::from(&qgb), Arg::from(&o1))
        })
        .unwrap();
        let tm = gpu
            .run(|e| {
                let a = [Arg::from(&tb), Arg::from(&ptab), Arg::from(&pb), Arg::from(&phys)];
                e.dispatch(&p[0], &a, [n.div_ceil(256) * 256, 1, 1], [256, 1, 1])?;
                let (k, v) = (Arg::from(&poolb), Arg { buf: &poolb, offset: 2 * P * row });
                paged.run(e, [qa, k, v, Arg::from(&phys), pa, sa, pt], Arg::from(&qgb), Arg::from(&o2))
            })
            .unwrap();
        let (a, bb) = (o1.to_vec::<u16>(), o2.to_vec::<u16>());
        assert!(a.iter().any(|&x| x != 0));
        assert_eq!(a, bb, "KQ {kq}: paged output differs");
        let ph = phys.to_vec::<i32>();
        for (k, &t) in toks.iter().enumerate() {
            assert_eq!(ph[k], perm[t as usize / P] * 4 * P as i32 + t % P as i32);
        }
        eprintln!(
            "KQ {kq}: paged == contiguous ({} rows, pool {} slots); map + attention {:.1} us",
            n,
            slots,
            tm.seconds * 1e6
        );
    }
}
