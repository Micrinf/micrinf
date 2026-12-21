//! INT8 KV cache (crate::kv, `KQ` template parameter): every kernel that writes or reads the K / V caches, on random
//! data, needs neither the model nor reference files.
//!
//! * writers (attention_prep, attention_prep_prefill, draft_mtp_attention_prep, draft_mtp_kv_prep_prefill): the INT8
//!   rows equal the CPU quantization of the rows the fp16 kernel writes (exact), every other output is unchanged;
//! * readers (attention_keys_nax dense / sparse, attention_split_dim_prefill_nax, attention_per_query_gather_prefill, draft_mtp_attention): the INT8 kernel on a quantized cache equals
//!   the fp16 kernel on the dequantized cache bit for bit; attention_keys_nax also against a float CPU attention
//!   (tolerance).
//!
use crate::a;
use crate::common;
use crate::common::XorShift;
use micrinf_engine_metal::device::gpu::{Buffer, Gpu, Pipeline};
use micrinf_engine_metal::qwen4::specs::mtp::{self as ms, b, i};
use micrinf_engine_metal::qwen4::specs::prefill::longctx::GATHER_NSG;
use micrinf_engine_metal::qwen4::specs::prefill::{
    self as pk, ATTENTION_PER_QUERY_GATHER_PREFILL, ATTENTION_PREP_PREFILL, ATTENTION_SPLIT_DIM_PREFILL_NAX,
};
use micrinf_engine_metal::qwen4::specs::{self, spec};
use micrinf_engine_metal::weights::npy::{f16_to_f32 as f, f32_to_f16 as h};

const NH: usize = 16;
const NKV: usize = 2;
const HD: usize = 256;
const RD: usize = 64;
const ID: usize = 128;
const IH: usize = 4;
const GROUPS: [usize; 2] = [32, 64];

fn row_bytes(kq: usize) -> usize {
    if kq == 0 {
        2 * HD
    } else {
        HD + 2 * (HD / kq)
    }
}

/// CPU reference of the INT8 row of one fp16 row: s = fp16(absmax / 127), q = clamp(rint(x / s), -127, 127).
fn quant_row(x: &[u16], kq: usize) -> Vec<u8> {
    let mut out = vec![0u8; row_bytes(kq)];
    for g in 0..HD / kq {
        let v: Vec<f32> = x[g * kq..(g + 1) * kq].iter().map(|&e| f(e)).collect();
        let a = v.iter().fold(0f32, |m, x| m.max(x.abs()));
        let s = h(a / 127.0);
        let sf = f(s);
        for (k, x) in v.iter().enumerate() {
            let q = if sf > 0.0 { (x / sf).round_ties_even().clamp(-127.0, 127.0) as i8 } else { 0 };
            out[g * kq + k] = q as u8;
        }
        out[HD + 2 * g..HD + 2 * g + 2].copy_from_slice(&s.to_le_bytes());
    }
    out
}

/// fp16 values of an INT8 row: fp16(q * s)
fn deq_row(r: &[u8], kq: usize) -> Vec<u16> {
    (0..HD)
        .map(|d| {
            let s = f(u16::from_le_bytes([r[HD + 2 * (d / kq)], r[HD + 2 * (d / kq) + 1]]));
            h(r[d] as i8 as f32 * s)
        })
        .collect()
}

/// Random INT8 cache [NKV][cap][row] and its dequantized fp16 copy [NKV][cap][HD].
fn random_cache(rng: &mut XorShift, cap: usize, kq: usize) -> (Vec<u8>, Vec<u16>) {
    let rb = row_bytes(kq);
    let mut c8 = vec![0u8; NKV * cap * rb];
    let mut c16 = Vec::with_capacity(NKV * cap * HD);
    for r in c8.chunks_mut(rb) {
        for d in 0..HD {
            r[d] = ((rng.u() % 255) as i32 - 127) as i8 as u8;
        }
        for g in 0..HD / kq {
            let s = h(0.0005 + 0.008 * rng.unit());
            r[HD + 2 * g..HD + 2 * g + 2].copy_from_slice(&s.to_le_bytes());
        }
        c16.extend(deq_row(r, kq));
    }
    (c8, c16)
}

fn buf<T: micrinf_engine_metal::device::gpu::Pod>(gpu: &Gpu, v: &[T]) -> Buffer {
    gpu.buffer_from(v).unwrap()
}
/// Compares the INT8 cache rows `c8` at `positions` with the quantized fp16 rows `c16`; mismatching rows.
fn check_rows(label: &str, c16: &[u16], c8: &[u8], cap: usize, positions: &[usize], kq: usize) -> usize {
    let rb = row_bytes(kq);
    let (mut bad, mut err, mut amax) = (0, 0f32, 0f32);
    for j in 0..NKV {
        for &p in positions {
            let x = &c16[(j * cap + p) * HD..(j * cap + p + 1) * HD];
            let got = &c8[(j * cap + p) * rb..(j * cap + p + 1) * rb];
            if quant_row(x, kq) != got {
                bad += 1;
            }
            for (d, y) in deq_row(got, kq).iter().enumerate() {
                err = err.max((f(*y) - f(x[d])).abs());
                amax = amax.max(f(x[d]).abs());
            }
        }
    }
    println!("  {label:28} KQ {kq:2}: {} rows, {bad} differ from the CPU quantization; max |deq - x| {err:.2e} (|x| max {amax:.2})", NKV * positions.len());
    bad
}

fn same(label: &str, x: &[u16], y: &[u16]) -> usize {
    assert_eq!(x.len(), y.len());
    let n = x.iter().zip(y).filter(|(p, q)| p != q).count();
    println!("  {label:28} {n} / {} differ", x.len());
    n
}

// ------------------------------------------------------------------------------------------------ writers

#[test]
fn writers_quantize_exactly() {
    let Some(gpu) = common::gpu() else { return };
    // (contiguous addressing: LP = 0, the page table is not read)
    let ptab = buf(&gpu, &[0i32; 4]);
    let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
    let rb_ = buf(&gpu, &[(1e7f32).log2()]);
    let (qn, kn) = (buf(&gpu, &rng.f16s(HD, 0.3)), buf(&gpu, &rng.f16s(HD, 0.3)));
    let cap = 64;
    let mut bad = 0;
    for kq in GROUPS {
        // ---- decode attention_prep (the verify pass runs the same kernel per row)
        let ta = |kq: usize| {
            vec![
                ("NH", i(NH)),
                ("NKV", i(NKV)),
                ("HD", i(HD)),
                ("RD", i(RD)),
                ("CAP", i(cap)),
                ("ID", i(ID)),
                ("IH", i(IH)),
                ("KQ", i(kq)),
                ("LP", i(0)),
                ("WR", b(false)),
            ]
        };
        let insts = [spec("attention_prep").instance(&ta(0), &[]), spec("attention_prep").instance(&ta(kq), &[])];
        let p = specs::build(&gpu, &insts).unwrap();
        let caches = |kq: usize| {
            (gpu.buffer(NKV * cap * row_bytes(kq)).unwrap(), gpu.buffer(NKV * cap * row_bytes(kq)).unwrap())
        };
        let ((k0, v0), (k1, v1)) = (caches(0), caches(kq));
        let (ik0, ik1) = (gpu.buffer(cap * ID * 2).unwrap(), gpu.buffer(cap * ID * 2).unwrap());
        let positions = [0usize, 7, 33, 63];
        for &pos in &positions {
            let qg = buf(&gpu, &rng.f16s(NH * 2 * HD, 2.0));
            let mut kvv = rng.f16s(2 * NKV * HD, 3.0);
            if pos == 7 {
                kvv[NKV * HD..NKV * HD + 64].fill(0); // an all-zero V group (scale 0)
                kvv[NKV * HD + 100] = h(60.0); // an outlier
            }
            if pos == 33 {
                // V head 1, group 0: scale exactly 1, ties rounded to even (2.5 -> 2, -3.5 -> -4, 0.5 -> 0)
                let o = NKV * HD + HD;
                kvv[o..o + 64].fill(0);
                for (k, x) in [127.0f32, 2.5, -3.5, 0.5].iter().enumerate() {
                    kvv[o + k] = h(*x);
                }
            }
            let kv = buf(&gpu, &kvv);
            let qk = buf(&gpu, &rng.f16s((IH + 1) * ID, 1.0));
            let prm = buf(&gpu, &[pos as i32, pos as i32 + 1, 0, 0, 0, 0, 0, 0]);
            let (q0, q1) = (gpu.buffer(NH * HD * 2).unwrap(), gpu.buffer(NH * HD * 2).unwrap());
            gpu.run(|e| {
                let g = [(NH + NKV) * 64, 1, 1];
                e.dispatch(
                    &p[0],
                    &[
                        a(&qg),
                        a(&kv),
                        a(&qk),
                        a(&qn),
                        a(&kn),
                        a(&prm),
                        a(&rb_),
                        a(&ptab),
                        a(&q0),
                        a(&k0),
                        a(&v0),
                        a(&ik0),
                    ],
                    g,
                    [64, 1, 1],
                )?;
                e.dispatch(
                    &p[1],
                    &[
                        a(&qg),
                        a(&kv),
                        a(&qk),
                        a(&qn),
                        a(&kn),
                        a(&prm),
                        a(&rb_),
                        a(&ptab),
                        a(&q1),
                        a(&k1),
                        a(&v1),
                        a(&ik1),
                    ],
                    g,
                    [64, 1, 1],
                )
            })
            .unwrap();
            bad += same(&format!("attention_prep q (pos {pos})"), &q0.to_vec::<u16>(), &q1.to_vec::<u16>());
        }
        bad += same("attention_prep indexer keys", &ik0.to_vec::<u16>(), &ik1.to_vec::<u16>());
        bad += check_rows("attention_prep K", &k0.to_vec::<u16>(), &k1.to_vec::<u8>(), cap, &positions, kq);
        bad += check_rows("attention_prep V", &v0.to_vec::<u16>(), &v1.to_vec::<u8>(), cap, &positions, kq);
        let v1b = v1.to_vec::<u8>();
        let r = &v1b[(cap + 33) * row_bytes(kq)..];
        assert_eq!([r[0] as i8, r[1] as i8, r[2] as i8, r[3] as i8], [127, 2, -4, 0], "round half to even");
        assert_eq!(u16::from_le_bytes([r[HD], r[HD + 1]]), h(1.0), "scale absmax / 127");

        // ---- prefill attention_prep_prefill (S rows at off..)
        let (s, off) = (5usize, 3usize);
        let tp =
            |kq: usize| [NH as i64, NKV as i64, HD as i64, RD as i64, cap as i64, ID as i64, IH as i64, kq as i64, 0];
        let p = pk::build(&gpu, &[ATTENTION_PREP_PREFILL.instance(&tp(0)), ATTENTION_PREP_PREFILL.instance(&tp(kq))])
            .unwrap();
        let ((k0, v0), (k1, v1)) = (caches(0), caches(kq));
        let (ik0, ik1) = (gpu.buffer(cap * ID * 2).unwrap(), gpu.buffer(cap * ID * 2).unwrap());
        let qg = buf(&gpu, &rng.f16s(s * NH * 2 * HD, 2.0));
        let kv = buf(&gpu, &rng.f16s(s * 2 * NKV * HD, 3.0));
        let qk = buf(&gpu, &rng.f16s(s * (IH + 1) * ID, 1.0));
        let prm = buf(&gpu, &[s as i32, off as i32]);
        // rope positions: the index on all three axes
        let rp = buf(&gpu, &(off..off + s).flat_map(|p| [p as i32; 3]).collect::<Vec<i32>>());
        let (q0, q1) = (gpu.buffer(s * NH * HD * 2).unwrap(), gpu.buffer(s * NH * HD * 2).unwrap());
        gpu.run(|e| {
            let g = [HD / 4 * (NH + NKV), s, 1];
            e.dispatch(
                &p[0],
                &[
                    a(&qg),
                    a(&kv),
                    a(&qk),
                    a(&qn),
                    a(&kn),
                    a(&prm),
                    a(&rb_),
                    a(&ptab),
                    a(&rp),
                    a(&q0),
                    a(&k0),
                    a(&v0),
                    a(&ik0),
                ],
                g,
                [HD / 4, 1, 1],
            )?;
            e.dispatch(
                &p[1],
                &[
                    a(&qg),
                    a(&kv),
                    a(&qk),
                    a(&qn),
                    a(&kn),
                    a(&prm),
                    a(&rb_),
                    a(&ptab),
                    a(&rp),
                    a(&q1),
                    a(&k1),
                    a(&v1),
                    a(&ik1),
                ],
                g,
                [HD / 4, 1, 1],
            )
        })
        .unwrap();
        let rows: Vec<usize> = (off..off + s).collect();
        bad += same("attention_prep_prefill q", &q0.to_vec::<u16>(), &q1.to_vec::<u16>());
        bad += same("attention_prep_prefill indexer keys", &ik0.to_vec::<u16>(), &ik1.to_vec::<u16>());
        bad += check_rows("attention_prep_prefill K", &k0.to_vec::<u16>(), &k1.to_vec::<u8>(), cap, &rows, kq);
        bad += check_rows("attention_prep_prefill V", &v0.to_vec::<u16>(), &v1.to_vec::<u8>(), cap, &rows, kq);

        // ---- MTP layer: draft_mtp_attention_prep (R rows), draft_mtp_kv_prep_prefill (prefill rows)
        let r = 3usize;
        let tm = |kq: usize| {
            vec![
                ("NH", i(NH)),
                ("NKV", i(NKV)),
                ("HD", i(HD)),
                ("RD", i(RD)),
                ("CAP", i(cap)),
                ("KQ", i(kq)),
                ("LP", i(0)),
            ]
        };
        let tk = |kq: usize| {
            vec![("NKV", i(NKV)), ("HD", i(HD)), ("RD", i(RD)), ("CAP", i(cap)), ("KQ", i(kq)), ("LP", i(0))]
        };
        let insts = [
            ms::spec("draft_mtp_attention_prep").instance(&tm(0)),
            ms::spec("draft_mtp_attention_prep").instance(&tm(kq)),
            ms::spec("draft_mtp_kv_prep_prefill").instance(&tk(0)),
            ms::spec("draft_mtp_kv_prep_prefill").instance(&tk(kq)),
        ];
        let k = ms::Kernels::build(&gpu, &insts).unwrap();
        let pp = |n: usize| -> &Pipeline { k.pipeline_by_host(&insts[n].host_name).unwrap() };
        let ((k0, v0), (k1, v1)) = (caches(0), caches(kq));
        let ((k2, v2), (k3, v3)) = (caches(0), caches(kq));
        let qg = buf(&gpu, &rng.f16s(r * NH * 2 * HD, 2.0));
        let kv = buf(&gpu, &rng.f16s(r * 2 * NKV * HD, 3.0));
        let p0 = buf(&gpu, &[10i32]);
        let (q0, q1) = (gpu.buffer(r * NH * HD * 2).unwrap(), gpu.buffer(r * NH * HD * 2).unwrap());
        gpu.run(|e| {
            let g = [(NH + NKV) * 64, r, 1];
            e.dispatch(
                pp(0),
                &[a(&qg), a(&kv), a(&qn), a(&kn), a(&p0), a(&rb_), a(&ptab), a(&q0), a(&k0), a(&v0)],
                g,
                [64, 1, 1],
            )?;
            e.dispatch(
                pp(1),
                &[a(&qg), a(&kv), a(&qn), a(&kn), a(&p0), a(&rb_), a(&ptab), a(&q1), a(&k1), a(&v1)],
                g,
                [64, 1, 1],
            )?;
            let g = [NKV * 64, r, 1];
            e.dispatch(pp(2), &[a(&kv), a(&kn), a(&p0), a(&rb_), a(&ptab), a(&k2), a(&v2)], g, [64, 1, 1])?;
            e.dispatch(pp(3), &[a(&kv), a(&kn), a(&p0), a(&rb_), a(&ptab), a(&k3), a(&v3)], g, [64, 1, 1])
        })
        .unwrap();
        let rows: Vec<usize> = (10..10 + r).collect();
        bad += same("draft_mtp_attention_prep q", &q0.to_vec::<u16>(), &q1.to_vec::<u16>());
        bad += check_rows("draft_mtp_attention_prep K", &k0.to_vec::<u16>(), &k1.to_vec::<u8>(), cap, &rows, kq);
        bad += check_rows("draft_mtp_attention_prep V", &v0.to_vec::<u16>(), &v1.to_vec::<u8>(), cap, &rows, kq);
        bad += check_rows("draft_mtp_kv_prep_prefill K", &k2.to_vec::<u16>(), &k3.to_vec::<u8>(), cap, &rows, kq);
        bad += check_rows("draft_mtp_kv_prep_prefill V", &v2.to_vec::<u16>(), &v3.to_vec::<u8>(), cap, &rows, kq);
        bad +=
            same("draft_mtp_kv_prep_prefill K = draft_mtp_attention_prep K", &k2.to_vec::<u16>(), &k0.to_vec::<u16>());
    }
    assert_eq!(bad, 0, "INT8 writers");
}

// ------------------------------------------------------------------------------------------------ readers

/// Float CPU attention of one query head over keys `toks` of the dequantized cache, then the output gate.
fn cpu_attn(
    q: &[u16],
    c16k: &[u16],
    c16v: &[u16],
    cap: usize,
    kvh: usize,
    toks: &[usize],
    scale: f32,
    gate: &[u16],
) -> Vec<f32> {
    let row = |c: &[u16], t: usize| -> Vec<f32> {
        c[(kvh * cap + t) * HD..(kvh * cap + t + 1) * HD].iter().map(|&e| f(e)).collect()
    };
    let sc: Vec<f32> =
        toks.iter().map(|&t| row(c16k, t).iter().zip(q).map(|(k, &x)| k * f(x)).sum::<f32>() * scale).collect();
    let m = sc.iter().cloned().fold(f32::MIN, f32::max);
    let w: Vec<f32> = sc.iter().map(|s| (s - m).exp()).collect();
    let z: f32 = w.iter().sum();
    let mut o = vec![0f32; HD];
    for (wi, &t) in w.iter().zip(toks) {
        for (d, v) in row(c16v, t).iter().enumerate() {
            o[d] += wi / z * v;
        }
    }
    o.iter().zip(gate).map(|(x, &g)| x / (1.0 + (-f(g)).exp())).collect()
}

#[test]
fn readers_match_fp16_on_dequantized_cache() {
    let Some(gpu) = common::gpu() else { return };
    // (contiguous addressing: LP = 0, the page table is not read)
    let ptab = buf(&gpu, &[0i32; 4]);
    let mut rng = XorShift(0x2545_F491_4F6C_DD1D);
    let mut bad = 0;
    for kq in GROUPS {
        // ---- decode attention_keys_nax, dense and sparse (also the verify pass)
        let cap = 512;
        let (k8, k16) = random_cache(&mut rng, cap, kq);
        let (v8, v16) = random_cache(&mut rng, cap, kq);
        let (bk8, bk16, bv8, bv16) = (buf(&gpu, &k8), buf(&gpu, &k16), buf(&gpu, &v8), buf(&gpu, &v16));
        let p =
            [(false, 0), (false, kq), (true, 0), (true, kq)].map(|(s, q)| common::attn::Attn::new(&gpu, cap, s, q, 0));
        let scale = 1.0 / 16.0;
        let sc = buf(&gpu, &[scale]);
        for (sparse, n) in [(false, 300usize), (true, 137)] {
            let qv = rng.f16s(NH * HD, 1.5);
            let qgv = rng.f16s(NH * 2 * HD, 2.0);
            let (q, qg) = (buf(&gpu, &qv), buf(&gpu, &qgv));
            let toks: Vec<i32> =
                (0..n).map(|k| if sparse { (rng.u() % cap as u64) as i32 } else { k as i32 }).collect();
            let tok = buf(&gpu, &toks);
            let prm = buf(&gpu, &[n as i32, n as i32, 0, 0, 0, 0, 0, 0]);
            let (o0, o1) = (gpu.buffer(NH * HD * 2).unwrap(), gpu.buffer(NH * HD * 2).unwrap());
            let j = 2 * sparse as usize;
            gpu.run(|e| {
                let keys = |k, v| [a(&q), a(k), a(v), a(&tok), a(&prm), a(&sc), a(&ptab)];
                p[j].run(e, keys(&bk16, &bv16), a(&qg), a(&o0))?;
                p[j + 1].run(e, keys(&bk8, &bv8), a(&qg), a(&o1))
            })
            .unwrap();
            let got = o1.to_vec::<u16>();
            bad += same(
                &format!("attention_keys_nax {} N {n} KQ {kq}", if sparse { "sparse" } else { "dense" }),
                &o0.to_vec::<u16>(),
                &got,
            );
            // float reference
            let t: Vec<usize> = toks.iter().map(|&x| x as usize).collect();
            let mut err = 0f32;
            for hh in 0..NH {
                let r = cpu_attn(
                    &qv[hh * HD..(hh + 1) * HD],
                    &k16,
                    &v16,
                    cap,
                    hh / (NH / NKV),
                    &t,
                    scale,
                    &qgv[hh * 2 * HD + HD..(hh + 1) * 2 * HD],
                );
                for d in 0..HD {
                    err = err.max((f(got[hh * HD + d]) - r[d]).abs() / (1e-2 + r[d].abs()));
                }
            }
            println!("    vs float CPU attention: max rel err {err:.2e}");
            assert!(err < 2e-2, "attention_keys_nax vs CPU");
        }

        // ---- prefill attention_split_dim_prefill_nax (causal NAX, partial blocks at both ends)
        let (s, off) = (100usize, 37usize);
        let tp = |kq: usize| [NH as i64, NKV as i64, HD as i64, cap as i64, 64, 32, 4, 2, 1, 0, kq as i64, 0];
        let p = pk::build(
            &gpu,
            &[ATTENTION_SPLIT_DIM_PREFILL_NAX.instance(&tp(0)), ATTENTION_SPLIT_DIM_PREFILL_NAX.instance(&tp(kq))],
        )
        .unwrap();
        let q = buf(&gpu, &rng.f16s(s * NH * HD, 1.5));
        let qg = buf(&gpu, &rng.f16s(s * NH * 2 * HD, 2.0));
        let dummy = gpu.buffer(16).unwrap();
        let prm = buf(&gpu, &[s as i32, (off + s) as i32, off as i32, cap as i32]);
        let (o0, o1) = (gpu.buffer(s * NH * HD * 2).unwrap(), gpu.buffer(s * NH * HD * 2).unwrap());
        gpu.run(|e| {
            let g = [s.div_ceil(64) * 8 * 32, NH, 1];
            e.dispatch(
                &p[0],
                &[a(&q), a(&bk16), a(&bv16), a(&qg), a(&dummy), a(&prm), a(&sc), a(&ptab), a(&o0)],
                g,
                [256, 1, 1],
            )?;
            e.dispatch(
                &p[1],
                &[a(&q), a(&bk8), a(&bv8), a(&qg), a(&dummy), a(&prm), a(&sc), a(&ptab), a(&o1)],
                g,
                [256, 1, 1],
            )
        })
        .unwrap();
        bad += same(
            &format!("attention_split_dim_prefill_nax S {s} off {off} KQ {kq}"),
            &o0.to_vec::<u16>(),
            &o1.to_vec::<u16>(),
        );

        // ---- long-context gather attention (KG = 16 groups per row here)
        let (s, off, kg) = (8usize, 200usize, 16usize);
        // KVS = QR = 1 (the prefill's configuration; KVS = QR = 0, K and V staged side by side and the query read from
        // threadgroup memory every tile, must give the same bits)
        let tg = |kq: usize, kvs_qr: i64| [kg as i64, GATHER_NSG as i64, kq as i64, kvs_qr, kvs_qr, 0];
        let insts = [tg(0, 1), tg(kq, 1), tg(kq, 0)].map(|t| ATTENTION_PER_QUERY_GATHER_PREFILL.instance(&t));
        let p = pk::build(&gpu, &insts).unwrap();
        let q = buf(&gpu, &rng.f16s(s * NH * HD, 1.5));
        let qg = buf(&gpu, &rng.f16s(s * NH * 2 * HD, 2.0));
        let ngmin = (off + 1) / 4;
        let mut rsel = Vec::new();
        for _ in 0..s {
            let mut g: Vec<i32> = Vec::new();
            while g.len() < kg {
                let x = (rng.u() % ngmin as u64) as i32;
                if !g.contains(&x) {
                    g.push(x);
                }
            }
            g.sort();
            rsel.extend(g);
        }
        let rsel = buf(&gpu, &rsel);
        let mut lpv = [0i32; 16];
        lpv[1] = ((off + s) / 4) as i32;
        lpv[2] = cap as i32;
        lpv[9] = off as i32;
        let lp = buf(&gpu, &lpv);
        let (o0, o1) = (gpu.buffer(s * NH * HD * 2).unwrap(), gpu.buffer(s * NH * HD * 2).unwrap());
        let o2 = gpu.buffer(s * NH * HD * 2).unwrap();
        gpu.run(|e| {
            let g = [s * GATHER_NSG * 32, NKV, 1];
            e.dispatch(
                &p[2],
                &[a(&q), a(&bk8), a(&bv8), a(&qg), a(&rsel), a(&lp), a(&ptab), a(&o2)],
                g,
                [GATHER_NSG * 32, 1, 1],
            )?;
            e.dispatch(
                &p[0],
                &[a(&q), a(&bk16), a(&bv16), a(&qg), a(&rsel), a(&lp), a(&ptab), a(&o0)],
                g,
                [GATHER_NSG * 32, 1, 1],
            )?;
            e.dispatch(
                &p[1],
                &[a(&q), a(&bk8), a(&bv8), a(&qg), a(&rsel), a(&lp), a(&ptab), a(&o1)],
                g,
                [GATHER_NSG * 32, 1, 1],
            )
        })
        .unwrap();
        bad += same(&format!("attention_per_query_gather_prefill KQ {kq}"), &o0.to_vec::<u16>(), &o1.to_vec::<u16>());
        let (v1, v2) = (o1.to_vec::<u16>(), o2.to_vec::<u16>());
        if v1 != v2 {
            eprintln!("attention_per_query_gather_prefill KQ {kq}: KVS = QR = 1 differs from KVS = QR = 0");
            bad += 1;
        }

        // ---- MTP layer draft_mtp_attention (R causal rows)
        let (r, n0) = (3usize, 50i32);
        let tm = |kq: usize| {
            vec![("NH", i(NH)), ("NKV", i(NKV)), ("D", i(HD)), ("CAP", i(cap)), ("KQ", i(kq)), ("LP", i(0))]
        };
        let insts =
            [ms::spec("draft_mtp_attention").instance(&tm(0)), ms::spec("draft_mtp_attention").instance(&tm(kq))];
        let k = ms::Kernels::build(&gpu, &insts).unwrap();
        let q = buf(&gpu, &rng.f16s(r * NH * HD, 1.5));
        let qg = buf(&gpu, &rng.f16s(r * NH * 2 * HD, 2.0));
        let n0b = buf(&gpu, &[n0]);
        let (o0, o1) = (gpu.buffer(r * NH * HD * 2).unwrap(), gpu.buffer(r * NH * HD * 2).unwrap());
        gpu.run(|e| {
            let g = [NH * 1024, r, 1];
            e.dispatch(
                k.pipeline_by_host(&insts[0].host_name)?,
                &[a(&q), a(&bk16), a(&bv16), a(&qg), a(&n0b), a(&sc), a(&ptab), a(&o0)],
                g,
                [1024, 1, 1],
            )?;
            e.dispatch(
                k.pipeline_by_host(&insts[1].host_name)?,
                &[a(&q), a(&bk8), a(&bv8), a(&qg), a(&n0b), a(&sc), a(&ptab), a(&o1)],
                g,
                [1024, 1, 1],
            )
        })
        .unwrap();
        bad += same(&format!("draft_mtp_attention R {r} KQ {kq}"), &o0.to_vec::<u16>(), &o1.to_vec::<u16>());
    }
    assert_eq!(bad, 0, "INT8 readers");
}
