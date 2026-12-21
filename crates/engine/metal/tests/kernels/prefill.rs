//! The prefill module compiles every kernel for the model's shapes in one library (src/prefill/mod.rs `Prefill::new`),
//! for both KV cache formats.
use crate::a;
use crate::common;
use micrinf_engine_metal::qwen4::context::KvCache;
use micrinf_engine_metal::qwen4::run::chunk::{ChunkBuffers, HyperArgs, Prefill, FW, QW};
use micrinf_engine_metal::qwen4::weights::store;
use micrinf_engine_metal::weights::npy::{f16_to_f32, f32_to_f16};

#[test]
fn prefill_library_builds() {
    let Some(gpu) = common::gpu() else { return };
    for kv in [KvCache::Int8, KvCache::F16] {
        let t = std::time::Instant::now();
        let p = Prefill::new(&gpu, 32768, 2048, kv, store::trellis_codecs()).unwrap();
        println!("prefill library (cap {}, kv {}): {:.2} s", p.cap, p.kv, t.elapsed().as_secs_f64());
    }
}

/// Pseudo-random words (xorshift).
fn words(mut seed: u32) -> impl FnMut() -> u32 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    }
}
/// `n` fp16 values of both signs with `span` exponents from `low` (biased) on.
fn halves(next: &mut impl FnMut() -> u32, n: usize, low: u32, span: u32) -> Vec<u16> {
    let half = |r: u32| ((r >> 31) << 15 | (low + r % span) << 10 | (r >> 8) & 1023) as u16;
    (0..n).map(|_| half(next())).collect()
}
/// The simple matmul2d tiles (dense_matmul_prefill_nax, dense_matmul_down_prefill_nax, dense_matmul_mix_prefill_nax)
/// give the staged kernels' results bit for bit: every dense shape and a hyper-connection on random values, for whole
/// and for cut tiles.
#[test]
fn simple_tiles_match_the_staged_ones() {
    let Some(gpu) = common::gpu() else { return };
    let mut p = Prefill::new(&gpu, 4096, 2048, KvCache::Int8, store::trellis_codecs()).unwrap();
    p.enable_c8(&gpu, &[]).unwrap();
    let mut next = words(1);
    let mut half = |n: usize| gpu.buffer_from(&halves(&mut next, n, 7, 9)).unwrap();
    let weights = half(8192 * 256 / 2);
    let scales = |n: usize| gpu.buffer_from(&(0..n).map(|i| 1e-3 * (1 + i % 7) as f32).collect::<Vec<f32>>()).unwrap();
    let signs =
        |k: usize| gpu.buffer_from(&(0..k).map(|i| if i % 3 == 0 { -1i8 } else { 1 }).collect::<Vec<i8>>()).unwrap();
    let (dsc, dsg, usc, usg) = (scales(256), signs(8192), scales(8192), signs(256));
    let weights = &weights;
    let qw = |sc, sg, k, n| QW { w: [a(weights), a(sc), a(sg)], k, n, c8: n, bits: 8, one_x: false };
    let (norm, inj) = (half(8192), half(8192 * 4));
    let c = ChunkBuffers::new(&gpu, 2048, 4096).unwrap();
    let hx = half(2048 * 8192);
    for s in [2048, 1000, 300, 256] {
        p.set_params(&c, s, 0, (0, 0));
        let mut both = |f: &dyn Fn(&Prefill) -> Vec<u16>| {
            p.large = false;
            let old = f(&p);
            p.large = true;
            assert!(old.iter().any(|&v| v != 0) && old.iter().all(|&v| v & 0x7c00 != 0x7c00), "a trivial reference");
            (old, f(&p))
        };
        for (k, n) in [(2048, 1024), (2048, 2048), (512, 2048)] {
            let (w, y) = (half(k * n), gpu.buffer(2048 * n * 2).unwrap());
            let (old, new) = both(&|p| {
                gpu.run_concurrent(|e| p.linear_f16(e, &c, s, a(&hx), FW { w: a(&w), k, n }, a(&y))).unwrap();
                y.to_vec::<u16>()[..s * n].to_vec()
            });
            assert!(old == new, "{k} x {n}, {s} rows");
        }
        gpu.copy(&[(a(&hx), a(&c.hx), hx.len())]).unwrap();
        for inject in [None, Some(FW { w: a(&inj), k: 8192, n: 4 })] {
            let h =
                HyperArgs { norm: a(&norm), down: qw(&dsc, &dsg, 8192, 256), up: qw(&usc, &usg, 256, 8192), inject };
            let (old, new) = both(&|p| {
                gpu.run_concurrent(|e| p.hyper(e, &c, s, &h, a(&c.m))).unwrap();
                let mut v = c.m.to_vec::<u16>()[..s * 2048].to_vec();
                if inject.is_some() {
                    v.extend(&c.inj.to_vec::<u16>()[..s * 4]);
                }
                v
            });
            assert!(old == new, "hyper-connection, {s} rows, inject {}", inject.is_some());
        }
    }
}

/// The delta rule in steps of 32 rows (deltanet_scan_prep_prefill_nax, deltanet_scan_prefill_nax) gives the outputs and
/// the state of deltanet_chunk_prefill_nax up to fp16 rounding: whole and cut steps, the state carried over several
/// chunks.
#[test]
fn delta_rule_matches_the_old_kernel() {
    let Some(gpu) = common::gpu() else { return };
    let mut p = Prefill::new(&gpu, 4096, 2048, KvCache::Int8, store::trellis_codecs()).unwrap();
    let c = ChunkBuffers::new(&gpu, 2048, 4096).unwrap();
    let mut next = words(5);
    let mut uniform = |n: usize, lo: f32, hi: f32| -> Vec<f32> {
        (0..n).map(|_| lo + (hi - lo) * (next() >> 8) as f32 / (1 << 24) as f32).collect()
    };
    // unit keys and queries on average, neighbours alike (the steps' inner terms matter), gates and betas in (0, 1)
    let mut unit = |n: usize| -> Vec<u16> {
        let mut v = uniform(n, -0.15, 0.15);
        for i in 2048..n {
            v[i] = 0.7 * v[i - 2048] + 0.7 * v[i];
        }
        v.into_iter().map(f32_to_f16).collect()
    };
    let (q, k) = (unit(2048 * 2048), unit(2048 * 2048));
    let v: Vec<u16> = uniform(2048 * 4096, -1.0, 1.0).into_iter().map(f32_to_f16).collect();
    let (g, beta, st) =
        (uniform(2048 * 32, 0.9, 1.0), uniform(2048 * 32, 0.05, 0.95), uniform(32 * 128 * 128, -0.3, 0.3));
    for (to, from) in [(&c.q, q), (&c.k, k), (&c.v, v)] {
        gpu.copy(&[(a(&gpu.buffer_from(&from).unwrap()), a(to), from.len() * 2)]).unwrap();
    }
    for (to, from) in [(&c.g, g), (&c.beta, beta)] {
        gpu.copy(&[(a(&gpu.buffer_from(&from).unwrap()), a(to), from.len() * 4)]).unwrap();
    }
    let apart = |x: &[f32], y: &[f32]| {
        let e: f64 = x.iter().zip(y).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
        (e / y.iter().map(|y| (*y as f64).powi(2)).sum::<f64>()).sqrt()
    };
    for s in [2048, 1000, 257] {
        p.set_params(&c, s, 0, (0, 0));
        let mut run = |large: bool| {
            p.large = large;
            let state = gpu.buffer_from(&st).unwrap();
            for _ in 0..3 {
                gpu.run_concurrent(|e| p.delta_rule(e, s, &state, &c)).unwrap();
            }
            let y: Vec<f32> = c.yd.to_vec::<u16>()[..s * 4096].iter().map(|&h| f16_to_f32(h)).collect();
            (y, state.to_vec::<f32>())
        };
        let (old, new) = (run(false), run(true));
        let (y, state) = (apart(&new.0, &old.0), apart(&new.1, &old.1));
        println!("{s} rows: outputs {:.3} %, state {:.3} % apart", y * 100., state * 100.);
        assert!(y < 5e-3 && state < 5e-3, "{s} rows: outputs {y}, state {state}");
    }
}

/// attention_tile_prefill_nax and attention_blocked_sparse_prefill_nax give the attention of the kernels they replace (attention_split_dim_prefill_nax, attention_per_query_gather_prefill) up to fp16 rounding: whole and cut
/// chunks, at the start and later in the cache, aligned to a group or not, INT8 and fp16.
#[test]
fn attention_tiles_match_the_old_kernels() {
    let Some(gpu) = common::gpu() else { return };
    let mut next = words(7);
    let mut small = |n: usize, low: u32| halves(&mut next, n, low, 4);
    const CAP: usize = 8192;
    for kv in [KvCache::Int8, KvCache::F16] {
        let mut p = Prefill::new(&gpu, CAP, 2048, kv, store::trellis_codecs()).unwrap();
        p.enable_c8(&gpu, &[]).unwrap();
        let c = ChunkBuffers::new(&gpu, 2048, CAP).unwrap();
        // the cache rows: fp16, or 256 INT8 values and 8 fp16 scales
        let rows = |v: Vec<u16>| match kv {
            KvCache::F16 => gpu.buffer_from(&v).unwrap(),
            _ => {
                let mut b: Vec<u8> = v.iter().map(|&x| (x >> 3) as u8 | 1).take(2 * CAP * 272).collect();
                for row in b.chunks_mut(272) {
                    for (g, s) in row[256..].chunks_mut(2).enumerate() {
                        s.copy_from_slice(&(0x1c00 + 64 * (g + g * 5 % 7) as u16).to_le_bytes());
                    }
                }
                gpu.buffer_from(&b).unwrap()
            }
        };
        let (kc, vc) = (rows(small(2 * CAP * 272, 12)), rows(small(2 * CAP * 272, 12)));
        let pt = gpu.buffer_from(&(0..CAP as i32).collect::<Vec<_>>()).unwrap();
        let kg = gpu.buffer_from(&small(CAP / 4 * 128, 13)).unwrap();
        gpu.copy(&[
            (a(&gpu.buffer_from(&small(2048 * 4096, 13)).unwrap()), a(&c.qa), 2048 * 4096 * 2),
            (a(&gpu.buffer_from(&small(2048 * 8192, 13)).unwrap()), a(&c.qg), 2048 * 8192 * 2),
        ])
        .unwrap();
        for (s, off) in
            [(2048, 0), (1000, 0), (300, 1700), (256, 64), (2048, 2048), (2048, 6144), (1001, 4097), (257, 7003)]
        {
            p.set_params(&c, s, off, (0, 0));
            let sparse = off + s > 2051;
            if sparse {
                // each token's own queries: every one takes other groups
                gpu.copy(&[(a(&gpu.buffer_from(&small(2048 * 512, 13)).unwrap()), a(&c.iq), 2048 * 512 * 2)]).unwrap();
            }
            let run = |p: &Prefill| {
                let l = [a(&kc), a(&vc), a(&pt)];
                gpu.run_concurrent(|e| {
                    if sparse {
                        p.sparse_attention(e, l, a(&kg), s, off + s, &c)
                    } else {
                        p.dense_attention(e, l, s, off + s, &c)
                    }
                })
                .unwrap();
                c.og.to_vec::<u16>()[..s * 4096].to_vec()
            };
            let new = run(&p);
            p.large = false;
            let old = run(&p);
            p.large = true;
            let (mut e, mut q) = (0., 0.);
            for (&x, &y) in new.iter().zip(&old) {
                let (x, y) = (f16_to_f32(x) as f64, f16_to_f32(y) as f64);
                e += (x - y) * (x - y);
                q += y * y;
            }
            let err = (e / q).sqrt();
            println!("{kv:?} rows {s} at {off}: {:.4} % apart", err * 100.);
            assert!(q > 0. && err < 2e-3, "{kv:?} {s} rows at {off}: {err}");
        }
    }
}
