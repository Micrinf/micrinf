//! Paged sparse decode attention for the SSD-tiered KV (engine/longseq.rs): kPageMap (selection -> slot pool rows) + the
//! unchanged kSdpa over a page-contiguous slot pool (CAP = P, K at the pool, V at pool + 2 P rows)
//! with the pages in shuffled slots equals kSdpa over the contiguous cache, bit for bit (fp16 and INT8 caches). Random data; needs neither the model nor reference files.
//! Run:  MICRINF_GPU_TESTS=1 cargo test --release --test kvtier_paged -- --nocapture  (GPU: under the bench lock)
mod common;

use micrinf_engine_metal::gpu::Arg;
use micrinf_engine_metal::npy::f32_to_f16 as h;
use micrinf_engine_metal::specs::{self, b, i, spec};

const NH: usize = 16;
const NKV: usize = 2;
const D: usize = 256;
const P: usize = 64;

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
}

#[test]
fn paged_sparse_attention_matches_contiguous() {
    let Some(gpu) = common::gpu() else { return };
    let cap = 8192usize;
    let pages = cap / P;
    let slots = pages + 37; // pool with spare slots
    for kq in [0usize, 32] {
        let row = if kq == 0 { 2 * D } else { D + 2 * (D / kq) };
        let sd = |c: usize| {
            vec![
                ("NH", i(NH as i64)),
                ("NKV", i(NKV as i64)),
                ("D", i(D as i64)),
                ("CAP", i(c as i64)),
                ("SPARSE", b(true)),
                ("KQ", i(kq as i64)),
                // contiguous addressing (this pool's own page layout goes through kPageMap)
                ("LP", i(0)),
            ]
        };
        let insts = [
            spec("kSdpa").instance(&sd(cap), &[]),
            spec("kSdpa").instance(&sd(P), &[]),
            spec("kPageMap").instance(&[("P", i(P as i64)), ("SR", i(4 * P as i64))], &[]),
        ];
        let p = specs::build(&gpu, &insts).unwrap();
        let mut r = Rng(0xfeed_beef_1234_5678 + kq as u64);
        // cache bytes [NKV][cap][row]: fp16 values, or INT8 values + fp16 scales
        let mut cache = vec![0u8; NKV * cap * row];
        for rr in cache.chunks_mut(row) {
            if kq == 0 {
                for v in rr.chunks_mut(2) {
                    v.copy_from_slice(&h(r.sym()).to_le_bytes());
                }
            } else {
                for v in rr[..D].iter_mut() {
                    *v = ((r.u() % 255) as i32 - 127) as i8 as u8;
                }
                for v in rr[D..].chunks_mut(2) {
                    v.copy_from_slice(&h(0.002 + 0.01 * r.sym().abs()).to_le_bytes());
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
        let q: Vec<u16> = (0..NH * D).map(|_| h(r.sym())).collect();
        let qg: Vec<u16> = (0..NH * 2 * D).map(|_| h(r.sym())).collect();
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
        gpu.run(|e| {
            let a = [
                Arg::from(&qb),
                Arg::from(&kc),
                Arg::from(&vc),
                Arg::from(&qgb),
                Arg::from(&tb),
                Arg::from(&pb),
                Arg::from(&scb),
                Arg::from(&ptab),
                Arg::from(&o1),
            ];
            e.dispatch(&p[0], &a, [NH * 1024, 1, 1], [1024, 1, 1])
        })
        .unwrap();
        let tm = gpu
            .run(|e| {
                let a = [Arg::from(&tb), Arg::from(&ptab), Arg::from(&pb), Arg::from(&phys)];
                e.dispatch(&p[2], &a, [n.div_ceil(256) * 256, 1, 1], [256, 1, 1])?;
                let a = [
                    Arg::from(&qb),
                    Arg::from(&poolb),
                    Arg { buf: &poolb, offset: 2 * P * row },
                    Arg::from(&qgb),
                    Arg::from(&phys),
                    Arg::from(&pb),
                    Arg::from(&scb),
                    Arg::from(&ptab),
                    Arg::from(&o2),
                ];
                e.dispatch(&p[1], &a, [NH * 1024, 1, 1], [1024, 1, 1])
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
