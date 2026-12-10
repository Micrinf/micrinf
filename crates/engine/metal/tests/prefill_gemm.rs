//! Throughput of the INT8 prefill GEMM (kernels/prefill_gemm.metal, NAX) on the prefill shapes: an ignored
//! benchmark on random data (the fanless M5 throttles, so interleave short runs).
//! Run:  cargo test --release -p micrinf-engine-metal --test prefill_gemm -- --ignored --nocapture --test-threads 1
// Every unsafe block states its invariant (`// SAFETY:`); see the unsafe audit (v0.2.2). The CUDA crate is not
// covered yet.
#![deny(clippy::undocumented_unsafe_blocks, unsafe_op_in_unsafe_fn)]
mod common;

use micrinf_engine_metal::{
    gpu::{Arg, Buffer},
    prefill::kernels::{build, q8_gemm, GemmCfg},
};

fn fill_random(buf: &Buffer, seed: u64, mask: u16) {
    let mut s = seed | 1;
    // SAFETY: fresh buffer, not in use by the GPU
    for v in unsafe { buf.as_mut_slice::<u16>() } {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *v = (s as u16) & mask;
    }
}

/// Prefill shapes (K, N): qkvz, out_proj/o_proj, q_proj, shared gate_up, hyper down (K = 4 x 2048), hyper up, shared down.
pub const SHAPES: [(usize, usize); 7] =
    [(2048, 12288), (4096, 2048), (2048, 8192), (2048, 1024), (8192, 256), (256, 8192), (512, 2048)];

#[test]
#[ignore = "benchmark (runs the GPU for a while)"]
fn gemm_throughput() {
    let Some(gpu) = common::gpu() else { return };
    let m: usize = 2048;
    let reps = 10;
    for (k, n) in SHAPES {
        let x = gpu.buffer(m * k * 2).unwrap();
        fill_random(&x, 1, 0x3BFF); // fp16 values in [0, 1)
        let w = gpu.buffer(n * k).unwrap();
        fill_random(&w, 2, 0xFFFF);
        let s = gpu.buffer(n * k / 128 * 2).unwrap();
        fill_random(&s, 3, 0x1FFF);
        let b = gpu.buffer(n * k / 128 * 2).unwrap();
        fill_random(&b, 4, 0x1FFF);
        let prm = gpu.buffer_from(&[m as i32]).unwrap();
        let y = gpu.buffer(m * n * 2).unwrap();
        let cfgs: Vec<GemmCfg> = vec![GemmCfg::pick(k, n)];
        let insts: Vec<_> = cfgs.iter().map(|c| c.instance(k, n)).collect();
        let ps = build(&gpu, &insts).unwrap();
        for (p, cfg) in ps.iter().zip(&cfgs) {
            let run = || {
                gpu.run(|enc| {
                    for _ in 0..reps {
                        q8_gemm(
                            enc,
                            p,
                            *cfg,
                            m,
                            n,
                            Arg::from(&x),
                            [Arg::from(&w), Arg::from(&s), Arg::from(&b)],
                            Arg::from(&prm),
                            Arg::from(&y),
                        )?;
                    }
                    Ok(())
                })
                .unwrap()
                .seconds
                    / reps as f64
            };
            run();
            let mut best = f64::MAX;
            for _ in 0..5 {
                best = best.min(run());
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            println!(
                "M {m:5} K {k:5} N {n:6} {cfg:?}: {:8.3} ms {:6.2} TFLOP/s",
                best * 1e3,
                2.0 * (m * k * n) as f64 / best / 1e12
            );
        }
    }
}
