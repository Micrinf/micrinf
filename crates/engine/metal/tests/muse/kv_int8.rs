//! The INT8 KV rows of the global layers on the GPU against a CPU reference. Random q / k / v / gate rows
//! (32 query heads, 2 KV heads, 128 wide, no rope: a global layer) go through `qk_prepare` (norm, INT8 quantization into the
//! cache) and the attention of 40 prompt rows (the matrix-unit kernel when the GPU has it, else the exact one), then of
//! one row (position 39) and of 4 rows (positions 36 to 39) (the few-row kernels). The reference quantizes the way the edition's
//! quality was measured (`scale = fp16(max(amax / 127, 2^-24))`, `q = rtne(x / scale)` clamped to +-127, bf16 values) and
//! computes the softmax in f64. The largest error relative to the largest output must stay below `TOLERANCE`. Needs an
//! Apple M5 or later GPU for the matrix-unit kernels; on another GPU the exact kernels are checked. No model.

const TOLERANCE: f64 = 2e-2;

#[test]
fn int8_kv_rows_match_the_cpu_reference() {
    use micrinf_engine_metal::device::gpu::{Arg, Gpu};
    use micrinf_engine_metal::muse::kernels::Pipes;
    use micrinf_engine_metal::muse::kv::KvMode;
    use micrinf_engine_metal::muse::linear::Params;
    let gpu = Gpu::new().unwrap();
    let pipes = Pipes::new(&gpu).unwrap();
    let params = Params::new(&gpu).unwrap();
    const T: usize = 40;
    const SLOTS: usize = 64;
    let (heads, kvh, hd) = (32usize, 2usize, 128usize);
    let bf16 = |x: f32| -> u16 {
        let b = x.to_bits();
        ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16
    };
    let unbf = |h: u16| f32::from_bits((h as u32) << 16);
    let rb = |x: f32| unbf(bf16(x));
    let mut seed = 777u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 40) as f32 / 8388608.0) - 1.0
    };
    let q: Vec<u16> = (0..T * heads * hd).map(|_| bf16(rnd() * 3.0)).collect();
    let k: Vec<u16> = (0..T * kvh * hd).map(|_| bf16(rnd() * 3.0 + 0.5)).collect();
    let v: Vec<u16> = (0..T * kvh * hd).map(|_| bf16(rnd())).collect();
    let gate: Vec<u16> = (0..T * heads * hd).map(|_| bf16(rnd() * 2.0)).collect();
    let (eps, qscale) = (1e-6f32, 1.0f32);
    let scale = (hd as f32).powf(-0.5);
    // the dims of a call: tokens, pos0, window, slots, heads, kv_heads, scale, eps, qscale, theta, flags
    let dims = |tokens: usize, pos0: usize| -> usize {
        let mut b = vec![];
        for x in [tokens as u32, pos0 as u32, 0, SLOTS as u32, heads as u32, kvh as u32] {
            b.extend(x.to_le_bytes());
        }
        for x in [scale, eps, qscale, 0.0] {
            b.extend(x.to_le_bytes());
        }
        b.extend(KvMode::Int8.flags().to_le_bytes());
        params.put(&b).unwrap()
    };
    let (qb, kb, vb, gb) = (
        gpu.buffer_from(&q).unwrap(),
        gpu.buffer_from(&k).unwrap(),
        gpu.buffer_from(&v).unwrap(),
        gpu.buffer_from(&gate).unwrap(),
    );
    let (kc, vc) = (gpu.buffer(kvh * SLOTS * hd).unwrap(), gpu.buffer(kvh * SLOTS * hd).unwrap());
    let (ks, vs, o1, o2) = (
        gpu.buffer(kvh * SLOTS * 2).unwrap(),
        gpu.buffer(kvh * SLOTS * 2).unwrap(),
        gpu.buffer(16).unwrap(),
        gpu.buffer(16).unwrap(),
    );
    let part = micrinf_engine_metal::muse::attention::partial_buffer(&gpu, heads).unwrap();
    let out = gpu.buffer(T * heads * hd * 2).unwrap();
    let out_few = gpu.buffer(4 * heads * hd * 2).unwrap();
    let out_one = gpu.buffer(heads * hd * 2).unwrap();
    let sc: [Arg; 4] = [(&ks).into(), (&o1).into(), (&vs).into(), (&o2).into()];
    // 1: qk_prepare of all rows, then the attention of the 40 rows
    let d_all = dims(T, 0);
    gpu.run(|enc| {
        enc.dispatch(
            &pipes.qk_prepare,
            &[
                (&qb).into(),
                (&kb).into(),
                (&vb).into(),
                (&kc).into(),
                (&vc).into(),
                params.at(d_all),
                sc[0],
                sc[1],
                sc[2],
                sc[3],
            ],
            [T * 128, heads + kvh, 1],
            [128, 1, 1],
        )?;
        enc.barrier();
        micrinf_engine_metal::muse::attention::attention(
            enc,
            &pipes,
            &params,
            ((&qb).into(), (&kc).into(), (&vc).into(), (&gb).into(), (&out).into(), &part),
            sc,
            KvMode::Int8,
            d_all,
            T,
            heads,
            kvh,
        )
    })
    .map_err(|e| e.0)
    .unwrap();
    // 2: the few-row kernels over the same cache: rows 36..40 (4 rows) and row 39 (1 row)
    fn row(buf: &micrinf_engine_metal::device::gpu::Buffer, r: usize, w: usize) -> Arg<'_> {
        Arg { buf, offset: r * w * 2 }
    }
    let (d4, d1) = (dims(4, 36), dims(1, 39));
    gpu.run(|enc| {
        micrinf_engine_metal::muse::attention::attention(
            enc,
            &pipes,
            &params,
            (row(&qb, 36, heads * hd), (&kc).into(), (&vc).into(), row(&gb, 36, heads * hd), (&out_few).into(), &part),
            sc,
            KvMode::Int8,
            d4,
            4,
            heads,
            kvh,
        )?;
        enc.barrier();
        micrinf_engine_metal::muse::attention::attention(
            enc,
            &pipes,
            &params,
            (row(&qb, 39, heads * hd), (&kc).into(), (&vc).into(), row(&gb, 39, heads * hd), (&out_one).into(), &part),
            sc,
            KvMode::Int8,
            d1,
            1,
            heads,
            kvh,
        )
    })
    .map_err(|e| e.0)
    .unwrap();
    // reference
    let norm = |x: &[u16]| -> Vec<f32> {
        let ss: f64 = x.iter().map(|&h| (unbf(h) as f64).powi(2)).sum::<f64>() / x.len() as f64;
        let inv = 1.0 / (ss + eps as f64).sqrt();
        x.iter().map(|&h| rb((unbf(h) as f64 * inv) as f32)).collect()
    };
    let quant = |x: &[f32]| -> Vec<f32> {
        let amax = x.iter().fold(0f32, |m, v| m.max(v.abs()));
        let s = f16_round((amax / 127.0).max(5.9604645e-8));
        x.iter().map(|&v| rb((v / s).round_ties_even().clamp(-127.0, 127.0) * s)).collect()
    };
    let mut kq = vec![vec![0f32; hd]; T * kvh];
    let mut vq = vec![vec![0f32; hd]; T * kvh];
    for t in 0..T {
        for h in 0..kvh {
            let i = (t * kvh + h) * hd;
            kq[t * kvh + h] = quant(&norm(&k[i..i + hd]));
            vq[t * kvh + h] = quant(&v[i..i + hd].iter().map(|&h| unbf(h)).collect::<Vec<_>>());
        }
    }
    let reference = |t: usize, h: usize| -> Vec<f64> {
        let qn: Vec<f32> =
            norm(&q[(t * heads + h) * hd..(t * heads + h + 1) * hd]).iter().map(|&x| rb(x * qscale)).collect();
        let kv = h / (heads / kvh);
        let s: Vec<f64> = (0..=t)
            .map(|j| qn.iter().zip(&kq[j * kvh + kv]).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale as f64)
            .collect();
        let m = s.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        (0..hd)
            .map(|d| {
                let a: f64 = (0..=t).map(|j| e[j] / z * vq[j * kvh + kv][d] as f64).sum();
                let g = unbf(gate[(t * heads + h) * hd + d]) as f64;
                a / (1.0 + (-g).exp())
            })
            .collect()
    };
    let cmp = |name: &str, got: Vec<u16>, rows: std::ops::Range<usize>| {
        let (mut worst, mut mx) = (0f64, 0f64);
        for (i, t) in rows.enumerate() {
            for h in 0..heads {
                let want = reference(t, h);
                for d in 0..hd {
                    let g = unbf(got[(i * heads + h) * hd + d]) as f64;
                    mx = mx.max(want[d].abs());
                    worst = worst.max((g - want[d]).abs());
                }
            }
        }
        println!("{name}: max err {:.2e} of the largest output", worst / mx);
        assert!(worst / mx < TOLERANCE, "{name}: error {:.2e} of the largest output", worst / mx);
    };
    cmp("40 rows (prefill kernel)", out.to_vec::<u16>(), 0..T);
    cmp("4 rows (few-row kernel)", out_few.to_vec::<u16>(), 36..40);
    cmp("1 row (few-row kernel)", out_one.to_vec::<u16>(), 39..40);
}

fn f16_round(x: f32) -> f32 {
    micrinf_engine_metal::muse::codes::f16_to_f64(micrinf_engine_metal::muse::codes::f16_bits(x as f64)) as f32
}
