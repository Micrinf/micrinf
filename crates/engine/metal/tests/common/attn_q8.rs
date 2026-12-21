//! The OCR tower's attention forms on given q, k and v (fp16, `[16][NP][80]`): vision_attention_pad80_nax and the INT8
//! scores (vision_qk_quantize, vision_attention_q8k_nax) and the INT8 scores and weights times values
//! (vision_values_scale, vision_values_quantize, vision_attention_pv8_nax), and the CPU references of these.
use micrinf_engine_metal::{
    device::gpu::{Arg, Buffer, Gpu, Pipeline},
    qwen4::specs::prefill::{
        build, VISION_ATTENTION_PAD80_NAX, VISION_ATTENTION_PV8_NAX, VISION_ATTENTION_Q8K_NAX, VISION_QK_QUANTIZE,
        VISION_VALUES_QUANTIZE, VISION_VALUES_SCALE,
    },
    weights::npy::f16_to_f32,
};

pub const LD: usize = 80;

pub struct Forms {
    pad80: Pipeline,
    quant: Pipeline,
    q8: Pipeline,
    vscale: Pipeline,
    vquant: Pipeline,
    pv8: Pipeline,
}

/// v as bytes with the scale of every head and channel, as vision_values_quantize writes them.
pub struct QuantizedV {
    pub v8: Vec<i8>,
    pub vs: Vec<f32>,
}

/// q and k as bytes with their scales (rows of `LD`), as vision_qk_quantize writes them.
pub struct Quantized {
    pub q8: Vec<i8>,
    pub k8: Vec<i8>,
    pub qs: Vec<f32>,
    pub ks: Vec<f32>,
}

fn a(b: &Buffer) -> Arg<'_> {
    Arg::from(b)
}

impl Forms {
    pub fn new(gpu: &Gpu) -> Forms {
        let mut p = build(
            gpu,
            &[
                VISION_ATTENTION_PAD80_NAX.instance(&[]),
                VISION_QK_QUANTIZE.instance(&[LD as i64]),
                VISION_ATTENTION_Q8K_NAX.instance(&[LD as i64]),
                VISION_VALUES_SCALE.instance(&[LD as i64]),
                VISION_VALUES_QUANTIZE.instance(&[LD as i64]),
                VISION_ATTENTION_PV8_NAX.instance(&[LD as i64]),
            ],
        )
        .unwrap()
        .into_iter();
        Forms {
            pad80: p.next().unwrap(),
            quant: p.next().unwrap(),
            q8: p.next().unwrap(),
            vscale: p.next().unwrap(),
            vquant: p.next().unwrap(),
            pv8: p.next().unwrap(),
        }
    }

    /// `np * 1152` outputs of the fp16 form.
    pub fn run_pad80(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize) -> Buffer {
        let np = n.next_multiple_of(64);
        let out = gpu.buffer_from(&vec![0x7e00u16; np * 1152]).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        gpu.run(|e| {
            e.dispatch(&self.pad80, &[a(q), a(k), a(v), a(&prm), a(&out)], [np / 64 * 192, 16, 1], [192, 1, 1])
        })
        .unwrap();
        out
    }

    /// The three kernels of the INT8 form in one command buffer; returns the output and the quantized q and k.
    pub fn run_q8(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize) -> (Buffer, Quantized) {
        let np = n.next_multiple_of(64);
        let rows = (16 * np + 64) * LD;
        let (q8, k8) = (gpu.buffer_from(&vec![0x55u8; rows]).unwrap(), gpu.buffer_from(&vec![0x55u8; rows]).unwrap());
        let (qs, ks) =
            (gpu.buffer_from(&vec![7.0f32; 16 * np]).unwrap(), gpu.buffer_from(&vec![7.0f32; 16 * np]).unwrap());
        let out = gpu.buffer_from(&vec![0x7e00u16; np * 1152]).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        gpu.run(|e| {
            e.dispatch(&self.quant, &[a(q), a(k), a(&prm), a(&q8), a(&k8), a(&qs), a(&ks)], [np, 16, 1], [64, 1, 1])?;
            e.dispatch(
                &self.q8,
                &[a(&q8), a(&k8), a(&qs), a(&ks), a(v), a(&prm), a(&out)],
                [np / 64 * 192, 16, 1],
                [192, 1, 1],
            )
        })
        .unwrap();
        let bytes = |b: &Buffer| b.to_vec::<u8>().into_iter().map(|x| x as i8).collect::<Vec<i8>>();
        (out, Quantized { q8: bytes(&q8), k8: bytes(&k8), qs: qs.to_vec(), ks: ks.to_vec() })
    }

    /// The INT8 form of both products in one command buffer; returns the output and the quantized q, k and v.
    pub fn run_pv8(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize) -> (Buffer, Quantized, QuantizedV) {
        let np = n.next_multiple_of(64);
        let rows = (16 * np + 64) * LD;
        let (q8, k8) = (gpu.buffer_from(&vec![0x55u8; rows]).unwrap(), gpu.buffer_from(&vec![0x55u8; rows]).unwrap());
        let v8 = gpu.buffer_from(&vec![0x55u8; rows]).unwrap();
        let (qs, ks) =
            (gpu.buffer_from(&vec![7.0f32; 16 * np]).unwrap(), gpu.buffer_from(&vec![7.0f32; 16 * np]).unwrap());
        let vs = gpu.buffer_from(&[7.0f32; 16 * 72]).unwrap();
        let out = gpu.buffer_from(&vec![0x7e00u16; np * 1152]).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        gpu.run(|e| self.pv8_steps(e, q, k, v, &prm, [&q8, &k8, &v8, &qs, &ks, &vs], &out, np, (true, true))).unwrap();
        let bytes = |b: &Buffer| b.to_vec::<u8>().into_iter().map(|x| x as i8).collect::<Vec<i8>>();
        (
            out,
            Quantized { q8: bytes(&q8), k8: bytes(&k8), qs: qs.to_vec(), ks: ks.to_vec() },
            QuantizedV { v8: bytes(&v8), vs: vs.to_vec() },
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn pv8_steps(
        &self,
        e: &micrinf_engine_metal::device::gpu::Encoder,
        q: &Buffer,
        k: &Buffer,
        v: &Buffer,
        prm: &Buffer,
        [q8, k8, v8, qs, ks, vs]: [&Buffer; 6],
        out: &Buffer,
        np: usize,
        (prep, attention): (bool, bool),
    ) -> micrinf_engine_metal::device::gpu::Result<()> {
        if prep {
            e.dispatch(&self.quant, &[a(q), a(k), a(prm), a(q8), a(k8), a(qs), a(ks)], [np, 16, 1], [64, 1, 1])?;
            e.dispatch(&self.vscale, &[a(v), a(prm), a(vs)], [576, 16, 1], [576, 1, 1])?;
            e.dispatch(&self.vquant, &[a(v), a(vs), a(prm), a(v8)], [LD, np, 16], [LD, 1, 1])?;
        }
        if !attention {
            return Ok(());
        }
        e.dispatch(
            &self.pv8,
            &[a(q8), a(k8), a(qs), a(ks), a(v8), a(vs), a(prm), a(out)],
            [np / 64 * 192, 16, 1],
            [192, 1, 1],
        )
    }

    /// Time of the INT8 form of both products: its quantizing kernels (`prep`) or its attention alone.
    pub fn time_pv8(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize, prep: bool) -> f64 {
        let np = n.next_multiple_of(64);
        let rows = (16 * np + 64) * LD;
        let (q8, k8, v8) = (gpu.buffer(rows).unwrap(), gpu.buffer(rows).unwrap(), gpu.buffer(rows).unwrap());
        let (qs, ks) = (gpu.buffer(16 * np * 4).unwrap(), gpu.buffer(16 * np * 4).unwrap());
        let vs = gpu.buffer(16 * 72 * 4).unwrap();
        let out = gpu.buffer(np * 1152 * 2).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        let t = gpu
            .run(|e| self.pv8_steps(e, q, k, v, &prm, [&q8, &k8, &v8, &qs, &ks, &vs], &out, np, (prep, !prep)))
            .unwrap();
        t.seconds * 1e3
    }

    /// The fp16 form's time in ms.
    pub fn time_pad80(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize) -> f64 {
        let np = n.next_multiple_of(64);
        let out = gpu.buffer(np * 1152 * 2).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        let t = gpu
            .run(|e| {
                e.dispatch(&self.pad80, &[a(q), a(k), a(v), a(&prm), a(&out)], [np / 64 * 192, 16, 1], [192, 1, 1])
            })
            .unwrap();
        t.seconds * 1e3
    }

    /// Only the quantizing kernels' time and the attention's, for timing: (mean + quantize, attention) in one buffer each.
    pub fn time_q8(&self, gpu: &Gpu, q: &Buffer, k: &Buffer, v: &Buffer, n: usize, prep: bool) -> f64 {
        let np = n.next_multiple_of(64);
        let rows = (16 * np + 64) * LD;
        let (q8, k8) = (gpu.buffer(rows).unwrap(), gpu.buffer(rows).unwrap());
        let (qs, ks) = (gpu.buffer(16 * np * 4).unwrap(), gpu.buffer(16 * np * 4).unwrap());
        let out = gpu.buffer(np * 1152 * 2).unwrap();
        let prm = gpu.buffer_from(&[n as i32, np as i32]).unwrap();
        let t = gpu
            .run(|e| {
                if prep {
                    e.dispatch(
                        &self.quant,
                        &[a(q), a(k), a(&prm), a(&q8), a(&k8), a(&qs), a(&ks)],
                        [np, 16, 1],
                        [64, 1, 1],
                    )
                } else {
                    e.dispatch(
                        &self.q8,
                        &[a(&q8), a(&k8), a(&qs), a(&ks), a(v), a(&prm), a(&out)],
                        [np / 64 * 192, 16, 1],
                        [192, 1, 1],
                    )
                }
            })
            .unwrap();
        t.seconds * 1e3
    }
}

/// The quantization of vision_qk_quantize on the CPU in the same f32 steps (the mean's order of addition differs).
pub fn quantize_cpu(qh: &[u16], kh: &[u16], n: usize, np: usize, smooth: bool) -> Quantized {
    let rows = (16 * np + 64) * LD;
    let mut o = Quantized { q8: vec![0; rows], k8: vec![0; rows], qs: vec![0.0; 16 * np], ks: vec![0.0; 16 * np] };
    for hd in 0..16 {
        let mut mean = [0.0f32; 72];
        if smooth {
            for t in 0..n {
                for d in 0..72 {
                    mean[d] += f16_to_f32(kh[(hd * np + t) * LD + d]);
                }
            }
            for m in mean.iter_mut() {
                *m /= n as f32;
            }
        }
        for t in 0..n {
            for w in 0..2 {
                let (src, dst, sc) = if w == 0 { (qh, &mut o.q8, &mut o.qs) } else { (kh, &mut o.k8, &mut o.ks) };
                let row = (hd * np + t) * LD;
                let v: Vec<f32> =
                    (0..72).map(|d| f16_to_f32(src[row + d]) - if w == 1 { mean[d] } else { 0.0 }).collect();
                let top = v.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                let inv = if top > 0.0 { 127.0 / top } else { 0.0 };
                for d in 0..72 {
                    dst[row + d] = (v[d] * inv).round_ties_even() as i8;
                }
                sc[hd * np + t] = top / 127.0;
            }
        }
    }
    o
}

/// Softmax attention of one query row against `n` keys in f64: `score(j)` the scaled score (any constant shift is
/// fine), `v(j, d)` the value; the 72 outputs.
pub fn attend(n: usize, score: impl Fn(usize) -> f64, v: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let s: Vec<f64> = (0..n).map(score).collect();
    let m = s.iter().cloned().fold(f64::MIN, f64::max);
    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
    let z: f64 = e.iter().sum();
    (0..72).map(|d| (0..n).map(|j| e[j] * v(j, d)).sum::<f64>() / z).collect()
}

/// The weights-times-values form of vision_attention_pv8_nax for one query row in f64 with the kernel's steps: blocks of
/// 96 keys, the weights of a block relative to its maximum rounded to 0..127, `vq(j, d)` the value bytes, `vs[d]` their
/// scales; the 72 outputs. `score(j)` is the scaled score.
pub fn attend_pv8(n: usize, score: impl Fn(usize) -> f64, vq: impl Fn(usize, usize) -> i8, vs: &[f32]) -> Vec<f64> {
    let s: Vec<f64> = (0..n).map(score).collect();
    let (mut top, mut sum, mut acc) = (f64::MIN, 0.0f64, [0.0f64; 72]);
    for j0 in (0..n).step_by(96) {
        let j1 = (j0 + 96).min(n);
        let bm = s[j0..j1].iter().cloned().fold(f64::MIN, f64::max);
        let nm = top.max(bm);
        let (f, g) = (if top == f64::MIN { 0.0 } else { (top - nm).exp() }, (bm - nm).exp());
        top = nm;
        sum = sum * f + g * s[j0..j1].iter().map(|x| (x - bm).exp()).sum::<f64>();
        for d in 0..72 {
            let i: i64 = (j0..j1).map(|j| ((s[j] - bm).exp() * 127.0).round_ties_even() as i64 * vq(j, d) as i64).sum();
            acc[d] = acc[d] * f + i as f64 * g / 127.0;
        }
    }
    (0..72).map(|d| acc[d] / sum * vs[d] as f64).collect()
}
