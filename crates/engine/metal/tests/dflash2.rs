//! The DFlash2 draft forward on Metal (src/dflash, kernels/dflash.metal) against a CPU reference written from the
//! algorithm (f64 accumulation, the draft's matrices as the engine quantizes them: INT8 `dequantize_q8`), on the real
//! draft weights and synthetic target features. Needs the draft checkpoint (no target model): `MICRINF_TEST_DRAFT=<dir with config.json and
//! model.safetensors>`, else the Hugging Face cache copy of incoai/Qwen4-35B-A3B-DFlash2; skipped when absent.
//!
//! With `MICRINF_DFLASH2_FIXTURE=<dir>` the outputs are also checked against an independent PyTorch oracle's (inputs and
//! outputs as .npy, written by a separate script from the same weights, with its MLX-style INT8 rounding of the
//! matrices).
//!   cargo test --release -p micrinf-engine-metal --test dflash2 -- --nocapture
mod common;

use std::path::{Path, PathBuf};

use micrinf_engine_metal::dflash::draft::{dequantize_q8, rope_rows};
use micrinf_engine_metal::dflash::{Candidates, Checkpoint, DraftModel, FeatRows, FEAT, H, HD, NH, NKV, RANK};
use micrinf_engine_metal::gpu::Gpu;
use micrinf_engine_metal::npy::{f16_to_f32, f32_to_f16};

fn draft_dir() -> Option<PathBuf> {
    if let Some(d) = std::env::var_os("MICRINF_TEST_DRAFT") {
        return Some(PathBuf::from(d));
    }
    let snaps = PathBuf::from(std::env::var_os("HOME")?)
        .join(".cache/huggingface/hub/models--incoai--Qwen4-35B-A3B-DFlash2/snapshots");
    std::fs::read_dir(snaps)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.join("model.safetensors").exists())
}

fn setup() -> Option<(Gpu, PathBuf)> {
    let gpu = common::gpu()?;
    match draft_dir() {
        Some(d) => Some((gpu, d)),
        None => {
            eprintln!("skipped: no DFlash2 draft (MICRINF_TEST_DRAFT)");
            None
        }
    }
}

/// splitmix64 normal-ish values
struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
    fn n(&mut self) -> f32 {
        let (a, b) = (self.u().max(1e-12), self.u());
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    }
}

// ------------------------------------------------------------------ CPU reference
struct Cpu {
    ck: Checkpoint,
    theta: f64,
    window: usize,
    layers: usize,
    inter: usize,
}

impl Cpu {
    fn new(dir: &Path) -> Cpu {
        let ck = Checkpoint::open(dir).unwrap();
        let cfg = ck.cfg.clone();
        Cpu { ck, theta: cfg.rope_theta, window: cfg.window, layers: cfg.layers, inter: cfg.inter }
    }
    /// a norm / base kernel as the engine holds it (BF16)
    fn t(&self, name: &str) -> Vec<f32> {
        let shape = self.ck.info(name).unwrap().shape.clone();
        let raw = self.ck.bf16(name, &shape).unwrap();
        raw.chunks_exact(2).map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16)).collect()
    }
    /// y [rows][n] = W [n][k] x [rows][k], W as the engine holds it (INT8 of the checkpoint's values, `dequantize_q8`)
    fn lin(&self, name: &str, x: &[f32], k: usize) -> Vec<f32> {
        let shape = self.ck.info(name).unwrap().shape.clone();
        let w: Vec<f32> = self.ck.f32(name, &shape).unwrap().chunks(k).flat_map(dequantize_q8).collect();
        let n = w.len() / k;
        let rows = x.len() / k;
        let mut y = vec![0f32; rows * n];
        for r in 0..rows {
            let xr = &x[r * k..(r + 1) * k];
            for o in 0..n {
                let wr = &w[o * k..(o + 1) * k];
                y[r * n + o] = wr.iter().zip(xr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() as f32;
            }
        }
        y
    }
    fn rms(&self, name: &str, x: &[f32], d: usize) -> Vec<f32> {
        let w = self.t(name);
        x.chunks(d)
            .flat_map(|r| {
                let ss = r.iter().map(|v| *v as f64 * *v as f64).sum::<f64>() / d as f64;
                let inv = 1.0 / (ss + 1e-6).sqrt();
                r.iter().zip(&w).map(move |(v, w)| (*v as f64 * inv * *w as f64) as f32).collect::<Vec<_>>()
            })
            .collect()
    }
    /// per-head RMSNorm (weight `name`) + neox RoPE of rows at positions p0.. ([rows][heads][HD])
    fn norm_rope(&self, name: &str, x: &[f32], heads: usize, p0: usize) -> Vec<f32> {
        let n = self.rms(name, x, HD);
        let rows = x.len() / (heads * HD);
        let mut rope = vec![0f32; rows * HD];
        rope_rows(self.theta, p0, rows, &mut rope);
        let mut out = n.clone();
        for r in 0..rows {
            for h in 0..heads {
                let b = (r * heads + h) * HD;
                for f in 0..HD / 2 {
                    let (c, s) = (rope[r * HD + 2 * f], rope[r * HD + 2 * f + 1]);
                    let (x1, x2) = (n[b + f], n[b + f + HD / 2]);
                    out[b + f] = x1 * c - x2 * s;
                    out[b + f + HD / 2] = x2 * c + x1 * s;
                }
            }
        }
        out
    }
    /// context K / V of every layer for feature rows at positions p0..: ([layer] K [rows][NKV][HD], V)
    fn ctx(&self, feat: &[f32], p0: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
        let h = self.rms("hidden_norm.weight", &self.lin("fc.weight", feat, FEAT), H);
        (0..self.layers)
            .map(|l| {
                let p = format!("layers.{l}.self_attn.");
                let k = self.norm_rope(
                    &format!("{p}k_norm.weight"),
                    &self.lin(&format!("{p}k_proj.weight"), &h, H),
                    NKV,
                    p0,
                );
                (k, self.lin(&format!("{p}v_proj.weight"), &h, H))
            })
            .collect()
    }
    fn conv(&self, x: &[f32], coef: &[f32], base: &[f32], side: usize) -> Vec<f32> {
        let t = x.len() / H;
        let mut y = vec![0f32; x.len()];
        for r in 0..t {
            let c = &coef[r * 512 + side * 256..];
            for ch in 0..H {
                let g = ch / 16;
                let mut v = (base[side * 2 * H + ch] + c[g]) as f64 * x[r * H + ch] as f64;
                if r >= 1 {
                    v += (base[side * 2 * H + H + ch] + c[128 + g]) as f64 * x[(r - 1) * H + ch] as f64;
                }
                y[r * H + ch] = v as f32;
            }
        }
        y
    }
    /// block forward: rows x at positions p0..; context `ctx` per layer with its positions. Returns (hn, proj).
    fn block(&self, x: &[f32], p0: usize, ctx: &[(Vec<f32>, Vec<f32>)], cpos: &[usize]) -> (Vec<f32>, Vec<f32>) {
        let t = x.len() / H;
        let mut x = x.to_vec();
        for (l, (kc, vc)) in ctx.iter().enumerate().take(self.layers) {
            let p = |s: &str| format!("layers.{l}.{s}");
            let a = self.rms(&p("input_layernorm.weight"), &x, H);
            let coef = self.lin(&p("attention_conv.kernel_projection.weight"), &a, H);
            let base = self.t(&p("attention_conv.base_kernel"));
            let a = self.conv(&a, &coef, &base, 0);
            let q =
                self.norm_rope(&p("self_attn.q_norm.weight"), &self.lin(&p("self_attn.q_proj.weight"), &a, H), NH, p0);
            let k =
                self.norm_rope(&p("self_attn.k_norm.weight"), &self.lin(&p("self_attn.k_proj.weight"), &a, H), NKV, p0);
            let v = self.lin(&p("self_attn.v_proj.weight"), &a, H);
            let mut o = vec![0f32; t * NH * HD];
            for r in 0..t {
                let pt = p0 + r;
                for h in 0..NH {
                    let kh = h / (NH / NKV);
                    let qv = &q[(r * NH + h) * HD..][..HD];
                    let mut keys: Vec<(&[f32], &[f32])> = Vec::new();
                    for (j, &cp) in cpos.iter().enumerate() {
                        if cp < p0 && cp + self.window > pt {
                            keys.push((&kc[(j * NKV + kh) * HD..][..HD], &vc[(j * NKV + kh) * HD..][..HD]));
                        }
                    }
                    for b in 0..=r {
                        keys.push((&k[(b * NKV + kh) * HD..][..HD], &v[(b * NKV + kh) * HD..][..HD]));
                    }
                    let s: Vec<f64> = keys
                        .iter()
                        .map(|(kk, _)| {
                            qv.iter().zip(*kk).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() / (HD as f64).sqrt()
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..HD {
                        o[(r * NH + h) * HD + d] =
                            (keys.iter().zip(&e).map(|((_, vv), w)| vv[d] as f64 * w).sum::<f64>() / z) as f32;
                    }
                }
            }
            let att = self.conv(&self.lin(&p("self_attn.o_proj.weight"), &o, NH * HD), &coef, &base, 1);
            x.iter_mut().zip(&att).for_each(|(a, b)| *a += b);
            let m = self.rms(&p("post_attention_layernorm.weight"), &x, H);
            let coef = self.lin(&p("mlp_conv.kernel_projection.weight"), &m, H);
            let base = self.t(&p("mlp_conv.base_kernel"));
            let m = self.conv(&m, &coef, &base, 0);
            let g = self.lin(&p("mlp.gate_proj.weight"), &m, H);
            let u = self.lin(&p("mlp.up_proj.weight"), &m, H);
            let act: Vec<f32> =
                g.iter().zip(&u).map(|(g, u)| (*g as f64 / (1.0 + (-*g as f64).exp()) * *u as f64) as f32).collect();
            let f = self.conv(&self.lin(&p("mlp.down_proj.weight"), &act, self.inter), &coef, &base, 1);
            x.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
        let hn = self.rms("norm.weight", &x, H);
        let proj = self.lin("candidate_selector.hidden_projection.weight", &hn[H..], H);
        (hn, proj)
    }
}

/// max |a - b| / max |b| and the cosine similarity
fn close(what: &str, a: &[f32], b: &[f32], tol: f64) {
    close_c(what, a, b, tol, 1e-6)
}

/// [`close`] with the cosine similarity above 1 - `ctol`
fn close_c(what: &str, a: &[f32], b: &[f32], tol: f64, ctol: f64) {
    assert_eq!(a.len(), b.len(), "{what}: lengths");
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs() as f64));
    let err = a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - *y as f64).abs()));
    let dot: f64 = a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum();
    let na: f64 = a.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (na * nb).max(1e-30);
    eprintln!("{what}: max err {err:.3e} of max {scale:.3e} (rel {:.2e}), cosine {cos:.9}", err / scale.max(1e-30));
    assert!(err <= tol * scale && cos > 1.0 - ctol, "{what}: relative error {} > {tol}", err / scale.max(1e-30));
}

/// fp16 feature rows -> a GPU buffer and their float values
fn features(gpu: &Gpu, rows: usize, rng: &mut Rng) -> (micrinf_engine_metal::gpu::Buffer, Vec<f32>) {
    let h: Vec<u16> = (0..rows * FEAT).map(|_| f32_to_f16(rng.n())).collect();
    let f = h.iter().map(|&x| f16_to_f32(x)).collect();
    (gpu.buffer_from(&h).unwrap(), f)
}

/// Ring rows of `positions` (layer-major) read back from the GPU.
fn ring(d: &DraftModel, seq: usize, positions: &[usize], layers: usize, w: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    (0..layers)
        .map(|l| {
            let (mut k, mut v) = (Vec::new(), Vec::new());
            for &p in positions {
                let (kk, vv, tag) = d.ring_row(seq, l, p % w);
                assert_eq!(tag, p as i32, "ring slot of position {p}");
                k.extend(kk);
                v.extend(vv);
            }
            (k, v)
        })
        .collect()
}

// Tolerances, relative to a tensor's largest value (both sides use the BF16 weights exactly). The context K / V are
// float linears as before, then rounded to fp16 once (relative 2^-11 at most).
const TOL_KV: f64 = 5e-4;
// The block: its attention reads those K / V and takes its operands and weights in fp16, 1.0e-3 measured over 5 layers.
// 2e-3 still catches any semantic error (a wrong tap, mask, rope pair or norm moves the outputs by > 1e-2).
const TOL: f64 = 2e-3;
/// The neural-accelerator linears round weights and inputs to fp16 (relative 2^-11 per operand): ~1.5e-3 measured.
const TOL_NAX: f64 = 4e-3;

#[test]
fn draft_forward_matches_cpu_reference() {
    let Some((gpu, dir)) = setup() else { return };
    // (with the candidate stage's kernels for the 3.8bit model's vocabulary A: compiled, not run here)
    let mut d = DraftModel::load(&gpu, &dir, 1, 16, Some(148104)).unwrap();
    let cpu = Cpu::new(&dir);
    let w = d.cfg.window;
    // the linears with float operands (simdgroup matrices / ALU), then the neural-accelerator linears (fp16 operands)
    for (nax, kv, tol, ctol) in [(0, TOL_KV, TOL, 1e-6), (3, TOL_NAX, TOL_NAX, 1e-5)] {
        d.set_nax(nax);
        d.clear(0);
        let mut rng = Rng(7);
        // 40 context rows at positions 100..140 (appended in passes of 16 rows), block at 140..148
        let (fb, feat) = features(&gpu, 40, &mut rng);
        d.append(&gpu, 0, FeatRows { buf: &fb, offset: 0, rows: 40 }, 100).unwrap();
        assert_eq!(d.next_pos(0), 140);
        let cpos: Vec<usize> = (100..140).collect();
        let ctx = cpu.ctx(&feat, 100);
        let got = ring(&d, 0, &cpos, cpu.layers, w);
        for l in 0..cpu.layers {
            close_c(&format!("nax {nax}: context K layer {l}"), &got[l].0, &ctx[l].0, kv, ctol);
            close_c(&format!("nax {nax}: context V layer {l}"), &got[l].1, &ctx[l].1, kv, ctol);
        }
        let x: Vec<f32> = (0..d.cfg.block * H).map(|_| 0.02 * rng.n()).collect();
        d.forward(&gpu, 0, &x, 140).unwrap();
        let (hn, proj) = cpu.block(&x, 140, &ctx, &cpos);
        close_c(&format!("nax {nax}: block hidden"), &d.hidden(), &hn, tol, 1e-5);
        close_c(&format!("nax {nax}: selector projection"), &d.proj(), &proj, tol, 1e-5);
    }
}

#[test]
fn draft_context_window_and_gaps() {
    let Some((gpu, dir)) = setup() else { return };
    let mut d = DraftModel::load(&gpu, &dir, 2, 256, None).unwrap();
    d.set_nax(0);
    let cpu = Cpu::new(&dir);
    let w = d.cfg.window;
    let mut rng = Rng(11);
    // more rows than the window: only the last `w` are written; the block at n sees positions > n + t - w
    let n = w + 12;
    let (fb, _) = features(&gpu, n, &mut rng);
    d.append(&gpu, 1, FeatRows { buf: &fb, offset: 0, rows: n }, 0).unwrap();
    for s in [0, 11, 12, 2047] {
        let (_, _, tag) = d.ring_row(1, 0, s);
        assert_eq!(tag as usize, if s < 12 { w + s } else { s }, "slot {s}");
    }
    // sequence 0 untouched
    assert_eq!(d.ring_row(0, 0, 5).2, -1);
    let x: Vec<f32> = (0..d.cfg.block * H).map(|_| 0.02 * rng.n()).collect();
    d.forward(&gpu, 1, &x, n).unwrap();
    let cpos: Vec<usize> = (n - w..n).collect();
    let ctx = ring(&d, 1, &cpos, cpu.layers, w);
    let (hn, _) = cpu.block(&x, n, &ctx, &cpos);
    close("block hidden over a full window", &d.hidden(), &hn, TOL);
    // an append that does not continue the ring clears it: only the new rows are context
    let (fb2, _) = features(&gpu, 3, &mut rng);
    d.append(&gpu, 1, FeatRows { buf: &fb2, offset: 0, rows: 3 }, 500).unwrap();
    assert_eq!(d.next_pos(1), 503);
    let live: Vec<i32> = (0..w).map(|s| d.ring_row(1, 0, s).2).filter(|&t| t >= 0).collect();
    assert_eq!(live, vec![500, 501, 502]);
    d.forward(&gpu, 1, &x, 503).unwrap();
    let cpos = vec![500, 501, 502];
    let ctx = ring(&d, 1, &cpos, cpu.layers, w);
    let (hn, _) = cpu.block(&x, 503, &ctx, &cpos);
    close("block hidden after a reset", &d.hidden(), &hn, TOL);
}

fn npy_f32(dir: &Path, name: &str) -> Vec<f32> {
    micrinf_engine_metal::npy::read::<f32>(&dir.join(name), "'<f4'").unwrap().1
}
fn npy_i32(dir: &Path, name: &str) -> Vec<i32> {
    micrinf_engine_metal::npy::read::<i32>(&dir.join(name), "'<i4'").unwrap().1
}

/// The PyTorch oracle's fixture (see the module documentation): context K / V, block hidden rows, projections, and
/// the selector walk over its synthetic candidates.
#[test]
fn draft_matches_pytorch_oracle_fixture() {
    let Some(fx) = std::env::var_os("MICRINF_DFLASH2_FIXTURE").map(PathBuf::from) else {
        eprintln!("skipped: MICRINF_DFLASH2_FIXTURE not set");
        return;
    };
    let Some((gpu, dir)) = setup() else { return };
    let mut d = DraftModel::load(&gpu, &dir, 1, 64, None).unwrap();
    d.set_nax(0);
    let meta = npy_i32(&fx, "meta.npy");
    let (start, c, anchor) = (meta[0] as usize, meta[1] as usize, meta[2] as u32);
    let feat: Vec<u16> = npy_f32(&fx, "feat.npy").iter().map(|&x| f32_to_f16(x)).collect();
    let fb = gpu.buffer_from(&feat).unwrap();
    d.append(&gpu, 0, FeatRows { buf: &fb, offset: 0, rows: c }, start).unwrap();
    let cpos: Vec<usize> = (start..start + c).collect();
    let got = ring(&d, 0, &cpos, d.cfg.layers, d.cfg.window);
    for (l, (k, v)) in got.iter().enumerate() {
        close(&format!("oracle context K layer {l}"), k, &npy_f32(&fx, &format!("ctx_k{l}.npy")), TOL_KV);
        close(&format!("oracle context V layer {l}"), v, &npy_f32(&fx, &format!("ctx_v{l}.npy")), TOL_KV);
    }
    d.forward(&gpu, 0, &npy_f32(&fx, "block_emb.npy"), start + c).unwrap();
    close("oracle block hidden", &d.hidden(), &npy_f32(&fx, "hidden.npy"), TOL);
    close("oracle selector projection", &d.proj(), &npy_f32(&fx, "proj.npy"), TOL);
    let cand = npy_i32(&fx, "cand.npy");
    let unary = npy_f32(&fx, "unary.npy");
    let cands: Vec<Candidates> = (0..d.cfg.block - 1)
        .map(|i| Candidates {
            tokens: cand[i * 16..(i + 1) * 16].iter().map(|&t| t as u32).collect(),
            unary: unary[i * 16..(i + 1) * 16].to_vec(),
        })
        .collect();
    let path: Vec<u32> = npy_i32(&fx, "path.npy").iter().map(|&t| t as u32).collect();
    let (proj, mut walk) = (d.proj(), vec![anchor]);
    for (c, p) in cands.iter().zip(proj.chunks(RANK)) {
        let s = d.edge_scores(*walk.last().unwrap(), c, p).unwrap();
        walk.push(c.tokens[(0..s.len()).fold(0, |b, j| if s[j] > s[b] { j } else { b })]);
    }
    assert_eq!(walk[1..], path, "selector walk");
}
