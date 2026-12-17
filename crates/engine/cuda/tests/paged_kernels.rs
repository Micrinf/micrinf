// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! Paged KV kernels (kernels/common.cuh `kv_row` / `kv_grp`, kernels/pages.cuh): every kernel that reads or writes KV
//! rows gives, through a random page table over a pool holding the same rows at permuted pages, bit for bit what it
//! gives on the contiguous rows (the raw indexer keys stay in their ring, never paged) (decode: attn_prep, idx_group_key, idx_score, sdpa_part dense / sparse, the batched
//! variants with one contiguous and one paged row; prefill: pf_attn_prep, pf_group_key, pf_attn SIMT / tensor-core
//! 1, 2 and 4 rows; MTP uses the same kernels). Plus the page copy and the group-key gather, and the time of the
//! indirection (printed). Skipped without a CUDA device.
//! Run: cargo test --release -p micrinf-engine-cuda --test paged_kernels -- --test-threads 1 --nocapture
#![cfg(target_os = "linux")]
use micrinf_engine_cuda::cuda::{launch, Cuda, DevBuf, Event};
use micrinf_engine_cuda::params::*;
use micrinf_engine_cuda::util::{as_bytes, f32_to_f16};

const CAP: usize = 8192;
const PAGE: usize = 16;

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn f(&mut self) -> f32 {
        ((self.u() >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
    }
    fn h(&mut self, n: usize, s: f32) -> Vec<u16> {
        (0..n).map(|_| f32_to_f16(self.f() * s)).collect()
    }
}

fn cuda() -> Option<Cuda> {
    if !micrinf_engine_cuda::cuda::available() {
        eprintln!("no CUDA device: skipped");
        return None;
    }
    Some(Cuda::new().unwrap())
}
fn run<T: Copy>(c: &Cuda, name: &'static str, grid: [u32; 3], block: [u32; 3], smem: u32, p: &T) {
    launch(c.func(name).unwrap(), grid, block, smem, &c.stream, p).unwrap();
    c.stream.sync().unwrap();
}
fn bytes(b: &DevBuf) -> Vec<u8> {
    b.to_vec::<u8>().unwrap()
}
fn dev<T: micrinf_engine_cuda::util::Pod>(v: &[T]) -> DevBuf {
    DevBuf::from_slice(v).unwrap()
}

/// A random page table over CAP / PAGE pages (a permutation).
fn table(r: &mut Rng) -> Vec<u32> {
    let np = CAP / PAGE;
    let mut t: Vec<u32> = (0..np as u32).collect();
    for i in (1..np).rev() {
        t.swap(i, (r.u() % (i as u64 + 1)) as usize);
    }
    t
}
fn phys(t: &[u32], row: usize) -> usize {
    t[row / PAGE] as usize * PAGE + row % PAGE
}
fn physg(t: &[u32], g: usize) -> usize {
    t[g / (PAGE / 4)] as usize * (PAGE / 4) + g % (PAGE / 4)
}

/// The same logical rows (`blocks` x CAP rows of `rb` bytes, rows [0, n) filled) contiguous and through table `t`.
fn pair(data: &[u8], blocks: usize, rb: usize, n: usize, t: &[u32], grp: bool) -> (DevBuf, DevBuf) {
    let rows = if grp { CAP / 4 } else { CAP };
    let mut c = vec![0u8; blocks * rows * rb];
    let mut p = vec![0u8; blocks * rows * rb];
    for b in 0..blocks {
        for i in 0..n {
            let src = &data[(b * n + i) * rb..(b * n + i + 1) * rb];
            c[(b * rows + i) * rb..(b * rows + i + 1) * rb].copy_from_slice(src);
            let ph = if grp { physg(t, i) } else { phys(t, i) };
            p[(b * rows + ph) * rb..(b * rows + ph + 1) * rb].copy_from_slice(src);
        }
    }
    (dev(&c), dev(&p))
}

/// Random KV rows: fp16 values, or INT8 values with positive fp16 scales.
fn kv_rows(r: &mut Rng, q8: bool, n: usize) -> Vec<u8> {
    let rb = if q8 { 272 } else { 512 };
    let mut v = vec![0u8; n * rb];
    for row in v.chunks_mut(rb) {
        if q8 {
            for x in row[..256].iter_mut() {
                *x = (r.u() % 255) as u8 ^ 0x80;
            }
            for k in 0..8 {
                let s = f32_to_f16(0.002 + 0.01 * (r.f() + 1.0)).to_le_bytes();
                row[256 + 2 * k..258 + 2 * k].copy_from_slice(&s);
            }
        } else {
            let h = r.h(256, 1.0);
            row.copy_from_slice(as_bytes(&h));
        }
    }
    v
}

/// Row parameters with prm[7] = `q` (sequence + 1 of the kernels' page tables; 0: contiguous).
fn prm(vals: [i32; 6], q: i32) -> DevBuf {
    dev(&[vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], 0, q])
}

/// The page tables `tabs` ([sequences][entries]) as the kernels' tables (common.cuh g_kv_pt, g_kv_ptcap).
fn tables(c: &Cuda, tabs: &[&[i32]]) -> DevBuf {
    let cap = tabs[0].len();
    let all: Vec<i32> = tabs.iter().flat_map(|t| t.iter().copied()).collect();
    let b = dev(&all);
    let (p, _) = c.global("g_kv_pt").unwrap();
    micrinf_engine_cuda::cuda::copy_h2d(p, &b.ptr.to_le_bytes()).unwrap();
    let (p, _) = c.global("g_kv_ptcap").unwrap();
    micrinf_engine_cuda::cuda::copy_h2d(p, &(cap as i32).to_le_bytes()).unwrap();
    b
}

/// Logical rows [0, n) of `blocks` blocks of a contiguous buffer vs the paged one.
fn same_rows(
    what: &str,
    c: &DevBuf,
    p: &DevBuf,
    blocks: usize,
    rows: usize,
    rb: usize,
    n: usize,
    f: &dyn Fn(usize) -> usize,
) {
    let (c, p) = (bytes(c), bytes(p));
    for b in 0..blocks {
        for i in 0..n {
            let ph = f(i);
            assert_eq!(
                &c[(b * rows + i) * rb..(b * rows + i + 1) * rb],
                &p[(b * rows + ph) * rb..(b * rows + ph + 1) * rb],
                "{what}: block {b} row {i}"
            );
        }
    }
}

#[test]
fn decode_kernels_paged_equal_contiguous() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(31);
    let t = table(&mut r);
    let _td = tables(&c, &[&t.iter().map(|&x| x as i32).collect::<Vec<_>>()]);
    let theta = 1e7f32;
    for q8 in [false, true] {
        let row = if q8 { 272 } else { 512 };
        let sfx = if q8 { "q8" } else { "f16" };
        // T tokens of context (> 2051: the sparse path exists), the new token at position T - 1
        let tt = 3001usize;
        let (kc0, kcp) = pair(&kv_rows(&mut r, q8, 2 * tt), 2, row, tt, &t, false);
        let (vc0, vcp) = pair(&kv_rows(&mut r, q8, 2 * tt), 2, row, tt, &t, false);
        let ikd: Vec<u16> = r.h(tt * 128, 1.0);
        // (raw indexer keys: the sequence's ring, slot = position & (IK_RING - 1), never through the page table)
        let mut ikr = ikd.clone();
        ikr.resize(CAP * 128, 0);
        let (ik0, ikp) = (dev(&ikr), dev(&ikr));
        let ng = tt / 4;
        let kgd: Vec<u16> = r.h(ng * 128, 1.0);
        let (kg0, kgp) = pair(as_bytes(&kgd), 1, 256, ng, &t, true);
        // attn_prep at position pos (writes K / V / indexer key rows)
        let pos = tt + 17;
        let qg = dev(&r.h(8192, 1.0));
        let kv = dev(&r.h(1024, 1.0));
        let qk = dev(&r.h(640, 1.0));
        let (qn, kn) = (dev(&r.h(256, 0.3)), dev(&r.h(256, 0.3)));
        let (q0, qp) = (DevBuf::zeroed(8192).unwrap(), DevBuf::zeroed(8192).unwrap());
        let ap = |prm: &DevBuf, q: &DevBuf, kc: &DevBuf, vc: &DevBuf, ik: &DevBuf| AttnPrepP {
            qg: qg.ptr,
            kv: kv.ptr,
            qk: qk.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: prm.ptr,
            q: q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: CAP as i32,
            tab: 0,
        };
        let name: &'static str = if q8 { "attn_prep_q8" } else { "attn_prep_f16" };
        let (p0, pp) = (prm([pos as i32, 0, 0, 0, 0, 0], 0), prm([pos as i32, 0, 0, 0, 0, 0], 1));
        run(&c, name, [18, 1, 1], [64, 1, 1], 0, &ap(&p0, &q0, &kc0, &vc0, &ik0));
        run(&c, name, [18, 1, 1], [64, 1, 1], 0, &ap(&pp, &qp, &kcp, &vcp, &ikp));
        assert_eq!(bytes(&q0), bytes(&qp), "{name} q");
        let f = |i: usize| phys(&t, i);
        same_rows(name, &kc0, &kcp, 2, CAP, row, pos + 1, &f);
        same_rows(name, &vc0, &vcp, 2, CAP, row, pos + 1, &f);
        assert_eq!(bytes(&ik0), bytes(&ikp), "{name}: indexer key ring");
        // group key of a group straddling... every group of 4 lies in one page; pick one in a later page
        let g = 700usize;
        let ig = |prm: &DevBuf, ik: &DevBuf, kg: &DevBuf| IdxGroupP {
            ik: ik.ptr,
            w: kn.ptr,
            prm: prm.ptr,
            kg: kg.ptr,
            theta,
            eps: 1e-6,
            tab: 0,
        };
        let (p0, pp) = (prm([0, 0, g as i32, 0, 0, 0], 0), prm([0, 0, g as i32, 0, 0, 0], 1));
        run(&c, "idx_group_key", [1, 1, 1], [32, 1, 1], 0, &ig(&p0, &ik0, &kg0));
        run(&c, "idx_group_key", [1, 1, 1], [32, 1, 1], 0, &ig(&pp, &ikp, &kgp));
        same_rows("idx_group_key", &kg0, &kgp, 1, CAP / 4, 256, ng, &|i| physg(&t, i));
        // indexer scores over ng groups
        let iq = dev(&r.h(512, 1.0));
        let (sc0, scp) = (DevBuf::zeroed(CAP).unwrap(), DevBuf::zeroed(CAP).unwrap());
        let (p0, pp) = (prm([0, 0, 0, ng as i32, tt as i32, 0], 0), prm([0, 0, 0, ng as i32, tt as i32, 0], 1));
        let isq = (128f32).sqrt();
        let grid = [ng.div_ceil(8) as u32, 1, 1];
        run(
            &c,
            "idx_score",
            grid,
            [256, 1, 1],
            0,
            &IdxScoreP { iq: iq.ptr, kg: kg0.ptr, prm: p0.ptr, sc: sc0.ptr, isq, tab: 0 },
        );
        run(
            &c,
            "idx_score",
            grid,
            [256, 1, 1],
            0,
            &IdxScoreP { iq: iq.ptr, kg: kgp.ptr, prm: pp.ptr, sc: scp.ptr, isq, tab: 0 },
        );
        assert_eq!(bytes(&sc0)[..ng * 4], bytes(&scp)[..ng * 4], "idx_score");
        // attention: dense over T keys, sparse over a selection
        let sel: Vec<i32> = (0..tt as i32).filter(|i| i % 3 != 1).take(2051).collect();
        let toks = dev(&sel);
        let qd = dev(&r.h(4096, 1.0));
        for sparse in [false, true] {
            let n = if sparse { sel.len() } else { tt };
            let name: &'static str = match (q8, sparse) {
                (false, false) => "sdpa_part_f16",
                (false, true) => "sdpa_part_f16_sparse",
                (true, false) => "sdpa_part_q8",
                (true, true) => "sdpa_part_q8_sparse",
            };
            let (p0, pp) =
                (prm([tt as i32 - 1, n as i32, 0, 0, 0, 0], 0), prm([tt as i32 - 1, n as i32, 0, 0, 0, 0], 1));
            let (o0, op) = (
                DevBuf::zeroed(16 * SDPA_SPLITS * 258 * 4).unwrap(),
                DevBuf::zeroed(16 * SDPA_SPLITS * 258 * 4).unwrap(),
            );
            let sp = |prm: &DevBuf, kc: &DevBuf, vc: &DevBuf, part: &DevBuf| SdpaP {
                q: qd.ptr,
                kc: kc.ptr,
                vc: vc.ptr,
                toks: toks.ptr,
                prm: prm.ptr,
                part: part.ptr,
                scale: 1.0 / 16.0,
                cap: CAP as i32,
                tab: 0,
            };
            run(&c, name, [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &sp(&p0, &kc0, &vc0, &o0));
            run(&c, name, [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &sp(&pp, &kcp, &vcp, &op));
            assert_eq!(bytes(&o0), bytes(&op), "{name}");
            eprintln!("{name}: paged = contiguous ({n} keys)");
        }
        // batched sdpa: row 0 on the contiguous cache (pt null), row 1 on the paged pool; each equals its single-row run
        let n = sel.len();
        let prms = dev(&[tt as i32 - 1, n as i32, 0, 600, 0, 0, 0, 0, tt as i32 - 1, n as i32, 0, 600, 0, 0, 0, 1]);
        let tabs = dev(&[kc0.ptr, vc0.ptr, ik0.ptr, kg0.ptr, kcp.ptr, vcp.ptr, ikp.ptr, kgp.ptr]);
        let mut tk = sel.clone();
        tk.resize(B_TOKS, 0);
        let tk2: Vec<i32> = tk.iter().chain(tk.iter()).copied().collect();
        let toks2 = dev(&tk2);
        let q2: Vec<u8> = bytes(&qd).iter().chain(bytes(&qd).iter()).copied().collect();
        let q2 = dev(&q2);
        let part = DevBuf::zeroed(2 * 16 * SDPA_SPLITS * 258 * 4).unwrap();
        let a = SdpaP {
            q: q2.ptr,
            kc: 0,
            vc: 0,
            toks: toks2.ptr,
            prm: prms.ptr,
            part: part.ptr,
            scale: 1.0 / 16.0,
            cap: CAP as i32,
            tab: tabs.ptr,
        };
        let bname: &'static str = if q8 { "sdpa_part_b_q8" } else { "sdpa_part_b_f16" };
        run(&c, bname, [16, SDPA_SPLITS as u32, 2], [256, 1, 1], 0, &SdpaBP { a, ts: 4 });
        let pb = bytes(&part);
        let half = pb.len() / 2;
        assert_eq!(pb[..half], pb[half..], "{bname}: the contiguous row and the paged row differ");
        eprintln!("{bname}: contiguous row = paged row; {sfx} decode kernels paged = contiguous");
    }
}

/// Prefill attention launch of `name` for `s` rows from `p0` (smem / grid as engine_prefill.rs pf_attn).
fn pf_attn_launch(c: &Cuda, name: &'static str, p: &PfAttnP, s: usize) {
    const KG: usize = 512;
    if name.starts_with("pf_attn_q8") || name.starts_with("pf_attn_f16") {
        run(c, name, [2, s.div_ceil(8) as u32, 1], [256, 1, 1], 0, p);
    } else if name.starts_with("pf_attn_tc_") {
        let smem = (16 * 264 * 2 + 2 * 64 * 264 * 2 + 16 * 64 * 4 + 16 * 72 * 2 + 16 * 256 * 4 + 3 * 16 * 4) as u32;
        run(c, name, [2, s as u32, 1], [128, 1, 1], smem, p);
    } else {
        let r = if name.starts_with("pf_attn_tc4") { 4 } else { 2 };
        let small = name.contains("tc2s");
        let tk = if r == 4 || small { 32 } else { 64 };
        let gw = (CAP / 4).div_ceil(32);
        let ta = 8 * r * 264 * 2
            + 2 * tk * 264 * 2
            + 8 * r * tk * 4
            + 8 * r * (tk + 8) * 2
            + 8 * r * 256 * 4
            + 3 * 8 * r * 4;
        let smem = (ta + r * gw * 4 + (KG * 4 + 4) * 4) as u32;
        run(c, name, [2, s.div_ceil(r) as u32, 1], [(32 * r * 2).max(128) as u32, 1, 1], smem, p);
    }
}

#[test]
fn prefill_kernels_paged_equal_contiguous() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(77);
    let t = table(&mut r);
    let td = tables(&c, &[&t.iter().map(|&x| x as i32).collect::<Vec<_>>()]);
    let theta = 1e7f32;
    for q8 in [false, true] {
        let row = if q8 { 272 } else { 512 };
        // a chunk of s rows at p0 (dense rows below 2052 tokens, QSA rows past it)
        let (p0, s) = (2030usize, 70usize);
        let tt = p0 + s;
        let (kc0, kcp) = pair(&kv_rows(&mut r, q8, 2 * p0), 2, row, p0, &t, false);
        let (vc0, vcp) = pair(&kv_rows(&mut r, q8, 2 * p0), 2, row, p0, &t, false);
        let ikd: Vec<u16> = r.h(p0 * 128, 1.0);
        let mut ikr = ikd.clone();
        ikr.resize(CAP * 128, 0);
        let (ik0, ikp) = (dev(&ikr), dev(&ikr));
        let kgd: Vec<u16> = r.h(p0 / 4 * 128, 1.0);
        let (kg0, kgp) = pair(as_bytes(&kgd), 1, 256, p0 / 4, &t, true);
        let qg = dev(&r.h(s * 8192, 1.0));
        let kv = dev(&r.h(s * 1024, 1.0));
        let qk = dev(&r.h(s * 640, 1.0));
        let (qn, kn) = (dev(&r.h(256, 0.3)), dev(&r.h(256, 0.3)));
        let q = DevBuf::zeroed(s * 8192).unwrap();
        let a = |kc: &DevBuf, vc: &DevBuf, ik: &DevBuf| AttnPrepP {
            qg: qg.ptr,
            kv: kv.ptr,
            qk: qk.ptr,
            qn: qn.ptr,
            kn: kn.ptr,
            prm: 0,
            q: q.ptr,
            kc: kc.ptr,
            vc: vc.ptr,
            ik: ik.ptr,
            rb: theta.log2(),
            eps: 1e-6,
            cap: CAP as i32,
            tab: 0,
        };
        let name: &'static str = if q8 { "pf_attn_prep_q8" } else { "pf_attn_prep_f16" };
        run(&c, name, [18, s as u32, 1], [64, 1, 1], 0, &PfAttnPrepP { a: a(&kc0, &vc0, &ik0), p0: p0 as i32, pt: 0 });
        run(
            &c,
            name,
            [18, s as u32, 1],
            [64, 1, 1],
            0,
            &PfAttnPrepP { a: a(&kcp, &vcp, &ikp), p0: p0 as i32, pt: td.ptr },
        );
        let f = |i: usize| phys(&t, i);
        same_rows(name, &kc0, &kcp, 2, CAP, row, tt, &f);
        same_rows(name, &vc0, &vcp, 2, CAP, row, tt, &f);
        assert_eq!(bytes(&ik0), bytes(&ikp), "{name}: indexer key ring");
        // group keys completed in the chunk
        let (g0, g1) = (p0.div_ceil(4), tt / 4);
        let ig = |ik: &DevBuf, kg: &DevBuf| IdxGroupP {
            ik: ik.ptr,
            w: kn.ptr,
            prm: 0,
            kg: kg.ptr,
            theta,
            eps: 1e-6,
            tab: 0,
        };
        let gr = [(g1 - g0) as u32, 1, 1];
        run(&c, "pf_group_key", gr, [32, 1, 1], 0, &PfGroupP { a: ig(&ik0, &kg0), g0: g0 as i32, pt: 0 });
        run(&c, "pf_group_key", gr, [32, 1, 1], 0, &PfGroupP { a: ig(&ikp, &kgp), g0: g0 as i32, pt: td.ptr });
        same_rows("pf_group_key", &kg0, &kgp, 1, CAP / 4, 256, g1, &|i| physg(&t, i));
        // the logical gather of the group keys = the contiguous ones
        let out = DevBuf::zeroed(CAP / 4 * 256).unwrap();
        let kgg = KgGatherP { kg: kgp.ptr, pt: td.ptr, out: out.ptr, ng: g1 as i32 };
        run(&c, "kg_gather", [(g1 * 16).div_ceil(256) as u32, 1, 1], [256, 1, 1], 0, &kgg);
        assert_eq!(bytes(&out)[..g1 * 256], bytes(&kg0)[..g1 * 256], "kg_gather");
        // attention: QSA rows (past 2051 tokens) take 512 random groups + the tail
        let mut toks = vec![0i32; s * 2052];
        for rr in 0..s {
            let tq = p0 + rr + 1;
            let ng = tq / 4;
            if ng <= 512 {
                continue;
            }
            let mut gs: Vec<usize> = (0..ng).collect();
            for i in (1..ng).rev() {
                gs.swap(i, (r.u() % (i as u64 + 1)) as usize);
            }
            for (i, &g) in gs[..512].iter().enumerate() {
                for j in 0..4 {
                    toks[rr * 2052 + i * 4 + j] = (g * 4 + j) as i32;
                }
            }
            for j in 0..tq - ng * 4 {
                toks[rr * 2052 + 2048 + j] = (ng * 4 + j) as i32;
            }
        }
        let toks = dev(&toks);
        let names: [&'static str; 4] = if q8 {
            ["pf_attn_q8", "pf_attn_tc_q8", "pf_attn_tc2_q8", "pf_attn_tc4_q8"]
        } else {
            ["pf_attn_f16", "pf_attn_tc_f16", "pf_attn_tc2_f16", "pf_attn_tc4_f16"]
        };
        for name in names {
            if name.contains("tc2_") && c.max_smem < 160 * 1024 {
                continue;
            }
            let (o0, op) = (DevBuf::zeroed(s * 8192).unwrap(), DevBuf::zeroed(s * 8192).unwrap());
            let pa = |kc: &DevBuf, vc: &DevBuf, og: &DevBuf, pt: u64| PfAttnP {
                q: q.ptr,
                kc: kc.ptr,
                vc: vc.ptr,
                toks: toks.ptr,
                qg: qg.ptr,
                og: og.ptr,
                scale: 1.0 / 16.0,
                cap: CAP as i32,
                p0: p0 as i32,
                s: s as i32,
                pt,
                ctx: 0,
            };
            pf_attn_launch(&c, name, &pa(&kc0, &vc0, &o0, 0), s);
            pf_attn_launch(&c, name, &pa(&kcp, &vcp, &op, td.ptr), s);
            assert_eq!(bytes(&o0), bytes(&op), "{name}");
            eprintln!("{name}: paged = contiguous ({s} rows from {p0})");
        }
    }
}

#[test]
fn page_copy() {
    let Some(c) = cuda() else { return };
    let mut r = Rng(5);
    let row = 272usize;
    // two regions: K ([2][CAP][row]) and group keys ([CAP / 4][256])
    let kd: Vec<u8> = (0..2 * CAP * row).map(|_| r.u() as u8).collect();
    let gd: Vec<u8> = (0..CAP / 4 * 256).map(|_| r.u() as u8).collect();
    let (k, g) = (dev(&kd), dev(&gd));
    let regs: Vec<u64> = vec![
        k.ptr,
        (CAP * row) as u64,
        2 | ((PAGE * row) as u64) << 32,
        0,
        g.ptr,
        0,
        1 | ((PAGE / 4 * 256) as u64) << 32,
        0,
    ];
    let regs = dev(&regs);
    let pairs = [(3i32, 100i32), (7, 8), (511, 0)];
    let pv: Vec<i32> = pairs.iter().flat_map(|&(a, b)| [a, b]).collect();
    let pd = dev(&pv);
    run(&c, "kv_page_copy", [pairs.len() as u32, 2, 2], [256, 1, 1], 0, &KvPageCopyP { regs: regs.ptr, pairs: pd.ptr });
    let (mut kw, mut gw) = (kd.clone(), gd.clone());
    for &(a, b) in &pairs {
        let (a, b) = (a as usize, b as usize);
        for h in 0..2 {
            let o = h * CAP * row;
            let src = kd[o + a * PAGE * row..o + (a + 1) * PAGE * row].to_vec();
            kw[o + b * PAGE * row..o + (b + 1) * PAGE * row].copy_from_slice(&src);
        }
        let pb = PAGE / 4 * 256;
        let src = gd[a * pb..(a + 1) * pb].to_vec();
        gw[b * pb..(b + 1) * pb].copy_from_slice(&src);
    }
    assert!(bytes(&k) == kw, "kv_page_copy: K");
    assert!(bytes(&g) == gw, "kv_page_copy: group keys");
}

/// Time of the indirection: decode attention / indexer scores at a long context and a prefill attention chunk,
/// contiguous (pt null), identity table, scrambled table (printed; no assertion).
#[test]
fn paged_timing() {
    let Some(c) = cuda() else { return };
    let cap = 131072usize;
    let np = cap / PAGE;
    let row = 272usize;
    let mut r = Rng(9);
    let ident: Vec<i32> = (0..np as i32).collect();
    let mut scr = ident.clone();
    for i in (1..np).rev() {
        scr.swap(i, (r.u() % (i as u64 + 1)) as usize);
    }
    let tb = tables(&c, &[&ident, &scr]);
    let (ti, ts) = (tb.ptr, tb.ptr + (np * 4) as u64);
    let kc = DevBuf::new(2 * cap * row).unwrap();
    let vc = DevBuf::new(2 * cap * row).unwrap();
    c.stream.memset(kc.ptr, 1, kc.len).unwrap();
    c.stream.memset(vc.ptr, 1, vc.len).unwrap();
    let kg = dev(&r.h(cap / 4 * 128, 1.0));
    let iq = dev(&r.h(512, 1.0));
    let sc = DevBuf::zeroed(cap).unwrap();
    let q = dev(&r.h(4096, 1.0));
    let part = DevBuf::zeroed(16 * SDPA_SPLITS * 258 * 4).unwrap();
    let (e0, e1) = (Event::new().unwrap(), Event::new().unwrap());
    let time = |f: &dyn Fn()| -> f64 {
        f();
        c.stream.sync().unwrap();
        e0.record(&c.stream).unwrap();
        for _ in 0..50 {
            f();
        }
        e1.record(&c.stream).unwrap();
        c.stream.sync().unwrap();
        e0.elapsed_ms(&e1).unwrap() as f64 * 1000.0 / 50.0
    };
    let t = cap - 64;
    let ng = t / 4;
    // sparse selection: 512 random groups + tail (as decode past 2051 tokens)
    let mut sel: Vec<i32> = Vec::new();
    for _ in 0..512 {
        let g = (r.u() % ng as u64) as i32;
        sel.extend((0..4).map(|j| g * 4 + j));
    }
    let toks = dev(&sel);
    for (what, sq, _pt) in [("contiguous", 0, 0u64), ("identity table", 1, ti), ("scrambled table", 2, ts)] {
        let pm = prm([t as i32 - 1, sel.len() as i32, 0, ng as i32, t as i32, 0], sq);
        let us_sd = time(&|| {
            let p = SdpaP {
                q: q.ptr,
                kc: kc.ptr,
                vc: vc.ptr,
                toks: toks.ptr,
                prm: pm.ptr,
                part: part.ptr,
                scale: 1.0 / 16.0,
                cap: cap as i32,
                tab: 0,
            };
            launch(c.func("sdpa_part_q8_sparse").unwrap(), [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &c.stream, &p)
                .unwrap();
        });
        let pmd = prm([2047, 2048, 0, 512, 2048, 0], sq);
        let us_dense = time(&|| {
            let p = SdpaP {
                q: q.ptr,
                kc: kc.ptr,
                vc: vc.ptr,
                toks: toks.ptr,
                prm: pmd.ptr,
                part: part.ptr,
                scale: 1.0 / 16.0,
                cap: cap as i32,
                tab: 0,
            };
            launch(c.func("sdpa_part_q8").unwrap(), [16, SDPA_SPLITS as u32, 1], [256, 1, 1], 0, &c.stream, &p)
                .unwrap();
        });
        let us_sc = time(&|| {
            let p = IdxScoreP { iq: iq.ptr, kg: kg.ptr, prm: pm.ptr, sc: sc.ptr, isq: 11.3, tab: 0 };
            launch(c.func("idx_score").unwrap(), [ng.div_ceil(8) as u32, 1, 1], [256, 1, 1], 0, &c.stream, &p).unwrap();
        });
        eprintln!(
            "{what:>16}: sdpa sparse (2048 keys at {t}) {us_sd:.1} us, sdpa dense (2048 keys) {us_dense:.1} us, idx_score ({ng} groups) {us_sc:.1} us"
        );
    }
    // prefill: a 2048-row chunk at 16K (QSA rows) through the 2-row tensor-core kernel
    let (p0, s) = (16384usize, 2048usize);
    let qp = dev(&r.h(s * 4096, 1.0));
    let qg = dev(&r.h(s * 8192, 1.0));
    let og = DevBuf::zeroed(s * 8192).unwrap();
    let mut tk = vec![0i32; s * 2052];
    for rr in 0..s {
        let tq = p0 + rr + 1;
        let ng = tq / 4;
        for i in 0..512 {
            let g = (r.u() % ng as u64) as i32;
            for j in 0..4 {
                tk[rr * 2052 + i * 4 + j] = g * 4 + j as i32;
            }
        }
        for j in 0..tq - ng * 4 {
            tk[rr * 2052 + 2048 + j] = (ng * 4 + j) as i32;
        }
    }
    let tkd = dev(&tk);
    let small = c.max_smem < 160 * 1024;
    let name: &'static str = if small { "pf_attn_tc2s_q8" } else { "pf_attn_tc2_q8" };
    let tkk = if small { 32 } else { 64 };
    let rr = 2;
    let gw = (cap / 4).div_ceil(32);
    let ta = 8 * rr * 264 * 2
        + 2 * tkk * 264 * 2
        + 8 * rr * tkk * 4
        + 8 * rr * (tkk + 8) * 2
        + 8 * rr * 256 * 4
        + 3 * 8 * rr * 4;
    let smem = (ta + rr * gw * 4 + (512 * 4 + 4) * 4) as u32;
    for (what, pt) in [("contiguous", 0u64), ("identity table", ti), ("scrambled table", ts)] {
        let us = time(&|| {
            let p = PfAttnP {
                q: qp.ptr,
                kc: kc.ptr,
                vc: vc.ptr,
                toks: tkd.ptr,
                qg: qg.ptr,
                og: og.ptr,
                scale: 1.0 / 16.0,
                cap: cap as i32,
                p0: p0 as i32,
                s: s as i32,
                pt,
                ctx: 0,
            };
            launch(c.func(name).unwrap(), [2, (s / 2) as u32, 1], [128, 1, 1], smem, &c.stream, &p).unwrap();
        });
        eprintln!("{what:>16}: {name} ({s} rows at {p0}) {:.2} ms", us / 1000.0);
    }
}
