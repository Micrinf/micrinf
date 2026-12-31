// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The dense projections (GEMV / GEMM over the trellis-coded or FP16 weights, one row to many), the hyper-connection
//! mixing and the PLE.
use crate::run::*;

impl Engine {
    /// Kernel name of the R-row variant (`base` for one row, `base_r{n}` otherwise).
    /// The FP16-weight twin of a qmv8 kernel (`<name>_h`).
    pub(crate) fn hname(name: &'static str) -> &'static str {
        thread_local! {
            static NAMES: std::cell::RefCell<HashMap<&'static str, &'static str>> = std::cell::RefCell::new(HashMap::new());
        }
        NAMES.with(|m| *m.borrow_mut().entry(name).or_insert_with(|| Box::leak(format!("{name}_h").into_boxed_str())))
    }

    pub(crate) fn rname(base: &'static str, n: usize) -> &'static str {
        if n == 1 {
            return base;
        }
        thread_local! {
            static NAMES: std::cell::RefCell<HashMap<(&'static str, usize), &'static str>> = std::cell::RefCell::new(HashMap::new());
        }
        NAMES.with(|m| {
            *m.borrow_mut().entry((base, n)).or_insert_with(|| Box::leak(format!("{base}_r{n}").into_boxed_str()))
        })
    }

    /// y = W x (MLX affine INT8) for `n` input rows (row strides in `p.xrs` / `p.yrs`); per row exactly the one-row
    /// arithmetic.
    pub(crate) fn qmv(&self, mode: &str, l: &QLin, p: QmvP, n: usize) -> Result<()> {
        if l.tn != 0
            && !(self.gm.get()
                && mode != "hup"
                && gemm_part(match mode {
                    "plain" => 2,
                    "swiglu" => 4,
                    _ => 8,
                }))
        {
            // trellis codes: chunks of 8 / 4 / 3 / 2 / 1 rows (the staged and rotated inputs of a chunk must fit the
            // block's shared memory), the row pointers offset
            let rmax = [8usize, 4, 3, 2, 1]
                .into_iter()
                .find(|&r| tr_smem_n(l.k, r) <= (self.cuda.max_smem.max(16 * 1024) as usize) - 8 * 1024)
                .unwrap_or(1);
            for (o, c) in tr_chunks(n, rmax) {
                let mut q = p;
                let off = |ptr: u64, bytes: usize| if ptr == 0 { 0 } else { ptr + (o * bytes) as u64 };
                q.x = off(p.x, p.xrs as usize * 2);
                q.y = off(p.y, p.yrs as usize * 2);
                q.inj = off(p.inj, 4 * 2);
                q.y2 = off(p.y2, 4 * 2);
                q.bi = off(p.bi, 16 * 4);
                q.xf = off(p.xf, l.k / 16 * 4);
                if mode == "hup" {
                    q.hx = off(p.hx, HC * 2);
                }
                self.qmv_tr(mode, l, q, c)?;
            }
            return Ok(());
        }
        if self.gm.get()
            && mode != "hup"
            && gemm_part(match mode {
                "plain" => 2,
                "swiglu" => 4,
                _ => 8,
            })
        {
            if l.tn != 0 && tr_mma_rows(l, n) {
                return self.qmv_mma(mode, l, p, n);
            }
            return self.qmv_gemm(mode, l, p, n);
        }
        if n <= RM {
            return self.qmv_n(mode, l, p, n);
        }
        // batched passes: chunks of the instantiated row counts (16, 8, 4, 3, 2, 1), the row pointers offset
        for (o, c) in row_chunks(n, qmv_rows_max()) {
            let mut q = p;
            let off = |ptr: u64, bytes: usize| if ptr == 0 { 0 } else { ptr + (o * bytes) as u64 };
            q.x = off(p.x, p.xrs as usize * 2);
            q.y = off(p.y, p.yrs as usize * 2);
            q.inj = off(p.inj, 4 * 2);
            q.y2 = off(p.y2, 4 * 2);
            q.bi = off(p.bi, 16 * 4);
            q.xf = off(p.xf, l.k / 16 * 4);
            if mode == "hup" {
                q.hx = off(p.hx, HC * 2);
            }
            self.qmv_n(mode, l, q, c)?;
        }
        Ok(())
    }

    /// A trellis-coded projection of a batched pass or a prefill chunk with few rows (tr_mma_rows) on the matrix
    /// units: chunks of 64, 32, 16, 8, 4, 3, 2, 1 rows, each the rotated rows (tr_prerot_pairs) and qmvt_mma_r<rows>
    /// (dense_tr_mma.cuh). Instead of decoding the whole tensor to FP16 for the GEMM, the weights are decoded once per
    /// chunk. Modes: those of the batched GEMM (plain, swiglu, inject, pre); others are an error.
    pub(crate) fn qmv_mma(&self, mode: &str, l: &QLin, p: QmvP, n: usize) -> Result<()> {
        if !matches!(mode, "plain" | "swiglu" | "inject" | "pre") {
            return Err(Error(format!("qmv_mma: no {mode} projection")));
        }
        let mut o = 0;
        while o < n {
            let c = [64, 32, 16, 8, 4, 3, 2, 1].into_iter().find(|&c| c <= n - o).unwrap();
            let off = |ptr: u64, bytes: usize| if ptr == 0 { 0 } else { ptr + (o * bytes) as u64 };
            let mut q = p;
            q.x = off(p.x, p.xrs as usize * 2);
            q.y = off(p.y, p.yrs as usize * 2);
            q.inj = off(p.inj, 4 * 2);
            q.y2 = off(p.y2, 4 * 2);
            q.bi = off(p.bi, 16 * 4);
            q.xf = off(p.xf, l.k / 16 * 4);
            // e rows of ADDE (FP16, ers elements apart; 0: one e for all rows), as epilogue_chunk offsets them inside a
            // launch. The allowed modes do not read hx; offsetting it keeps every per-row input of a chunk consistent.
            q.hx = off(p.hx, p.ers as usize * 2);
            q.w = l.w;
            q.s = l.s;
            q.b = l.b;
            q.k = l.k as i32;
            q.n = l.n as i32;
            q.eps = self.cfg.eps;
            q.tn = l.tn as i32;
            q.tmode = tr_mode(mode)?;
            q.xr = self.tr_xr.ptr + (self.cur.get() * TR_XR_STREAM * 2) as u64;
            self.k("tr_prerot_pairs", [c as u32, 1, 1], [256, 1, 1], (4 * (l.k + 256)) as u32, &q)?;
            let name = match c {
                1 => "qmvt_mma_r1",
                2 => "qmvt_mma_r2",
                3 => "qmvt_mma_r3",
                4 => "qmvt_mma_r4",
                8 => "qmvt_mma_r8",
                16 => "qmvt_mma_r16",
                32 => "qmvt_mma_r32",
                _ => "qmvt_mma_r64",
            };
            self.k(name, [(l.n / 32) as u32, 1, 1], [128, 1, 1], 0, &q)?;
            o += c;
        }
        Ok(())
    }

    /// The INT8 projection of a batched pass as a cuBLAS GEMM on the fp16 copy (the prefill's arithmetic): plain
    /// (y = W x), swiglu (W silu(g) u), pre / inject (hx += inj * W x).
    pub(crate) fn qmv_gemm(&self, mode: &str, l: &QLin, p: QmvP, n: usize) -> Result<()> {
        let pf = self.pf.as_ref().unwrap();
        let b = self.batch.as_ref().unwrap();
        match mode {
            "plain" if p.xrs as usize == l.k && p.yrs as usize == l.n => self.g(pf, p.x, l, p.y, n),
            "swiglu" if p.yrs as usize == l.n => {
                let m = (n * l.k) as i64;
                self.k(
                    "pf_elt",
                    [(m as usize).div_ceil(256) as u32, 1, 1],
                    [256, 1, 1],
                    0,
                    &PfEltP { x: p.x, out: b.gt.ptr, n: m, i: l.k as i32 },
                )?;
                self.g(pf, b.gt.ptr, l, p.y, n)
            }
            "pre" | "inject" if p.xrs as usize == l.k && l.n == H => {
                self.g(pf, p.x, l, b.gy.ptr, n)?;
                self.k(
                    "pf_inject",
                    [(H / 256) as u32, n as u32, 1],
                    [256, 1, 1],
                    0,
                    &PfInjectP { y: b.gy.ptr, inj: p.inj, hx: p.y },
                )
            }
            _ => Err(Error(format!("batched GEMM: no {mode} projection {}x{}", l.n, l.k))),
        }
    }

    /// `n` (1, 2, 3, 4 or 8) rows of a trellis-coded projection (dense_tr.cuh qmvt).
    pub(crate) fn qmv_tr(&self, mode: &str, l: &QLin, mut p: QmvP, n: usize) -> Result<()> {
        p.w = l.w;
        p.s = l.s;
        p.b = l.b;
        p.k = l.k as i32;
        p.n = l.n as i32;
        p.eps = self.cfg.eps;
        p.tn = l.tn as i32;
        p.tmode = tr_mode(mode)?;
        // lanes per 4-row group: whole warps share a group the more the fewer rows there are (as the INT8 kernels'
        // split), but never more lanes than the group has tasks (K / 16: row, segment, half)
        let tasks = l.k / 16;
        let mut split = if l.n >= 4096 {
            1
        } else if l.n >= 2048 {
            2
        } else if l.n >= 1024 {
            4
        } else {
            8
        };
        while split > 1 && 32 * split > tasks {
            split /= 2;
        }
        let lg = if tasks < 32 { tasks.max(8) } else { 32 * split };
        p.tlg = lg as i32;
        // the rotated input is computed once per block: at most `sms x 6` blocks, each looping over groups
        let blocks = (l.n / 4).div_ceil(256 / lg).min(self.cuda.sms as usize * 6);
        // the rotated inputs once per pass instead of once per block: rows 2.. only
        if n >= 2 {
            // one scratch per stream (the shared expert runs on a side stream)
            p.xr = self.tr_xr.ptr + (self.cur.get() * TR_XR_STREAM * 2) as u64;
            self.k("tr_prerot_pairs", [n as u32, 1, 1], [256, 1, 1], (4 * (l.k + 256)) as u32, &p)?;
        }
        let name = match n {
            1 => "qmvt_r1",
            2 => "qmvt_r2",
            3 => "qmvt_r3",
            4 => "qmvt_r4",
            8 => "qmvt_r8",
            _ => return Err(Error(format!("qmvt rows {n}"))),
        };
        self.k(name, [blocks as u32, 1, 1], [256, 1, 1], tr_smem_n(l.k, n) as u32, &p)
    }

    pub(crate) fn qmv_n(&self, mode: &str, l: &QLin, mut p: QmvP, n: usize) -> Result<()> {
        if l.tn != 0 {
            return self.qmv_tr(mode, l, p, n);
        }
        p.w = l.w;
        p.s = l.s;
        p.b = l.b;
        p.k = l.k as i32;
        p.n = l.n as i32;
        p.eps = self.cfg.eps;
        let (name, rows): (&'static str, usize) = match mode {
            // x read from global memory (MICRINF_QMV_STAGED=1: staged in shared memory, the earlier variant)
            "plain" if self.qmv_direct && l.n >= 4096 => ("qmv8_direct_l32_s1", 32),
            "plain" if self.qmv_direct && l.n >= 2048 => ("qmv8_direct_l32_s2", 16),
            "plain" if self.qmv_direct && l.n >= 1024 => ("qmv8_direct_l32_s4", 8),
            "plain" if self.qmv_direct => ("qmv8_direct_l32_s8", 4),
            "plain" if l.n >= 4096 => ("qmv8_plain_l32_s1", 32),
            "plain" if l.n >= 2048 => ("qmv8_plain_l32_s2", 16),
            "plain" if l.n >= 1024 => ("qmv8_plain_l32_s4", 8),
            "plain" => ("qmv8_plain_l32_s8", 4),
            "inject" if self.qmv_direct => ("qmv8_injectd_l32_s2", 16),
            "inject" => ("qmv8_inject_l32_s2", 16),
            "dout" => ("qmv8_dout_l32_s2", 16),
            "swiglu" => ("qmv8_swiglu_l32_s1", 32),
            "hup" => ("qmv8_hup_l16_s1", 64),
            "adde" => ("qmv8_adde_l32_s2", 16),
            "pre" => ("qmv8_pre_l32_s2", 16),
            _ => return Err(Error(format!("qmv mode {mode}"))),
        };
        if n > 1 && !self.qmv_direct && (mode == "plain" || mode == "inject") {
            return Err(Error("multi-row GEMV needs the direct variants (MICRINF_QMV_STAGED unset)".into()));
        }
        let name = Self::rname(name, n);
        let name = if l.f16 { Self::hname(name) } else { name };
        let blocks = l.n.div_ceil(rows);
        let direct = ["qmv8_direct", "qmv8_injectd", "qmv8_adde", "qmv8_pre"].iter().any(|d| name.starts_with(d));
        let smem = if direct { 0 } else { (n * (l.k + l.k / 16) * 4) as u32 };
        self.k(name, [blocks as u32, 1, 1], [256, 1, 1], smem, &p)
    }

    /// FP16 GEMV for `n` rows (input rows of `xrs`, output rows of `yrs` elements).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv(
        &self,
        l: &HLin,
        x: u64,
        y: u64,
        sig_from: Option<usize>,
        n: usize,
        xrs: usize,
        yrs: usize,
    ) -> Result<()> {
        if self.gm.get() && xrs == l.k && gemm_part(16) {
            let pf = self.pf.as_ref().unwrap();
            self.gh(pf, x, l, y, n, yrs)?;
            if let Some(c) = sig_from.filter(|&c| c < l.n) {
                for col in c..l.n {
                    self.k(
                        "sig_col",
                        [1, 1, 1],
                        [32, 1, 1],
                        0,
                        &SigColP { y, ys: yrs as i32, col: col as i32, rows: n as i32 },
                    )?;
                }
            }
            return Ok(());
        }
        if n > RM {
            for (o, c) in row_chunks(n, 8) {
                self.gemv_n(l, x + (o * xrs * 2) as u64, y + (o * yrs * 2) as u64, sig_from, c, xrs, yrs)?;
            }
            return Ok(());
        }
        self.gemv_n(l, x, y, sig_from, n, xrs, yrs)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn gemv_n(
        &self,
        l: &HLin,
        x: u64,
        y: u64,
        sig_from: Option<usize>,
        n: usize,
        xrs: usize,
        yrs: usize,
    ) -> Result<()> {
        let p = GemvP {
            w: l.w,
            x,
            y,
            k: l.k as i32,
            n: l.n as i32,
            sig: sig_from.unwrap_or(l.n) as i32,
            xrs: xrs as i32,
            yrs: yrs as i32,
        };
        let (name, rows) = if l.k >= 2048 { ("gemv16_s8", 4) } else { ("gemv16_s2", 16) };
        self.k(Self::rname(name, n), [l.n.div_ceil(rows) as u32, 1, 1], [256, 1, 1], (n * l.k * 2) as u32, &p)
    }

    pub(crate) fn rms(&self, x: u64, w: u64, y: u64, rows: usize, axis: usize, wmod: usize) -> Result<()> {
        let p = RmsP { x, w, y, axis: axis as i32, wmod: wmod as i32, eps: self.cfg.eps };
        self.k("rms_rows", [rows as u32, 1, 1], [256, 1, 1], 0, &p)
    }

    /// Hyper-connection of `n` bus rows at `hx` (rows of 4 H): hn, dn -> act.mixed rows (+ act.inj rows with inject).
    pub(crate) fn hyper(&self, h: &HyperW, hx: u64, n: usize) -> Result<()> {
        let a = &self.act;
        let bw = h.inject.map(|i| i.w).unwrap_or(0);
        let p = HnP { hx, nw: h.norm, bw, hn: a.hn.ptr, bip: a.bip.ptr, eps: self.cfg.eps };
        self.k("hyper_norm", [4, n as u32, 1], [256, 1, 1], 0, &p)?;
        if self.gm.get() && gemm_part(1) {
            // the prefill's arithmetic: down GEMM, silu(x / 4), up GEMM, mix
            let (pf, b) = (self.pf.as_ref().unwrap(), self.batch.as_ref().unwrap());
            self.g(pf, a.hn.ptr, &h.down, a.dn.ptr, n)?;
            let m = (n * HL) as i64;
            self.k(
                "pf_elt",
                [(m as usize).div_ceil(256) as u32, 1, 1],
                [256, 1, 1],
                0,
                &PfEltP { x: a.dn.ptr, out: b.gt.ptr, n: m, i: 0 },
            )?;
            self.g(pf, b.gt.ptr, &h.up, b.gup.ptr, n)?;
            let p = PfMixP {
                up: b.gup.ptr,
                hn: a.hn.ptr,
                bip: if bw != 0 { a.bip.ptr } else { 0 },
                mixed: a.mixed.ptr,
                inj: a.inj.ptr,
            };
            return self.k("pf_hyper_mix", [(H / 256) as u32, n as u32, 1], [256, 1, 1], 0, &p);
        }
        self.qmv(
            "plain",
            &h.down,
            QmvP { x: a.hn.ptr, y: a.dn.ptr, xrs: HC as i32, yrs: HL as i32, ..Default::default() },
            n,
        )?;
        let p = QmvP {
            x: a.dn.ptr,
            hx: a.hn.ptr,
            bi: if bw != 0 { a.bip.ptr } else { 0 },
            y: a.mixed.ptr,
            y2: a.inj.ptr,
            xrs: HL as i32,
            yrs: H as i32,
            ..Default::default()
        };
        self.qmv("hup", &h.up, p, n)
    }

    pub(crate) fn enc_hyper(&self, h: &HyperW, n: usize) -> Result<()> {
        self.hyper(h, self.act.hx.ptr, n)
    }

    pub(crate) fn enc_ple(&self, p: &PleW, n: usize) -> Result<()> {
        let a = &self.act;
        let emb = a.inp.at(INP_EMB);
        self.gemv(&p.key, emb, a.knr.ptr, None, n, H, p.key.n)?;
        self.gemv(&p.val, emb, a.val.ptr, None, n, H, p.val.n)?;
        self.rms(a.hx.ptr, p.norm_query, a.qn.ptr, 4 * n, H, 4)?;
        self.rms(a.knr.ptr, p.norm_key, a.kn.ptr, 4 * n, H, 4)?;
        let g = PleGateP { kn: a.kn.ptr, qn: a.qn.ptr, val: a.val.ptr, gv: a.gv.ptr, sq: (H as f32).sqrt() };
        self.k("ple_gate", [4, n as u32, 1], [512, 1, 1], 0, &g)?;
        self.rms(a.gv.ptr, p.norm_conv, a.gvn.ptr, 4 * n, H, 4)?;
        for r in 0..n {
            let o = (r * HC * 2) as u64;
            let c = PleConvP {
                st: 0,
                gvn: a.gvn.ptr + o,
                gv: a.gv.ptr + o,
                cw: p.conv_w,
                hx: a.hx.ptr + o,
                nst: 0,
                tab: self.tab_at(r, self.layers.len()),
            };
            self.k("ple_conv", [(HC / 256) as u32, 1, 1], [256, 1, 1], 0, &c)?;
        }
        Ok(())
    }
}

/// Dynamic shared memory of qmvt for `n` rows: with the pass's rotated rows (tr_prerot_pairs, rows 2..) only those.
pub(crate) fn tr_smem_n(k: usize, n: usize) -> usize {
    if n >= 2 {
        4 * n * (k / 2 + k / 32)
    } else {
        tr_smem(k, n)
    }
}

/// Most rows of one INT8 GEMV launch in batched passes (MICRINF_QMV_ROWS: 16, 8 or 4; default 16).
pub(crate) fn qmv_rows_max() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("MICRINF_QMV_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|r| [4, 8, 16].contains(r))
            .unwrap_or(16)
    })
}

/// Which projections of a GEMM pass run as GEMMs (MICRINF_BATCH_GEMM_PARTS bits: 1 hyper-connections, 2 plain INT8,
/// 4 shared expert down, 8 out / o projections, 16 fp16 projections; default all).
pub(crate) fn gemm_part(bit: u32) -> bool {
    static M: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *M.get_or_init(|| std::env::var("MICRINF_BATCH_GEMM_PARTS").ok().and_then(|v| v.parse().ok()).unwrap_or(31)) & bit
        != 0
}

/// The qmvt MODE of a projection mode (dense.cuh M_*).
fn tr_mode(mode: &str) -> Result<i32> {
    Ok(match mode {
        "plain" => 0,
        "inject" => 1,
        "swiglu" => 2,
        "hup" => 4,
        "dout" => 5,
        "adde" => 8,
        "pre" => 9,
        _ => return Err(Error(format!("qmv mode {mode}"))),
    })
}

/// Whether a batched pass or prefill chunk of `n` rows runs a trellis-coded projection on the matrix units (qmv_mma)
/// instead of its FP16 decode and a cuBLAS GEMM: rows4 codes of 32-row multiples and K = 256 .. 8192, and few rows,
/// where decoding the whole tensor costs more than decoding it once per chunk (RTX 3080, measured: up to 128 rows of
/// the projections of 4M weights and more, 32 of the smaller ones). MICRINF_TR_MMA_ROWS=<n> replaces the row limit of
/// both size classes with n (0: never; values above 128 are allowed). The segment bits are checked again (the kernels
/// are instantiated for 384 .. 1024 only); a tensor with tn != 0 runs from its codes only when c8::direct_ok held at
/// load (mul1 codebook, those segment sizes).
pub(crate) fn tr_mma_rows(l: &QLin, n: usize) -> bool {
    static CAP: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let cap = *CAP.get_or_init(|| std::env::var("MICRINF_TR_MMA_ROWS").ok().and_then(|v| v.parse().ok()));
    let limit = cap.unwrap_or(if l.n * l.k >= 1 << 22 { 128 } else { 32 });
    !l.r1
        && matches!(l.tn, 384 | 512 | 640 | 768 | 896 | 1024)
        && l.n.is_multiple_of(32)
        && l.k.is_power_of_two()
        && (256..=8192).contains(&l.k)
        && n <= limit
}

pub(crate) fn tr_smem(k: usize, r: usize) -> usize {
    4 * (k + 256) + 4 * r * (k / 2 + k / 32)
}

/// Row chunks of the trellis kernels (R = 8, 4, 3, 2, 1 rows per launch, at most `max`).
pub(crate) fn tr_chunks(n: usize, max: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut o = 0;
    while o < n {
        let c = [8, 4, 3, 2, 1].into_iter().find(|&c| c <= n - o && c <= max).unwrap();
        v.push((o, c));
        o += c;
    }
    v
}

/// Row chunks (offset, rows) of a pass of `n` rows for kernels instantiated for 1..=4, 8 and 16 rows (up to `max`).
pub(crate) fn row_chunks(n: usize, max: usize) -> Vec<(usize, usize)> {
    let mut v = Vec::new();
    let mut o = 0;
    while o < n {
        let c = [16, 8, 4, 3, 2, 1].into_iter().find(|&c| c <= n - o && c <= max).unwrap();
        v.push((o, c));
        o += c;
    }
    v
}
