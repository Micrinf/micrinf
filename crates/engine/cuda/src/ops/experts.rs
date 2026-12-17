// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The routed experts and the shared expert of a decode pass.
use crate::run::*;

impl Engine {
    /// `li`: the base layer (None: MTP head, whose experts are resident).
    pub(crate) fn enc_moe(&self, m: &MoeW, n: usize, li: Option<usize>) -> Result<()> {
        let a = &self.act;
        let nu = n as u32;
        // offload: per-pair sources / read-through targets / CPU flags from off_plan
        let (src, dst, cpu) = match (&self.off, li) {
            (Some(o), Some(_)) => (o.shared.src(), o.shared.dst(), o.shared.cpu()),
            _ => (0, 0, 0),
        };
        // next-layer prefetch (decode steps, MICRINF_OFFLOAD_PF): the previous layer's copies must have landed before this
        // layer's routing plan; this layer starts the copies for the next (on side stream 3, while its experts and the next
        // layer's mixer compute)
        if self.pf_pending.get() {
            self.cuda.stream.wait(&self.pf_done)?;
            self.pf_pending.set(false);
        }
        let can_prefetch =
            self.pf_top > 0 && n == 1 && self.concurrent && !self.gm.get() && self.prof.borrow().is_none();
        if let Some((o, li)) = self.off.as_ref().zip(li.filter(|&l| can_prefetch && l + 1 < self.layers.len())) {
            self.cuda.stream.d2d(self.pf_x.ptr, a.mixed.ptr, H * 2)?;
            self.pf_fork.record(&self.cuda.stream)?;
            self.side[2].wait(&self.pf_fork)?;
            self.cur.set(3);
            let p = OffPfPlanP {
                l: o.layers[li + 1].param,
                rec_bytes: o.layers[li + 1].param.cls + (EXPERTS * 4) as u64,
                gate: self.layers[li + 1].moe.router.w,
                x: self.pf_x.ptr,
                list: self.pf_list.ptr,
                top: self.pf_top as i32,
                max_copies: self.pf_max as i32,
                lfu: o.opts.lfu,
            };
            let r = self
                .k("off_pf_gate", [32, 1, 1], [256, 1, 1], 0, &p)
                .and_then(|_| self.k("off_pf_plan", [1, 1, 1], [32, 1, 1], 0, &p))
                .and_then(|_| self.k("off_pf_copy", [16, 1, 1], [256, 1, 1], 0, &self.pf_list.ptr));
            self.cur.set(0);
            r?;
            self.pf_done.record(&self.side[2])?;
            self.pf_pending.set(true);
        }
        let routed = || -> Result<()> {
            // router logits (rows 0..256) and the shared expert gate sigmoid (row 256) in one GEMV
            self.gemv(&m.router, a.mixed.ptr, a.rl.ptr, Some(EXPERTS), n, H, ROUTER_ROWS)?;
            self.k(
                "router_topk",
                [nu, 1, 1],
                [256, 1, 1],
                0,
                &RouterP { logits: a.rl.ptr, idx: a.idx.ptr, w: a.w.ptr },
            )?;
            if let (Some(o), Some(li)) = (&self.off, li) {
                let sh = &o.shared;
                let p = OffPlanP {
                    l: o.layers[li].param,
                    idx: a.idx.ptr,
                    pairs: (PER_TOKEN * n) as i32,
                    topk: PER_TOKEN as i32,
                    hidden: a.mixed.ptr,
                    hrows: n as i32,
                    src,
                    dst,
                    cpu,
                    job: sh.job.dev,
                    hout: sh.hidden.dev,
                    seq: sh.seq(),
                    expected: sh.expected(),
                    stats: if o.opts.stats { sh.stats() } else { 0 },
                    // multi-row passes (short prompts) carry more misses: a larger CPU share
                    cpu_budget: match (o._cpu.is_some(), n > 1) {
                        (false, _) => 0,
                        (true, false) => o.opts.cpu_budget as i32,
                        (true, true) => o.opts.cpu_budget_pass as i32,
                    },
                    cpu_gbps: o.opts.cpu_gbps,
                    pcie_gbps: o.opts.pcie_gbps,
                    lfu: o.opts.lfu,
                };
                self.k("off_plan", [1, 1, 1], [32, 1, 1], 0, &p)?;
            }
            let (rec, fmt) = (m.ex.rec_ptr(), m.ex.fmt_ptr());
            let p = ExpAP { rec, fmt, idx: a.idx.ptr, x: a.mixed.ptr, xr: a.xr.ptr, gu: a.gu.ptr, src, dst, cpu };
            self.k("exp_gate_up", [32, PER_TOKEN as u32 * nu, 1], [256, 1, 1], 0, &p)?;
            self.k(
                "exp_act",
                [PER_TOKEN as u32 * nu, 1, 1],
                [256, 1, 1],
                0,
                &ExpActP { rec, fmt, idx: a.idx.ptr, gu: a.gu.ptr, act: a.act.ptr, src, cpu },
            )?;
            self.k(
                "exp_down",
                [64, PER_TOKEN as u32 * nu, 1],
                [256, 1, 1],
                0,
                &ExpBP { rec, fmt, idx: a.idx.ptr, act: a.act.ptr, y: a.y.ptr, src, dst, cpu },
            )
        };
        let shared = || -> Result<()> {
            self.qmv(
                "plain",
                &m.sgu,
                QmvP { x: a.mixed.ptr, y: a.sgu.ptr, xrs: H as i32, yrs: (2 * INTER) as i32, ..Default::default() },
                n,
            )?;
            self.qmv(
                "swiglu",
                &m.sdown,
                QmvP { x: a.sgu.ptr, y: a.sh.ptr, xrs: (2 * INTER) as i32, yrs: H as i32, ..Default::default() },
                n,
            )
        };
        // the input rotation is tiny: before the fork, on the main stream
        self.k("had_in", [nu, 1, 1], [256, 1, 1], 0, &HadP { x: a.mixed.ptr, sign: m.ex.sign.ptr, xr: a.xr.ptr })?;
        self.branches(&[&routed, &shared])?;
        let p = match &self.off {
            Some(o) if cpu != 0 => CombineP {
                y: a.y.ptr,
                w: a.w.ptr,
                sh: a.sh.ptr,
                sg: a.rl.at(EXPERTS * 2),
                inj: a.inj.ptr,
                hx: a.hx.ptr,
                cpu,
                cpu_out: o.shared.cpu_out.dev,
                done: o.shared.done.dev,
                expected: o.shared.expected(),
            },
            _ => CombineP {
                y: a.y.ptr,
                w: a.w.ptr,
                sh: a.sh.ptr,
                sg: a.rl.at(EXPERTS * 2),
                inj: a.inj.ptr,
                hx: a.hx.ptr,
                ..Default::default()
            },
        };
        self.k("moe_combine", [(H / 256) as u32, nu, 1], [256, 1, 1], 0, &p)
    }
}
