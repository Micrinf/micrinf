// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The DeltaNet (linear attention) layer of a decode pass.
use crate::run::*;

impl Engine {
    pub(crate) fn enc_lin(&self, li: usize, w: &LinW, v: Variant) -> Result<()> {
        let a = &self.act;
        let n = v.rows;
        self.branches(&[
            &|| {
                self.qmv(
                    "plain",
                    &w.qkvz,
                    QmvP { x: a.mixed.ptr, y: a.qkvz.ptr, xrs: H as i32, yrs: DN_QKVZ as i32, ..Default::default() },
                    n,
                )
            },
            &|| self.gemv(&w.ba, a.mixed.ptr, a.ba.ptr, None, n, H, DN_BA),
        ])?;
        let dp = |r: usize| DeltaP {
            qkvz: a.qkvz.at(r * DN_QKVZ * 2),
            ba: a.ba.at(r * DN_BA * 2),
            cst: 0,
            cw: w.conv_w,
            alog: w.alog,
            dtb: w.dtb,
            st: 0,
            o: a.o.at(r * DN_V * 4),
            ncst: 0,
            eps: self.cfg.eps,
            tab: self.tab_at(r, li),
        };
        if v.batch && v.smask != 0 {
            // merged pass with drafts: each sequence's rows in order (run/merged.rs)
            self.delta_multi(dp(0), n)?;
        } else if v.batch {
            // rows of different sequences: one block row per sequence, each with its own states
            let p = DeltaRowsP { d: dp(0), tstride: (TAB_ROW / 8) as i32 };
            self.k("delta_batch", [128, n as u32, 1], [256, 1, 1], 0, &p)?;
        } else if n == 1 || std::env::var("MICRINF_DELTA_ROWS").map(|v| v == "0").unwrap_or(false) {
            for r in 0..n {
                self.k("delta_step", [128, 1, 1], [256, 1, 1], 0, &dp(r))?;
            }
        } else {
            // all rows in one kernel (state read once)
            let p = DeltaRowsP { d: dp(0), tstride: (TAB_ROW / 8) as i32 };
            self.k(Self::rname("delta_rows", n), [128, 1, 1], [256, 1, 1], 0, &p)?;
        }
        // RMSNormGated once per row (gated_norm), then the out_proj GEMV on it (the arithmetic of qmv8_dout)
        let g = GnP {
            xf: a.o.ptr,
            z: a.qkvz.ptr,
            nw: w.nw,
            x: a.gx.ptr,
            xsum: a.gxs.ptr,
            k: DN_V as i32,
            xrs: DN_V as i32,
            zrs: DN_QKVZ as i32,
            zoff: DN_CONV as i32,
            eps: self.cfg.eps,
        };
        self.k("gated_norm", [NV as u32, n as u32, 1], [32, 1, 1], 0, &g)?;
        let p = QmvP {
            x: a.gx.ptr,
            xf: a.gxs.ptr,
            inj: a.inj.ptr,
            y: a.hx.ptr,
            xrs: DN_V as i32,
            yrs: HC as i32,
            ..Default::default()
        };
        self.qmv("pre", &w.out, p, n)
    }
}
