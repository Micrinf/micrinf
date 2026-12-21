//! DeltaNet layers (the recurrent linear attention): one row, several rows, merged rows and tree rows.

use crate::qwen4::run::merged::*;
use crate::qwen4::run::tree::*;
use crate::qwen4::run::verify::*;
use crate::qwen4::run::*;

pub(crate) fn t_vdelta(nt: usize) -> TA {
    vec![("NK", i(NK as i64)), ("NV", i(NV as i64)), ("DK", i(DK as i64)), ("DV", i(DV as i64)), ("NT", i(nt as i64))]
}

impl Engine {
    pub(crate) fn enc_lin(&self, enc: &Recorder, s: &LayerState, w: &LinW, v: Variant) -> Result<()> {
        let a = &self.act;
        self.qmv(enc, &w.qkvz, &a.mixed, Arg::from(&a.qkvz))?;
        self.hl(enc, &w.ba, &a.mixed, &a.ba)?;
        enc.barrier();
        let conv = s.conv.as_ref().unwrap();
        let st = s.st.as_ref().unwrap();
        let args = [
            Arg::from(&a.qkvz),
            Arg::from(&a.ba),
            Arg::from(&conv[v.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&a.dprm),
            Arg::from(&a.hout),
            Arg::from(st),
            Arg::from(&conv[1 - v.par]),
        ];
        self.d(enc, "deltanet_step", &t_delta(), &args, [NV * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        self.qmv_inject(enc, &w.out, Arg::from(&a.hout))?;
        enc.barrier();
        Ok(())
    }

    pub(crate) fn vlin(&self, enc: &Recorder, li: usize, w: &LinW, k: VKey) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let s = k.s;
        self.vqmv(enc, &w.qkvz, 0, Arg::from(&v.mixed), Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let ls = &self.state[li];
        let conv = ls.conv.as_ref().unwrap();
        let st = ls.st.as_ref().unwrap();
        let (sscr, cscr) = v.st_scr[li].as_ref().unwrap();
        let args = [
            Arg::from(&v.qkvz),
            Arg::from(&v.ba),
            Arg::from(&conv[k.par]),
            self.wa(w.conv_w),
            self.wa(w.alog),
            self.wa(w.dtb),
            self.wa(w.nw),
            Arg::from(st),
            Arg::from(&self.act.dprm),
            Arg::from(&v.hout),
            Arg::from(st),
            Arg::from(sscr),
            Arg::from(&conv[1 - k.par]),
            Arg::from(cscr),
        ];
        self.vd(enc, "deltanet_step_verify", &t_vdelta(s), &args, [NV * 1024, 1, 1], [1024, 1, 1])?;
        enc.barrier();
        let o = &w.out;
        self.vinject(enc, o, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    pub(crate) fn mlin(&self, enc: &Recorder, li: usize, w: &LinW, gs: &[G], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        self.vqmv(enc, &w.qkvz, 0, Arg::from(&v.mixed), Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let (sscr, cscr) = v.st_scr[li].as_ref().unwrap();
        let cfg = &self.cfg;
        let nvdv = cfg.lin_nv * cfg.lin_dv;
        let cd = 2 * cfg.lin_nk * cfg.lin_dk + nvdv;
        let stb = nvdv * cfg.lin_dk * 4;
        let cb = (cfg.conv_k - 1) * cd * 2;
        for g in gs {
            let ls = &g.seq.state[li];
            let conv = ls.conv.as_ref().unwrap();
            let st = ls.st.as_ref().unwrap();
            let r0 = g.r0;
            // scratch slots sb .. sb + n - 2 (none for one row: any valid offset)
            let sr = if g.n > 1 { g.sb } else { 0 };
            let args = [
                at(&v.qkvz, r0 * (cd + nvdv) * 2),
                at(&v.ba, r0 * 2 * cfg.lin_nv * 2),
                Arg::from(&conv[g.par]),
                self.wa(w.conv_w),
                self.wa(w.alog),
                self.wa(w.dtb),
                self.wa(w.nw),
                Arg::from(st),
                Arg::from(&self.act.dprm),
                at(&v.hout, r0 * nvdv * 2),
                Arg::from(st),
                at(sscr, sr * stb),
                Arg::from(&conv[1 - g.par]),
                at(cscr, sr * cb),
            ];
            self.vd(enc, "deltanet_step_verify", &t_vdelta(g.n), &args, [NV * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.out, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }

    /// DeltaNet layer `li` of the tree rows (deltanet_step_tree)
    pub(crate) fn tlin(&self, enc: &Recorder, li: usize, w: &LinW, gs: &[TreeG], s: usize) -> Result<()> {
        let v = self.vf.as_ref().unwrap();
        let tr = v.tree.as_ref().unwrap();
        self.vqmv(enc, &w.qkvz, 0, Arg::from(&v.mixed), Arg::from(&v.qkvz), s)?;
        self.vgemv(enc, &w.ba, Arg::from(&v.mixed), Arg::from(&v.ba), s)?;
        enc.barrier();
        let c = &self.cfg;
        let nvdv = c.lin_nv * c.lin_dv;
        let cd = 2 * c.lin_nk * c.lin_dk + nvdv;
        let (tape, conv_t) = (tr.tape[li].as_ref().unwrap(), tr.conv[li].as_ref().unwrap());
        for g in gs {
            let ls = &g.seq.state[li];
            let r0 = g.r0;
            let args = [
                at(&v.qkvz, r0 * (cd + nvdv) * 2),
                at(&v.ba, r0 * 2 * c.lin_nv * 2),
                Arg::from(&ls.conv.as_ref().unwrap()[g.par]),
                self.wa(w.conv_w),
                self.wa(w.alog),
                self.wa(w.dtb),
                self.wa(w.nw),
                Arg::from(ls.st.as_ref().unwrap()),
                Arg::from(&self.act.dprm),
                self.vprm(r0),
                at(&v.hout, r0 * nvdv * 2),
                at(tape, r0 * c.lin_nv * (c.lin_dk + c.lin_dv + 2) * 4),
                at(conv_t, r0 * (c.conv_k - 1) * cd * 2),
            ];
            self.vd(enc, "deltanet_step_tree", &t_vdelta(g.n), &args, [NV * 1024, 1, 1], [1024, 1, 1])?;
        }
        enc.barrier();
        self.vinject(enc, &w.out, Arg::from(&v.hout), s)?;
        enc.barrier();
        Ok(())
    }
}

/// The same operation for the rows of a prefill chunk ([`Prefill`](crate::qwen4::run::chunk::Prefill)).
pub(crate) mod prefill {

    use crate::device::gpu::{Arg, Buffer, Result};
    use crate::qwen4::run::chunk::dims::*;
    use crate::qwen4::run::chunk::*;
    use crate::qwen4::specs::prefill::*;

    impl Prefill {
        /// The delta rule of rows 0..s: c.q, c.k, c.v, c.g, c.beta -> c.yd, `state` updated. Large chunks go in steps of 32
        /// rows (whole steps are read), small ones in one kernel.
        pub fn delta_rule(&self, enc: &dyn Enc, s: usize, state: &Buffer, c: &ChunkBuffers) -> Result<()> {
            let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
            if !self.is_large(s) {
                enc.dispatch(
                    self.pipe(&DELTANET_CHUNK_PREFILL_NAX, &[dk, dv, nk, nv, 16]),
                    &[a(&c.q), a(&c.k), a(&c.v), a(&c.g), a(&c.beta), a(state), prm(c, slot::S), a(&c.yd), a(state)],
                    [32, DV / 16, NV],
                    [32, 4, 1],
                )?;
            } else {
                enc.dispatch(
                    self.pipe(&DELTANET_SCAN_PREP_PREFILL_NAX, &[dk, nk, nv]),
                    &[a(&c.q), a(&c.k), a(&c.g), a(&c.beta), prm(c, slot::S), a(&c.gpre)],
                    [32, s.div_ceil(32), NV],
                    [32, 1, 1],
                )?;
                enc.barrier();
                enc.dispatch(
                    self.pipe(&DELTANET_SCAN_PREFILL_NAX, &[dk, dv, nk, nv]),
                    &[a(&c.q), a(&c.k), a(&c.v), a(&c.gpre), a(state), prm(c, slot::S), a(&c.yd), a(state)],
                    [128 * DV / 32, NV, 1],
                    [128, 1, 1],
                )?;
            }
            Ok(())
        }

        /// DeltaNet mixer of rows 0..s: c.m -> c.y (state and conv state updated).
        pub fn deltanet(&self, enc: &dyn Enc, l: &LinLayer, s: usize, c: &ChunkBuffers) -> Result<()> {
            let (nk, nv, dk, dv) = (NK as i64, NV as i64, DK as i64, DV as i64);
            self.linear_q8(enc, c, s, a(&c.m), l.qkvz, a(&c.qkvz))?;
            self.linear_f16(enc, c, s, a(&c.m), l.ba, a(&c.ba))?;
            enc.barrier();
            let fp = |i: usize| Arg { buf: &c.fprm, offset: i * 4 };
            enc.dispatch(
                self.pipe(&DELTANET_PREP_PREFILL, &[nk, nv, dk, dv]),
                &[
                    a(&c.qkvz),
                    a(&c.ba),
                    a(l.conv_in),
                    l.conv_w,
                    l.alog,
                    l.dtb,
                    prm(c, slot::S),
                    fp(0),
                    a(&c.q),
                    a(&c.k),
                    a(&c.v),
                    a(&c.g),
                    a(&c.beta),
                    a(l.conv_out),
                ],
                [s * 1024, 1, 1],
                [1024, 1, 1],
            )?;
            enc.barrier();
            self.delta_rule(enc, s, l.state, c)?;
            enc.barrier();
            enc.dispatch(
                self.pipe(&DELTANET_OUT_PREFILL, &[nk, nv, dk, dv]),
                &[a(&c.yd), a(&c.qkvz), l.nw, prm(c, slot::S), fp(2), a(&c.hout)],
                [32, NV, s],
                [32, 1, 1],
            )?;
            enc.barrier();
            self.linear_q8(enc, c, s, a(&c.hout), l.out, a(&c.y))
        }
    }
}
