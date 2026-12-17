use micrinf_engine_metal::{
    device::gpu::{Arg, Buffer, Encoder, Gpu, Pipeline, Result},
    specs::{self, b, i, spec},
};

/// The decode attention (16 heads, 2 KV heads of 256): attention_keys_nax in 5 parts and attention_join_gate.
pub struct Attn {
    keys: Pipeline,
    join: Pipeline,
    part: Buffer,
}

impl Attn {
    pub fn new(gpu: &Gpu, cap: usize, sparse: bool, kq: usize, lp: usize) -> Attn {
        let n = |v: usize| i(v as i64);
        let t = [
            ("NH", i(16)),
            ("NKV", i(2)),
            ("D", i(256)),
            ("CAP", n(cap)),
            ("SPARSE", b(sparse)),
            ("KQ", n(kq)),
            ("LP", n(lp)),
            ("SEG", i(5)),
        ];
        let insts = [
            spec("attention_keys_nax").instance(&t, &[]),
            spec("attention_join_gate").instance(&[("D", i(256)), ("SEG", i(5))], &[]),
        ];
        let mut p = specs::build(gpu, &insts).unwrap();
        let (join, keys) = (p.pop().unwrap(), p.pop().unwrap());
        Attn { keys, join, part: gpu.buffer(2 * 5 * (16 + 8 * 256) * 4).unwrap() }
    }

    /// `keys`: q, K, V, tok, prm, scale, page table
    pub fn run(&self, e: &Encoder, keys: [Arg; 7], qg: Arg, og: Arg) -> Result<()> {
        let [q, k, v, tok, prm, sc, pt] = keys;
        let part = Arg::from(&self.part);
        e.dispatch(&self.keys, &[q, k, v, tok, prm, sc, pt, part], [5 * 256, 2, 1], [256, 1, 1])?;
        e.barrier();
        e.dispatch(&self.join, &[part, qg, og], [16 * 64, 1, 1], [64, 1, 1])
    }
}
