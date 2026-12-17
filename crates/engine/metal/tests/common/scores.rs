use micrinf_engine_metal::{
    device::gpu::{Arg, Buffer, Encoder, Gpu, Pipeline, Result},
    specs::{self, b, i, spec},
};

/// The indexer scores of up to 8 query rows (attention_indexer_scores_nax), `groups` score columns, parameter rows `ps`
/// ints apart.
pub struct Scores {
    pipe: Pipeline,
    counts: Buffer,
    groups: usize,
}

impl Scores {
    pub fn new(gpu: &Gpu, groups: usize, ps: usize, lp: usize, tree: bool) -> Scores {
        let n = |v: usize| i(v as i64);
        let t = [("ID", i(128)), ("KG", i(512)), ("PS", n(ps)), ("SS", n(groups)), ("LP", n(lp)), ("TREE", b(tree))];
        let pipe = specs::build(gpu, &[spec("attention_indexer_scores_nax").instance(&t, &[])]).unwrap().pop().unwrap();
        Scores { pipe, counts: gpu.buffer_from(&(0..=8).collect::<Vec<i32>>()).unwrap(), groups }
    }

    /// `keys`: kg, kgt, page table
    #[allow(clippy::too_many_arguments)]
    pub fn run(&self, e: &Encoder, rows: usize, iq: Arg, keys: [Arg; 3], prm: Arg, isq: Arg, sc: Arg) -> Result<()> {
        let [kg, kgt, pt] = keys;
        let nr = Arg { buf: &self.counts, offset: 4 * rows };
        let grid = [self.groups.next_multiple_of(32), 1, 1];
        e.dispatch(&self.pipe, &[iq, kg, kgt, prm, nr, isq, pt, sc], grid, [32, 1, 1])
    }
}
