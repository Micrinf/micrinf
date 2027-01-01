//! The GPU as the Muse engine uses it: the device with Muse's kernels ([`crate::device::kernels::muse_fatbin`]), the main
//! stream and three side streams (the products of one input run side by side: q / k / v / gate, MLP gate / up), and
//! launches by kernel name.
use crate::cuda::{launch, Cuda, Event, Stream};
use crate::util::Result;

pub struct Gpu {
    pub cuda: Cuda,
    /// programmatic dependent launch as it was before (restored on drop: Qwen4's kernels use it)
    pdl: bool,
    /// side streams 1..3 (stream 0 is `cuda.stream`)
    side: [Stream; 3],
    forked: Event,
    joined: [Event; 3],
}

impl Gpu {
    pub fn open() -> Result<Gpu> {
        let cuda = Cuda::with_kernels(crate::device::kernels::muse_fatbin())?;
        // (the Muse kernels do not wait on griddepcontrol: no programmatic dependent launch while they run)
        let pdl = crate::cuda::set_pdl(false);
        Ok(Gpu {
            cuda,
            pdl,
            side: [Stream::new()?, Stream::new()?, Stream::new()?],
            forked: Event::ordering()?,
            joined: [Event::ordering()?, Event::ordering()?, Event::ordering()?],
        })
    }

    /// Stream `i` (0: the main one).
    pub fn stream(&self, i: usize) -> &Stream {
        if i == 0 {
            &self.cuda.stream
        } else {
            &self.side[i - 1]
        }
    }

    /// Launches kernel `name` with parameter struct `p` on stream `s`.
    pub fn run<P: Copy>(&self, name: &str, grid: [u32; 3], block: u32, smem: u32, s: usize, p: &P) -> Result<()> {
        let f = self.cuda.func(name)?;
        launch(f, grid, [block, 1, 1], smem, self.stream(s), p)
    }

    /// Side streams 1..=n wait for what the main stream has queued.
    pub fn fork(&self, n: usize) -> Result<()> {
        self.forked.record(&self.cuda.stream)?;
        for s in &self.side[..n] {
            s.wait(&self.forked)?;
        }
        Ok(())
    }

    /// The main stream waits for side streams 1..=n.
    pub fn join(&self, n: usize) -> Result<()> {
        for (s, e) in self.side[..n].iter().zip(&self.joined) {
            e.record(s)?;
            self.cuda.stream.wait(e)?;
        }
        Ok(())
    }

    pub fn sync(&self) -> Result<()> {
        self.cuda.stream.sync()
    }

    /// Streaming multiprocessors of the GPU.
    pub fn sms(&self) -> usize {
        self.cuda.sms.max(1) as usize
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        crate::cuda::set_pdl(self.pdl);
    }
}
