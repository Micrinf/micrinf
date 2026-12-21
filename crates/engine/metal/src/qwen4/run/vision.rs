//! Image input in the engine: the images of a sequence (where their pads are, so that the language model's rotary
//! positions follow), the rows the vision tower made for them, and where they replace the embeddings of the pads.
use super::*;
use crate::qwen4::vision::ImageRows;
use micrinf_engine_common::vision::{Grid, ImageSource};

impl Engine {
    /// The folder of the model's vision tower, if it has one.
    pub fn vision_dir(&self) -> Option<&std::path::Path> {
        self.vision_dir.as_deref()
    }

    /// Whether the selected sequence holds images (it then decodes plainly: no speculation).
    pub fn has_images(&self) -> bool {
        !self.rope.is_empty()
    }

    /// The rows kept for the image with `digest`, if any (it is then the most recently used).
    pub fn cached_rows(&mut self, digest: &[u8; 32]) -> Option<ImageRows> {
        self.rows_cache.get(digest)
    }

    /// Loads the vision tower (about 0.9 GB of weights; the caller keeps it in `self.tower` and drops it when no
    /// sequence has images left to make).
    pub(crate) fn open_tower(&self) -> Result<crate::qwen4::vision::Tower> {
        let dir = self.vision_dir().ok_or_else(|| Error("this model has no vision tower (no vision folder)".into()))?;
        crate::qwen4::vision::Tower::open(&self.gpu, dir)
    }

    /// The rows of one image from `tower`: its patches are made now and dropped after, and the rows go to the cache at
    /// once (a request that is stopped later does not repeat them).
    pub fn make_rows(&mut self, im: &ImageSource) -> Result<ImageRows> {
        let t = Instant::now();
        let tower = self.tower.as_ref().ok_or_else(|| Error("the vision tower is not loaded".into()))?;
        let rows = tower.run(&im.patches()?)?;
        self.rows_cache.put(im.digest, rows.clone(), rows.buf.len());
        eprintln!(
            "vision tower: image of {} patches in {:.2} s; {} images ({} MB) kept",
            im.grid.patches(),
            t.elapsed().as_secs_f64(),
            self.rows_cache.images(),
            self.rows_cache.bytes() >> 20
        );
        Ok(rows)
    }

    /// Registers the images of a prompt `ids` that will be appended to the selected sequence
    /// ([`ImageSpans::add_prompt`]). Returns the sequence index of each image's first pad. Nothing changes on an error.
    pub fn add_images(&mut self, ids: &[u32], images: &[(Grid, usize)]) -> Result<Vec<usize>> {
        let pos = self.pos;
        self.rope.add_prompt(pos, ids, images)
    }

    /// The last index (within `pos .. pos + s`) of a token that has an image row due.
    pub(crate) fn last_image_row(&self, pos: usize, s: usize) -> Option<usize> {
        self.vis
            .iter()
            .filter(|(start, rows)| *start < pos + s && start + rows.rows > pos)
            .map(|(start, rows)| (start + rows.rows).min(pos + s) - 1 - pos)
            .max()
    }

    /// The image rows [`Engine::prefill`] puts at the pads' positions: (sequence index of the first pad, rows).
    pub fn set_image_rows(&mut self, rows: Vec<(usize, ImageRows)>) {
        self.vis = rows;
    }

    /// Copies the image rows over the embeddings `emb` of the tokens at `pos .. pos + s`.
    pub(crate) fn patch_image_rows(&self, emb: &mut [u16], pos: usize, s: usize) {
        for (start, rows) in &self.vis {
            let (a, b) = ((*start).max(pos), (start + rows.rows).min(pos + s));
            if a >= b {
                continue;
            }
            // SAFETY: the GPU is idle between chunks and the tower's pass has completed
            let src = unsafe { rows.buf.as_slice::<u16>() };
            let w = crate::qwen4::vision::OUT_H;
            for p in a..b {
                let (r, d) = (p - start, p - pos);
                emb[d * H..(d + 1) * H].copy_from_slice(&src[r * w..(r + 1) * w]);
            }
        }
    }

    /// Whether image rows are due at one of `pos .. pos + s` (those tokens cannot run as decode steps).
    pub(crate) fn images_in(&self, pos: usize, s: usize) -> bool {
        self.vis.iter().any(|(start, rows)| micrinf_engine_common::vision::rows_in(*start, rows.rows, pos, s))
    }
}
