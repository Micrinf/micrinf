//! Images in a prompt: what the vision tower gets, and how the prompt's token list tells two images apart.
//!
//! The chat template renders an image as `<|vision_start|><|image_pad|><|vision_end|>`, one pad; the prompt then holds
//! as many pads as the image has rows (`Grid::pads`). The prefix cache, the saved states and the scheduler compare
//! token lists, and the pads of two images of the same size are the same token: a prompt with the second image would
//! reuse the cache of the first. So in the token list of a job each pad is an **image key**: an id above every token
//! (bit 31 set) taken from the SHA-256 digest of the image (its file bytes and the resize limits) and the pad's index.
//! Two images never share a key (up to 31 bits), the same image at the same place does, so a request that repeats an
//! image reuses the cached state, up to any pad of it. [`real_id`] turns a key back into the pad token for the model.
use std::sync::Arc;

use micrinf_engine_common::vision::muse_image;
use micrinf_engine_common::vision::{Grid, ImageSource, Patches};
use sha2::{Digest, Sha256};

use super::prepare_bytes;
use super::request::Sizing;
use crate::text::dialect::ImageTokens;

/// Set in every image key (and in no token id).
pub const KEY_BIT: u32 = 1 << 31;

/// Whether `id` is an image key.
pub fn is_key(id: u32) -> bool {
    id & KEY_BIT != 0
}

/// The token the model sees for `id`: the image `pad` for a key, else `id`.
pub fn real_id(id: u32, pad: u32) -> u32 {
    if is_key(id) {
        pad
    } else {
        id
    }
}

/// A prompt's token ids with the image keys replaced by the pad token.
pub fn real_ids(ids: &[u32], pad: u32) -> std::borrow::Cow<'_, [u32]> {
    if ids.iter().any(|&i| is_key(i)) {
        ids.iter().map(|&i| real_id(i, pad)).collect::<Vec<_>>().into()
    } else {
        ids.into()
    }
}

/// An image of a prompt. Only its header is read when the request arrives (size, grid, keys); the pixels are decoded
/// when the engine needs the tower's rows for it (`source`), so an image whose rows are known, or whose pads are all
/// in a reused prefix, is never decoded.
#[derive(Debug)]
pub struct PromptImage {
    /// SHA-256 of the file bytes and the limits
    pub digest: [u8; 32],
    pub grid: Grid,
    /// the key of each pad, in the order of the rows the tower produces
    pub keys: Vec<u32>,
    bytes: Arc<Vec<u8>>,
    sizing: Sizing,
}

impl PromptImage {
    /// Reads the header of an image file.
    pub fn from_bytes(bytes: &[u8], sizing: Sizing) -> anyhow::Result<PromptImage> {
        Self::from_vec(bytes.to_vec(), sizing)
    }

    /// [`PromptImage::from_bytes`] for a file the caller gives up.
    pub fn from_vec(bytes: Vec<u8>, sizing: Sizing) -> anyhow::Result<PromptImage> {
        let (w, h) = super::decode::image_size(&bytes)?;
        let grid = match sizing {
            Sizing::Pixels(limits) => {
                let (rh, rw) =
                    micrinf_engine_common::vision::smart_resize(h, w, limits).map_err(|e| anyhow::anyhow!("{e}"))?;
                Grid::of_pixels(rh, rw)
            }
            // (patches of 14 pixels, 2 x 2 of them one row: the grid counts patches like Qwen4's)
            Sizing::Rows(most) => {
                let (rh, rw) = muse_image::smart_resize(h, w, most).map_err(|e| anyhow::anyhow!("{e}"))?;
                Grid { h: rh / muse_image::PATCH, w: rw / muse_image::PATCH }
            }
        };
        let digest = digest_of(&bytes, sizing);
        let keys = (0..grid.pads()).map(|i| key(&digest, i)).collect();
        Ok(PromptImage { digest, grid, keys, bytes: Arc::new(bytes), sizing })
    }

    /// Pads (rows for the language model) this image has.
    pub fn pads(&self) -> usize {
        self.keys.len()
    }

    /// Decodes, resizes and cuts the image into patches (one image's worth of memory, made when asked for).
    pub fn patches(&self) -> anyhow::Result<Patches> {
        prepare(&self.bytes, self.sizing)
    }

    /// What the engine gets: the digest and grid now, the patches when it asks.
    pub fn source(&self) -> Arc<ImageSource> {
        let (bytes, sizing) = (self.bytes.clone(), self.sizing);
        Arc::new(ImageSource::new(self.digest, self.grid, move || {
            prepare(&bytes, sizing).map_err(|e| micrinf_engine_common::Error(format!("{e:#}")))
        }))
    }
}

/// An image file as the model's tower takes it.
///
/// Muse Glimmer's patches are in the order `muse_image` gives them (patch by patch in raster order, one frame); the
/// engine's join of its tower says if it wants another.
fn prepare(bytes: &[u8], sizing: Sizing) -> anyhow::Result<Patches> {
    match sizing {
        Sizing::Pixels(limits) => Ok(prepare_bytes(bytes, limits)?.patches),
        Sizing::Rows(most) => {
            let img = super::decode::decode_image(bytes)?;
            let p = muse_image::prepare_image(&img.data, img.height, img.width, most)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            Ok(Patches { grid: Grid { h: p.grid.h, w: p.grid.w }, temporal: 1, data: p.data })
        }
    }
}

/// The digest an image is known by: its file and what is done to it (a change of the sizing is another image).
pub fn digest_of(bytes: &[u8], sizing: Sizing) -> [u8; 32] {
    let mut h = Sha256::new();
    match sizing {
        Sizing::Pixels(limits) => {
            h.update(b"micrinf-image-v1");
            h.update((limits.min_pixels as u64).to_le_bytes());
            h.update((limits.max_pixels as u64).to_le_bytes());
        }
        Sizing::Rows(most) => {
            h.update(b"micrinf-image-muse-v1");
            h.update((most as u64).to_le_bytes());
        }
    }
    h.update(bytes);
    h.finalize().into()
}

/// The key of pad `index` of the image with `digest`.
pub fn key(digest: &[u8; 32], index: usize) -> u32 {
    let mut h = Sha256::new();
    h.update(digest);
    h.update((index as u64).to_le_bytes());
    let d = h.finalize();
    KEY_BIT | (u32::from_le_bytes([d[0], d[1], d[2], d[3]]) & !KEY_BIT)
}

/// Replaces each single image pad of `ids` (what the template rendered) by the keys of the images, in order, with the
/// tokens that wrap them when the template does not write those. The number of pads must be the number of images: a
/// pad the user typed into their text is a mismatch, not an image.
pub fn expand_pads(ids: &[u32], images: &[Arc<PromptImage>], tokens: ImageTokens) -> Result<Vec<u32>, String> {
    let n = ids.iter().filter(|&&i| i == tokens.pad).count();
    if n != images.len() {
        return Err(format!(
            "the prompt has {n} image placeholders for {} images (is the image token in the text?)",
            images.len()
        ));
    }
    let mut out = Vec::with_capacity(ids.len() + images.iter().map(|i| i.pads()).sum::<usize>());
    let mut next = images.iter();
    for &id in ids {
        if id == tokens.pad {
            out.extend(tokens.wrap.map(|w| w.0));
            out.extend_from_slice(&next.next().expect("counted").keys);
            out.extend(tokens.wrap.map(|w| w.1));
        } else {
            out.push(id);
        }
    }
    Ok(out)
}

/// The images of a request (their files) in the prompt `ids` the template rendered: the token ids with the images' keys
/// (as many pads as each image has rows, [`expand_pads`]), and the images.
pub fn attach(
    files: Vec<Vec<u8>>,
    sizing: Sizing,
    tokens: ImageTokens,
    ids: &[u32],
) -> Result<(Vec<u32>, Vec<Arc<PromptImage>>), String> {
    let images = files
        .into_iter()
        .enumerate()
        .map(|(i, f)| PromptImage::from_vec(f, sizing).map(Arc::new).map_err(|e| format!("image {}: {e:#}", i + 1)))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((expand_pads(ids, &images, tokens)?, images))
}

/// [`attach`] for the server's configuration and dialect (a model without a vision part, or a tokenizer without
/// the image tokens, takes none).
pub fn attach_to(
    cfg: Option<&super::VisionConfig>,
    dialect: &crate::text::dialect::Dialect,
    files: Vec<Vec<u8>>,
    ids: &[u32],
) -> Result<(Vec<u32>, Vec<Arc<PromptImage>>), String> {
    let cfg = cfg.copied().unwrap_or_default();
    let tokens = dialect.image_tokens().ok_or("this model's tokenizer has no image tokens")?;
    attach(files, cfg.sizing, tokens, ids)
}

/// The tokens a reply may have after a prompt with images, which stays in the KV pool of `pool` tokens: a prompt that
/// does not fit it is refused.
pub fn pool_clamp(n_prompt: usize, pool: usize, max_tokens: u64) -> Result<u32, String> {
    if n_prompt >= pool {
        return Err(format!(
            "a prompt with images of {n_prompt} tokens does not fit the context memory ({} tokens at most): images \
             cannot be used beyond it",
            pool.saturating_sub(1)
        ));
    }
    Ok(max_tokens.min((pool - n_prompt) as u64) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use micrinf_engine_common::model::IMAGE_PAD;
    use micrinf_engine_common::vision::ImageLimits;

    fn png(name: &str) -> Vec<u8> {
        std::fs::read(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images").join(name))
            .unwrap()
    }

    #[test]
    fn two_images_of_the_same_size_have_different_keys() {
        let lim = Sizing::Pixels(ImageLimits::default());
        let (a, b) = (
            PromptImage::from_bytes(&png("rgb.png"), lim).unwrap(),
            PromptImage::from_bytes(&png("rgba.png"), lim).unwrap(),
        );
        assert_eq!(a.grid, b.grid);
        assert_eq!(a.pads(), 70);
        assert_ne!(a.digest, b.digest);
        assert!(a.keys.iter().zip(&b.keys).all(|(x, y)| x != y), "no pad key is shared");
        assert!(a.keys.iter().all(|&k| is_key(k)));
        // the same bytes: the same keys; other limits: other keys
        let a2 = PromptImage::from_bytes(&png("rgb.png"), lim).unwrap();
        assert_eq!(a.keys, a2.keys);
        let small = Sizing::Pixels(ImageLimits { min_pixels: 1024, ..ImageLimits::default() });
        assert_ne!(PromptImage::from_bytes(&png("rgb.png"), small).unwrap().digest, a.digest);
        // within an image the keys differ from pad to pad
        let mut k = a.keys.clone();
        k.sort_unstable();
        k.dedup();
        assert_eq!(k.len(), a.keys.len());
    }

    #[test]
    fn pads_are_replaced_in_order() {
        let lim = Sizing::Pixels(ImageLimits { min_pixels: 1024, max_pixels: 1 << 20 });
        let qwen = ImageTokens { pad: IMAGE_PAD, wrap: None };
        let a = Arc::new(PromptImage::from_bytes(&png("rgb.png"), lim).unwrap());
        let b = Arc::new(PromptImage::from_bytes(&png("baseline.jpg"), lim).unwrap());
        assert_eq!((a.pads(), b.pads()), (2, 2));
        let ids = [5, 248053, IMAGE_PAD, 248054, 6, 248053, IMAGE_PAD, 248054];
        let out = expand_pads(&ids, &[a.clone(), b.clone()], qwen).unwrap();
        assert_eq!(out.len(), ids.len() + 2);
        assert_eq!(&out[2..4], &a.keys[..]);
        assert_eq!(&out[7..9], &b.keys[..]);
        assert_eq!(real_ids(&out, IMAGE_PAD).iter().filter(|&&i| i == IMAGE_PAD).count(), 4);
        assert!(real_ids(&out, IMAGE_PAD).iter().all(|&i| !is_key(i)));
        assert!(expand_pads(&ids, std::slice::from_ref(&a), qwen).is_err());
        assert!(expand_pads(&[1, 2], &[a], qwen).is_err());
        assert_eq!(expand_pads(&[1, 2], &[], qwen).unwrap(), vec![1, 2]);
        assert!(matches!(real_ids(&[1, 2], IMAGE_PAD), std::borrow::Cow::Borrowed(_)));
    }

    /// Muse Glimmer: rows by the most an image may give, the template's one `<|patch|>` becomes
    /// start + the keys + end, and two images of one size still have keys of their own.
    #[test]
    fn muse_images_are_sized_by_rows_and_wrapped() {
        let tokens = ImageTokens { pad: 200092, wrap: Some((200080, 200081)) };
        let rows = Sizing::Rows(crate::vision::request::MUSE_IMAGE_ROWS);
        let (a, b) = (
            Arc::new(PromptImage::from_bytes(&png("rgb.png"), rows).unwrap()),
            Arc::new(PromptImage::from_bytes(&png("rgba.png"), rows).unwrap()),
        );
        // 24 x 16 pixels: patches of 14, so the smallest the model takes is 2 x 2 patches, one row, at least
        // (the model's resize only shrinks: a small picture is not enlarged to the limit)
        assert_eq!(a.pads(), 1, "24 x 16 pixels are one block");
        assert_eq!(a.grid.h * a.grid.w / 4, a.pads());
        assert_ne!(a.keys[0], b.keys[0]);
        let ids = [5, 200092, 6, 200092, 7];
        let out = expand_pads(&ids, &[a.clone(), b.clone()], tokens).unwrap();
        assert_eq!(out.len(), 5 + 4 + a.pads() + b.pads() - 2);
        assert_eq!((out[1], out[2 + a.pads()]), (200080, 200081));
        assert_eq!(&out[2..2 + a.pads()], &a.keys[..]);
        let real = real_ids(&out, tokens.pad);
        assert_eq!(real.iter().filter(|&&i| i == 200092).count(), a.pads() + b.pads());
        // the digest tells another limit apart
        let small = PromptImage::from_bytes(&png("rgb.png"), Sizing::Rows(4)).unwrap();
        assert_ne!(small.digest, a.digest);
        assert!(small.pads() <= 4);
        // the engine gets the patches the grid says
        let src = a.source();
        let p = src.patches().unwrap();
        assert_eq!(p.grid, a.grid);
        assert_eq!(p.data.len(), a.grid.patches() * muse_image::PATCH_VALUES);
    }

    #[test]
    fn images_clamp_the_reply_to_the_pool() {
        assert_eq!(pool_clamp(40_000, 65_536, 32_768), Ok(25_536));
        assert_eq!(pool_clamp(100, 65_536, 50), Ok(50));
        assert!(pool_clamp(65_536, 65_536, 5).unwrap_err().contains("does not fit"));
        assert!(pool_clamp(70_000, 65_536, 5).is_err());
    }
}
