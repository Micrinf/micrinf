//! JPEG files of the saved document: the page as read and the picture crops.
use crate::image::Rgb;
use anyhow::{anyhow, Result};

/// The longest side of the page image in a saved document.
pub const PAGE_MAX_SIDE: usize = 2000;
/// JPEG quality of the page image and of the crops.
pub const PAGE_QUALITY: u8 = 85;
pub const CROP_QUALITY: u8 = 90;

/// `image` scaled down (area average) so that its longest side is at most `max_side`; a smaller image is returned as
/// it is.
pub fn fit(image: &Rgb, max_side: usize) -> Rgb {
    let longest = image.width.max(image.height);
    if longest <= max_side {
        return image.clone();
    }
    let w = (image.width * max_side / longest).max(1);
    let h = (image.height * max_side / longest).max(1);
    let mut out = Rgb::new(w, h, 0);
    for y in 0..h {
        let (y0, y1) = (y * image.height / h, ((y + 1) * image.height).div_ceil(h).min(image.height));
        for x in 0..w {
            let (x0, x1) = (x * image.width / w, ((x + 1) * image.width).div_ceil(w).min(image.width));
            let mut sum = [0u32; 3];
            for yy in y0..y1.max(y0 + 1) {
                for xx in x0..x1.max(x0 + 1) {
                    let p = image.pixel(xx, yy);
                    for c in 0..3 {
                        sum[c] += p[c] as u32;
                    }
                }
            }
            let n = ((y1.max(y0 + 1) - y0) * (x1.max(x0 + 1) - x0)) as u32;
            out.set(x, y, [(sum[0] / n) as u8, (sum[1] / n) as u8, (sum[2] / n) as u8]);
        }
    }
    out
}

/// The baseline JPEG of `image` at `quality`.
pub fn encode(image: &Rgb, quality: u8) -> Result<Vec<u8>> {
    let (w, h) = (u16::try_from(image.width), u16::try_from(image.height));
    let (Ok(w), Ok(h)) = (w, h) else { return Err(anyhow!("jpeg: {} x {} is too large", image.width, image.height)) };
    let mut out = Vec::new();
    jpeg_encoder::Encoder::new(&mut out, quality)
        .encode(&image.data, w, h, jpeg_encoder::ColorType::Rgb)
        .map_err(|e| anyhow!("jpeg: {e}"))?;
    Ok(out)
}
