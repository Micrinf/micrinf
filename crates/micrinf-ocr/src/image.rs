//! The image side on the CPU: PNG / JPEG bytes -> RGB pixels, and the 800 x 800 bicubic resize that feeds the
//! layout model.
//!
//! The decoders are the ones of the server's image input (`png`, `zune-jpeg`), with the same rules: alpha is
//! dropped, 16-bit values are cut to 8 bits, grey becomes RGB, the EXIF orientation is not applied, the size is
//! checked against a limit before a pixel buffer is allocated.
use anyhow::{anyhow, bail, Result};

/// The largest image, in pixels, that is decoded.
pub const MAX_DECODED_PIXELS: usize = 48 * 1024 * 1024;

/// An 8-bit RGB image: `height` rows of `width` pixels, 3 bytes each.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

impl Rgb {
    pub fn new(width: usize, height: usize, fill: u8) -> Self {
        Rgb { width, height, data: vec![fill; width * height * 3] }
    }

    pub fn pixel(&self, x: usize, y: usize) -> [u8; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    pub fn set(&mut self, x: usize, y: usize, p: [u8; 3]) {
        let i = (y * self.width + x) * 3;
        self.data[i..i + 3].copy_from_slice(&p);
    }
}

fn check_size(width: usize, height: usize) -> Result<()> {
    if width == 0 || height == 0 {
        bail!("image: empty ({width} x {height})");
    }
    if width.saturating_mul(height) > MAX_DECODED_PIXELS {
        bail!("image: {width} x {height} pixels is above the limit of {MAX_DECODED_PIXELS} pixels");
    }
    Ok(())
}

/// Decodes a PNG or JPEG file (the kind is read from the first bytes).
pub fn decode_image(bytes: &[u8]) -> Result<Rgb> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        decode_png(bytes)
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        decode_jpeg(bytes)
    } else {
        bail!("image: only PNG and JPEG are supported")
    }
}

fn decode_png(bytes: &[u8]) -> Result<Rgb> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(bytes));
    decoder.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut reader = decoder.read_info().map_err(|e| anyhow!("image: invalid PNG: {e}"))?;
    let (w, h) = (reader.info().width as usize, reader.info().height as usize);
    check_size(w, h)?;
    let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| anyhow!("image: PNG is too large"))?];
    let frame = reader.next_frame(&mut buf).map_err(|e| anyhow!("image: invalid PNG: {e}"))?;
    let px = &buf[..frame.buffer_size()];
    let (channels, grey) = match frame.color_type {
        png::ColorType::Rgb => (3, false),
        png::ColorType::Rgba => (4, false),
        png::ColorType::Grayscale => (1, true),
        png::ColorType::GrayscaleAlpha => (2, true),
        png::ColorType::Indexed => bail!("image: PNG palette was not expanded"),
    };
    if frame.bit_depth != png::BitDepth::Eight || px.len() != w * h * channels {
        bail!("image: unexpected PNG layout ({:?}, {:?})", frame.color_type, frame.bit_depth);
    }
    let mut data = Vec::with_capacity(w * h * 3);
    for p in px.chunks_exact(channels) {
        if grey {
            data.extend_from_slice(&[p[0]; 3]);
        } else {
            data.extend_from_slice(&p[..3]);
        }
    }
    Ok(Rgb { width: w, height: h, data })
}

fn decode_jpeg(bytes: &[u8]) -> Result<Rgb> {
    use zune_core::bytestream::ZCursor;
    use zune_core::colorspace::ColorSpace;
    use zune_core::options::DecoderOptions;
    let options = DecoderOptions::default()
        .jpeg_set_out_colorspace(ColorSpace::RGB)
        .set_use_unsafe(false)
        .set_max_width(65_535)
        .set_max_height(65_535);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(bytes), options);
    decoder.decode_headers().map_err(|e| anyhow!("image: invalid JPEG: {e:?}"))?;
    let (w, h) = decoder.output_dimensions().ok_or_else(|| anyhow!("image: invalid JPEG: no size"))?;
    check_size(w, h)?;
    let data = decoder.decode().map_err(|e| anyhow!("image: invalid JPEG: {e:?}"))?;
    if data.len() != w * h * 3 {
        bail!("image: unexpected JPEG layout ({} bytes for {w} x {h})", data.len());
    }
    Ok(Rgb { width: w, height: h, data })
}

/// The cubic convolution kernel of PyTorch's `upsample_bicubic2d` (a = -0.75), the one of the reference
/// preprocessing (torchvision, `antialias=False`).
fn cubic(x: f64) -> f64 {
    const A: f64 = -0.75;
    let x = x.abs();
    if x <= 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// Per output index: the four input indices (clamped to the image) and their weights.
fn taps(n_in: usize, n_out: usize) -> Vec<([usize; 4], [f32; 4])> {
    let scale = n_in as f64 / n_out as f64;
    (0..n_out)
        .map(|i| {
            let real = (i as f64 + 0.5) * scale - 0.5;
            let base = real.floor();
            let t = real - base;
            let mut idx = [0usize; 4];
            let mut w = [0f32; 4];
            for k in 0..4 {
                let off = k as f64 - 1.0;
                idx[k] = ((base + off).max(0.0) as usize).min(n_in - 1);
                w[k] = cubic(off - t) as f32;
            }
            (idx, w)
        })
        .collect()
}

/// The input of the layout model: the page squashed to `side` x `side` (aspect ratio not kept) by bicubic
/// interpolation without antialiasing, the result rounded to uint8 and clamped, then scaled by 1/255 (mean 0,
/// standard deviation 1). Planar `3 x side x side` floats in `0..=1`.
///
/// Follows `PPDocLayoutV4ImageProcessor._preprocess` (transformers): resize on float, `round().clamp(0, 255)`.
pub fn layout_input(img: &Rgb, side: usize) -> Vec<f32> {
    let (tx, ty) = (taps(img.width, side), taps(img.height, side));
    let mut out = vec![0f32; 3 * side * side];
    let mut mid = vec![0f32; img.height * side];
    for c in 0..3 {
        for y in 0..img.height {
            for (x, (idx, w)) in tx.iter().enumerate() {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += w[k] * img.data[(y * img.width + idx[k]) * 3 + c] as f32;
                }
                mid[y * side + x] = acc;
            }
        }
        for (y, (idx, w)) in ty.iter().enumerate() {
            for x in 0..side {
                let mut acc = 0f32;
                for k in 0..4 {
                    acc += w[k] * mid[idx[k] * side + x];
                }
                out[(c * side + y) * side + x] = acc.round_ties_even().clamp(0.0, 255.0) / 255.0;
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_sums_to_one() {
        for t in [0.0, 0.25, 0.5, 0.9] {
            let s: f64 = (0..4).map(|k| cubic(k as f64 - 1.0 - t)).sum();
            assert!((s - 1.0).abs() < 1e-12, "{t}: {s}");
        }
    }

    #[test]
    fn flat_image_stays_flat_and_a_ramp_keeps_its_order() {
        let img = Rgb::new(37, 21, 200);
        assert!(layout_input(&img, 16).iter().all(|&v| (v - 200.0 / 255.0).abs() < 1e-6));
        let mut ramp = Rgb::new(64, 8, 0);
        for y in 0..8 {
            for x in 0..64 {
                ramp.set(x, y, [(x * 4) as u8; 3]);
            }
        }
        let r = layout_input(&ramp, 8);
        assert!(r[..8].windows(2).all(|w| w[0] <= w[1]));
    }

    #[test]
    fn rejects_unknown_bytes() {
        assert!(decode_image(b"not an image").is_err());
    }
}
