//! PNG and JPEG bytes -> 8-bit RGB pixels. Pure Rust decoders (`png`, `zune-jpeg`); the size is read from the header
//! and checked against the limit before any pixel buffer is allocated.
use anyhow::{anyhow, bail, Result};

/// The largest image, in pixels, that is decoded (the resize reads the whole image; larger photos are refused rather
/// than allocated).
pub const MAX_DECODED_PIXELS: usize = 48 * 1024 * 1024;

/// A decoded image: `data` is `height` rows of `width` RGB pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rgb {
    pub width: usize,
    pub height: usize,
    pub data: Vec<u8>,
}

/// The image formats that are accepted.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
}

impl Format {
    /// From the first bytes of the file (not from a name or a media type that the request claims).
    pub fn sniff(bytes: &[u8]) -> Option<Format> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some(Format::Png)
        } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Format::Jpeg)
        } else {
            None
        }
    }
}

/// Decodes a PNG or JPEG file. Alpha is dropped (as the original model's image reading does), 16-bit values are cut
/// to 8 bits, grey and palette images become RGB. The orientation flag of JPEG (EXIF) is not applied.
pub fn decode_image(bytes: &[u8]) -> Result<Rgb> {
    match Format::sniff(bytes) {
        Some(Format::Png) => decode_png(bytes),
        Some(Format::Jpeg) => decode_jpeg(bytes),
        None => bail!("image: only PNG and JPEG are supported"),
    }
}

/// The pixel size (width, height) of a PNG or JPEG file from its header, without decoding the pixels.
pub fn image_size(bytes: &[u8]) -> Result<(usize, usize)> {
    let (w, h) = match Format::sniff(bytes) {
        Some(Format::Png) => {
            let reader = png::Decoder::new(std::io::Cursor::new(bytes))
                .read_info()
                .map_err(|e| anyhow!("image: invalid PNG: {e}"))?;
            (reader.info().width as usize, reader.info().height as usize)
        }
        Some(Format::Jpeg) => {
            use zune_core::bytestream::ZCursor;
            let mut decoder = zune_jpeg::JpegDecoder::new_with_options(
                ZCursor::new(bytes),
                zune_core::options::DecoderOptions::default().set_max_width(65_535).set_max_height(65_535),
            );
            decoder.decode_headers().map_err(|e| anyhow!("image: invalid JPEG: {e:?}"))?;
            decoder.output_dimensions().ok_or_else(|| anyhow!("image: invalid JPEG: no size"))?
        }
        None => bail!("image: only PNG and JPEG are supported"),
    };
    check_size(w, h)?;
    Ok((w, h))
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

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(name: &str) -> Vec<u8> {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
        std::fs::read(dir.join(name)).unwrap_or_else(|e| panic!("{name}: {e}"))
    }

    /// PNG decoding is exact: the pixels PIL reads from the same file.
    #[test]
    fn png_variants_decode_to_the_pixels_pil_reads() {
        for name in ["rgb", "rgba", "gray", "graya", "palette", "gray16"] {
            let img = decode_image(&fixture(&format!("{name}.png"))).unwrap();
            assert_eq!((img.width, img.height), (24, 16), "{name}");
            assert_eq!(img.data, fixture(&format!("{name}.rgb")), "{name}");
        }
    }

    /// JPEG decoders differ by a level or two in the inverse transform and the colour conversion.
    #[test]
    fn jpeg_variants_decode_close_to_the_pixels_pil_reads() {
        for name in ["baseline", "progressive", "subsampled", "grayjpeg"] {
            let img = decode_image(&fixture(&format!("{name}.jpg"))).unwrap();
            assert_eq!((img.width, img.height), (24, 16), "{name}");
            let want = fixture(&format!("{name}.rgb"));
            assert_eq!(img.data.len(), want.len());
            let worst = img.data.iter().zip(&want).map(|(a, b)| (*a as i32 - *b as i32).abs()).max().unwrap();
            // chroma upsampling (a smooth gradient with subsampled colour) differs most between decoders
            assert!(worst <= if name == "subsampled" { 12 } else { 4 }, "{name}: differs by {worst}");
        }
    }

    #[test]
    fn the_size_is_read_from_the_header() {
        for name in ["rgb.png", "palette.png", "gray16.png", "baseline.jpg", "progressive.jpg", "grayjpeg.jpg"] {
            assert_eq!(image_size(&fixture(name)).unwrap(), (24, 16), "{name}");
        }
        assert!(image_size(b"GIF89a....").is_err());
        let mut png = fixture("rgb.png");
        png[16..20].copy_from_slice(&30_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&30_000u32.to_be_bytes());
        assert!(image_size(&png).is_err());
    }

    #[test]
    fn other_data_is_refused() {
        assert!(decode_image(b"GIF89a....").is_err());
        assert!(decode_image(b"").is_err());
        let mut png = fixture("rgb.png");
        png.truncate(png.len() / 2);
        assert!(decode_image(&png).unwrap_err().to_string().contains("PNG"));
        let mut jpg = fixture("baseline.jpg");
        jpg.truncate(40);
        assert!(decode_image(&jpg).is_err());
        assert_eq!(Format::sniff(&fixture("rgb.png")), Some(Format::Png));
        assert_eq!(Format::sniff(&fixture("baseline.jpg")), Some(Format::Jpeg));
    }

    /// A header that promises more pixels than the limit is refused before the pixels are allocated.
    #[test]
    fn a_huge_picture_is_refused_from_its_header() {
        let mut png = fixture("rgb.png");
        // IHDR: width at byte 16..20, height at 20..24 (the CRC is not checked before the size is)
        png[16..20].copy_from_slice(&30_000u32.to_be_bytes());
        png[20..24].copy_from_slice(&30_000u32.to_be_bytes());
        let e = decode_image(&png).unwrap_err().to_string();
        assert!(e.contains("limit") || e.contains("PNG"), "{e}");
    }
}
