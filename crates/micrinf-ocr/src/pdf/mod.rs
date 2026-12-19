//! PDF input: the pages of a PDF file drawn into RGB pixels by the system's PDF engine (CoreGraphics, macOS only), and
//! the parsing of a page selection (`3-7`, `3,5,9-12`). Other systems get a clear error on opening a PDF.
use crate::image::{Rgb, MAX_DECODED_PIXELS};
use anyhow::{bail, Result};

/// The resolution pages are drawn at unless asked otherwise.
pub const DEFAULT_DPI: f64 = 200.0;
/// The resolution the layout model sees PDF pages at: the original pipeline draws them at scale 2.0 (144 dpi), and
/// the layout is stable at that size (at 200 dpi small-caps headings become formulas, neighbouring boxes overlap).
pub const LAYOUT_DPI: f64 = 144.0;
/// The largest resolution accepted.
pub const MAX_DPI: f64 = 1200.0;

/// Whether `bytes` start like a PDF file (`%PDF-` within the first 1,024 bytes, as readers accept).
pub fn is_pdf(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(1024)].windows(5).any(|w| w == b"%PDF-")
}

/// The pages `spec` selects out of `total`, 1-based, ascending, each once. `spec` is a comma list of `N`, `A-B` and `A-`
/// (to the last page); `None` selects all pages.
pub fn parse_pages(spec: Option<&str>, total: usize) -> Result<Vec<usize>> {
    let Some(spec) = spec else { return Ok((1..=total).collect()) };
    let mut keep = vec![false; total + 1];
    for part in spec.split(',').map(str::trim) {
        let bad = || anyhow::anyhow!("--pages: cannot read `{part}` (use 3, 3-7, 3- or a list such as 3,5,9-12)");
        let (a, b) = match part.split_once('-') {
            Some((a, "")) => (a.trim().parse::<usize>().map_err(|_| bad())?, total),
            Some((a, b)) => {
                (a.trim().parse::<usize>().map_err(|_| bad())?, b.trim().parse::<usize>().map_err(|_| bad())?)
            }
            None => {
                let n = part.parse::<usize>().map_err(|_| bad())?;
                (n, n)
            }
        };
        if a == 0 || b < a {
            return Err(bad());
        }
        if b > total {
            bail!("--pages: page {b} is past the end: the file has {total} page(s)");
        }
        keep[a..=b].fill(true);
    }
    Ok((1..=total).filter(|&i| keep[i]).collect())
}

/// The resolution a page of `width_pt` x `height_pt` points is drawn at when `dpi` is asked: `dpi`, or less when the
/// page would have more pixels than an image may (a very long or large page).
pub fn fit_dpi(width_pt: f64, height_pt: f64, dpi: f64) -> f64 {
    let pixels = width_pt * height_pt * (dpi / 72.0).powi(2);
    if pixels > MAX_DECODED_PIXELS as f64 {
        dpi * (MAX_DECODED_PIXELS as f64 / pixels).sqrt() * 0.999
    } else {
        dpi
    }
}

/// The pixel size of a page of `width_pt` x `height_pt` points at `dpi` (or at [`fit_dpi`] of it).
pub fn pixel_size(width_pt: f64, height_pt: f64, dpi: f64) -> Result<(usize, usize)> {
    let s = fit_dpi(width_pt, height_pt, dpi) / 72.0;
    let (w, h) = ((width_pt * s).round(), (height_pt * s).round());
    if !(w >= 1.0 && h >= 1.0) {
        bail!("PDF: a page without a size ({width_pt} x {height_pt} points)");
    }
    Ok((w as usize, h as usize))
}

pub use imp::Pdf;

#[cfg(target_os = "macos")]
mod imp {
    use super::*;
    use objc2_core_foundation::{CFData, CFRetained, CGPoint, CGRect, CGSize};
    use objc2_core_graphics::{
        CGBitmapContextCreate, CGColorSpace, CGContext, CGDataProvider, CGInterpolationQuality, CGPDFBox,
        CGPDFDocument, CGPDFPage,
    };

    /// `kCGImageAlphaNoneSkipLast`: RGBX, 8 bits each.
    const RGBX: u32 = 5;

    /// An open PDF file.
    pub struct Pdf {
        doc: CFRetained<CGPDFDocument>,
        pages: usize,
    }

    impl Pdf {
        /// Opens the PDF in `bytes`. Errors: not a PDF or damaged, protected by a password, no pages.
        pub fn open(bytes: &[u8]) -> Result<Pdf> {
            if !is_pdf(bytes) {
                bail!("PDF: not a PDF file");
            }
            let data = CFData::from_bytes(bytes);
            let doc = CGDataProvider::with_cf_data(Some(&data))
                .and_then(|p| CGPDFDocument::with_provider(Some(&p)))
                .ok_or_else(|| anyhow::anyhow!("PDF: the file cannot be read (damaged?)"))?;
            if CGPDFDocument::is_encrypted(Some(&doc)) && !CGPDFDocument::is_unlocked(Some(&doc)) {
                // many encrypted files open with the empty password
                // SAFETY: the password is a NUL-terminated C string that outlives the call.
                let ok =
                    unsafe { CGPDFDocument::unlock_with_password(Some(&doc), std::ptr::NonNull::from(c"").cast()) };
                if !ok {
                    bail!("PDF: the file is protected by a password; remove the protection first");
                }
            }
            let pages = CGPDFDocument::number_of_pages(Some(&doc));
            if pages == 0 {
                bail!("PDF: the file has no pages");
            }
            Ok(Pdf { doc, pages })
        }

        pub fn pages(&self) -> usize {
            self.pages
        }

        /// The resolution page `n` is really drawn at when `dpi` is asked: less for a page too large to draw whole.
        pub fn effective_dpi(&self, n: usize, dpi: f64) -> Result<f64> {
            let (w, h) = Self::upright_points(&*self.page(n)?);
            Ok(fit_dpi(w, h, dpi))
        }

        /// The size in pixels of page `n` (1-based) at `dpi`, with the page's rotation applied.
        pub fn page_size(&self, n: usize, dpi: f64) -> Result<(usize, usize)> {
            let page = self.page(n)?;
            let (w, h) = Self::upright_points(&page);
            pixel_size(w, h, dpi)
        }

        fn page(&self, n: usize) -> Result<CFRetained<CGPDFPage>> {
            if n == 0 || n > self.pages {
                bail!("PDF: page {n} does not exist (the file has {} page(s))", self.pages);
            }
            CGPDFDocument::page(Some(&self.doc), n).ok_or_else(|| anyhow::anyhow!("PDF: page {n} cannot be read"))
        }

        /// Width and height of the crop box in points as shown (turned by the page's rotation).
        fn upright_points(page: &CGPDFPage) -> (f64, f64) {
            let r = CGPDFPage::box_rect(Some(page), CGPDFBox::CropBox);
            let (w, h) = (r.size.width.abs(), r.size.height.abs());
            if CGPDFPage::rotation_angle(Some(page)).rem_euclid(180) == 90 {
                (h, w)
            } else {
                (w, h)
            }
        }

        /// Page `n` (1-based) drawn on white at `dpi`: the crop box, turned by the page's rotation.
        pub fn render(&self, n: usize, dpi: f64) -> Result<Rgb> {
            if !(dpi > 0.0 && dpi <= MAX_DPI) {
                bail!("--dpi: between 1 and {MAX_DPI}");
            }
            let page = self.page(n)?;
            let (pw, ph) = Self::upright_points(&page);
            let (w, h) = pixel_size(pw, ph, dpi)?;
            let mut buf = vec![255u8; w * h * 4];
            let space = CGColorSpace::new_device_rgb().ok_or_else(|| anyhow::anyhow!("PDF: no colour space"))?;
            // SAFETY: `buf` holds `h` rows of `w * 4` bytes and outlives `ctx`, which is dropped before `buf` is read.
            let ctx = unsafe { CGBitmapContextCreate(buf.as_mut_ptr().cast(), w, h, 8, w * 4, Some(&space), RGBX) }
                .ok_or_else(|| anyhow::anyhow!("PDF: no drawing surface for {w} x {h} pixels"))?;
            // pixels = points x scale; the page's box is mapped onto a rect of its (upright) size in points, with the
            // page's rotation (the transform only moves and turns: it never scales)
            let scale = w as f64 / pw;
            let surface =
                CGRect { origin: CGPoint { x: 0.0, y: 0.0 }, size: CGSize { width: w as f64, height: h as f64 } };
            let rect = CGRect { origin: CGPoint { x: 0.0, y: 0.0 }, size: CGSize { width: pw, height: ph } };
            let t = CGPDFPage::drawing_transform(Some(&page), CGPDFBox::CropBox, rect, 0, true);
            CGContext::set_rgb_fill_color(Some(&ctx), 1.0, 1.0, 1.0, 1.0);
            CGContext::fill_rect(Some(&ctx), surface);
            CGContext::set_interpolation_quality(Some(&ctx), CGInterpolationQuality::High);
            CGContext::scale_ctm(Some(&ctx), scale, h as f64 / ph);
            CGContext::clip_to_rect(Some(&ctx), rect);
            CGContext::concat_ctm(Some(&ctx), t);
            CGContext::draw_pdf_page(Some(&ctx), Some(&page));
            drop(ctx);
            let mut data = Vec::with_capacity(w * h * 3);
            for px in buf.chunks_exact(4) {
                data.extend_from_slice(&px[..3]);
            }
            Ok(Rgb { width: w, height: h, data })
        }
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use super::*;

    /// PDF input needs the macOS PDF engine.
    pub struct Pdf;

    impl Pdf {
        pub fn open(_bytes: &[u8]) -> Result<Pdf> {
            bail!("PDF input needs macOS (its built-in PDF engine); give images instead")
        }
        pub fn pages(&self) -> usize {
            0
        }
        pub fn page_size(&self, _n: usize, _dpi: f64) -> Result<(usize, usize)> {
            bail!("PDF input needs macOS")
        }
        pub fn render(&self, _n: usize, _dpi: f64) -> Result<Rgb> {
            bail!("PDF input needs macOS")
        }
        pub fn effective_dpi(&self, _n: usize, _dpi: f64) -> Result<f64> {
            bail!("PDF input needs macOS")
        }
    }
}

#[cfg(test)]
mod tests;
