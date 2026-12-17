//! Image input: decoding of the images a request carries (`decode`), what a request may carry (`request`), and the
//! images of a prompt with the keys that tell them apart in the prefix cache (`prompt`). The numbers (sizes, patches,
//! positions) are in `micrinf_engine_common::vision`.
pub mod decode;
pub mod prompt;
pub mod request;

use anyhow::Result;
use micrinf_engine_common::vision::{prepare_image, Grid, ImageLimits, Patches};

pub use prompt::PromptImage;
pub use request::VisionConfig;

/// An image ready for the vision tower.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedImage {
    pub grid: Grid,
    /// the normalised patches, one frame per patch (the tower folds the two kernel frames of its patch convolution)
    pub patches: Patches,
}

/// PNG or JPEG bytes -> decode, resize within `limits`, normalise, cut into patches.
pub fn prepare_bytes(bytes: &[u8], limits: ImageLimits) -> Result<PreparedImage> {
    let img = decode::decode_image(bytes)?;
    let patches = prepare_image(&img.data, img.height, img.width, limits, 1).map_err(|e| anyhow::anyhow!("{e}"))?;
    Ok(PreparedImage { grid: patches.grid, patches })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_to_patches() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/images");
        let png = std::fs::read(dir.join("rgb.png")).unwrap();
        // 24 x 16 pixels are below the model's minimum: scaled up to 224 x 320 (14 x 20 patches, 70 rows)
        let p = prepare_bytes(&png, ImageLimits::default()).unwrap();
        assert_eq!(p.grid, Grid { h: 14, w: 20 });
        assert_eq!(p.grid.pads(), 70);
        assert_eq!(p.patches.data.len(), 14 * 20 * 768);
        let tiny = ImageLimits { min_pixels: 1024, max_pixels: 1 << 20 };
        assert_eq!(prepare_bytes(&png, tiny).unwrap().grid, Grid { h: 2, w: 4 });
        assert!(prepare_bytes(b"not an image", tiny).is_err());
    }
}
