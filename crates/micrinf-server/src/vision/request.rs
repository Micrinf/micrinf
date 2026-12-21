//! The images a request carries: OpenAI `image_url` parts (only `data:` URLs) and Anthropic `image` blocks (base64).
//! The server never fetches an address a request names.
use base64::Engine;
use micrinf_engine_common::vision::ImageLimits;
use serde_json::Value;

/// How a model sizes an image: Qwen4 by a range of pixels, Muse Glimmer by the most rows (tokens) one image may give.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sizing {
    Pixels(ImageLimits),
    Rows(usize),
}

/// The most rows (tokens) one image gives Muse Glimmer's prompt (the model's own limit is 4,096: an image of that size
/// takes the tower 16 s). At 1,280 rows ten-pixel digits were misread (7 of 10), at 2,560 all were right; it costs 11 to
/// 13 s of the tower. The model's resize only shrinks a picture that is above the limit: a small one stays its own size.
/// One value for the server, the tests and the docs.
pub const MUSE_IMAGE_ROWS: usize = 2560;

/// What images a request may carry, and what is done to them. A server whose model has a vision part has one of these
/// (`Config::vision`); without, images stay "[image omitted]".
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisionConfig {
    /// what an image is resized into
    pub sizing: Sizing,
    /// images in one request
    pub max_images: usize,
    /// bytes of one image file
    pub max_image_bytes: usize,
}

/// Images in one request.
pub const MAX_IMAGES: usize = 32;
/// Bytes of one image file (the request body is limited as a whole too).
pub const MAX_IMAGE_BYTES: usize = 16 << 20;

impl Default for VisionConfig {
    fn default() -> Self {
        VisionConfig {
            sizing: Sizing::Pixels(ImageLimits::default()),
            max_images: MAX_IMAGES,
            max_image_bytes: MAX_IMAGE_BYTES,
        }
    }
}

impl VisionConfig {
    /// The configuration of a model family's images.
    pub fn of(family: micrinf_models::Family) -> Self {
        match family {
            micrinf_models::Family::MuseGlimmer => {
                VisionConfig { sizing: Sizing::Rows(MUSE_IMAGE_ROWS), ..Default::default() }
            }
            _ => Self::default(),
        }
    }
}

/// The images found while a request is mapped to template messages: their file bytes, in the order of the prompt.
#[derive(Debug, Default)]
pub struct Images<'a> {
    pub cfg: Option<&'a VisionConfig>,
    pub found: Vec<Vec<u8>>,
}

impl<'a> Images<'a> {
    pub fn new(cfg: Option<&'a VisionConfig>) -> Self {
        Images { cfg, found: Vec::new() }
    }

    /// Whether images are taken into the prompt (else they are replaced by a text placeholder).
    pub fn on(&self) -> bool {
        self.cfg.is_some()
    }

    /// Adds an image file; refused above the request's limit.
    pub fn add(&mut self, bytes: Vec<u8>) -> Result<(), String> {
        let max = self.cfg.map_or(0, |c| c.max_images);
        if self.found.len() >= max {
            return Err(format!("a request may carry at most {max} images"));
        }
        self.found.push(bytes);
        Ok(())
    }
}

const REMOTE: &str = "remote URLs are not fetched: send the image as a base64 `data:` URL";

/// The bytes of a `data:[<media type>];base64,<data>` URL. Anything else is refused: a remote address with a message
/// of its own (the server does not fetch).
pub fn data_url_bytes(url: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let url = url.trim();
    let Some(rest) = url.get(..5).filter(|p| p.eq_ignore_ascii_case("data:")).map(|_| &url[5..]) else {
        let scheme = url.split_once(':').map(|(s, _)| s.to_ascii_lowercase()).unwrap_or_default();
        return Err(match scheme.as_str() {
            "http" | "https" | "ftp" | "s3" | "gs" => REMOTE.to_string(),
            "file" => "local files are not read: send the image as a base64 `data:` URL".to_string(),
            _ => "image URL: only `data:` URLs are accepted".to_string(),
        });
    };
    let (head, data) = rest.split_once(',').ok_or("image data URL: no `,` before the data")?;
    if !head.to_ascii_lowercase().ends_with(";base64") {
        return Err("image data URL: only base64 data is accepted".into());
    }
    base64_bytes(data, max_bytes)
}

/// Decodes base64 (standard alphabet, padding optional, whitespace ignored) after checking the size.
pub fn base64_bytes(data: &str, max_bytes: usize) -> Result<Vec<u8>, String> {
    let text: String = data.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if text.len() / 4 * 3 > max_bytes + 3 {
        return Err(format!("image: larger than {} MiB", max_bytes >> 20));
    }
    let trimmed = text.trim_end_matches('=');
    let bytes = base64::engine::general_purpose::STANDARD_NO_PAD
        .decode(trimmed)
        .map_err(|e| format!("image: invalid base64: {e}"))?;
    if bytes.len() > max_bytes {
        return Err(format!("image: larger than {} MiB", max_bytes >> 20));
    }
    if bytes.is_empty() {
        return Err("image: empty".into());
    }
    Ok(bytes)
}

/// The file of an OpenAI content part `image_url` (`{"image_url": {"url": ...}}` or `{"image_url": "<url>"}`, also the
/// `input_image` form of the Responses API).
pub fn openai_image(part: &Value, max_bytes: usize) -> Result<Vec<u8>, String> {
    let field = part.get("image_url").or_else(|| part.get("image"));
    let url = match field {
        Some(Value::String(s)) => s.as_str(),
        Some(o) => o.get("url").and_then(|u| u.as_str()).ok_or("image_url: `url` is required")?,
        None => return Err("image_url: `image_url.url` is required".into()),
    };
    data_url_bytes(url, max_bytes)
}

/// The file of an Anthropic `image` block: `{"source": {"type": "base64", "media_type": ..., "data": ...}}`. A `url`
/// source is refused.
pub fn anthropic_image(block: &Value, max_bytes: usize) -> Result<Vec<u8>, String> {
    let src = block.get("source").ok_or("image: `source` is required")?;
    match src.get("type").and_then(|t| t.as_str()) {
        Some("base64") => {
            let data = src.get("data").and_then(|d| d.as_str()).ok_or("image: `source.data` is required")?;
            base64_bytes(data, max_bytes)
        }
        Some("url") => Err(REMOTE.replace("`data:` URL", "base64 `source`")),
        other => Err(format!("image: source type {other:?} is not supported (only base64)")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    const PNG_B64: &str = "iVBORw0KGgo=";

    #[test]
    fn data_urls() {
        let ok = data_url_bytes(&format!("data:image/png;base64,{PNG_B64}"), 100).unwrap();
        assert_eq!(&ok[..4], b"\x89PNG");
        // padding optional, whitespace ignored, the scheme in any case
        assert_eq!(data_url_bytes("DATA:image/png;BASE64,iVBO\nRw0K Ggo", 100).unwrap(), ok);
        for (url, want) in [
            ("https://example.com/a.png", "not fetched"),
            ("http://127.0.0.1:8484/x", "not fetched"),
            ("file:///etc/passwd", "not read"),
            ("/tmp/a.png", "only `data:`"),
            ("data:image/png,abc", "base64"),
            ("data:image/png;base64", "no `,`"),
            ("data:image/png;base64,@@@@", "base64"),
            ("data:image/png;base64,", "empty"),
        ] {
            let e = data_url_bytes(url, 100).unwrap_err();
            assert!(e.contains(want), "{url}: {e}");
        }
        let e = data_url_bytes(&format!("data:image/png;base64,{}", "AAAA".repeat(100)), 100).unwrap_err();
        assert!(e.contains("larger than"), "{e}");
    }

    #[test]
    fn openai_and_anthropic_forms() {
        let url = format!("data:image/png;base64,{PNG_B64}");
        let want = data_url_bytes(&url, 100).unwrap();
        assert_eq!(
            openai_image(&json!({"type": "image_url", "image_url": {"url": url, "detail": "low"}}), 100),
            Ok(want.clone())
        );
        assert_eq!(openai_image(&json!({"type": "input_image", "image_url": url}), 100), Ok(want.clone()));
        assert!(openai_image(&json!({"type": "image_url", "image_url": {"url": "https://x/y.png"}}), 100).is_err());
        assert!(openai_image(&json!({"type": "image_url"}), 100).is_err());
        let b = json!({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG_B64}});
        assert_eq!(anthropic_image(&b, 100), Ok(want));
        let e = anthropic_image(&json!({"type": "image", "source": {"type": "url", "url": "https://x/y.png"}}), 100)
            .unwrap_err();
        assert!(e.contains("not fetched"), "{e}");
        assert!(anthropic_image(&json!({"type": "image", "source": {"type": "file", "file_id": "f"}}), 100).is_err());
        assert!(anthropic_image(&json!({"type": "image"}), 100).is_err());
    }

    #[test]
    fn at_most_so_many_images() {
        let cfg = VisionConfig { max_images: 2, ..Default::default() };
        let mut im = Images::new(Some(&cfg));
        im.add(vec![1]).unwrap();
        im.add(vec![2]).unwrap();
        assert!(im.add(vec![3]).unwrap_err().contains("at most 2"));
        assert!(!Images::new(None).on());
    }
}
