//! What the reading helper sends back to the app: plain data in a length-limited format that the app parses defensively
//! (every length is checked against a limit before anything is allocated, an unknown tag or a cut-off stream is an error).
//! No other crate code is used here, so the tests of the helper's process can include this file as it is.
//!
//! Stream: the magic `MDH1`, then frames, the last one `END`. A frame is: tag (1 byte), document id (12 bytes, ASCII hex;
//! zeros when none), name length (u16), name, payload length (u64), payload (all little endian).

pub const MAGIC: &[u8; 4] = b"MDH1";
pub const MAX_NAME: usize = 128;
/// Largest payload of one frame: a text file (`sandbox::MAX_TEXT`) or a picture is smaller.
pub const MAX_PAYLOAD: u64 = 64 << 20;
/// Largest total the app accepts from one run.
pub const MAX_TOTAL: u64 = 768 << 20;
/// Frames of one run: a batch of 25 documents with a text, a failure and 400 pictures each, and some to spare.
pub const MAX_FRAMES: usize = 25 * 403 + 50;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tag {
    /// `END`: no more frames.
    End = 0,
    /// `document.json` of the document.
    Json = 1,
    /// `document.md` of the document.
    Markdown = 2,
    /// the name of a usable picture of the document (no payload).
    Picture = 3,
    /// the bytes of picture `name`.
    PictureBytes = 4,
    /// the document (or the picture) could not be read; the payload says why.
    Failed = 5,
}

impl Tag {
    fn from(b: u8) -> Option<Tag> {
        Some(match b {
            0 => Tag::End,
            1 => Tag::Json,
            2 => Tag::Markdown,
            3 => Tag::Picture,
            4 => Tag::PictureBytes,
            5 => Tag::Failed,
            _ => return None,
        })
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    pub tag: Tag,
    pub id: String,
    pub name: String,
    pub payload: Vec<u8>,
}

fn hex_id(id: &str) -> bool {
    id.len() == 12 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

pub fn encode(f: &Frame) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + f.name.len() + f.payload.len());
    out.push(f.tag as u8);
    let mut id = [0u8; 12];
    if f.id.len() == 12 {
        id.copy_from_slice(f.id.as_bytes());
    }
    out.extend_from_slice(&id);
    out.extend_from_slice(&(f.name.len() as u16).to_le_bytes());
    out.extend_from_slice(f.name.as_bytes());
    out.extend_from_slice(&(f.payload.len() as u64).to_le_bytes());
    out.extend_from_slice(&f.payload);
    out
}

#[allow(dead_code)] // (the tests of the helper's process)
pub fn encode_end() -> Vec<u8> {
    encode(&Frame { tag: Tag::End, id: String::new(), name: String::new(), payload: vec![] })
}

fn take<'a>(b: &'a [u8], at: &mut usize, n: usize) -> Result<&'a [u8], String> {
    let end = at.checked_add(n).filter(|e| *e <= b.len()).ok_or("the reading helper's answer is cut off")?;
    let s = &b[*at..end];
    *at = end;
    Ok(s)
}

/// All frames of `bytes` (up to and including `END`; nothing may follow it).
pub fn decode(bytes: &[u8]) -> Result<Vec<Frame>, String> {
    if bytes.len() as u64 > MAX_TOTAL + 1024 {
        return Err("the reading helper's answer is too large".into());
    }
    let mut at = 0;
    if take(bytes, &mut at, 4)? != MAGIC {
        return Err("the reading helper's answer is not in the expected format".into());
    }
    let mut out = Vec::new();
    let mut total = 0u64;
    loop {
        let tag = Tag::from(take(bytes, &mut at, 1)?[0]).ok_or("the reading helper sent an unknown kind of data")?;
        let raw_id = take(bytes, &mut at, 12)?;
        let nlen = u16::from_le_bytes(take(bytes, &mut at, 2)?.try_into().unwrap()) as usize;
        if nlen > MAX_NAME {
            return Err("the reading helper sent a name that is too long".into());
        }
        let name = std::str::from_utf8(take(bytes, &mut at, nlen)?).map_err(|_| "a name is not text")?.to_string();
        let plen = u64::from_le_bytes(take(bytes, &mut at, 8)?.try_into().unwrap());
        if plen > MAX_PAYLOAD {
            return Err("the reading helper sent a part that is too large".into());
        }
        total += plen;
        if total > MAX_TOTAL {
            return Err("the reading helper's answer is too large".into());
        }
        let payload = take(bytes, &mut at, plen as usize)?.to_vec();
        if tag == Tag::End {
            if at != bytes.len() {
                return Err("the reading helper sent more after its end".into());
            }
            return Ok(out);
        }
        let id = if raw_id.iter().all(|b| *b == 0) {
            String::new()
        } else {
            let s = std::str::from_utf8(raw_id).map_err(|_| "an id is not text")?;
            if !hex_id(s) {
                return Err("the reading helper sent something that is not a document id".into());
            }
            s.to_string()
        };
        if out.len() >= MAX_FRAMES {
            return Err("the reading helper sent too many parts".into());
        }
        out.push(Frame { tag, id, name, payload });
    }
}
