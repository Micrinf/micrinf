//! The model families Micrinf can run, and how a model folder says which one it is. Each family has its own engine,
//! its own chat format and its own output parser; the server picks them by the family of the folder it starts.
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Family {
    /// Qwen4-35B-A3B (the folder has `cpp-meta.txt`)
    Qwen4,
    /// Muse Glimmer 1.5 30B (the folder has the Hugging Face `config.json` with `model_type` `muse_glimmer`)
    MuseGlimmer,
}

/// The family of the model folder `dir`: Muse Glimmer when its `config.json` says so, else Qwen4 (the default).
pub fn family_of(dir: &Path) -> Family {
    let text = std::fs::read_to_string(dir.join("config.json")).unwrap_or_default();
    match serde_json::from_str::<serde_json::Value>(&text) {
        Ok(v) if v.get("model_type").and_then(|t| t.as_str()) == Some("muse_glimmer") => Family::MuseGlimmer,
        _ => Family::Qwen4,
    }
}

impl Family {
    /// The folder name the published model of this family uses (Hugging Face repository name + `-Mac`).
    pub fn name(self) -> &'static str {
        match self {
            Family::Qwen4 => "Qwen4-35B-A3B",
            Family::MuseGlimmer => "Muse-Glimmer-1.5-30B",
        }
    }
}

/// Global KV bytes per token. Sliding layers are included in the fixed memory estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheBytes {
    pub int8: u64,
    pub full: u64,
}

impl CacheBytes {
    pub fn for_precision(self, full: bool) -> u64 {
        if full {
            self.full
        } else {
            self.int8
        }
    }
}

/// What differs between the families that the server, the app and the CLI decide with, as data: sizes of the context,
/// what a token costs, whether the SSD tier and the speculation choices exist, where the tokenizer is.
#[derive(Debug, Clone, Copy)]
pub struct Profile {
    pub family: Family,
    /// the family in a settings file and in the app's context plan (`Family::from_key`)
    pub key: &'static str,
    /// the largest context the server takes
    pub max_context: usize,
    /// the context when nothing is chosen
    pub default_context: usize,
    /// the sizes to recommend, the first that fits memory comfortably
    pub context_choices: [usize; 3],
    /// cache sizes by precision, or None when the engine computes them
    pub token_bytes: Option<CacheBytes>,
    /// sliding-window ring bytes held by each saved slot (`(bytes_per_token, max_tokens)`), when slots copy rings
    pub slot_ring: Option<(u64, usize)>,
    /// contexts beyond memory on the SSD
    pub ssd_tier: bool,
    /// requests at once share a KV pool larger than one context
    pub shared_pool: bool,
    /// the server takes the context 0 as "the family's default, shrunk to what fits the memory"
    pub shrinks_to_fit: bool,
    /// the model id the server reports when none is given (None: the brand's)
    pub model_id: Option<&'static str>,
    /// the app offers the choice of speculative decoding (MTP, the draft) for this family
    pub speculation_choice: bool,
    /// the CUDA engine runs the model's DFlash2 draft (`--speculate auto | dflash2` on Linux)
    pub cuda_draft: bool,
    /// the model has an MTP head (`--mtp`)
    pub mtp: bool,
    /// the model has the korean and global vocabulary heads (`--mode`)
    pub lang_modes: bool,
    /// requests the engine runs at once, at most (the others wait in the queue)
    pub max_sequences: u16,
    /// the folder holds what the engine needs (the model's own checks are made elsewhere when None)
    pub complete: Option<fn(&Path) -> bool>,
    /// the folder of the model that holds `tokenizer.json` and `chat_template.jinja` (empty: the model folder)
    pub tokenizer_dir: &'static str,
    /// the memory of the weights of a folder without its context; None: counted from the engine's files
    pub dense_bytes: fn(&Path) -> Option<u64>,
}

/// Qwen4's largest context, and the context when nothing is chosen.
pub const QWEN4_MAX_CONTEXT: usize = 1 << 20;
pub const QWEN4_DEFAULT_CONTEXT: usize = 65_536;

impl Family {
    pub fn profile(self) -> Profile {
        match self {
            Family::Qwen4 => Profile {
                family: Family::Qwen4,
                key: "qwen4",
                max_context: QWEN4_MAX_CONTEXT,
                default_context: QWEN4_DEFAULT_CONTEXT,
                context_choices: [131_072, 65_536, 65_536],
                token_bytes: None,
                slot_ring: None,
                ssd_tier: true,
                shared_pool: true,
                shrinks_to_fit: true,
                model_id: None,
                speculation_choice: true,
                cuda_draft: false,
                mtp: true,
                lang_modes: true,
                max_sequences: u16::MAX,
                complete: None,
                tokenizer_dir: "tokenizer",
                dense_bytes: |_| None,
            },
            Family::MuseGlimmer => Profile {
                family: Family::MuseGlimmer,
                key: "muse_glimmer",
                max_context: MUSE_MAX_CONTEXT,
                default_context: MUSE_DEFAULT_CONTEXT,
                context_choices: [262_144, 131_072, 65_536],
                token_bytes: Some(CacheBytes { int8: MUSE_TOKEN_BYTES, full: MUSE_BF16_TOKEN_BYTES }),
                slot_ring: Some((MUSE_RING_TOKEN_BYTES, MUSE_RING_SLOTS)),
                ssd_tier: false,
                shared_pool: false,
                shrinks_to_fit: true,
                model_id: Some("muse-glimmer-1.5-30b"),
                speculation_choice: false,
                cuda_draft: true,
                mtp: false,
                lang_modes: false,
                // (the engine's sequences share one pool of cache rows; the ones beyond the first are made when requests
                // run at once: about 0.26 GB each with the draft)
                max_sequences: MUSE_SEQUENCES as u16,
                complete: Some(muse_complete),
                tokenizer_dir: "",
                dense_bytes: |dir| Some(muse_bytes(dir)),
            },
        }
    }

    /// The family a settings key names (`Profile::key`); None for one this version does not know.
    pub fn from_key(key: &str) -> Option<Family> {
        [Family::Qwen4, Family::MuseGlimmer].into_iter().find(|f| f.profile().key == key)
    }
}

/// The original three text shards or the per-layer Trellis edition. Vision is optional.
pub fn muse_complete(dir: &Path) -> bool {
    let has = |files: &[&str]| files.iter().all(|f| dir.join(f).is_file());
    if !has(&["config.json", "tokenizer.json", "chat_template.jinja"]) || crate::pending(dir) {
        return false;
    }
    if !dir.join("head.safetensors").exists() {
        return (1..=3).all(|i| {
            dir.join(format!("model-{i}.safetensors")).is_file()
                || dir.join(format!("model-{i:05}-of-00004.safetensors")).is_file()
        });
    }
    let config = |path: &Path| {
        std::fs::read(path.join("config.json"))
            .ok()
            .and_then(|data| serde_json::from_slice::<serde_json::Value>(&data).ok())
            .unwrap_or_default()
    };
    let layers = |path: &Path, cfg: &serde_json::Value, width: usize| {
        cfg["num_hidden_layers"]
            .as_u64()
            .is_some_and(|n| n > 0 && (0..n).all(|i| path.join(format!("L{i:0width$}.safetensors")).is_file()))
    };
    if !has(&["embed.safetensors", "head.safetensors", "norms.safetensors"])
        || !layers(dir, &config(dir)["text_config"], 2)
    {
        return false;
    }
    let draft = dir.join(crate::DRAFT_DIR);
    !draft.exists()
        || (has(&["dflash2/bf16_tensors.safetensors", "dflash2/fc.safetensors", "dflash2/selector.safetensors"])
            && layers(&draft, &config(&draft), 1))
}

/// Context of the Muse Glimmer server when nothing is said (tried up to 214,000 tokens). A token takes little memory: most layers
/// see the last tokens only.
pub const MUSE_DEFAULT_CONTEXT: usize = micrinf_engine_common::model::muse::DEFAULT_CONTEXT;
/// The largest context of Muse Glimmer: the model's own (`max_position_embeddings`). Sizes above the default were not tried; the
/// server says so when it starts with one.
pub const MUSE_MAX_CONTEXT: usize = 1 << 20;
/// Cache bytes of a token: 13 global layers, 2 KV heads, a key and a value of 130 bytes each.
pub const MUSE_TOKEN_BYTES: u64 = 13 * 2 * 2 * 130;
/// The same global layers with 128 BF16 values per row and no scales.
pub const MUSE_BF16_TOKEN_BYTES: u64 = 13 * 2 * 2 * 128 * 2;
/// Sliding-window ring bytes per token in a saved slot: 39 sliding layers, 2 KV heads, K and V of 128 BF16 values.
pub const MUSE_RING_TOKEN_BYTES: u64 = 39 * 2 * 2 * 128 * 2;
/// Most positions a saved slot's sliding-window rings hold (`sliding_window + CHUNK`).
pub const MUSE_RING_SLOTS: usize = 2048 + 2048;

/// Requests a Muse Glimmer server runs at once, at most (the default of `--max-concurrency`).
pub const MUSE_SEQUENCES: usize = 4;

/// Memory of a Muse Glimmer server without its context, about: the weights of the folder (the draft's too) and 4.6 GB for the passes, the
/// sliding windows, the Neural Engine and the embedding pages in use (measured with the 2.5-bit edition and one sequence: 17.2 GB
/// at 214,000 tokens), and [`MUSE_ANE_HALVES`]. The other [`MUSE_SEQUENCES`] are not counted, on purpose: they are made
/// only when requests run at once (about 0.26 GB each with the draft: sliding rings, draft context, scratch), so one
/// request at a time costs no more than one sequence. The price: on a Mac whose context was fitted tightly, the second to
/// fourth request at once can find no memory for its sequence; it then waits (the pool's `reserve` says no room) or
/// fails, at run time rather than at start.
/// The measured part, beside the weights: [`MUSE_PASSES_BYTES`].
pub fn muse_bytes(dir: &Path) -> u64 {
    let weights = |d: &Path| -> u64 {
        let files = std::fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path());
        files
            .filter(|p| p.extension().is_some_and(|x| x == "safetensors"))
            .filter_map(|p| p.metadata().ok().map(|m| m.len()))
            .sum()
    };
    // (the image part: its tower takes about 1.8 GB while a picture is computed including any retained weights, so the
    // estimate counts it as a peak when the folder has it)
    let picture = if micrinf_engine_common::vision::vision_in(dir).is_some() { MUSE_PICTURE_PEAK } else { 0 };
    weights(dir) + weights(&dir.join(crate::DRAFT_DIR)) + MUSE_PASSES_BYTES + MUSE_ANE_HALVES + picture
}

/// The passes, the sliding windows, the Neural Engine and the embedding pages in use, as measured (2.5-bit edition: 17.2 GB at 214,000
/// tokens) before the Neural Engine's pass ran in halves.
pub const MUSE_PASSES_BYTES: u64 = 4_600_000_000;

/// What the Neural Engine's prompt pass in two halves of rows holds beyond [`MUSE_PASSES_BYTES`] (computed from the surfaces): the
/// halves' inputs and results of 1024 rows (148 MB) and, from position 8192 on, their ffn's (382 MB). (A split pass of 2048 rows does
/// not make the q / k / v / gate results of the whole rows, 71 MB, but a pass of 1025 to 1535 rows does: not counted off.)
pub const MUSE_ANE_HALVES: u64 = 530_000_000;

/// Memory the image tower takes while a picture of the most rows (2,560) is computed: 1.07 GB for the weights plus the
/// scratch, which grows with the rows (0.14 GB at 560, 0.20 at 768, 1.05 at 4,096), about 0.7 GB at 2,560.
pub const MUSE_PICTURE_PEAK: u64 = 1_800_000_000;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profiles_have_their_own_keys_and_sizes() {
        for f in [Family::Qwen4, Family::MuseGlimmer] {
            assert_eq!(Family::from_key(f.profile().key), Some(f));
            assert!(f.profile().default_context <= f.profile().max_context);
        }
        assert_eq!(Family::from_key("something-new"), None);
        let (q, m) = (Family::Qwen4.profile(), Family::MuseGlimmer.profile());
        assert_eq!((q.default_context, m.default_context), (65_536, 262_144));
        assert!(q.token_bytes.is_none() && m.token_bytes.is_some() && q.ssd_tier && !m.ssd_tier);
        assert!(!q.cuda_draft && m.cuda_draft);
        assert_eq!(q.slot_ring, None);
        assert_eq!(m.slot_ring, Some((MUSE_RING_TOKEN_BYTES, MUSE_RING_SLOTS)));
        assert_eq!(MUSE_RING_TOKEN_BYTES * MUSE_RING_SLOTS as u64, 39 * 2 * 2 * 4096 * 128 * 2);
        // both take the default context as 0 and shrink it to what fits the memory
        assert!(q.shrinks_to_fit && m.shrinks_to_fit);
    }

    #[test]
    fn the_image_part_counts_as_a_peak_of_the_estimate() {
        let dir = std::env::temp_dir().join(format!("micrinf-muse-bytes-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("vision")).unwrap();
        let without = muse_bytes(&dir);
        std::fs::write(dir.join("vision").join(micrinf_engine_common::vision::MUSE_FILE), b"x").unwrap();
        assert_eq!(muse_bytes(&dir), without + MUSE_PICTURE_PEAK);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn family_comes_from_config_json() {
        let d = std::env::temp_dir().join(format!("micrinf-family-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        assert_eq!(family_of(&d), Family::Qwen4);
        std::fs::write(d.join("config.json"), r#"{"model_type": "muse_glimmer"}"#).unwrap();
        assert_eq!(family_of(&d), Family::MuseGlimmer);
        assert!(!muse_complete(&d));
        for f in [
            "tokenizer.json",
            "chat_template.jinja",
            "model-1.safetensors",
            "model-2.safetensors",
            "model-3.safetensors",
        ] {
            std::fs::write(d.join(f), "x").unwrap();
        }
        assert!(muse_complete(&d) && crate::is_complete(&d));
        std::fs::write(d.join("config.json"), r#"{"model_type": "qwen3"}"#).unwrap();
        assert_eq!(family_of(&d), Family::Qwen4);
        std::fs::remove_dir_all(&d).unwrap();
    }
}
