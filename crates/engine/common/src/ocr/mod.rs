// Copyright 2026 The Micrinf Authors. SPDX-License-Identifier: Apache-2.0
//! The host side of the document-OCR models (PaddleOCR-VL's recognizer, the page side of PP-DocLayoutV4 is in `layout`): the
//! recognizer's sizes, the prompt, and the rotary angles of its language model. The image side is [`image`].
//!
//! The vision tower has the sizes of Qwen4's (`model::VIS_*`: 27 blocks, width 1152, 16 heads, 2 x 2 merge) with
//! patches of 14 pixels, one frame, a 27 x 27 position table and an output width of 1,024; the language model is an
//! ERNIE-4.5 style decoder of 18 layers.
pub mod image;
pub mod layout;

use crate::vision::{segment_positions, Segment};

/// The language model.
pub const LM_LAYERS: usize = 18;
pub const LM_H: usize = 1024;
pub const LM_INTER: usize = 3072;
pub const LM_HEADS: usize = 16;
pub const LM_KV_HEADS: usize = 2;
pub const LM_HD: usize = 128;
pub const LM_VOCAB: usize = 103_424;
pub const LM_RMS_EPS: f32 = 1e-5;
pub const LM_ROPE_THETA: f32 = 500_000.0;
/// Rotary pairs of a head (neox style: pair `k` is values `k` and `k + 64`).
pub const LM_PAIRS: usize = LM_HD / 2;
/// Pairs of the time, height and width axis (`mrope_section`).
pub const LM_SECTIONS: [usize; 3] = [16, 24, 24];

/// Token ids (tokenizer.json of the model).
pub const BEGIN_ID: u32 = 100_273;
pub const IMAGE_START_ID: u32 = 101_305;
pub const IMAGE_END_ID: u32 = 101_306;
pub const IMAGE_PAD_ID: u32 = 100_295;
/// `</s>`, the end of an answer.
pub const EOS_ID: u32 = 2;

/// What the recognizer is asked to do with a region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Ocr,
    Table,
    Formula,
    Chart,
    Spotting,
    Seal,
}

impl Task {
    /// The task's prompt text (the model card's).
    pub fn prompt(self) -> &'static str {
        match self {
            Task::Ocr => "OCR:",
            Task::Table => "Table Recognition:",
            Task::Formula => "Formula Recognition:",
            Task::Chart => "Chart Recognition:",
            Task::Spotting => "Spotting:",
            Task::Seal => "Seal Recognition:",
        }
    }

    pub fn from_name(name: &str) -> Option<Task> {
        Some(match name {
            "ocr" => Task::Ocr,
            "table" => Task::Table,
            "formula" => Task::Formula,
            "chart" => Task::Chart,
            "spotting" => Task::Spotting,
            "seal" => Task::Seal,
            _ => return None,
        })
    }
}

/// The prompt text of one image of `pads` rows: the chat template of the model with one user turn.
pub fn prompt_text(task: Task, pads: usize) -> String {
    let mut s = String::from("<|begin_of_sentence|>User: <|IMAGE_START|>");
    for _ in 0..pads {
        s.push_str("<|IMAGE_PLACEHOLDER|>");
    }
    s.push_str("<|IMAGE_END|>");
    s.push_str(task.prompt());
    s.push_str("\nAssistant:\n");
    s
}

/// The prompt's 3-D positions: the text before the image, the pads on the merged grid (`h` x `w`), the text after.
/// `before` and `after` count the tokens around the pads (the image's delimiters are text).
pub fn positions(before: usize, h: usize, w: usize, after: usize) -> crate::vision::PromptPositions {
    segment_positions(&[Segment::Text(before), Segment::Image { h, w }, Segment::Text(after)])
}

/// The angle of each of the 64 rotary pairs of a token at (t, h, w): pair `k` takes the axis of its section and the
/// frequency `theta^(-k / 64)`.
pub fn rope_angles(pos: [i32; 3]) -> [f32; LM_PAIRS] {
    let mut out = [0f32; LM_PAIRS];
    for (k, a) in out.iter_mut().enumerate() {
        let axis = if k < LM_SECTIONS[0] {
            0
        } else if k < LM_SECTIONS[0] + LM_SECTIONS[1] {
            1
        } else {
            2
        };
        *a = pos[axis] as f32 / LM_ROPE_THETA.powf(k as f32 / LM_PAIRS as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prompt_has_the_template_shape() {
        let t = prompt_text(Task::Table, 2);
        assert_eq!(
            t,
            "<|begin_of_sentence|>User: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>Table Recognition:\nAssistant:\n"
        );
        assert_eq!(Task::from_name("formula"), Some(Task::Formula));
        assert_eq!(Task::from_name("nope"), None);
    }

    #[test]
    fn positions_follow_the_original_rule() {
        // 5 tokens before the pads, a 2 x 3 grid, 4 after
        let p = positions(5, 2, 3, 4);
        assert_eq!(p.pos.len(), 5 + 6 + 4);
        assert_eq!(p.pos[4], [4; 3]);
        assert_eq!(p.pos[5], [5, 5, 5]);
        assert_eq!(p.pos[10], [5, 6, 7]);
        // text goes on after max(h, w) = 3 positions
        assert_eq!(p.pos[11], [8; 3]);
        assert_eq!(p.rope_delta, 11 + 1 - 15);
    }

    #[test]
    fn rope_angles_take_the_axis_of_their_section() {
        let a = rope_angles([3, 5, 7]);
        assert_eq!(a[0], 3.0);
        assert!((a[16] - 5.0 / 500_000f32.powf(16.0 / 64.0)).abs() < 1e-6);
        assert!((a[40] - 7.0 / 500_000f32.powf(40.0 / 64.0)).abs() < 1e-6);
    }
}
