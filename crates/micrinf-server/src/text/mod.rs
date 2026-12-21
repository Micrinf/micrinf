//! Text in and out of the model: tokenizer, chat template, tool-call and reasoning parsers, structured output,
//! sampling defaults and the guards on the answer.
pub(crate) mod answer_guard;
pub mod dialect;
pub mod muse;
pub mod muse_parser;
pub mod parser;
pub mod pyjson;
pub mod qwen4;
pub mod qwen4_parser;
pub mod reasoning;
pub mod sampling;
pub mod structured;
pub mod template;
pub(crate) mod think_hint;
pub mod tokenizer;
