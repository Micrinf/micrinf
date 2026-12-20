//! The HTTP side: the OpenAI and Anthropic routes, the engine endpoints and the client of a running server.
pub mod cache_mark;
pub mod client;
pub mod completions;
pub mod engine_api;
pub mod mapping;
pub mod openai;
pub mod server;
