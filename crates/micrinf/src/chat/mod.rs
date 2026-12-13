//! Local chat with the model (no HTTP): session / turn logic, slash commands and the input queue.
//! The terminal UI lives in `crate::tui`.
pub mod command;
pub mod prefs;
pub mod queue;
pub mod session;
