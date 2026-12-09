//! The `micrinf` command line: chat with the local model in the terminal (TUI or one-shot `-p`), run or
//! control the resident server (`serve`, `start`, `stop`, `status`) and download the model. The server itself is the
//! `micrinf-server` library.
pub mod chat;
pub mod cli;
pub mod download;
pub mod menubar;
pub mod tui;
