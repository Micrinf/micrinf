//! Starting the server: the serve command, the background daemon, the model folder and memory checks, names shown
//! to users and the usage statistics.
pub mod brand;
pub mod daemon;
pub mod memory;
pub mod model;
#[cfg(target_os = "macos")]
pub mod one_model;
pub mod serve;
pub mod stats;
