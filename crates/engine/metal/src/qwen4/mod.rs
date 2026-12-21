//! Qwen4-35B-A3B: its layers (`ops`), passes (`run`), contexts, kernel signatures (`specs`), weights, speculation
//! (`mtp`, `dflash2`), image tower (`vision`) and the worker the server talks to (`backend`).
pub mod backend;
pub mod context;
pub mod dflash2;
pub mod mtp;
pub mod ops;
pub mod run;
pub mod specs;
pub mod vision;
pub mod weights;
