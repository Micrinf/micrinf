//! Speculative decoding with the checkpoint's 1-layer MTP head (greedy output identical to plain decoding): the MTP layer
//! forward ([`head`]), its weights ([`weights`]), the kernels ([`specs`]: kernels/mtp_*.metal plus the multi-row
//! kernels the base verify pass needs), the draft / verify / commit cycle over an abstract base engine ([`cycle`])
//! and the rollback rules of a verify pass ([`rollback`]).
pub mod cycle;
pub mod head;
pub mod rollback;
pub mod specs;
pub mod weights;

pub use cycle::{generate, BusView, CycleOut, Drafter, Features, Greedy, MtpDrafter, Policy, SpecBase, SpecStats};
pub use head::TrellisMoe;
pub use head::{Bus, HeadGroup, HeadOpts, MtpCache, MtpHead, StepOut};
pub use weights::{BaseHead, Embeddings, LmHead, MtpExperts, MtpStore, MtpWeights};
