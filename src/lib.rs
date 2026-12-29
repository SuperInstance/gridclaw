//! gridclaw — a pure-Rust, CPU-first command queue and cell-grid execution core.
//!
//! Phase 0 of the rewrite that replaces the CUDA-coupled `cudaclaw` crate.
//! Nothing here needs CUDA, a GPU, a build script or a non-Rust dependency.

pub mod command;
pub mod dispatcher;
pub mod machine;
pub mod queue;

pub use command::{Command, CommandType, QUEUE_SIZE};
pub use dispatcher::{DispatchPriority, DispatchStats, Dispatcher};
pub use machine::{Backend, Engine, Machine, Outcome};
pub use queue::{bounded, Consumer, Producer};
