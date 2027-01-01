//! gridclaw — a pure-Rust, CPU-first command queue and cell-grid execution core.
//!
//! Phase 0 of the rewrite that replaces the CUDA-coupled `cudaclaw` crate.
//! Nothing here needs CUDA, a GPU, a build script or a non-Rust dependency.

pub mod bridge;
pub mod command;
pub mod crdt;
pub mod dispatcher;
pub mod machine;
pub mod queue;

pub use bridge::{BridgeConfig, BridgeStats, CellRoot, DataPattern, SpreadsheetBridge};
pub use command::{Command, CommandType, QUEUE_SIZE};
pub use crdt::{CrdtState, LwwCell};
pub use dispatcher::{
    Clock, DispatchPriority, DispatchStats, Dispatcher, LogicalClock, SystemClock,
};
pub use machine::{Backend, Engine, Machine, Outcome};
pub use queue::{bounded, Consumer, Producer};
