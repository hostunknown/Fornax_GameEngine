//! # `fornax-core`
//!
//! Low-level runtime infrastructure engineered for zero-allocation steady-state frames
//! and full multi-core CPU saturation.

pub mod arena;
pub mod events;
pub mod jobs;
pub mod log;
pub mod profiler;
pub mod rng;
pub mod slotmap;
pub mod time;

pub use arena::FrameArena;
pub use events::EventQueue;
pub use jobs::JobSystem;
pub use log::{LogEntry, LogLevel, LogRing};
pub use profiler::{FrameCounters, FrameMetrics, PassTiming, Profiler};
pub use rng::Pcg64;
pub use slotmap::{Handle, SlotMap};
pub use time::{Clock, FixedTimestep};
