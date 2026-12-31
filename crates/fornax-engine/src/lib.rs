//! # `fornax-engine`
//!
//! Unified runtime orchestrating every Fornax subsystem:
//! ECS, Work-Stealing Jobs, GPU-Driven PBR/GI Renderer, 3D Physics, Lock-Free 3D Audio,
//! FornaxScript VM, Animation/IK, Rollback Netcode, Input, and Studio UI.

pub mod benchmark;
pub mod components;
pub mod runtime;
pub mod showcase;

pub use benchmark::{run_all_benchmarks, BenchmarkReport};
pub use components::{IkSentinelArm, MeshRenderer, PointLightComponent, SpinComponent};
pub use runtime::FornaxEngine;
pub use showcase::{build_celestial_sanctuary, ShowcaseHandles};
