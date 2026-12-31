//! # `fornax-engine`
//!
//! Unified runtime orchestrating every Fornax subsystem:
//! ECS, Work-Stealing Jobs, GPU-Driven PBR/GI Renderer, 3D Physics, Lock-Free 3D Audio,
//! FornaxScript VM, Animation/IK, Rollback Netcode, Input, Scene Serialization, and Studio UI.

pub mod benchmark;
pub mod components;
pub mod mesh_library;
pub mod runtime;
pub mod scene_io;
pub mod showcase;

pub use benchmark::{run_all_benchmarks, BenchmarkReport};
pub use components::{
    ColliderKind, IkSentinelArm, MaterialComponent, MeshKindComponent, MeshRenderer,
    PhysicsBodyComponent, PointLightComponent, SpinComponent,
};
pub use mesh_library::{MeshKind, MeshLibrary};
pub use runtime::FornaxEngine;
pub use scene_io::{export_scene_document, load_scene_document, load_scene_template, SceneTemplate};
pub use showcase::{build_celestial_sanctuary, build_celestial_sanctuary_with_lib, ShowcaseHandles};
