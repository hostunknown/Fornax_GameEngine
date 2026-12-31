//! # `fornax-rhi`
//!
//! Hardware abstraction layer over `wgpu 31` (Vulkan / DX12 / Metal / WebGPU) plus
//! a declarative DAG [`RenderGraph`] for explicit pass scheduling & dead-pass culling.

pub mod context;
pub mod graph;

pub use context::{GpuContext, GpuInfo};
pub use graph::{CompiledGraph, PassId, PassKind, RenderGraph, ResourceId};
pub use wgpu;
