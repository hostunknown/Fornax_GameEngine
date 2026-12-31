//! # `fornax-render`
//!
//! Unified GPU-driven Physically Based Renderer for **Fornax Game Engine**:
//! - Compute Meshlet Frustum + Normal-Cone + Hi-Z Occlusion Culling -> Indirect Draw
//! - 3-Cascade PCF Soft Shadow Maps
//! - Compact 3-Target G-Buffer with procedural multi-scale PBR textures & TBN normal maps
//! - Ground-Truth Ambient Occlusion (GTAO)
//! - Real-Time Screen-Space Radiance Cascades Diffuse Global Illumination
//! - Cook-Torrance GGX + Kulla-Conty Multi-Scattering + Clearcoat PBR
//! - Analytical Nishita Physical Atmospheric Sky & Aerial Perspective Height Fog
//! - Dual-Filter Kawase HDR Bloom + AgX / ACES Filmic Tone Mapping + FXAA 3.11
//! - Single-Draw-Call GPU-Instanced SDF 2D UI Overlay & Headless PNG Capture

pub mod gpu_types;
pub mod renderer;
pub mod scene_data;

pub use renderer::{FornaxRenderer, RenderStats};
pub use scene_data::{
    Camera, DebugViewMode, DirectionalLight, MaterialId, MeshId, PointLight, RenderObject,
    RenderSettings, TonemapMode,
};
