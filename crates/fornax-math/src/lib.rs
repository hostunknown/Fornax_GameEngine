//! # `fornax-math`
//!
//! Zero-overhead, SIMD-accelerated 3D math, geometry primitives, color math, and
//! Structure-of-Arrays (SoA) batch transformation kernels for **Fornax Game Engine**.
//!
//! ## Conventions
//! - **Right-handed coordinate system**: `+X` right, `+Y` up, `-Z` forward.
//! - **Column-major matrices** (`Mat3`, `Mat4`) directly matching WGSL / Vulkan / DX12 memory layouts.
//! - **Reverse-Z & Standard `[0, 1]` Depth** perspective projections supported natively.
//! - All GPU-facing types derive `bytemuck::Pod` and `bytemuck::Zeroable`.

pub mod color;
pub mod geometry;
pub mod mat;
pub mod quat;
pub mod soa;
pub mod transform;
pub mod vec;

pub use color::Color;
pub use geometry::{Aabb, BoundingSphere, Frustum, Plane, Ray, RayHit};
pub use mat::{Mat3, Mat4};
pub use quat::Quat;
pub use soa::SoaTransforms;
pub use transform::Transform;
pub use vec::{Vec2, Vec3, Vec3A, Vec4};

pub const PI: f32 = core::f32::consts::PI;
pub const TAU: f32 = core::f32::consts::TAU;
pub const FRAC_PI_2: f32 = core::f32::consts::FRAC_PI_2;
pub const EPSILON: f32 = 1e-6;

#[inline(always)]
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline(always)]
pub fn clamp(x: f32, min: f32, max: f32) -> f32 {
    x.clamp(min, max)
}

#[inline(always)]
pub fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
pub fn deg_to_rad(deg: f32) -> f32 {
    deg * (PI / 180.0)
}

#[inline(always)]
pub fn rad_to_deg(rad: f32) -> f32 {
    rad * (180.0 / PI)
}
