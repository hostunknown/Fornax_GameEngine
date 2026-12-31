use fornax_math::{Aabb, Mat3, PI, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Collision geometry attached to a [`crate::RigidBody`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ColliderShape {
    /// Solid sphere centered at local origin.
    Sphere { radius: f32 },
    /// Oriented box centered at local origin with half-extents `(hx, hy, hz)`.
    Box { half_extents: Vec3 },
    /// Capsule aligned along local `+Y` with hemisphere centers at `(0, ±half_height, 0)`.
    Capsule { radius: f32, half_height: f32 },
    /// Infinite half-space plane defined by `dot(normal, p) = distance` (outward unit `normal`).
    Plane { normal: Vec3, distance: f32 },
    /// General convex polyhedron defined by local-space vertices.
    ConvexHull { vertices: Vec<Vec3> },
}

impl ColliderShape {
    /// Returns `true` for unbounded shapes (infinite planes) handled outside the BVH.
    #[inline]
    pub fn is_infinite(&self) -> bool {
        matches!(self, Self::Plane { .. })
    }

    /// Exact GJK support function returning the furthest point on the shape in local-space
    /// direction `dir_local`.
    #[inline]
    pub fn support(&self, dir_local: Vec3) -> Vec3 {
        match self {
            Self::Sphere { radius } => {
                let len_sq = dir_local.length_squared();
                if len_sq > 1e-12 {
                    dir_local * (*radius / len_sq.sqrt())
                } else {
                    Vec3::new(*radius, 0.0, 0.0)
                }
            }
            Self::Box { half_extents } => Vec3::new(
                if dir_local.x >= 0.0 {
                    half_extents.x
                } else {
                    -half_extents.x
                },
                if dir_local.y >= 0.0 {
                    half_extents.y
                } else {
                    -half_extents.y
                },
                if dir_local.z >= 0.0 {
                    half_extents.z
                } else {
                    -half_extents.z
                },
            ),
            Self::Capsule {
                radius,
                half_height,
            } => {
                let len_sq = dir_local.length_squared();
                let mut pt = if len_sq > 1e-12 {
                    dir_local * (*radius / len_sq.sqrt())
                } else {
                    Vec3::new(*radius, 0.0, 0.0)
                };
                pt.y += if dir_local.y >= 0.0 {
                    *half_height
                } else {
                    -*half_height
                };
                pt
            }
            Self::Plane { normal, distance } => normal.normalize_or_zero() * *distance,
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return Vec3::ZERO;
                }
                let mut best = vertices[0];
                let mut best_dot = best.dot(dir_local);
                for &v in &vertices[1..] {
                    let d = v.dot(dir_local);
                    if d > best_dot {
                        best_dot = d;
                        best = v;
                    }
                }
                best
            }
        }
    }

    /// World-space GJK support point given body position `pos` and orientation `rot`.
    #[inline]
    pub fn support_world(&self, dir_world: Vec3, pos: Vec3, rot: Quat) -> Vec3 {
        let dir_local = rot.conjugate() * dir_world;
        pos + rot * self.support(dir_local)
    }

    /// Computes a tight world-space Axis-Aligned Bounding Box at `(pos, rot)`.
    pub fn compute_world_aabb(&self, pos: Vec3, rot: Quat) -> Aabb {
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs();
                Aabb::from_center_half_extents(pos, Vec3::splat(r))
            }
            Self::Box { half_extents } => {
                let m = Mat3::from_quat(rot);
                let e = half_extents.abs();
                let world_e = Vec3::new(
                    m.x_axis.x.abs() * e.x + m.y_axis.x.abs() * e.y + m.z_axis.x.abs() * e.z,
                    m.x_axis.y.abs() * e.x + m.y_axis.y.abs() * e.y + m.z_axis.y.abs() * e.z,
                    m.x_axis.z.abs() * e.x + m.y_axis.z.abs() * e.y + m.z_axis.z.abs() * e.z,
                );
                Aabb::from_center_half_extents(pos, world_e)
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs();
                let up = rot * Vec3::new(0.0, half_height.abs(), 0.0);
                let a = pos + up;
                let b = pos - up;
                let pad = Vec3::splat(r);
                Aabb::new(a.min(b) - pad, a.max(b) + pad)
            }
            Self::Plane { .. } => Aabb::new(Vec3::splat(-1e6), Vec3::splat(1e6)),
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return Aabb::from_center_half_extents(pos, Vec3::ZERO);
                }
                let mut aabb = Aabb::EMPTY;
                for &v in vertices {
                    aabb.expand_point(pos + rot * v);
                }
                aabb
            }
        }
    }

    /// Computes the principal diagonal inertia tensor `(Ix, Iy, Iz)` in local space for `mass`.
    pub fn compute_inertia_tensor(&self, mass: f32) -> Vec3 {
        if mass <= 0.0 || !mass.is_finite() {
            return Vec3::ZERO;
        }
        match self {
            Self::Sphere { radius } => {
                let r = radius.abs().max(1e-4);
                let i = 0.4 * mass * r * r;
                Vec3::splat(i)
            }
            Self::Box { half_extents } => {
                let e = half_extents.abs().max(Vec3::splat(1e-4));
                let factor = mass / 3.0;
                Vec3::new(
                    factor * (e.y * e.y + e.z * e.z),
                    factor * (e.x * e.x + e.z * e.z),
                    factor * (e.x * e.x + e.y * e.y),
                )
            }
            Self::Capsule {
                radius,
                half_height,
            } => {
                let r = radius.abs().max(1e-4);
                let h = 2.0 * half_height.abs();
                let r2 = r * r;
                let vol_cyl = PI * r2 * h;
                let vol_sph = (4.0 / 3.0) * PI * r2 * r;
                let vol_total = (vol_cyl + vol_sph).max(1e-9);
                let m_cyl = mass * (vol_cyl / vol_total);
                let m_sph = mass * (vol_sph / vol_total);

                // Symmetry axis (local Y).
                let iy = 0.5 * m_cyl * r2 + 0.4 * m_sph * r2;
                // Perpendicular axes (local X and Z) using parallel-axis theorem for hemispheres.
                let ix = m_cyl * (h * h / 12.0 + 0.25 * r2)
                    + m_sph * (0.4 * r2 + 0.25 * h * h + 0.375 * h * r);
                Vec3::new(ix.max(1e-6), iy.max(1e-6), ix.max(1e-6))
            }
            Self::Plane { .. } => Vec3::ZERO,
            Self::ConvexHull { vertices } => {
                if vertices.is_empty() {
                    return Vec3::splat(0.4 * mass);
                }
                let local_aabb = Aabb::from_points(vertices);
                let e = local_aabb.half_extents().max(Vec3::splat(1e-4));
                let factor = mass / 3.0;
                Vec3::new(
                    factor * (e.y * e.y + e.z * e.z),
                    factor * (e.x * e.x + e.z * e.z),
                    factor * (e.x * e.x + e.y * e.y),
                )
            }
        }
    }
}
