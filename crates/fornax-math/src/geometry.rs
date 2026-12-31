use crate::{Mat4, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Axis-Aligned Bounding Box.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Default for Aabb {
    fn default() -> Self {
        Self::EMPTY
    }
}

impl Aabb {
    pub const EMPTY: Self = Self {
        min: Vec3::splat(f32::INFINITY),
        max: Vec3::splat(f32::NEG_INFINITY),
    };

    #[inline(always)]
    pub const fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }

    #[inline(always)]
    pub fn from_center_half_extents(center: Vec3, half_extents: Vec3) -> Self {
        Self {
            min: center - half_extents,
            max: center + half_extents,
        }
    }

    pub fn from_points(points: &[Vec3]) -> Self {
        let mut aabb = Self::EMPTY;
        for &p in points {
            aabb.expand_point(p);
        }
        aabb
    }

    #[inline(always)]
    pub fn expand_point(&mut self, p: Vec3) {
        self.min = self.min.min(p);
        self.max = self.max.max(p);
    }

    #[inline(always)]
    pub fn merge(&self, other: &Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    #[inline(always)]
    pub fn expand(&self, margin: f32) -> Self {
        let m = Vec3::splat(margin);
        Self {
            min: self.min - m,
            max: self.max + m,
        }
    }

    #[inline(always)]
    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    #[inline(always)]
    pub fn half_extents(&self) -> Vec3 {
        (self.max - self.min) * 0.5
    }

    #[inline(always)]
    pub fn extents(&self) -> Vec3 {
        self.max - self.min
    }

    #[inline(always)]
    pub fn surface_area(&self) -> f32 {
        let e = self.extents();
        2.0 * (e.x * e.y + e.y * e.z + e.z * e.x)
    }

    #[inline(always)]
    pub fn intersects(&self, other: &Self) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    #[inline(always)]
    pub fn contains_aabb(&self, other: &Self) -> bool {
        self.min.x <= other.min.x
            && self.min.y <= other.min.y
            && self.min.z <= other.min.z
            && self.max.x >= other.max.x
            && self.max.y >= other.max.y
            && self.max.z >= other.max.z
    }

    #[inline(always)]
    pub fn contains_point(&self, p: Vec3) -> bool {
        p.x >= self.min.x
            && p.x <= self.max.x
            && p.y >= self.min.y
            && p.y <= self.max.y
            && p.z >= self.min.z
            && p.z <= self.max.z
    }

    /// Fast Arvo AABB transform by an affine `Mat4`.
    #[inline]
    pub fn transform(&self, m: &Mat4) -> Self {
        let c = self.center();
        let e = self.half_extents();
        let new_center = m.transform_point3(c);
        let new_e = Vec3::new(
            m.x_axis.x.abs() * e.x + m.y_axis.x.abs() * e.y + m.z_axis.x.abs() * e.z,
            m.x_axis.y.abs() * e.x + m.y_axis.y.abs() * e.y + m.z_axis.y.abs() * e.z,
            m.x_axis.z.abs() * e.x + m.y_axis.z.abs() * e.y + m.z_axis.z.abs() * e.z,
        );
        Self::from_center_half_extents(new_center, new_e)
    }

    #[inline]
    pub fn bounding_sphere(&self) -> BoundingSphere {
        let c = self.center();
        BoundingSphere::new(c, self.half_extents().length())
    }
}

/// 16-byte GPU-ready bounding sphere `(center.xyz, radius)`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct BoundingSphere {
    pub center: [f32; 3],
    pub radius: f32,
}

impl BoundingSphere {
    #[inline(always)]
    pub const fn new(center: Vec3, radius: f32) -> Self {
        Self { center: center.to_array(), radius }
    }

    #[inline(always)]
    pub const fn center_vec(&self) -> Vec3 {
        Vec3::from_array(self.center)
    }

    /// Ritter's tight linear-time bounding sphere over a point set.
    pub fn from_points(points: &[Vec3]) -> Self {
        if points.is_empty() {
            return Self::new(Vec3::ZERO, 0.0);
        }
        let aabb = Aabb::from_points(points);
        let mut center = aabb.center();
        let mut radius_sq = 0.0f32;
        for &p in points {
            radius_sq = radius_sq.max(p.distance_squared(center));
        }
        let mut radius = radius_sq.sqrt();
        // Refine center & radius slightly using Ritter expansion pass.
        for &p in points {
            let d = p - center;
            let dist_sq = d.length_squared();
            if dist_sq > radius * radius {
                let dist = dist_sq.sqrt();
                let new_r = (radius + dist) * 0.5;
                let k = (new_r - radius) / dist;
                center += d * k;
                radius = new_r;
            }
        }
        Self::new(center, radius)
    }

    #[inline]
    pub fn transform(&self, m: &Mat4) -> Self {
        let c = m.transform_point3(self.center_vec());
        let sx = m.x_axis.truncate().length_squared();
        let sy = m.y_axis.truncate().length_squared();
        let sz = m.z_axis.truncate().length_squared();
        let max_scale = sx.max(sy).max(sz).sqrt();
        Self::new(c, self.radius * max_scale)
    }
}

/// Plane represented as `dot(normal, p) + d = 0` with inward-pointing unit normal.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Plane {
    pub normal: [f32; 3],
    pub d: f32,
}

impl Plane {
    #[inline]
    pub fn from_vec4_normalized(v: Vec4) -> Self {
        let n = v.truncate();
        let len = n.length();
        if len > 1e-12 {
            let inv = 1.0 / len;
            Self {
                normal: (n * inv).to_array(),
                d: v.w * inv,
            }
        } else {
            Self { normal: [0.0, 1.0, 0.0], d: 0.0 }
        }
    }

    #[inline(always)]
    pub fn signed_distance(&self, p: Vec3) -> f32 {
        Vec3::from_array(self.normal).dot(p) + self.d
    }
}

/// 6-plane viewing frustum (Left, Right, Bottom, Top, Near, Far) for `[0, 1]` NDC depth.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Frustum {
    pub planes: [Plane; 6],
}

impl Frustum {
    /// Gribb-Hartmann frustum extraction for column-major `view_proj` with `[0, 1]` depth.
    pub fn from_view_proj(vp: &Mat4) -> Self {
        let r0 = vp.row(0);
        let r1 = vp.row(1);
        let r2 = vp.row(2);
        let r3 = vp.row(3);
        Self {
            planes: [
                Plane::from_vec4_normalized(r3 + r0), // Left
                Plane::from_vec4_normalized(r3 - r0), // Right
                Plane::from_vec4_normalized(r3 + r1), // Bottom
                Plane::from_vec4_normalized(r3 - r1), // Top
                Plane::from_vec4_normalized(r2),      // Near (z >= 0)
                Plane::from_vec4_normalized(r3 - r2), // Far  (z <= w)
            ],
        }
    }

    #[inline]
    pub fn intersects_sphere(&self, sphere: &BoundingSphere) -> bool {
        let c = sphere.center_vec();
        for p in &self.planes {
            if p.signed_distance(c) < -sphere.radius {
                return false;
            }
        }
        true
    }

    #[inline]
    pub fn intersects_aabb(&self, aabb: &Aabb) -> bool {
        let c = aabb.center();
        let e = aabb.half_extents();
        for p in &self.planes {
            let n = Vec3::from_array(p.normal);
            let r = e.dot(n.abs());
            if n.dot(c) + p.d < -r {
                return false;
            }
        }
        true
    }
}

/// 3D Ray with precomputed reciprocal direction for fast slab tests.
#[derive(Copy, Clone, Debug)]
pub struct Ray {
    pub origin: Vec3,
    pub dir: Vec3,
    pub inv_dir: Vec3,
}

#[derive(Copy, Clone, Debug)]
pub struct RayHit {
    pub t: f32,
    pub point: Vec3,
    pub normal: Vec3,
}

impl Ray {
    #[inline]
    pub fn new(origin: Vec3, dir: Vec3) -> Self {
        let dir = dir.normalize_or_zero();
        let inv = |x: f32| if x.abs() > 1e-12 { 1.0 / x } else { f32::INFINITY };
        Self {
            origin,
            dir,
            inv_dir: Vec3::new(inv(dir.x), inv(dir.y), inv(dir.z)),
        }
    }

    #[inline(always)]
    pub fn point_at(&self, t: f32) -> Vec3 {
        self.origin + self.dir * t
    }

    /// Branchless Kay-Kajiya slab ray-AABB intersection; returns `Some(t_near)` in `[0, max_t]`.
    #[inline]
    pub fn intersect_aabb(&self, aabb: &Aabb, max_t: f32) -> Option<f32> {
        let t1 = (aabb.min.x - self.origin.x) * self.inv_dir.x;
        let t2 = (aabb.max.x - self.origin.x) * self.inv_dir.x;
        let t3 = (aabb.min.y - self.origin.y) * self.inv_dir.y;
        let t4 = (aabb.max.y - self.origin.y) * self.inv_dir.y;
        let t5 = (aabb.min.z - self.origin.z) * self.inv_dir.z;
        let t6 = (aabb.max.z - self.origin.z) * self.inv_dir.z;

        let tmin = t1.min(t2).max(t3.min(t4)).max(t5.min(t6));
        let tmax = t1.max(t2).min(t3.max(t4)).min(t5.max(t6));

        if tmax < 0.0 || tmin > tmax || tmin > max_t {
            None
        } else {
            Some(tmin.max(0.0))
        }
    }

    /// Analytic ray-sphere intersection.
    #[inline]
    pub fn intersect_sphere(&self, center: Vec3, radius: f32, max_t: f32) -> Option<RayHit> {
        let oc = self.origin - center;
        let b = oc.dot(self.dir);
        let c = oc.length_squared() - radius * radius;
        let disc = b * b - c;
        if disc < 0.0 {
            return None;
        }
        let sqrt_d = disc.sqrt();
        let mut t = -b - sqrt_d;
        if t < 0.0 {
            t = -b + sqrt_d;
        }
        if t < 0.0 || t > max_t {
            return None;
        }
        let point = self.point_at(t);
        let normal = (point - center).normalize_or_zero();
        Some(RayHit { t, point, normal })
    }

    /// Möller–Trumbore ray-triangle intersection.
    #[inline]
    pub fn intersect_triangle(
        &self,
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        max_t: f32,
    ) -> Option<RayHit> {
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let h = self.dir.cross(e2);
        let a = e1.dot(h);
        if a.abs() < 1e-7 {
            return None;
        }
        let f = 1.0 / a;
        let s = self.origin - v0;
        let u = f * s.dot(h);
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = f * self.dir.dot(q);
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = f * e2.dot(q);
        if t <= 1e-6 || t > max_t {
            return None;
        }
        let normal = e1.cross(e2).normalize_or_zero();
        Some(RayHit { t, point: self.point_at(t), normal })
    }
}
