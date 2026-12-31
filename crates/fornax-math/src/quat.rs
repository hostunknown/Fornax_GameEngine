use crate::{Mat3, Vec3};
use bytemuck::{Pod, Zeroable};
use core::ops::{Mul, Neg};
use serde::{Deserialize, Serialize};

/// Unit quaternion representing a 3D rotation `(x, y, z, w)`.
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    #[inline(always)]
    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self { x, y, z, w }
    }

    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        let half = angle * 0.5;
        let (s, c) = half.sin_cos();
        let a = axis.normalize_or_zero();
        Self::from_xyzw(a.x * s, a.y * s, a.z * s, c)
    }

    #[inline]
    pub fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(s, 0.0, 0.0, c)
    }

    #[inline]
    pub fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(0.0, s, 0.0, c)
    }

    #[inline]
    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(0.0, 0.0, s, c)
    }

    /// Intrinsic Y-X-Z (yaw, pitch, roll) Euler angles in radians.
    #[inline]
    pub fn from_euler_yxz(yaw: f32, pitch: f32, roll: f32) -> Self {
        Self::from_rotation_y(yaw) * Self::from_rotation_x(pitch) * Self::from_rotation_z(roll)
    }

    /// Extracts intrinsic Y-X-Z `(yaw, pitch, roll)` Euler angles in radians.
    #[inline]
    pub fn to_euler_yxz(self) -> (f32, f32, f32) {
        let q = self.normalize();
        // Forward vector (-Z rotated) & basis elements for R_y(yaw) * R_x(pitch) * R_z(roll)
        let sin_pitch = (2.0 * (q.w * q.x - q.y * q.z)).clamp(-1.0, 1.0);
        let pitch = sin_pitch.asin();
        let (yaw, roll) = if sin_pitch.abs() < 0.9999 {
            let yaw = (2.0 * (q.w * q.y + q.x * q.z))
                .atan2(1.0 - 2.0 * (q.x * q.x + q.y * q.y));
            let roll = (2.0 * (q.w * q.z + q.x * q.y))
                .atan2(1.0 - 2.0 * (q.x * q.x + q.z * q.z));
            (yaw, roll)
        } else {
            let yaw = (-2.0 * (q.x * q.z - q.w * q.y))
                .atan2(1.0 - 2.0 * (q.y * q.y + q.z * q.z));
            (yaw, 0.0)
        };
        (yaw, pitch, roll)
    }

    /// Shortest-arc rotation from unit vector `from` to unit vector `to`.
    #[inline]
    pub fn from_rotation_arc(from: Vec3, to: Vec3) -> Self {
        let dot = from.dot(to);
        if dot > 0.999_999 {
            return Self::IDENTITY;
        }
        if dot < -0.999_999 {
            let axis = from.any_orthonormal_vector();
            return Self::from_xyzw(axis.x, axis.y, axis.z, 0.0);
        }
        let c = from.cross(to);
        Self::from_xyzw(c.x, c.y, c.z, 1.0 + dot).normalize()
    }

    /// Construct from a pure orthonormal 3x3 rotation matrix.
    pub fn from_mat3(m: &Mat3) -> Self {
        let (m00, m11, m22) = (m.x_axis.x, m.y_axis.y, m.z_axis.z);
        let trace = m00 + m11 + m22;
        if trace > 0.0 {
            let s = (trace + 1.0).sqrt() * 2.0;
            Self::from_xyzw(
                (m.y_axis.z - m.z_axis.y) / s,
                (m.z_axis.x - m.x_axis.z) / s,
                (m.x_axis.y - m.y_axis.x) / s,
                0.25 * s,
            )
            .normalize()
        } else if m00 > m11 && m00 > m22 {
            let s = (1.0 + m00 - m11 - m22).sqrt() * 2.0;
            Self::from_xyzw(
                0.25 * s,
                (m.y_axis.x + m.x_axis.y) / s,
                (m.z_axis.x + m.x_axis.z) / s,
                (m.y_axis.z - m.z_axis.y) / s,
            )
            .normalize()
        } else if m11 > m22 {
            let s = (1.0 + m11 - m00 - m22).sqrt() * 2.0;
            Self::from_xyzw(
                (m.y_axis.x + m.x_axis.y) / s,
                0.25 * s,
                (m.z_axis.y + m.y_axis.z) / s,
                (m.z_axis.x - m.x_axis.z) / s,
            )
            .normalize()
        } else {
            let s = (1.0 + m22 - m00 - m11).sqrt() * 2.0;
            Self::from_xyzw(
                (m.z_axis.x + m.x_axis.z) / s,
                (m.z_axis.y + m.y_axis.z) / s,
                0.25 * s,
                (m.x_axis.y - m.y_axis.x) / s,
            )
            .normalize()
        }
    }

    #[inline(always)]
    pub fn dot(self, rhs: Self) -> f32 {
        self.x * rhs.x + self.y * rhs.y + self.z * rhs.z + self.w * rhs.w
    }

    #[inline(always)]
    pub fn length_squared(self) -> f32 {
        self.dot(self)
    }

    #[inline(always)]
    pub fn normalize(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > 1e-12 {
            let inv = 1.0 / len_sq.sqrt();
            Self::from_xyzw(self.x * inv, self.y * inv, self.z * inv, self.w * inv)
        } else {
            Self::IDENTITY
        }
    }

    #[inline(always)]
    pub fn conjugate(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, self.w)
    }

    #[inline(always)]
    pub fn inverse(self) -> Self {
        let len_sq = self.length_squared();
        if len_sq > 1e-12 {
            let inv = 1.0 / len_sq;
            Self::from_xyzw(-self.x * inv, -self.y * inv, -self.z * inv, self.w * inv)
        } else {
            Self::IDENTITY
        }
    }

    /// Fast quaternion-vector rotation: `v + 2 * cross(q.xyz, cross(q.xyz, v) + q.w * v)`.
    #[inline(always)]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * 2.0;
        v + t * self.w + u.cross(t)
    }

    /// Spherical linear interpolation along the shortest arc.
    #[inline]
    pub fn slerp(self, mut end: Self, t: f32) -> Self {
        let mut dot = self.dot(end);
        if dot < 0.0 {
            end = -end;
            dot = -dot;
        }
        if dot > 0.9995 {
            return Self::from_xyzw(
                self.x + (end.x - self.x) * t,
                self.y + (end.y - self.y) * t,
                self.z + (end.z - self.z) * t,
                self.w + (end.w - self.w) * t,
            )
            .normalize();
        }
        let theta = dot.clamp(-1.0, 1.0).acos();
        let sin_theta = theta.sin();
        let w1 = ((1.0 - t) * theta).sin() / sin_theta;
        let w2 = (t * theta).sin() / sin_theta;
        Self::from_xyzw(
            self.x * w1 + end.x * w2,
            self.y * w1 + end.y * w2,
            self.z * w1 + end.z * w2,
            self.w * w1 + end.w * w2,
        )
    }

    /// Fast normalized linear interpolation.
    #[inline]
    pub fn nlerp(self, mut end: Self, t: f32) -> Self {
        if self.dot(end) < 0.0 {
            end = -end;
        }
        Self::from_xyzw(
            self.x + (end.x - self.x) * t,
            self.y + (end.y - self.y) * t,
            self.z + (end.z - self.z) * t,
            self.w + (end.w - self.w) * t,
        )
        .normalize()
    }

    /// Integrates an angular velocity `omega` (radians/sec) over `dt`.
    #[inline]
    pub fn integrate_angular_velocity(self, omega: Vec3, dt: f32) -> Self {
        let dq = Self::from_xyzw(omega.x, omega.y, omega.z, 0.0) * self;
        let h = 0.5 * dt;
        Self::from_xyzw(
            self.x + dq.x * h,
            self.y + dq.y * h,
            self.z + dq.z * h,
            self.w + dq.w * h,
        )
        .normalize()
    }

    /// Builds a right-handed look rotation pointing `-Z` along `forward`.
    pub fn look_rotation(forward: Vec3, up: Vec3) -> Self {
        let f = (-forward).normalize_or_zero();
        let r = up.cross(f).normalize_or_zero();
        let u = f.cross(r);
        Self::from_mat3(&Mat3::from_cols(r, u, f))
    }
}

impl Mul for Quat {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self::from_xyzw(
            self.w * rhs.x + self.x * rhs.w + self.y * rhs.z - self.z * rhs.y,
            self.w * rhs.y - self.x * rhs.z + self.y * rhs.w + self.z * rhs.x,
            self.w * rhs.z + self.x * rhs.y - self.y * rhs.x + self.z * rhs.w,
            self.w * rhs.w - self.x * rhs.x - self.y * rhs.y - self.z * rhs.z,
        )
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    #[inline(always)]
    fn mul(self, rhs: Vec3) -> Vec3 {
        self.mul_vec3(rhs)
    }
}

impl Neg for Quat {
    type Output = Self;
    #[inline(always)]
    fn neg(self) -> Self {
        Self::from_xyzw(-self.x, -self.y, -self.z, -self.w)
    }
}
