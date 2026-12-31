use crate::{Quat, Vec3, Vec4};
use bytemuck::{Pod, Zeroable};
use core::ops::Mul;
use serde::{Deserialize, Serialize};

/// Column-major 3x3 matrix.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Mat3 {
    pub x_axis: Vec3,
    pub y_axis: Vec3,
    pub z_axis: Vec3,
}

impl Default for Mat3 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat3 {
    pub const IDENTITY: Self = Self {
        x_axis: Vec3::X,
        y_axis: Vec3::Y,
        z_axis: Vec3::Z,
    };

    #[inline(always)]
    pub const fn from_cols(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3) -> Self {
        Self { x_axis, y_axis, z_axis }
    }

    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        let x2 = q.x + q.x;
        let y2 = q.y + q.y;
        let z2 = q.z + q.z;
        let xx = q.x * x2;
        let xy = q.x * y2;
        let xz = q.x * z2;
        let yy = q.y * y2;
        let yz = q.y * z2;
        let zz = q.z * z2;
        let wx = q.w * x2;
        let wy = q.w * y2;
        let wz = q.w * z2;

        Self {
            x_axis: Vec3::new(1.0 - (yy + zz), xy + wz, xz - wy),
            y_axis: Vec3::new(xy - wz, 1.0 - (xx + zz), yz + wx),
            z_axis: Vec3::new(xz + wy, yz - wx, 1.0 - (xx + yy)),
        }
    }

    #[inline(always)]
    pub fn from_diagonal(diag: Vec3) -> Self {
        Self {
            x_axis: Vec3::new(diag.x, 0.0, 0.0),
            y_axis: Vec3::new(0.0, diag.y, 0.0),
            z_axis: Vec3::new(0.0, 0.0, diag.z),
        }
    }

    #[inline(always)]
    pub fn transpose(&self) -> Self {
        Self {
            x_axis: Vec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
            y_axis: Vec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
            z_axis: Vec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
        }
    }

    #[inline]
    pub fn determinant(&self) -> f32 {
        self.z_axis.dot(self.x_axis.cross(self.y_axis))
    }

    #[inline]
    pub fn inverse(&self) -> Self {
        let tmp0 = self.y_axis.cross(self.z_axis);
        let tmp1 = self.z_axis.cross(self.x_axis);
        let tmp2 = self.x_axis.cross(self.y_axis);
        let det = self.z_axis.dot(tmp2);
        if det.abs() < 1e-12 {
            return Self::IDENTITY;
        }
        let inv_det = 1.0 / det;
        Self::from_cols(tmp0 * inv_det, tmp1 * inv_det, tmp2 * inv_det).transpose()
    }

    #[inline(always)]
    pub fn mul_vec3(&self, v: Vec3) -> Vec3 {
        self.x_axis * v.x + self.y_axis * v.y + self.z_axis * v.z
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    #[inline(always)]
    fn mul(self, rhs: Vec3) -> Vec3 {
        self.mul_vec3(rhs)
    }
}

impl Mul for Mat3 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        Self {
            x_axis: self.mul_vec3(rhs.x_axis),
            y_axis: self.mul_vec3(rhs.y_axis),
            z_axis: self.mul_vec3(rhs.z_axis),
        }
    }
}

/// Column-major 4x4 matrix (64-byte cache-line aligned, SIMD-accelerated multiplication).
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct Mat4 {
    pub x_axis: Vec4,
    pub y_axis: Vec4,
    pub z_axis: Vec4,
    pub w_axis: Vec4,
}

impl Default for Mat4 {
    #[inline(always)]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        x_axis: Vec4::X,
        y_axis: Vec4::Y,
        z_axis: Vec4::Z,
        w_axis: Vec4::W,
    };

    #[inline(always)]
    pub const fn from_cols(x_axis: Vec4, y_axis: Vec4, z_axis: Vec4, w_axis: Vec4) -> Self {
        Self { x_axis, y_axis, z_axis, w_axis }
    }

    #[inline(always)]
    pub const fn to_cols_array_2d(&self) -> [[f32; 4]; 4] {
        [
            self.x_axis.to_array(),
            self.y_axis.to_array(),
            self.z_axis.to_array(),
            self.w_axis.to_array(),
        ]
    }

    #[inline(always)]
    pub const fn from_translation(t: Vec3) -> Self {
        Self {
            x_axis: Vec4::X,
            y_axis: Vec4::Y,
            z_axis: Vec4::Z,
            w_axis: Vec4::new(t.x, t.y, t.z, 1.0),
        }
    }

    #[inline(always)]
    pub const fn from_scale(s: Vec3) -> Self {
        Self {
            x_axis: Vec4::new(s.x, 0.0, 0.0, 0.0),
            y_axis: Vec4::new(0.0, s.y, 0.0, 0.0),
            z_axis: Vec4::new(0.0, 0.0, s.z, 0.0),
            w_axis: Vec4::W,
        }
    }

    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        let m3 = Mat3::from_quat(q);
        Self {
            x_axis: m3.x_axis.extend(0.0),
            y_axis: m3.y_axis.extend(0.0),
            z_axis: m3.z_axis.extend(0.0),
            w_axis: Vec4::W,
        }
    }

    #[inline]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        let m3 = Mat3::from_quat(rotation);
        Self {
            x_axis: (m3.x_axis * scale.x).extend(0.0),
            y_axis: (m3.y_axis * scale.y).extend(0.0),
            z_axis: (m3.z_axis * scale.z).extend(0.0),
            w_axis: translation.extend(1.0),
        }
    }

    /// Right-handed view matrix looking from `eye` toward `target`.
    #[inline]
    pub fn look_at_rh(eye: Vec3, target: Vec3, up: Vec3) -> Self {
        let f = (target - eye).normalize_or_zero();
        let s = f.cross(up).normalize_or_zero();
        let u = s.cross(f);
        Self {
            x_axis: Vec4::new(s.x, u.x, -f.x, 0.0),
            y_axis: Vec4::new(s.y, u.y, -f.y, 0.0),
            z_axis: Vec4::new(s.z, u.z, -f.z, 0.0),
            w_axis: Vec4::new(-s.dot(eye), -u.dot(eye), f.dot(eye), 1.0),
        }
    }

    /// Right-handed perspective projection with `[0, 1]` NDC depth (WebGPU / Vulkan / DX12).
    #[inline]
    pub fn perspective_rh(fov_y_rad: f32, aspect: f32, near: f32, far: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        let inv_nf = 1.0 / (near - far);
        Self {
            x_axis: Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            y_axis: Vec4::new(0.0, f, 0.0, 0.0),
            z_axis: Vec4::new(0.0, 0.0, far * inv_nf, -1.0),
            w_axis: Vec4::new(0.0, 0.0, near * far * inv_nf, 0.0),
        }
    }

    /// Right-handed infinite reverse-Z perspective projection (`1.0` at near, `0.0` at infinity).
    #[inline]
    pub fn perspective_infinite_reverse_rh(fov_y_rad: f32, aspect: f32, near: f32) -> Self {
        let f = 1.0 / (fov_y_rad * 0.5).tan();
        Self {
            x_axis: Vec4::new(f / aspect, 0.0, 0.0, 0.0),
            y_axis: Vec4::new(0.0, f, 0.0, 0.0),
            z_axis: Vec4::new(0.0, 0.0, 0.0, -1.0),
            w_axis: Vec4::new(0.0, 0.0, near, 0.0),
        }
    }

    /// Right-handed orthographic projection with `[0, 1]` NDC depth.
    #[inline]
    pub fn orthographic_rh(
        left: f32,
        right: f32,
        bottom: f32,
        top: f32,
        near: f32,
        far: f32,
    ) -> Self {
        let rml = 1.0 / (right - left);
        let tmb = 1.0 / (top - bottom);
        let fmn = 1.0 / (far - near);
        Self {
            x_axis: Vec4::new(2.0 * rml, 0.0, 0.0, 0.0),
            y_axis: Vec4::new(0.0, 2.0 * tmb, 0.0, 0.0),
            z_axis: Vec4::new(0.0, 0.0, -fmn, 0.0),
            w_axis: Vec4::new(
                -(right + left) * rml,
                -(top + bottom) * tmb,
                -near * fmn,
                1.0,
            ),
        }
    }

    #[inline(always)]
    pub fn transpose(&self) -> Self {
        Self {
            x_axis: Vec4::new(self.x_axis.x, self.y_axis.x, self.z_axis.x, self.w_axis.x),
            y_axis: Vec4::new(self.x_axis.y, self.y_axis.y, self.z_axis.y, self.w_axis.y),
            z_axis: Vec4::new(self.x_axis.z, self.y_axis.z, self.z_axis.z, self.w_axis.z),
            w_axis: Vec4::new(self.x_axis.w, self.y_axis.w, self.z_axis.w, self.w_axis.w),
        }
    }

    #[inline(always)]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use core::arch::x86_64::*;
            let c0 = _mm_loadu_ps(&self.x_axis.x);
            let c1 = _mm_loadu_ps(&self.y_axis.x);
            let c2 = _mm_loadu_ps(&self.z_axis.x);
            let c3 = _mm_loadu_ps(&self.w_axis.x);
            let vx = _mm_set1_ps(v.x);
            let vy = _mm_set1_ps(v.y);
            let vz = _mm_set1_ps(v.z);
            let vw = _mm_set1_ps(v.w);
            let r = _mm_add_ps(
                _mm_add_ps(_mm_mul_ps(c0, vx), _mm_mul_ps(c1, vy)),
                _mm_add_ps(_mm_mul_ps(c2, vz), _mm_mul_ps(c3, vw)),
            );
            let mut out = [0.0f32; 4];
            _mm_storeu_ps(out.as_mut_ptr(), r);
            Vec4::from_array(out)
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            self.x_axis * v.x + self.y_axis * v.y + self.z_axis * v.z + self.w_axis * v.w
        }
    }

    #[inline(always)]
    pub fn mul_mat4(&self, rhs: &Self) -> Self {
        Self {
            x_axis: self.mul_vec4(rhs.x_axis),
            y_axis: self.mul_vec4(rhs.y_axis),
            z_axis: self.mul_vec4(rhs.z_axis),
            w_axis: self.mul_vec4(rhs.w_axis),
        }
    }

    #[inline(always)]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        let r = self.mul_vec4(p.extend(1.0));
        if r.w != 1.0 && r.w.abs() > 1e-12 {
            r.truncate() / r.w
        } else {
            r.truncate()
        }
    }

    #[inline(always)]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        (self.x_axis * v.x + self.y_axis * v.y + self.z_axis * v.z).truncate()
    }

    /// General 4x4 matrix inverse via 2x2 sub-determinant cofactors.
    pub fn inverse(&self) -> Self {
        let a = self.x_axis.truncate();
        let b = self.y_axis.truncate();
        let c = self.z_axis.truncate();
        let d = self.w_axis.truncate();

        let x = self.x_axis.w;
        let y = self.y_axis.w;
        let z = self.z_axis.w;
        let w = self.w_axis.w;

        let s = a.cross(b);
        let t = c.cross(d);
        let u = a * y - b * x;
        let v = c * w - d * z;

        let det = s.dot(v) + t.dot(u);
        if det.abs() < 1e-12 {
            return Self::IDENTITY;
        }
        let inv_det = 1.0 / det;
        let s = s * inv_det;
        let t = t * inv_det;
        let u = u * inv_det;
        let v = v * inv_det;

        let r0 = b.cross(v) + t * y;
        let r1 = v.cross(a) - t * x;
        let r2 = d.cross(u) + s * w;
        let r3 = u.cross(c) - s * z;

        Self {
            x_axis: Vec4::new(r0.x, r1.x, r2.x, r3.x),
            y_axis: Vec4::new(r0.y, r1.y, r2.y, r3.y),
            z_axis: Vec4::new(r0.z, r1.z, r2.z, r3.z),
            w_axis: Vec4::new(-b.dot(t), a.dot(t), -d.dot(s), c.dot(s)),
        }
    }

    #[inline(always)]
    pub fn row(&self, index: usize) -> Vec4 {
        match index {
            0 => Vec4::new(self.x_axis.x, self.y_axis.x, self.z_axis.x, self.w_axis.x),
            1 => Vec4::new(self.x_axis.y, self.y_axis.y, self.z_axis.y, self.w_axis.y),
            2 => Vec4::new(self.x_axis.z, self.y_axis.z, self.z_axis.z, self.w_axis.z),
            3 => Vec4::new(self.x_axis.w, self.y_axis.w, self.z_axis.w, self.w_axis.w),
            _ => panic!("Mat4 row index out of bounds"),
        }
    }
}

impl Mul for Mat4 {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: Self) -> Self {
        self.mul_mat4(&rhs)
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    #[inline(always)]
    fn mul(self, rhs: Vec4) -> Vec4 {
        self.mul_vec4(rhs)
    }
}
