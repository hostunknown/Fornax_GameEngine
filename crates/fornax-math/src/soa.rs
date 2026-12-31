use crate::{Mat4, Quat, Transform, Vec3};

/// Structure-of-Arrays (SoA) transform storage for extreme cache-line efficiency
/// and LLVM auto-vectorization / AVX2 batch updates.
#[derive(Clone, Debug, Default)]
pub struct SoaTransforms {
    pub px: Vec<f32>,
    pub py: Vec<f32>,
    pub pz: Vec<f32>,
    pub qx: Vec<f32>,
    pub qy: Vec<f32>,
    pub qz: Vec<f32>,
    pub qw: Vec<f32>,
    pub sx: Vec<f32>,
    pub sy: Vec<f32>,
    pub sz: Vec<f32>,
}

impl SoaTransforms {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            px: Vec::with_capacity(cap),
            py: Vec::with_capacity(cap),
            pz: Vec::with_capacity(cap),
            qx: Vec::with_capacity(cap),
            qy: Vec::with_capacity(cap),
            qz: Vec::with_capacity(cap),
            qw: Vec::with_capacity(cap),
            sx: Vec::with_capacity(cap),
            sy: Vec::with_capacity(cap),
            sz: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.px.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.px.is_empty()
    }

    pub fn push(&mut self, t: Transform) {
        self.px.push(t.translation.x);
        self.py.push(t.translation.y);
        self.pz.push(t.translation.z);
        self.qx.push(t.rotation.x);
        self.qy.push(t.rotation.y);
        self.qz.push(t.rotation.z);
        self.qw.push(t.rotation.w);
        self.sx.push(t.scale.x);
        self.sy.push(t.scale.y);
        self.sz.push(t.scale.z);
    }

    /// Vectorizable linear position integration `p += v * dt`.
    #[inline]
    pub fn integrate_linear(&mut self, vx: &[f32], vy: &[f32], vz: &[f32], dt: f32) {
        let n = self.len().min(vx.len()).min(vy.len()).min(vz.len());
        let px = &mut self.px[..n];
        let py = &mut self.py[..n];
        let pz = &mut self.pz[..n];
        for i in 0..n {
            px[i] += vx[i] * dt;
        }
        for i in 0..n {
            py[i] += vy[i] * dt;
        }
        for i in 0..n {
            pz[i] += vz[i] * dt;
        }
    }

    /// Batch converts all SoA transforms into GPU-ready `Mat4` matrices.
    pub fn compute_matrices(&self, out: &mut Vec<Mat4>) {
        let n = self.len();
        out.clear();
        out.reserve(n);
        for i in 0..n {
            let t = Vec3::new(self.px[i], self.py[i], self.pz[i]);
            let q = Quat::from_xyzw(self.qx[i], self.qy[i], self.qz[i], self.qw[i]);
            let s = Vec3::new(self.sx[i], self.sy[i], self.sz[i]);
            out.push(Mat4::from_scale_rotation_translation(s, q, t));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Aabb, Frustum, Ray};

    #[test]
    fn mat4_inverse_and_projection() {
        let t = Transform::from_xyz(3.0, -4.5, 12.0)
            .with_rotation(Quat::from_euler_yxz(0.7, -0.3, 0.2))
            .with_scale(Vec3::new(1.5, 2.0, 0.5));
        let m = t.to_mat4();
        let inv = m.inverse();
        let id = m * inv;
        assert!((id.x_axis.x - 1.0).abs() < 1e-4);
        assert!((id.y_axis.y - 1.0).abs() < 1e-4);
        assert!((id.z_axis.z - 1.0).abs() < 1e-4);
        assert!((id.w_axis.w - 1.0).abs() < 1e-4);
        assert!(id.w_axis.truncate().length() < 1e-4);

        let proj = Mat4::perspective_rh(crate::deg_to_rad(60.0), 16.0 / 9.0, 0.1, 500.0);
        let view = Mat4::look_at_rh(Vec3::new(0.0, 2.0, 5.0), Vec3::ZERO, Vec3::UP);
        let frustum = Frustum::from_view_proj(&(proj * view));
        assert!(frustum.intersects_aabb(&Aabb::from_center_half_extents(Vec3::ZERO, Vec3::ONE)));
        assert!(!frustum.intersects_aabb(&Aabb::from_center_half_extents(
            Vec3::new(0.0, 0.0, 50.0),
            Vec3::ONE
        )));
    }

    #[test]
    fn ray_intersections_and_soa() {
        let ray = Ray::new(Vec3::new(0.0, 0.0, 5.0), Vec3::NEG_Z);
        let hit = ray.intersect_sphere(Vec3::ZERO, 1.0, 100.0).unwrap();
        assert!((hit.t - 4.0).abs() < 1e-5);
        assert!((hit.normal - Vec3::Z).length() < 1e-5);

        let tri = ray
            .intersect_triangle(
                Vec3::new(-1.0, -1.0, 0.0),
                Vec3::new(1.0, -1.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
                100.0,
            )
            .unwrap();
        assert!((tri.t - 5.0).abs() < 1e-5);

        let mut soa = SoaTransforms::with_capacity(4);
        for i in 0..4 {
            soa.push(Transform::from_xyz(i as f32, 0.0, 0.0));
        }
        soa.integrate_linear(&[1.0; 4], &[2.0; 4], &[3.0; 4], 0.5);
        assert!((soa.px[2] - 2.5).abs() < 1e-6);
        assert!((soa.py[0] - 1.0).abs() < 1e-6);
    }
}
