use crate::meshlet::{bake_meshlets, Meshlet};
use bytemuck::{Pod, Zeroable};
use fornax_math::{Aabb, BoundingSphere, Vec2, Vec3};

/// 48-byte GPU-aligned PBR mesh vertex (position, normal, tangent + handedness, uv).
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub tangent: [f32; 4],
    pub uv: [f32; 2],
}

impl Vertex {
    pub const fn new(pos: Vec3, normal: Vec3, tangent: [f32; 4], uv: Vec2) -> Self {
        Self {
            position: pos.to_array(),
            normal: normal.to_array(),
            tangent,
            uv: uv.to_array(),
        }
    }
}

/// Complete CPU-side mesh ready for GPU upload, including pre-baked meshlets for GPU-driven culling.
#[derive(Clone, Debug)]
pub struct MeshData {
    pub name: String,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub aabb: Aabb,
    pub bounding_sphere: BoundingSphere,
    pub meshlets: Vec<Meshlet>,
    /// Flattened index buffer grouped contiguously by meshlet so each surviving meshlet
    /// can be dispatched directly via `draw_indexed_indirect` / `multi_draw_indexed_indirect`.
    pub meshlet_indices: Vec<u32>,
}

impl MeshData {
    pub fn new(name: impl Into<String>, mut vertices: Vec<Vertex>, indices: Vec<u32>) -> Self {
        compute_tangents(&mut vertices, &indices);
        let positions: Vec<Vec3> = vertices.iter().map(|v| Vec3::from_array(v.position)).collect();
        let aabb = Aabb::from_points(&positions);
        let bounding_sphere = BoundingSphere::from_points(&positions);
        let (meshlets, meshlet_indices) = bake_meshlets(&vertices, &indices);
        Self {
            name: name.into(),
            vertices,
            indices,
            aabb,
            bounding_sphere,
            meshlets,
            meshlet_indices,
        }
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// MikkTSpace-style orthogonalized vertex tangent computation for normal mapping.
pub fn compute_tangents(vertices: &mut [Vertex], indices: &[u32]) {
    let mut tan1 = vec![Vec3::ZERO; vertices.len()];
    let mut tan2 = vec![Vec3::ZERO; vertices.len()];

    for tri in indices.as_chunks::<3>().0 {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);
        let uv0 = vertices[i0].uv;
        let uv1 = vertices[i1].uv;
        let uv2 = vertices[i2].uv;

        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];

        let det = du1 * dv2 - du2 * dv1;
        let r = if det.abs() > 1e-8 { 1.0 / det } else { 0.0 };
        let sdir = (e1 * dv2 - e2 * dv1) * r;
        let tdir = (e2 * du1 - e1 * du2) * r;

        tan1[i0] += sdir;
        tan1[i1] += sdir;
        tan1[i2] += sdir;
        tan2[i0] += tdir;
        tan2[i1] += tdir;
        tan2[i2] += tdir;
    }

    for (i, v) in vertices.iter_mut().enumerate() {
        let n = Vec3::from_array(v.normal).normalize_or_zero();
        let t = tan1[i];
        let ortho = (t - n * n.dot(t)).normalize_or_zero();
        let final_t = if ortho.length_squared() > 1e-6 {
            ortho
        } else {
            n.any_orthonormal_vector()
        };
        let handedness = if n.cross(t).dot(tan2[i]) < 0.0 { -1.0 } else { 1.0 };
        v.tangent = [final_t.x, final_t.y, final_t.z, handedness];
    }
}
