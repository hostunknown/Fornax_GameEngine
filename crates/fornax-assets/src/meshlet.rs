use crate::Vertex;
use bytemuck::{Pod, Zeroable};
use fornax_math::{BoundingSphere, Vec3};

pub const MAX_MESHLET_VERTICES: usize = 64;
pub const MAX_MESHLET_TRIANGLES: usize = 124;

/// GPU-ready meshlet cluster descriptor (48 bytes, 16-byte aligned).
///
/// Includes tight bounding sphere AND normal backface cone for single-instruction GPU compute culling.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct Meshlet {
    pub index_offset: u32,
    pub index_count: u32,
    pub vertex_count: u32,
    pub triangle_count: u32,
    pub bounds_center: [f32; 3],
    pub bounds_radius: f32,
    pub cone_axis: [f32; 3],
    /// `sin(half_cone_angle)` (or `>= 1.0` when cluster normals span > 90 deg and cannot be cone-culled).
    pub cone_cutoff: f32,
}

/// Partitions an indexed triangle mesh into spatially coherent GPU meshlets (`<= 64` vertices,
/// `<= 124` triangles per cluster) and computes tight bounding spheres and backface normal cones.
pub fn bake_meshlets(vertices: &[Vertex], indices: &[u32]) -> (Vec<Meshlet>, Vec<u32>) {
    let tri_count = indices.len() / 3;
    if tri_count == 0 {
        return (Vec::new(), Vec::new());
    }

    // Precompute triangle centroids & geometric normals for spatial Morton/centroid sorting.
    let mut tri_order: Vec<(usize, Vec3, Vec3)> = Vec::with_capacity(tri_count);
    for t in 0..tri_count {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
            continue;
        }
        let p0 = Vec3::from_array(vertices[i0].position);
        let p1 = Vec3::from_array(vertices[i1].position);
        let p2 = Vec3::from_array(vertices[i2].position);
        let centroid = (p0 + p1 + p2) * (1.0 / 3.0);
        let normal = (p1 - p0).cross(p2 - p0).normalize_or_zero();
        tri_order.push((t, centroid, normal));
    }

    // Compute spatial Morton-like key across bounding box for cache-friendly spatial clustering.
    let mut min_c = Vec3::splat(f32::INFINITY);
    let mut max_c = Vec3::splat(f32::NEG_INFINITY);
    for (_, c, _) in &tri_order {
        min_c = min_c.min(*c);
        max_c = max_c.max(*c);
    }
    let inv_ext = Vec3::new(
        if (max_c.x - min_c.x) > 1e-6 { 1023.0 / (max_c.x - min_c.x) } else { 0.0 },
        if (max_c.y - min_c.y) > 1e-6 { 1023.0 / (max_c.y - min_c.y) } else { 0.0 },
        if (max_c.z - min_c.z) > 1e-6 { 1023.0 / (max_c.z - min_c.z) } else { 0.0 },
    );

    tri_order.sort_unstable_by_key(|(_, c, _)| {
        let qx = ((c.x - min_c.x) * inv_ext.x).clamp(0.0, 1023.0) as u32;
        let qy = ((c.y - min_c.y) * inv_ext.y).clamp(0.0, 1023.0) as u32;
        let qz = ((c.z - min_c.z) * inv_ext.z).clamp(0.0, 1023.0) as u32;
        morton_3d_10bit(qx, qy, qz)
    });

    let mut meshlets = Vec::new();
    let mut meshlet_indices = Vec::with_capacity(indices.len());
    // O(1) stamp-table membership tracking eliminates per-vertex linear search!
    let mut vert_stamp = vec![0u32; vertices.len()];
    let mut current_stamp = 1u32;
    let mut used_count = 0usize;
    let mut cluster_positions: Vec<Vec3> = Vec::with_capacity(MAX_MESHLET_VERTICES);
    let mut cluster_normals: Vec<Vec3> = Vec::with_capacity(MAX_MESHLET_TRIANGLES);
    let mut cluster_start = 0u32;
    let mut cluster_tris = 0usize;

    let flush = |meshlets: &mut Vec<Meshlet>,
                 cluster_start: u32,
                 cluster_tris: usize,
                 used_count: &mut usize,
                 current_stamp: &mut u32,
                 cluster_positions: &mut Vec<Vec3>,
                 cluster_normals: &mut Vec<Vec3>| {
        if cluster_tris == 0 {
            return;
        }
        let sphere = BoundingSphere::from_points(cluster_positions);
        let (cone_axis, cone_cutoff) = compute_normal_cone(cluster_normals);
        meshlets.push(Meshlet {
            index_offset: cluster_start,
            index_count: (cluster_tris * 3) as u32,
            vertex_count: *used_count as u32,
            triangle_count: cluster_tris as u32,
            bounds_center: sphere.center,
            bounds_radius: sphere.radius,
            cone_axis: cone_axis.to_array(),
            cone_cutoff,
        });
        *used_count = 0;
        *current_stamp += 1;
        cluster_positions.clear();
        cluster_normals.clear();
    };

    for (t, _, normal) in tri_order {
        let i0 = indices[t * 3] as usize;
        let i1 = indices[t * 3 + 1] as usize;
        let i2 = indices[t * 3 + 2] as usize;
        let mut new_verts = 0usize;
        if vert_stamp[i0] != current_stamp {
            new_verts += 1;
        }
        if i1 != i0 && vert_stamp[i1] != current_stamp {
            new_verts += 1;
        }
        if i2 != i0 && i2 != i1 && vert_stamp[i2] != current_stamp {
            new_verts += 1;
        }
        if cluster_tris >= MAX_MESHLET_TRIANGLES || used_count + new_verts > MAX_MESHLET_VERTICES {
            flush(
                &mut meshlets,
                cluster_start,
                cluster_tris,
                &mut used_count,
                &mut current_stamp,
                &mut cluster_positions,
                &mut cluster_normals,
            );
            cluster_start = meshlet_indices.len() as u32;
            cluster_tris = 0;
        }
        for v in [i0, i1, i2] {
            meshlet_indices.push(v as u32);
            if vert_stamp[v] != current_stamp {
                vert_stamp[v] = current_stamp;
                used_count += 1;
                cluster_positions.push(Vec3::from_array(vertices[v].position));
            }
        }
        cluster_normals.push(normal);
        cluster_tris += 1;
    }

    flush(
        &mut meshlets,
        cluster_start,
        cluster_tris,
        &mut used_count,
        &mut current_stamp,
        &mut cluster_positions,
        &mut cluster_normals,
    );

    (meshlets, meshlet_indices)
}

fn compute_normal_cone(normals: &[Vec3]) -> (Vec3, f32) {
    let mut avg = Vec3::ZERO;
    for &n in normals {
        avg += n;
    }
    let len = avg.length();
    if len < 1e-5 {
        return (Vec3::Y, 1.0); // Degenerate/omnidirectional cluster: disable cone culling
    }
    let axis = avg / len;
    let mut min_dot = 1.0f32;
    for &n in normals {
        min_dot = min_dot.min(axis.dot(n));
    }
    if min_dot <= 0.1 {
        // Cone half-angle approaches or exceeds 90 deg -> cannot backface cone-cull safely.
        return (axis, 1.0);
    }
    let sin_half_angle = (1.0 - min_dot * min_dot).max(0.0).sqrt();
    (axis, sin_half_angle)
}

#[inline]
fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x3FF;
    v = (v | (v << 16)) & 0x0300_00FF;
    v = (v | (v << 8)) & 0x0300_F00F;
    v = (v | (v << 4)) & 0x030C_30C3;
    v = (v | (v << 2)) & 0x0924_9249;
    v
}

#[inline]
fn morton_3d_10bit(x: u32, y: u32, z: u32) -> u32 {
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}
