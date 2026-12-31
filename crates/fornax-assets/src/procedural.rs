use crate::{MeshData, Vertex};
use fornax_math::{Vec2, Vec3, PI, TAU};

/// High-precision UV sphere with smooth normals and tangent basis.
pub fn create_uv_sphere(radius: f32, segments: u32, rings: u32) -> MeshData {
    let seg = segments.max(8);
    let rng = rings.max(6);
    let mut vertices = Vec::with_capacity(((seg + 1) * (rng + 1)) as usize);
    let mut indices = Vec::with_capacity((seg * rng * 6) as usize);

    for r in 0..=rng {
        let v = r as f32 / rng as f32;
        let phi = v * PI;
        let (sin_p, cos_p) = phi.sin_cos();
        for s in 0..=seg {
            let u = s as f32 / seg as f32;
            let theta = u * TAU;
            let (sin_t, cos_t) = theta.sin_cos();
            let normal = Vec3::new(sin_p * cos_t, cos_p, sin_p * sin_t);
            let pos = normal * radius;
            vertices.push(Vertex::new(pos, normal, [1.0, 0.0, 0.0, 1.0], Vec2::new(u, v)));
        }
    }

    let stride = seg + 1;
    for r in 0..rng {
        for s in 0..seg {
            let i0 = r * stride + s;
            let i1 = i0 + 1;
            let i2 = (r + 1) * stride + s;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i1, i2, i1, i3, i2]);
        }
    }

    MeshData::new("UVSphere", vertices, indices)
}

/// Beveled/clean axis-aligned box with sharp face normals and clean UVs.
pub fn create_box(half_extents: Vec3) -> MeshData {
    let (hx, hy, hz) = (half_extents.x, half_extents.y, half_extents.z);
    let faces = [
        // +Z
        (
            Vec3::Z,
            [
                Vec3::new(-hx, -hy, hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(-hx, hy, hz),
            ],
        ),
        // -Z
        (
            Vec3::NEG_Z,
            [
                Vec3::new(hx, -hy, -hz),
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, hy, -hz),
                Vec3::new(hx, hy, -hz),
            ],
        ),
        // +X
        (
            Vec3::X,
            [
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(hx, hy, hz),
            ],
        ),
        // -X
        (
            -Vec3::X,
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, -hy, hz),
                Vec3::new(-hx, hy, hz),
                Vec3::new(-hx, hy, -hz),
            ],
        ),
        // +Y
        (
            Vec3::Y,
            [
                Vec3::new(-hx, hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(-hx, hy, -hz),
            ],
        ),
        // -Y
        (
            -Vec3::Y,
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(-hx, -hy, hz),
            ],
        ),
    ];

    let uvs = [Vec2::new(0.0, 1.0), Vec2::new(1.0, 1.0), Vec2::new(1.0, 0.0), Vec2::new(0.0, 0.0)];
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);

    for (face_idx, (normal, corners)) in faces.iter().enumerate() {
        let base = (face_idx * 4) as u32;
        for (c, &uv) in corners.iter().zip(uvs.iter()) {
            vertices.push(Vertex::new(*c, *normal, [1.0, 0.0, 0.0, 1.0], uv));
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::new("Box", vertices, indices)
}

/// Subdivided ground plane centered at origin with `+Y` normal.
pub fn create_plane(width: f32, depth: f32, subdivisions: u32) -> MeshData {
    let sub = subdivisions.max(1);
    let verts_per_row = sub + 1;
    let mut vertices = Vec::with_capacity((verts_per_row * verts_per_row) as usize);
    let mut indices = Vec::with_capacity((sub * sub * 6) as usize);

    for z in 0..=sub {
        let vz = z as f32 / sub as f32;
        for x in 0..=sub {
            let vx = x as f32 / sub as f32;
            let px = (vx - 0.5) * width;
            let pz = (vz - 0.5) * depth;
            vertices.push(Vertex::new(
                Vec3::new(px, 0.0, pz),
                Vec3::Y,
                [1.0, 0.0, 0.0, 1.0],
                Vec2::new(vx, vz),
            ));
        }
    }

    for z in 0..sub {
        for x in 0..sub {
            let i0 = z * verts_per_row + x;
            let i1 = i0 + 1;
            let i2 = (z + 1) * verts_per_row + x;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    MeshData::new("Plane", vertices, indices)
}

/// Smooth mathematical torus knot / ring ideal for showcasing specular GGX highlights and GI bounce.
pub fn create_torus(major_r: f32, minor_r: f32, major_seg: u32, minor_seg: u32) -> MeshData {
    let maj = major_seg.max(12);
    let min = minor_seg.max(8);
    let mut vertices = Vec::with_capacity(((maj + 1) * (min + 1)) as usize);
    let mut indices = Vec::with_capacity((maj * min * 6) as usize);

    for i in 0..=maj {
        let u = i as f32 / maj as f32;
        let theta = u * TAU;
        let (sin_t, cos_t) = theta.sin_cos();
        let ring_center = Vec3::new(cos_t * major_r, 0.0, sin_t * major_r);
        for j in 0..=min {
            let v = j as f32 / min as f32;
            let phi = v * TAU;
            let (sin_p, cos_p) = phi.sin_cos();
            let normal = Vec3::new(cos_t * cos_p, sin_p, sin_t * cos_p).normalize();
            let pos = ring_center + normal * minor_r;
            vertices.push(Vertex::new(pos, normal, [1.0, 0.0, 0.0, 1.0], Vec2::new(u * 4.0, v * 2.0)));
        }
    }

    let stride = min + 1;
    for i in 0..maj {
        for j in 0..min {
            let i0 = i * stride + j;
            let i1 = i0 + 1;
            let i2 = (i + 1) * stride + j;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    MeshData::new("Torus", vertices, indices)
}

/// Sculpted architectural cylinder / fluted column.
pub fn create_cylinder(radius: f32, height: f32, segments: u32, fluted: bool) -> MeshData {
    let seg = segments.max(12);
    let half_h = height * 0.5;
    let mut vertices = Vec::new();
    let mut indices = Vec::new();

    // Side wall
    for s in 0..=seg {
        let u = s as f32 / seg as f32;
        let angle = u * TAU;
        let flute = if fluted { 1.0 - 0.055 * (angle * 12.0).cos().max(0.0) } else { 1.0 };
        let r = radius * flute;
        let (sin_a, cos_a) = angle.sin_cos();
        let n = Vec3::new(cos_a, 0.0, sin_a);
        vertices.push(Vertex::new(
            Vec3::new(cos_a * r, -half_h, sin_a * r),
            n,
            [1.0, 0.0, 0.0, 1.0],
            Vec2::new(u * 3.0, 1.0),
        ));
        vertices.push(Vertex::new(
            Vec3::new(cos_a * r, half_h, sin_a * r),
            n,
            [1.0, 0.0, 0.0, 1.0],
            Vec2::new(u * 3.0, 0.0),
        ));
    }
    for s in 0..seg {
        let b = s * 2;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 1, b + 3, b + 2]);
    }

    // Top & bottom caps
    for &(y, ny, flip) in &[(half_h, 1.0f32, false), (-half_h, -1.0f32, true)] {
        let center_idx = vertices.len() as u32;
        vertices.push(Vertex::new(
            Vec3::new(0.0, y, 0.0),
            Vec3::new(0.0, ny, 0.0),
            [1.0, 0.0, 0.0, 1.0],
            Vec2::new(0.5, 0.5),
        ));
        let ring_start = vertices.len() as u32;
        for s in 0..=seg {
            let angle = (s as f32 / seg as f32) * TAU;
            let (sin_a, cos_a) = angle.sin_cos();
            vertices.push(Vertex::new(
                Vec3::new(cos_a * radius, y, sin_a * radius),
                Vec3::new(0.0, ny, 0.0),
                [1.0, 0.0, 0.0, 1.0],
                Vec2::new(0.5 + 0.5 * cos_a, 0.5 + 0.5 * sin_a),
            ));
        }
        for s in 0..seg {
            let a = ring_start + s;
            let b = ring_start + s + 1;
            if flip {
                indices.extend_from_slice(&[center_idx, a, b]);
            } else {
                indices.extend_from_slice(&[center_idx, b, a]);
            }
        }
    }

    MeshData::new(if fluted { "FlutedColumn" } else { "Cylinder" }, vertices, indices)
}

/// Sculpted torus-knot hero sculpture (high triangle density ideal for showcasing GPU meshlets & PBR).
pub fn create_torus_knot(p: f32, q: f32, radius: f32, tube: f32, tubular_seg: u32, radial_seg: u32) -> MeshData {
    let t_seg = tubular_seg.max(64);
    let r_seg = radial_seg.max(12);

    let eval = |u: f32| -> Vec3 {
        let cu = (p * u).cos();
        let su = (p * u).sin();
        let qu = q * u;
        let r = radius * (2.0 + qu.cos()) * 0.5;
        Vec3::new(r * cu, radius * qu.sin() * 0.5, r * su)
    };

    let mut vertices = Vec::with_capacity(((t_seg + 1) * (r_seg + 1)) as usize);
    let mut indices = Vec::with_capacity((t_seg * r_seg * 6) as usize);

    for i in 0..=t_seg {
        let u_frac = i as f32 / t_seg as f32;
        let u = u_frac * TAU;
        let center = eval(u);
        let next = eval(u + 0.002);
        let tangent = (next - center).normalize_or_zero();
        let normal_ref = (center + Vec3::new(0.0, 0.01, 0.0)).normalize_or_zero();
        let binormal = tangent.cross(normal_ref).normalize_or_zero();
        let normal_frame = binormal.cross(tangent).normalize_or_zero();

        for j in 0..=r_seg {
            let v_frac = j as f32 / r_seg as f32;
            let v = v_frac * TAU;
            let (sv, cv) = v.sin_cos();
            let n = (normal_frame * cv + binormal * sv).normalize_or_zero();
            let pos = center + n * tube;
            vertices.push(Vertex::new(
                pos,
                n,
                [tangent.x, tangent.y, tangent.z, 1.0],
                Vec2::new(u_frac * 8.0, v_frac * 2.0),
            ));
        }
    }

    let stride = r_seg + 1;
    for i in 0..t_seg {
        for j in 0..r_seg {
            let a = i * stride + j;
            let b = a + 1;
            let c = (i + 1) * stride + j;
            let d = c + 1;
            indices.extend_from_slice(&[a, b, c, b, d, c]);
        }
    }

    MeshData::new("TorusKnot", vertices, indices)
}

/// Procedural terrain mesh using multi-octave value noise with smooth analytical normals.
pub fn create_terrain(size: f32, resolution: u32, max_height: f32) -> MeshData {
    let res = resolution.max(8);
    let stride = res + 1;
    let mut heights = vec![0.0f32; (stride * stride) as usize];

    for z in 0..=res {
        for x in 0..=res {
            let nx = (x as f32 / res as f32) - 0.5;
            let nz = (z as f32 / res as f32) - 0.5;
            let dist = (nx * nx + nz * nz).sqrt();
            // Keep center sanctuary flat for architectural courtyard, raise dramatic rim hills around it!
            let rim = ((dist - 0.18) / 0.32).clamp(0.0, 1.0);
            let rim_smooth = rim * rim * (3.0 - 2.0 * rim);
            let h = fbm2(nx * 7.5 + 1.3, nz * 7.5 - 0.7) * max_height * rim_smooth;
            heights[(z * stride + x) as usize] = h;
        }
    }

    let step = size / res as f32;
    let mut vertices = Vec::with_capacity((stride * stride) as usize);
    for z in 0..=res {
        for x in 0..=res {
            let h = heights[(z * stride + x) as usize];
            let hl = heights[(z * stride + x.saturating_sub(1)) as usize];
            let hr = heights[(z * stride + (x + 1).min(res)) as usize];
            let hd = heights[(z.saturating_sub(1) * stride + x) as usize];
            let hu = heights[((z + 1).min(res) * stride + x) as usize];
            let normal = Vec3::new(hl - hr, 2.0 * step, hd - hu).normalize_or_zero();
            let px = (x as f32 / res as f32 - 0.5) * size;
            let pz = (z as f32 / res as f32 - 0.5) * size;
            vertices.push(Vertex::new(
                Vec3::new(px, h, pz),
                normal,
                [1.0, 0.0, 0.0, 1.0],
                Vec2::new(x as f32 / res as f32 * 8.0, z as f32 / res as f32 * 8.0),
            ));
        }
    }

    let mut indices = Vec::with_capacity((res * res * 6) as usize);
    for z in 0..res {
        for x in 0..res {
            let i0 = z * stride + x;
            let i1 = i0 + 1;
            let i2 = (z + 1) * stride + x;
            let i3 = i2 + 1;
            indices.extend_from_slice(&[i0, i2, i1, i1, i2, i3]);
        }
    }
    MeshData::new("ProceduralTerrain", vertices, indices)
}

fn hash2(x: i32, y: i32) -> f32 {
    let mut n = x.wrapping_mul(374_761_393).wrapping_add(y.wrapping_mul(668_265_263));
    n = (n ^ (n >> 13)).wrapping_mul(1_274_126_177);
    ((n ^ (n >> 16)) as u32) as f32 / (u32::MAX as f32)
}

fn value_noise2(x: f32, y: f32) -> f32 {
    let xi = x.floor() as i32;
    let yi = y.floor() as i32;
    let xf = x - xi as f32;
    let yf = y - yi as f32;
    let u = xf * xf * (3.0 - 2.0 * xf);
    let v = yf * yf * (3.0 - 2.0 * yf);
    let a = hash2(xi, yi);
    let b = hash2(xi + 1, yi);
    let c = hash2(xi, yi + 1);
    let d = hash2(xi + 1, yi + 1);
    a + (b - a) * u + (c - a) * v + (a - b - c + d) * u * v
}

pub fn fbm2(mut x: f32, mut y: f32) -> f32 {
    let mut val = 0.0;
    let mut amp = 0.5;
    for _ in 0..5 {
        val += amp * value_noise2(x, y);
        x *= 2.03;
        y *= 2.01;
        amp *= 0.5;
    }
    val
}
