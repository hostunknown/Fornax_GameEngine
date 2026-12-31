use crate::collider::ColliderShape;
use fornax_math::{Aabb, Mat3, Quat, Ray, RayHit, Vec3};

/// Single contact point between body A and body B.
///
/// Convention: `normal` is a unit vector pointing **from A toward B** (separating B along
/// `+normal` and A along `-normal` resolves the penetration).
#[derive(Copy, Clone, Debug)]
pub struct ContactPoint {
    pub position: Vec3,
    pub normal: Vec3,
    pub penetration: f32,
}

#[derive(Copy, Clone)]
struct Pose {
    pos: Vec3,
    rot: Quat,
}

/// Generates contact points between `shape_a` at `(pos_a, rot_a)` and `shape_b` at `(pos_b, rot_b)`.
///
/// Fast analytical tests handle `Sphere`, `Box`, `Plane`, and `Capsule` pairs (including
/// multi-point clipped manifolds for Box-Plane and Box-Box stacking); arbitrary convex pairs
/// fall back to exact [`gjk_epa`].
pub fn collide_shapes(
    shape_a: &ColliderShape,
    pos_a: Vec3,
    rot_a: Quat,
    shape_b: &ColliderShape,
    pos_b: Vec3,
    rot_b: Quat,
    out: &mut Vec<ContactPoint>,
) {
    let pa = Pose {
        pos: pos_a,
        rot: rot_a,
    };
    let pb = Pose {
        pos: pos_b,
        rot: rot_b,
    };
    let start = out.len();

    match (shape_a, shape_b) {
        // ---- Plane pairs (analytical) ----
        (ColliderShape::Plane { .. }, ColliderShape::Plane { .. }) => {}
        (ColliderShape::Plane { normal, distance }, other) => {
            collide_shape_plane(other, pb, *normal, *distance, pa, out);
            // collide_shape_plane emits normal from shape -> plane; flip to A (plane) -> B (shape).
            for c in &mut out[start..] {
                c.normal = -c.normal;
            }
        }
        (other, ColliderShape::Plane { normal, distance }) => {
            collide_shape_plane(other, pa, *normal, *distance, pb, out);
        }

        // ---- Sphere pairs (analytical) ----
        (ColliderShape::Sphere { radius: ra }, ColliderShape::Sphere { radius: rb }) => {
            if let Some(c) = collide_sphere_sphere(pa.pos, *ra, pb.pos, *rb) {
                out.push(c);
            }
        }
        (ColliderShape::Sphere { radius }, ColliderShape::Box { half_extents }) => {
            if let Some(c) = collide_sphere_box(pa.pos, *radius, pb, *half_extents) {
                out.push(c);
            }
        }
        (ColliderShape::Box { half_extents }, ColliderShape::Sphere { radius }) => {
            if let Some(mut c) = collide_sphere_box(pb.pos, *radius, pa, *half_extents) {
                c.normal = -c.normal;
                out.push(c);
            }
        }
        (
            ColliderShape::Sphere { radius: rs },
            ColliderShape::Capsule {
                radius: rc,
                half_height,
            },
        ) => {
            if let Some(c) = collide_sphere_capsule(pa.pos, *rs, pb, *rc, *half_height) {
                out.push(c);
            }
        }
        (
            ColliderShape::Capsule {
                radius: rc,
                half_height,
            },
            ColliderShape::Sphere { radius: rs },
        ) => {
            if let Some(mut c) = collide_sphere_capsule(pb.pos, *rs, pa, *rc, *half_height) {
                c.normal = -c.normal;
                out.push(c);
            }
        }

        // ---- Box-Box (SAT + Sutherland-Hodgman face clipping for rock-solid stacking) ----
        (
            ColliderShape::Box { half_extents: ea },
            ColliderShape::Box { half_extents: eb },
        ) => {
            collide_box_box(pa, *ea, pb, *eb, out);
        }

        // ---- Capsule-Capsule (analytical closest segment points) ----
        (
            ColliderShape::Capsule {
                radius: ra,
                half_height: ha,
            },
            ColliderShape::Capsule {
                radius: rb,
                half_height: hb,
            },
        ) => {
            if let Some(c) = collide_capsule_capsule(pa, *ra, *ha, pb, *rb, *hb) {
                out.push(c);
            }
        }

        // ---- General convex pairs (Capsule-Box, ConvexHull-Box, ConvexHull-ConvexHull, etc.) ----
        _ => {
            if let Some(c) = gjk_epa(shape_a, pos_a, rot_a, shape_b, pos_b, rot_b) {
                out.push(c);
            }
        }
    }
}

/// Computes world-space `(unit_normal, offset_d)` for a plane collider at `pose`.
#[inline]
fn world_plane(normal: Vec3, distance: f32, pose: Pose) -> (Vec3, f32) {
    let n = (pose.rot * normal).normalize_or_zero();
    let n = if n.length_squared() > 0.5 { n } else { Vec3::Y };
    let d = n.dot(pose.pos) + distance;
    (n, d)
}

/// Emits contacts with normal pointing from `shape` (A) toward `plane` (B), i.e., `-plane_normal`.
fn collide_shape_plane(
    shape: &ColliderShape,
    shape_pose: Pose,
    plane_normal: Vec3,
    plane_distance: f32,
    plane_pose: Pose,
    out: &mut Vec<ContactPoint>,
) {
    let (n, d) = world_plane(plane_normal, plane_distance, plane_pose);
    match shape {
        ColliderShape::Sphere { radius } => {
            let signed_dist = n.dot(shape_pose.pos) - d;
            if signed_dist < *radius {
                let penetration = *radius - signed_dist;
                let position = shape_pose.pos - n * (*radius - penetration * 0.5);
                out.push(ContactPoint {
                    position,
                    normal: -n,
                    penetration,
                });
            }
        }
        ColliderShape::Box { half_extents } => {
            let e = *half_extents;
            let corners = [
                Vec3::new(-e.x, -e.y, -e.z),
                Vec3::new(e.x, -e.y, -e.z),
                Vec3::new(-e.x, e.y, -e.z),
                Vec3::new(e.x, e.y, -e.z),
                Vec3::new(-e.x, -e.y, e.z),
                Vec3::new(e.x, -e.y, e.z),
                Vec3::new(-e.x, e.y, e.z),
                Vec3::new(e.x, e.y, e.z),
            ];
            let mut hits: Vec<(Vec3, f32)> = Vec::with_capacity(8);
            for local_c in corners {
                let world_c = shape_pose.pos + shape_pose.rot * local_c;
                let signed_dist = n.dot(world_c) - d;
                if signed_dist <= 0.0 {
                    hits.push((world_c, -signed_dist));
                }
            }
            if hits.len() > 4 {
                hits.sort_by(|a, b| b.1.total_cmp(&a.1));
                hits.truncate(4);
            }
            for (corner, pen) in hits {
                out.push(ContactPoint {
                    position: corner + n * (pen * 0.5),
                    normal: -n,
                    penetration: pen,
                });
            }
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        } => {
            let up = shape_pose.rot * Vec3::new(0.0, *half_height, 0.0);
            let endpoints = [shape_pose.pos + up, shape_pose.pos - up];
            for ep in endpoints {
                let signed_dist = n.dot(ep) - d;
                if signed_dist < *radius {
                    let pen = *radius - signed_dist;
                    out.push(ContactPoint {
                        position: ep - n * (*radius - pen * 0.5),
                        normal: -n,
                        penetration: pen,
                    });
                }
            }
        }
        ColliderShape::ConvexHull { vertices } => {
            let mut hits: Vec<(Vec3, f32)> = Vec::new();
            for &v in vertices {
                let world_v = shape_pose.pos + shape_pose.rot * v;
                let signed_dist = n.dot(world_v) - d;
                if signed_dist <= 0.0 {
                    hits.push((world_v, -signed_dist));
                }
            }
            if hits.len() > 4 {
                hits.sort_by(|a, b| b.1.total_cmp(&a.1));
                hits.truncate(4);
            }
            for (pt, pen) in hits {
                out.push(ContactPoint {
                    position: pt + n * (pen * 0.5),
                    normal: -n,
                    penetration: pen,
                });
            }
        }
        ColliderShape::Plane { .. } => {}
    }
}

fn collide_sphere_sphere(pos_a: Vec3, ra: f32, pos_b: Vec3, rb: f32) -> Option<ContactPoint> {
    let delta = pos_b - pos_a;
    let dist_sq = delta.length_squared();
    let r_sum = ra + rb;
    if dist_sq >= r_sum * r_sum {
        return None;
    }
    let dist = dist_sq.sqrt();
    let normal = if dist > 1e-6 {
        delta / dist
    } else {
        Vec3::Y
    };
    let penetration = r_sum - dist;
    let position = pos_a + normal * (ra - penetration * 0.5);
    Some(ContactPoint {
        position,
        normal,
        penetration,
    })
}

/// Sphere (A) vs Box (B). Normal points from Sphere (A) toward Box (B).
fn collide_sphere_box(
    sphere_pos: Vec3,
    radius: f32,
    box_pose: Pose,
    half_extents: Vec3,
) -> Option<ContactPoint> {
    let inv_rot = box_pose.rot.conjugate();
    let local_center = inv_rot * (sphere_pos - box_pose.pos);
    let closest = local_center.clamp(-half_extents, half_extents);
    let diff = local_center - closest;
    let dist_sq = diff.length_squared();

    if dist_sq > radius * radius {
        return None;
    }

    if dist_sq > 1e-10 {
        let dist = dist_sq.sqrt();
        // diff points from box to sphere, so A(sphere) -> B(box) is -diff / dist.
        let local_n = -(diff / dist);
        let world_n = (box_pose.rot * local_n).normalize_or_zero();
        let penetration = radius - dist;
        let closest_world = box_pose.pos + box_pose.rot * closest;
        let position = closest_world - world_n * (penetration * 0.5);
        Some(ContactPoint {
            position,
            normal: world_n,
            penetration,
        })
    } else {
        // Sphere center lies inside the box: push out through the nearest face.
        let dx = half_extents.x - local_center.x.abs();
        let dy = half_extents.y - local_center.y.abs();
        let dz = half_extents.z - local_center.z.abs();
        let (local_out, min_d) = if dx <= dy && dx <= dz {
            (
                Vec3::new(if local_center.x >= 0.0 { 1.0 } else { -1.0 }, 0.0, 0.0),
                dx,
            )
        } else if dy <= dz {
            (
                Vec3::new(0.0, if local_center.y >= 0.0 { 1.0 } else { -1.0 }, 0.0),
                dy,
            )
        } else {
            (
                Vec3::new(0.0, 0.0, if local_center.z >= 0.0 { 1.0 } else { -1.0 }),
                dz,
            )
        };
        // local_out pushes sphere out of box, so A(sphere) -> B(box) is -local_out.
        let world_n = (box_pose.rot * (-local_out)).normalize_or_zero();
        let penetration = radius + min_d;
        Some(ContactPoint {
            position: sphere_pos,
            normal: world_n,
            penetration,
        })
    }
}

fn closest_point_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq < 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-10 && e <= 1e-10 {
        (0.0, 0.0)
    } else if a <= 1e-10 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-10 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-10 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };

    (p1 + d1 * s, p2 + d2 * t)
}

fn collide_sphere_capsule(
    sphere_pos: Vec3,
    rs: f32,
    cap_pose: Pose,
    rc: f32,
    half_height: f32,
) -> Option<ContactPoint> {
    let up = cap_pose.rot * Vec3::new(0.0, half_height, 0.0);
    let closest = closest_point_on_segment(sphere_pos, cap_pose.pos - up, cap_pose.pos + up);
    collide_sphere_sphere(sphere_pos, rs, closest, rc)
}

fn collide_capsule_capsule(
    pa: Pose,
    ra: f32,
    ha: f32,
    pb: Pose,
    rb: f32,
    hb: f32,
) -> Option<ContactPoint> {
    let up_a = pa.rot * Vec3::new(0.0, ha, 0.0);
    let up_b = pb.rot * Vec3::new(0.0, hb, 0.0);
    let (ca, cb) = closest_points_segments(pa.pos - up_a, pa.pos + up_a, pb.pos - up_b, pb.pos + up_b);
    collide_sphere_sphere(ca, ra, cb, rb)
}

// ============================================================================
// Box-Box SAT + Sutherland-Hodgman Face Clipping (up to 4 contact points)
// ============================================================================

#[derive(Copy, Clone)]
struct Obb {
    center: Vec3,
    axes: [Vec3; 3],
    extents: [f32; 3],
}

impl Obb {
    fn new(pose: Pose, half_extents: Vec3) -> Self {
        let m = Mat3::from_quat(pose.rot);
        Self {
            center: pose.pos,
            axes: [m.x_axis, m.y_axis, m.z_axis],
            extents: [half_extents.x, half_extents.y, half_extents.z],
        }
    }

    #[inline]
    fn project_radius(&self, axis: Vec3) -> f32 {
        self.extents[0] * self.axes[0].dot(axis).abs()
            + self.extents[1] * self.axes[1].dot(axis).abs()
            + self.extents[2] * self.axes[2].dot(axis).abs()
    }
}

fn clip_polygon_against_plane(poly: &[Vec3], origin: Vec3, outward_normal: Vec3) -> Vec<Vec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut a = *poly.last().unwrap();
    let mut da = (a - origin).dot(outward_normal);
    for &b in poly {
        let db = (b - origin).dot(outward_normal);
        let a_in = da <= 0.0;
        let b_in = db <= 0.0;
        if a_in && b_in {
            out.push(b);
        } else if a_in && !b_in {
            let denom = da - db;
            if denom.abs() > 1e-12 {
                out.push(a + (b - a) * (da / denom));
            }
        } else if !a_in && b_in {
            let denom = da - db;
            if denom.abs() > 1e-12 {
                out.push(a + (b - a) * (da / denom));
            }
            out.push(b);
        }
        a = b;
        da = db;
    }
    out
}

fn reduce_manifold_to_four(points: &[(Vec3, f32)], normal: Vec3) -> Vec<(Vec3, f32)> {
    if points.len() <= 4 {
        return points.to_vec();
    }
    // 1. Deepest point.
    let mut i0 = 0;
    for (i, &(_, pen)) in points.iter().enumerate().skip(1) {
        if pen > points[i0].1 {
            i0 = i;
        }
    }
    let p0 = points[i0].0;

    // 2. Point farthest from p0.
    let mut i1 = i0;
    let mut max_d2 = -1.0f32;
    for (i, &(p, _)) in points.iter().enumerate() {
        let d2 = p.distance_squared(p0);
        if d2 > max_d2 {
            max_d2 = d2;
            i1 = i;
        }
    }
    let p1 = points[i1].0;

    // 3. Point forming largest triangle with (p0, p1).
    let mut i2 = i1;
    let mut max_area = -1.0f32;
    let e01 = p1 - p0;
    for (i, &(p, _)) in points.iter().enumerate() {
        if i == i0 || i == i1 {
            continue;
        }
        let area = e01.cross(p - p0).dot(normal).abs();
        if area > max_area {
            max_area = area;
            i2 = i;
        }
    }
    let p2 = points[i2].0;

    // 4. Point maximizing total quad area outside the triangle (p0, p1, p2).
    let mut i3 = i2;
    let mut max_quad = -1.0f32;
    let tri_sign = e01.cross(p2 - p0).dot(normal);
    let (a, b, c) = if tri_sign >= 0.0 {
        (p0, p1, p2)
    } else {
        (p0, p2, p1)
    };
    for (i, &(p, _)) in points.iter().enumerate() {
        if i == i0 || i == i1 || i == i2 {
            continue;
        }
        // Check outside area on each edge of (a, b, c).
        let a0 = (b - a).cross(p - a).dot(normal);
        let a1 = (c - b).cross(p - b).dot(normal);
        let a2 = (a - c).cross(p - c).dot(normal);
        let score = (-a0).max(-a1).max(-a2).max(0.0)
            + p.distance_squared(p0).min(p.distance_squared(p1)).min(p.distance_squared(p2)) * 1e-3;
        if score > max_quad {
            max_quad = score;
            i3 = i;
        }
    }

    let mut chosen = [i0, i1, i2, i3];
    let mut result = Vec::with_capacity(4);
    for idx in &mut chosen {
        let idx_val = *idx;
        if !result.iter().any(|&(rp, _): &(Vec3, f32)| rp.distance_squared(points[idx_val].0) < 1e-8) {
            result.push(points[idx_val]);
        }
    }
    result
}

fn supporting_edge(obb: &Obb, axis_idx: usize, dir: Vec3) -> (Vec3, Vec3) {
    let mut center = obb.center;
    for k in 0..3 {
        if k == axis_idx {
            continue;
        }
        let sign = if obb.axes[k].dot(dir) >= 0.0 { 1.0 } else { -1.0 };
        center += obb.axes[k] * (sign * obb.extents[k]);
    }
    let half = obb.axes[axis_idx] * obb.extents[axis_idx];
    (center - half, center + half)
}

fn collide_box_box(
    pa: Pose,
    ea: Vec3,
    pb: Pose,
    eb: Vec3,
    out: &mut Vec<ContactPoint>,
) {
    let obb_a = Obb::new(pa, ea);
    let obb_b = Obb::new(pb, eb);
    let t = obb_b.center - obb_a.center;

    let mut best_pen = f32::INFINITY;
    let mut best_axis = Vec3::Y;
    // 0..3 => face of A, 3..6 => face of B, 6..15 => edge(i) x edge(j)
    let mut best_code: usize = 0;

    // Test 3 face axes of A.
    for i in 0..3 {
        let axis = obb_a.axes[i];
        let ra = obb_a.extents[i];
        let rb = obb_b.project_radius(axis);
        let pen = ra + rb - t.dot(axis).abs();
        if pen <= 0.0 {
            return;
        }
        if pen < best_pen {
            best_pen = pen;
            best_axis = axis;
            best_code = i;
        }
    }

    // Test 3 face axes of B.
    for j in 0..3 {
        let axis = obb_b.axes[j];
        let ra = obb_a.project_radius(axis);
        let rb = obb_b.extents[j];
        let pen = ra + rb - t.dot(axis).abs();
        if pen <= 0.0 {
            return;
        }
        // Slight bias towards A's faces to reduce flickering.
        if pen < best_pen - 1e-4 {
            best_pen = pen;
            best_axis = axis;
            best_code = 3 + j;
        }
    }

    let best_face_pen = best_pen;

    // Test 9 edge-edge cross-product axes.
    for i in 0..3 {
        for j in 0..3 {
            let cross = obb_a.axes[i].cross(obb_b.axes[j]);
            let len_sq = cross.length_squared();
            if len_sq < 1e-6 {
                continue;
            }
            let axis = cross / len_sq.sqrt();
            let ra = obb_a.project_radius(axis);
            let rb = obb_b.project_radius(axis);
            let pen = ra + rb - t.dot(axis).abs();
            if pen <= 0.0 {
                return;
            }
            // Prefer face-face contacts unless edge-edge penetration is distinctly smaller.
            if pen < best_face_pen * 0.95 - 0.001 && pen < best_pen {
                best_pen = pen;
                best_axis = axis;
                best_code = 6 + i * 3 + j;
            }
        }
    }

    // Orient normal from A toward B.
    let normal = if best_axis.dot(t) < 0.0 {
        -best_axis
    } else {
        best_axis
    };

    if best_code >= 6 {
        // Edge-edge contact.
        let edge_code = best_code - 6;
        let i = edge_code / 3;
        let j = edge_code % 3;
        let (a0, a1) = supporting_edge(&obb_a, i, normal);
        let (b0, b1) = supporting_edge(&obb_b, j, -normal);
        let (ca, cb) = closest_points_segments(a0, a1, b0, b1);
        out.push(ContactPoint {
            position: (ca + cb) * 0.5,
            normal,
            penetration: best_pen,
        });
        return;
    }

    // Face-face / face-vertex contact via Sutherland-Hodgman clipping.
    let (ref_obb, inc_obb, ref_axis_idx, ref_n) = if best_code < 3 {
        (&obb_a, &obb_b, best_code, normal)
    } else {
        (&obb_b, &obb_a, best_code - 3, -normal)
    };

    let ref_face_center = ref_obb.center + ref_n * ref_obb.extents[ref_axis_idx];

    // Pick incident face whose outward normal is most anti-parallel to ref_n.
    let mut inc_axis_idx = 0usize;
    let mut max_dot = -1.0f32;
    let mut inc_n = inc_obb.axes[0];
    for (k, &axis) in inc_obb.axes.iter().enumerate() {
        let d = axis.dot(ref_n);
        if d.abs() > max_dot {
            max_dot = d.abs();
            inc_axis_idx = k;
            inc_n = if d > 0.0 { -axis } else { axis };
        }
    }

    let iu = (inc_axis_idx + 1) % 3;
    let iv = (inc_axis_idx + 2) % 3;
    let inc_center = inc_obb.center + inc_n * inc_obb.extents[inc_axis_idx];
    let du = inc_obb.axes[iu] * inc_obb.extents[iu];
    let dv = inc_obb.axes[iv] * inc_obb.extents[iv];
    let mut poly = vec![
        inc_center - du - dv,
        inc_center + du - dv,
        inc_center + du + dv,
        inc_center - du + dv,
    ];

    // Clip incident quad against the 4 side planes of the reference face.
    let ru = (ref_axis_idx + 1) % 3;
    let rv = (ref_axis_idx + 2) % 3;
    let u_axis = ref_obb.axes[ru];
    let v_axis = ref_obb.axes[rv];
    let u_ext = ref_obb.extents[ru];
    let v_ext = ref_obb.extents[rv];

    poly = clip_polygon_against_plane(&poly, ref_obb.center + u_axis * u_ext, u_axis);
    poly = clip_polygon_against_plane(&poly, ref_obb.center - u_axis * u_ext, -u_axis);
    poly = clip_polygon_against_plane(&poly, ref_obb.center + v_axis * v_ext, v_axis);
    poly = clip_polygon_against_plane(&poly, ref_obb.center - v_axis * v_ext, -v_axis);

    let mut candidates: Vec<(Vec3, f32)> = Vec::with_capacity(poly.len());
    for p in poly {
        let pen = (ref_face_center - p).dot(ref_n);
        if pen >= -1e-4 {
            candidates.push((p, pen.max(0.0)));
        }
    }

    if candidates.is_empty() {
        // Fallback single contact at deepest estimate.
        out.push(ContactPoint {
            position: (obb_a.center + obb_b.center) * 0.5,
            normal,
            penetration: best_pen,
        });
        return;
    }

    let reduced = reduce_manifold_to_four(&candidates, ref_n);
    for (p, pen) in reduced {
        out.push(ContactPoint {
            position: p + ref_n * (pen * 0.5),
            normal,
            penetration: pen,
        });
    }
}

// ============================================================================
// General GJK + EPA for arbitrary convex ColliderShape pairs
// ============================================================================

#[derive(Copy, Clone, Debug)]
struct SupportVertex {
    /// Minkowski difference point `a - b`.
    point: Vec3,
    /// World-space witness point on shape A.
    a: Vec3,
    /// World-space witness point on shape B.
    b: Vec3,
}

#[derive(Clone, Debug)]
struct Simplex {
    verts: [SupportVertex; 4],
    len: usize,
}

impl Simplex {
    fn new() -> Self {
        let z = SupportVertex {
            point: Vec3::ZERO,
            a: Vec3::ZERO,
            b: Vec3::ZERO,
        };
        Self {
            verts: [z; 4],
            len: 0,
        }
    }

    #[inline]
    fn push_front(&mut self, v: SupportVertex) {
        self.verts[3] = self.verts[2];
        self.verts[2] = self.verts[1];
        self.verts[1] = self.verts[0];
        self.verts[0] = v;
        self.len = (self.len + 1).min(4);
    }

    #[inline]
    fn set(&mut self, slice: &[SupportVertex]) {
        self.len = slice.len();
        for (i, &v) in slice.iter().enumerate() {
            self.verts[i] = v;
        }
    }
}

#[inline]
fn minkowski_support(
    shape_a: &ColliderShape,
    pa: Pose,
    shape_b: &ColliderShape,
    pb: Pose,
    dir: Vec3,
) -> SupportVertex {
    let a = shape_a.support_world(dir, pa.pos, pa.rot);
    let b = shape_b.support_world(-dir, pb.pos, pb.rot);
    SupportVertex {
        point: a - b,
        a,
        b,
    }
}

fn handle_simplex_line(simplex: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = simplex.verts[0];
    let b = simplex.verts[1];
    let ab = b.point - a.point;
    let ao = -a.point;
    if ab.dot(ao) > 0.0 {
        let next = ab.cross(ao).cross(ab);
        if next.length_squared() < 1e-12 {
            // Origin lies directly on segment AB -> intersecting.
            return true;
        }
        *dir = next;
    } else {
        simplex.set(&[a]);
        *dir = ao;
    }
    false
}

fn handle_simplex_triangle(simplex: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = simplex.verts[0];
    let b = simplex.verts[1];
    let c = simplex.verts[2];
    let ab = b.point - a.point;
    let ac = c.point - a.point;
    let ao = -a.point;
    let abc = ab.cross(ac);

    if abc.cross(ac).dot(ao) > 0.0 {
        if ac.dot(ao) > 0.0 {
            simplex.set(&[a, c]);
            let next = ac.cross(ao).cross(ac);
            if next.length_squared() < 1e-12 {
                return true;
            }
            *dir = next;
        } else {
            simplex.set(&[a, b]);
            return handle_simplex_line(simplex, dir);
        }
    } else if ab.cross(abc).dot(ao) > 0.0 {
        simplex.set(&[a, b]);
        return handle_simplex_line(simplex, dir);
    } else {
        let d = abc.dot(ao);
        if d.abs() < 1e-12 {
            // Origin lies directly in the triangle plane inside its Voronoi region.
            return true;
        }
        if d > 0.0 {
            *dir = abc;
        } else {
            simplex.set(&[a, c, b]);
            *dir = -abc;
        }
    }
    false
}

fn handle_simplex_tetrahedron(simplex: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = simplex.verts[0];
    let b = simplex.verts[1];
    let c = simplex.verts[2];
    let d = simplex.verts[3];

    let ab = b.point - a.point;
    let ac = c.point - a.point;
    let ad = d.point - a.point;
    let ao = -a.point;

    let abc = ab.cross(ac);
    let acd = ac.cross(ad);
    let adb = ad.cross(ab);

    if abc.dot(ao) > 0.0 {
        simplex.set(&[a, b, c]);
        return handle_simplex_triangle(simplex, dir);
    }
    if acd.dot(ao) > 0.0 {
        simplex.set(&[a, c, d]);
        return handle_simplex_triangle(simplex, dir);
    }
    if adb.dot(ao) > 0.0 {
        simplex.set(&[a, d, b]);
        return handle_simplex_triangle(simplex, dir);
    }
    // Origin is enclosed inside the tetrahedron.
    true
}

fn update_simplex(simplex: &mut Simplex, dir: &mut Vec3) -> bool {
    match simplex.len {
        2 => handle_simplex_line(simplex, dir),
        3 => handle_simplex_triangle(simplex, dir),
        4 => handle_simplex_tetrahedron(simplex, dir),
        _ => false,
    }
}

/// Ensures the GJK simplex has 4 non-degenerate vertices before launching EPA.
fn expand_simplex_to_tetrahedron<F>(simplex: &mut Simplex, mut support: F) -> bool
where
    F: FnMut(Vec3) -> SupportVertex,
{
    let cardinal = [
        Vec3::X,
        -Vec3::X,
        Vec3::Y,
        -Vec3::Y,
        Vec3::Z,
        -Vec3::Z,
    ];

    if simplex.len == 1 {
        let p0 = simplex.verts[0].point;
        for d in cardinal {
            let s = support(d);
            if (s.point - p0).length_squared() > 1e-8 {
                simplex.push_front(s);
                break;
            }
        }
    }
    if simplex.len == 2 {
        let ab = simplex.verts[1].point - simplex.verts[0].point;
        let ortho = ab.normalize_or_zero().any_orthonormal_vector();
        let candidates = [ortho, -ortho, ab.cross(ortho), -ab.cross(ortho)];
        for d in candidates.into_iter().chain(cardinal) {
            if d.length_squared() < 1e-10 {
                continue;
            }
            let s = support(d);
            let area_sq = ab.cross(s.point - simplex.verts[0].point).length_squared();
            if area_sq > 1e-8 {
                simplex.push_front(s);
                break;
            }
        }
    }
    if simplex.len == 3 {
        let a = simplex.verts[0].point;
        let b = simplex.verts[1].point;
        let c = simplex.verts[2].point;
        let n = (b - a).cross(c - a);
        for d in [n, -n].into_iter().chain(cardinal) {
            if d.length_squared() < 1e-10 {
                continue;
            }
            let s = support(d);
            let vol = (s.point - a).dot(n).abs();
            if vol > 1e-7 {
                simplex.push_front(s);
                break;
            }
        }
    }
    simplex.len == 4
}

#[derive(Copy, Clone, Debug)]
struct EpaFace {
    idx: [usize; 3],
    normal: Vec3,
    dist: f32,
}

fn make_epa_face(verts: &[SupportVertex], i0: usize, i1: usize, i2: usize) -> Option<EpaFace> {
    let v0 = verts[i0].point;
    let v1 = verts[i1].point;
    let v2 = verts[i2].point;
    let raw = (v1 - v0).cross(v2 - v0);
    let len = raw.length();
    if len < 1e-7 {
        return None;
    }
    let normal = raw / len;
    let dist = normal.dot(v0);
    Some(EpaFace {
        idx: [i0, i1, i2],
        normal,
        dist,
    })
}

fn barycentric_coords(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-12 {
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    let u = u.clamp(0.0, 1.0);
    let v = v.clamp(0.0, 1.0);
    let w = w.clamp(0.0, 1.0);
    let sum = u + v + w;
    if sum > 1e-9 {
        (u / sum, v / sum, w / sum)
    } else {
        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    }
}

fn contact_from_epa_face(verts: &[SupportVertex], face: &EpaFace) -> ContactPoint {
    let s0 = verts[face.idx[0]];
    let s1 = verts[face.idx[1]];
    let s2 = verts[face.idx[2]];
    let proj = face.normal * face.dist;
    let (u, v, w) = barycentric_coords(proj, s0.point, s1.point, s2.point);
    let witness_a = s0.a * u + s1.a * v + s2.a * w;
    let witness_b = s0.b * u + s1.b * v + s2.b * w;
    ContactPoint {
        position: (witness_a + witness_b) * 0.5,
        normal: face.normal,
        penetration: face.dist.max(0.0),
    }
}

/// Full general **GJK + EPA** collision query for any two convex [`ColliderShape`]s.
///
/// Returns `Some(ContactPoint)` with outward unit `normal` pointing **from A toward B**,
/// exact penetration depth, and barycentric world-space contact point.
pub fn gjk_epa(
    shape_a: &ColliderShape,
    pos_a: Vec3,
    rot_a: Quat,
    shape_b: &ColliderShape,
    pos_b: Vec3,
    rot_b: Quat,
) -> Option<ContactPoint> {
    if shape_a.is_infinite() || shape_b.is_infinite() {
        return None;
    }
    let pa = Pose {
        pos: pos_a,
        rot: rot_a,
    };
    let pb = Pose {
        pos: pos_b,
        rot: rot_b,
    };
    let support = |d: Vec3| minkowski_support(shape_a, pa, shape_b, pb, d);

    let mut dir = pos_a - pos_b;
    if dir.length_squared() < 1e-10 {
        dir = Vec3::X;
    }

    let first = support(dir);
    let mut simplex = Simplex::new();
    simplex.push_front(first);
    dir = -first.point;

    let mut intersecting = false;
    for _ in 0..64 {
        if dir.length_squared() < 1e-12 {
            intersecting = true;
            break;
        }
        let next = support(dir);
        if next.point.dot(dir) < 0.0 {
            return None;
        }
        simplex.push_front(next);
        if update_simplex(&mut simplex, &mut dir) {
            intersecting = true;
            break;
        }
    }

    if !intersecting {
        return None;
    }

    if !expand_simplex_to_tetrahedron(&mut simplex, support) {
        return None;
    }

    // ---- EPA phase ----
    let mut verts: Vec<SupportVertex> = Vec::with_capacity(64);
    verts.extend_from_slice(&simplex.verts[..4]);

    let centroid = (verts[0].point + verts[1].point + verts[2].point + verts[3].point) * 0.25;
    let init_indices = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)];
    let mut faces: Vec<EpaFace> = Vec::with_capacity(64);
    for (i0, i1, i2) in init_indices {
        let v0 = verts[i0].point;
        let v1 = verts[i1].point;
        let v2 = verts[i2].point;
        let raw = (v1 - v0).cross(v2 - v0);
        let (a, b, c) = if raw.dot(v0 - centroid) < 0.0 {
            (i0, i2, i1)
        } else {
            (i0, i1, i2)
        };
        if let Some(f) = make_epa_face(&verts, a, b, c) {
            faces.push(f);
        }
    }

    if faces.is_empty() {
        return None;
    }

    let mut best_face = faces[0];
    let mut horizon: Vec<(usize, usize)> = Vec::with_capacity(32);

    for _ in 0..64 {
        // Find face closest to the origin.
        let mut min_idx = 0usize;
        let mut min_dist = f32::INFINITY;
        for (i, f) in faces.iter().enumerate() {
            if f.dist < min_dist {
                min_dist = f.dist;
                min_idx = i;
            }
        }
        best_face = faces[min_idx];

        let new_vert = support(best_face.normal);
        let s_dist = new_vert.point.dot(best_face.normal);

        if s_dist - best_face.dist < 1e-4 {
            return Some(contact_from_epa_face(&verts, &best_face));
        }

        // Guard against duplicate vertices halting progress.
        let is_dup = best_face
            .idx
            .iter()
            .any(|&vi| verts[vi].point.distance_squared(new_vert.point) < 1e-10);
        if is_dup {
            return Some(contact_from_epa_face(&verts, &best_face));
        }

        // Remove all faces visible from `new_vert` and collect boundary horizon edges.
        horizon.clear();
        let mut removed_any = false;
        let mut i = 0;
        while i < faces.len() {
            let f = faces[i];
            let visible = (new_vert.point - verts[f.idx[0]].point).dot(f.normal) > 1e-6;
            if visible {
                removed_any = true;
                let edges = [
                    (f.idx[0], f.idx[1]),
                    (f.idx[1], f.idx[2]),
                    (f.idx[2], f.idx[0]),
                ];
                for (ea, eb) in edges {
                    if let Some(pos) = horizon.iter().position(|&(ha, hb)| ha == eb && hb == ea) {
                        horizon.swap_remove(pos);
                    } else {
                        horizon.push((ea, eb));
                    }
                }
                faces.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if !removed_any || horizon.is_empty() {
            return Some(contact_from_epa_face(&verts, &best_face));
        }

        let new_idx = verts.len();
        verts.push(new_vert);

        let mut added = 0usize;
        for &(ea, eb) in &horizon {
            if let Some(mut f) = make_epa_face(&verts, ea, eb, new_idx) {
                if f.normal.dot(verts[ea].point - centroid) < 0.0 {
                    f.idx.swap(0, 1);
                    f.normal = -f.normal;
                    f.dist = -f.dist;
                }
                faces.push(f);
                added += 1;
            }
        }

        if added == 0 || faces.is_empty() {
            return Some(contact_from_epa_face(&verts, &best_face));
        }
    }

    // Return best face after iteration cap.
    let final_face = faces
        .iter()
        .min_by(|a, b| a.dist.total_cmp(&b.dist))
        .copied()
        .unwrap_or(best_face);
    Some(contact_from_epa_face(&verts, &final_face))
}

// ============================================================================
// Raycasting against all ColliderShape variants
// ============================================================================

impl ColliderShape {
    /// Intersects world-space `ray` against this collider at `(pos, rot)` within `[0, max_t]`.
    pub fn raycast_collider(&self, ray: &Ray, pos: Vec3, rot: Quat, max_t: f32) -> Option<RayHit> {
        raycast_collider(self, ray, pos, rot, max_t)
    }
}

/// Free-function wrapper for raycasting any [`ColliderShape`] at `(pos, rot)` within `[0, max_t]`.
pub fn raycast_collider(
    shape: &ColliderShape,
    ray: &Ray,
    pos: Vec3,
    rot: Quat,
    max_t: f32,
) -> Option<RayHit> {
    if max_t < 0.0 {
        return None;
    }
    match shape {
        ColliderShape::Sphere { radius } => ray.intersect_sphere(pos, *radius, max_t),
        ColliderShape::Box { half_extents } => {
            raycast_box(ray, pos, rot, *half_extents, max_t)
        }
        ColliderShape::Plane { normal, distance } => {
            let (n, d) = world_plane(*normal, *distance, Pose { pos, rot });
            let denom = n.dot(ray.dir);
            if denom.abs() < 1e-6 {
                return None;
            }
            let t = (d - n.dot(ray.origin)) / denom;
            if t < 0.0 || t > max_t {
                return None;
            }
            let hit_n = if denom < 0.0 { n } else { -n };
            Some(RayHit {
                t,
                point: ray.point_at(t),
                normal: hit_n,
            })
        }
        ColliderShape::Capsule {
            radius,
            half_height,
        } => raycast_capsule(ray, pos, rot, *radius, *half_height, max_t),
        ColliderShape::ConvexHull { vertices } => {
            raycast_convex_hull(ray, pos, rot, vertices, max_t)
        }
    }
}

fn raycast_box(
    ray: &Ray,
    pos: Vec3,
    rot: Quat,
    half_extents: Vec3,
    max_t: f32,
) -> Option<RayHit> {
    let inv_rot = rot.conjugate();
    let local_o = inv_rot * (ray.origin - pos);
    let local_d = inv_rot * ray.dir;

    let o = local_o.to_array();
    let d = local_d.to_array();
    let e = half_extents.to_array();

    let mut tmin = 0.0f32;
    let mut tmax = max_t;
    let mut hit_axis = 0usize;
    let mut hit_sign = -1.0f32;
    let mut inside = true;

    for i in 0..3 {
        if o[i].abs() > e[i] {
            inside = false;
        }
        if d[i].abs() < 1e-8 {
            if o[i] < -e[i] || o[i] > e[i] {
                return None;
            }
        } else {
            let inv_d = 1.0 / d[i];
            let mut t1 = (-e[i] - o[i]) * inv_d;
            let mut t2 = (e[i] - o[i]) * inv_d;
            let mut sign = -1.0f32;
            if t1 > t2 {
                core::mem::swap(&mut t1, &mut t2);
                sign = 1.0;
            }
            if t1 > tmin {
                tmin = t1;
                hit_axis = i;
                hit_sign = sign;
            }
            tmax = tmax.min(t2);
            if tmin > tmax {
                return None;
            }
        }
    }

    if inside {
        let local_n = (-local_d).normalize_or_zero();
        return Some(RayHit {
            t: 0.0,
            point: ray.origin,
            normal: (rot * local_n).normalize_or_zero(),
        });
    }

    let mut n_arr = [0.0f32; 3];
    n_arr[hit_axis] = hit_sign;
    let world_n = (rot * Vec3::from_array(n_arr)).normalize_or_zero();
    Some(RayHit {
        t: tmin,
        point: ray.point_at(tmin),
        normal: world_n,
    })
}

fn raycast_capsule(
    ray: &Ray,
    pos: Vec3,
    rot: Quat,
    radius: f32,
    half_height: f32,
    max_t: f32,
) -> Option<RayHit> {
    let inv_rot = rot.conjugate();
    let local_o = inv_rot * (ray.origin - pos);
    let local_d = inv_rot * ray.dir;
    let local_ray = Ray::new(local_o, local_d);

    let mut best_t = max_t;
    let mut best_local_n: Option<Vec3> = None;

    // 1. Finite cylinder x^2 + z^2 = r^2, y in [-half_height, +half_height].
    let a = local_d.x * local_d.x + local_d.z * local_d.z;
    let b = local_o.x * local_d.x + local_o.z * local_d.z;
    let c = local_o.x * local_o.x + local_o.z * local_o.z - radius * radius;
    if a > 1e-10 {
        let disc = b * b - a * c;
        if disc >= 0.0 {
            let sqrt_d = disc.sqrt();
            for cand_t in [(-b - sqrt_d) / a, (-b + sqrt_d) / a] {
                if cand_t >= 0.0 && cand_t <= best_t {
                    let hit_y = local_o.y + local_d.y * cand_t;
                    if hit_y >= -half_height && hit_y <= half_height {
                        let p = local_o + local_d * cand_t;
                        best_t = cand_t;
                        best_local_n = Some(Vec3::new(p.x, 0.0, p.z).normalize_or_zero());
                    }
                }
            }
        }
    }

    // 2. Top & bottom hemisphere caps.
    for cap_y in [half_height, -half_height] {
        let cap_center = Vec3::new(0.0, cap_y, 0.0);
        if let Some(hit) = local_ray.intersect_sphere(cap_center, radius, best_t)
            && hit.t <= best_t
        {
            best_t = hit.t;
            best_local_n = Some(hit.normal);
        }
    }

    best_local_n.map(|ln| RayHit {
        t: best_t,
        point: ray.point_at(best_t),
        normal: (rot * ln).normalize_or_zero(),
    })
}

/// Closest point on a local simplex (1..=4 points) to `target`, reducing `pts` to the minimal face.
fn closest_point_on_simplex(pts: &mut Vec<Vec3>, target: Vec3) -> Vec3 {
    match pts.len() {
        0 => Vec3::ZERO,
        1 => pts[0],
        2 => {
            let a = pts[0];
            let b = pts[1];
            let ab = b - a;
            let len_sq = ab.length_squared();
            if len_sq < 1e-12 {
                pts.truncate(1);
                return a;
            }
            let t = (target - a).dot(ab) / len_sq;
            if t <= 0.0 {
                pts.truncate(1);
                a
            } else if t >= 1.0 {
                pts[0] = b;
                pts.truncate(1);
                b
            } else {
                a + ab * t
            }
        }
        3 => {
            let (a, b, c) = (pts[0], pts[1], pts[2]);
            let ab = b - a;
            let ac = c - a;
            let ap = target - a;
            let d1 = ab.dot(ap);
            let d2 = ac.dot(ap);
            if d1 <= 0.0 && d2 <= 0.0 {
                pts.truncate(1);
                return a;
            }
            let bp = target - b;
            let d3 = ab.dot(bp);
            let d4 = ac.dot(bp);
            if d3 >= 0.0 && d4 <= d3 {
                pts[0] = b;
                pts.truncate(1);
                return b;
            }
            let vc = d1 * d4 - d3 * d2;
            if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
                let v = d1 / (d1 - d3);
                pts.truncate(2);
                return a + ab * v;
            }
            let cp = target - c;
            let d5 = ab.dot(cp);
            let d6 = ac.dot(cp);
            if d6 >= 0.0 && d5 <= d6 {
                pts[0] = c;
                pts.truncate(1);
                return c;
            }
            let vb = d5 * d2 - d1 * d6;
            if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
                let w = d2 / (d2 - d6);
                pts[1] = c;
                pts.truncate(2);
                return a + ac * w;
            }
            let va = d3 * d6 - d5 * d4;
            if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
                let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
                pts[0] = b;
                pts[1] = c;
                pts.truncate(2);
                return b + (c - b) * w;
            }
            let denom = 1.0 / (va + vb + vc);
            let v = vb * denom;
            let w = vc * denom;
            a + ab * v + ac * w
        }
        _ => {
            // Tetrahedron: test all 4 faces and pick closest point (or target if inside).
            let v = [pts[0], pts[1], pts[2], pts[3]];
            let faces = [
                (0, 1, 2, 3),
                (0, 2, 3, 1),
                (0, 3, 1, 2),
                (1, 3, 2, 0),
            ];
            let mut inside = true;
            let mut best_pt = target;
            let mut best_dist_sq = f32::INFINITY;
            let mut best_face: Vec<Vec3> = Vec::new();
            for (i0, i1, i2, i_opp) in faces {
                let mut n = (v[i1] - v[i0]).cross(v[i2] - v[i0]);
                if n.dot(v[i_opp] - v[i0]) > 0.0 {
                    n = -n;
                }
                if (target - v[i0]).dot(n) > 0.0 {
                    inside = false;
                    let mut tri = vec![v[i0], v[i1], v[i2]];
                    let q = closest_point_on_simplex(&mut tri, target);
                    let d2 = q.distance_squared(target);
                    if d2 < best_dist_sq {
                        best_dist_sq = d2;
                        best_pt = q;
                        best_face = tri;
                    }
                }
            }
            if inside {
                target
            } else {
                *pts = best_face;
                best_pt
            }
        }
    }
}

/// Gino van den Bergen's GJK Raycast against a general [`ColliderShape::ConvexHull`].
fn raycast_convex_hull(
    ray: &Ray,
    pos: Vec3,
    rot: Quat,
    vertices: &[Vec3],
    max_t: f32,
) -> Option<RayHit> {
    if vertices.is_empty() {
        return None;
    }
    let inv_rot = rot.conjugate();
    let local_o = inv_rot * (ray.origin - pos);
    let local_d = inv_rot * ray.dir;
    let local_ray = Ray::new(local_o, local_d);

    let local_aabb = Aabb::from_points(vertices);
    local_ray.intersect_aabb(&local_aabb, max_t)?;

    let hull_support = |dir: Vec3| -> Vec3 {
        let mut best = vertices[0];
        let mut best_dot = best.dot(dir);
        for &v in &vertices[1..] {
            let d = v.dot(dir);
            if d > best_dot {
                best_dot = d;
                best = v;
            }
        }
        best
    };

    let mut t = 0.0f32;
    let mut x = local_o;
    let mut hit_normal = (-local_d).normalize_or_zero();
    let mut simplex: Vec<Vec3> = Vec::with_capacity(4);
    let mut v = x - vertices[0];

    for _ in 0..64 {
        if v.length_squared() <= 1e-8 {
            return Some(RayHit {
                t,
                point: ray.point_at(t),
                normal: (rot * hit_normal).normalize_or_zero(),
            });
        }

        let p = hull_support(v);
        let w = x - p;
        let vw = v.dot(w);
        if vw > 0.0 {
            let vd = v.dot(local_d);
            if vd >= -1e-9 {
                return None;
            }
            let step = -vw / vd;
            t += step;
            if t > max_t {
                return None;
            }
            x = local_o + local_d * t;
            hit_normal = v.normalize_or_zero();
            simplex.clear();
        }

        if simplex.len() < 4 && !simplex.iter().any(|&s| s.distance_squared(p) < 1e-10) {
            simplex.push(p);
        } else {
            return Some(RayHit {
                t,
                point: ray.point_at(t),
                normal: (rot * hit_normal).normalize_or_zero(),
            });
        }

        let closest = closest_point_on_simplex(&mut simplex, x);
        v = x - closest;
    }

    None
}
