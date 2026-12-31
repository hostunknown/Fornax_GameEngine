//! Analytic 2-Bone Inverse Kinematics solver with pole-vector plane alignment.

use fornax_math::{Mat3, Quat, Vec3};
use serde::{Deserialize, Serialize};

/// Output joint positions and world-space bone orientations from [`solve_two_bone_ik`].
///
/// Bone orientation convention: local `+Y` points along the bone (root -> mid, mid -> end),
/// local `+X` aligns with the right-handed hinge normal, and local `+Z` lies in the bend plane.
#[derive(Copy, Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TwoBoneIkResult {
    pub mid_pos: Vec3,
    pub end_pos: Vec3,
    pub root_rot: Quat,
    pub mid_rot: Quat,
}

/// Solves 2-bone analytic inverse kinematics using the law of cosines and pole-vector alignment.
///
/// - When `target` lies within `[|mid_len - end_len|, mid_len + end_len]`, `end_pos` reaches `target`
///   analytically (within floating-point precision).
/// - When `target` is farther than `mid_len + end_len`, the chain extends straight toward `target`
///   and gracefully clamps `end_pos` to `root + dir * (mid_len + end_len)`.
/// - When `target` is closer than `|mid_len - end_len|`, the chain folds along the pole plane and
///   clamps to the nearest reachable distance.
pub fn solve_two_bone_ik(
    root: Vec3,
    mid_len: f32,
    end_len: f32,
    target: Vec3,
    pole: Vec3,
) -> TwoBoneIkResult {
    let l1 = mid_len.max(1e-6);
    let l2 = end_len.max(1e-6);

    let to_target = target - root;
    let dist = to_target.length();
    let target_dir = if dist > 1e-6 {
        to_target / dist
    } else {
        let to_pole = (pole - root).normalize_or_zero();
        if to_pole.length_squared() > 1e-6 {
            to_pole
        } else {
            Vec3::Y
        }
    };

    // Orthonormal bend direction in the plane defined by `root`, `target`, and `pole`.
    let to_pole = pole - root;
    let pole_perp = to_pole - target_dir * to_pole.dot(target_dir);
    let bend_dir = if pole_perp.length_squared() > 1e-12 {
        pole_perp.normalize()
    } else {
        target_dir.any_orthonormal_vector()
    };

    let min_dist = (l1 - l2).abs();
    let max_dist = l1 + l2;
    let clamped_dist = dist.clamp(min_dist, max_dist);

    // Law of cosines at the root joint.
    let (cos_alpha, sin_alpha) = if clamped_dist <= 1e-6 {
        // Equal-length chain folded exactly back onto `root` along `bend_dir`.
        (0.0, 1.0)
    } else {
        let cos_a = ((l1 * l1 + clamped_dist * clamped_dist - l2 * l2)
            / (2.0 * l1 * clamped_dist))
            .clamp(-1.0, 1.0);
        let sin_a = (1.0 - cos_a * cos_a).max(0.0).sqrt();
        (cos_a, sin_a)
    };

    let bone1_dir = (target_dir * cos_alpha + bend_dir * sin_alpha).normalize();
    let mid_pos = root + bone1_dir * l1;
    let end_pos = root + target_dir * clamped_dist;
    let bone2_dir = (end_pos - mid_pos).normalize();

    // Right-handed hinge normal perpendicular to both bones and the bend plane.
    let hinge_axis = target_dir.cross(bend_dir).normalize();
    let root_z = hinge_axis.cross(bone1_dir).normalize();
    let mid_z = hinge_axis.cross(bone2_dir).normalize();

    let root_rot = Quat::from_mat3(&Mat3::from_cols(hinge_axis, bone1_dir, root_z));
    let mid_rot = Quat::from_mat3(&Mat3::from_cols(hinge_axis, bone2_dir, mid_z));

    TwoBoneIkResult { mid_pos, end_pos, root_rot, mid_rot }
}
