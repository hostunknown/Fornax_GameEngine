//! # `fornax-anim`
//!
//! Keyframe animation clips (`Step`, `Linear`, `CubicHermite`), crossfade [`AnimationPlayer`],
//! 1D parameter blend trees, and analytic 2-Bone Inverse Kinematics for **Fornax Game Engine**.

pub mod clip;
pub mod ik;
pub mod player;

pub use clip::{AnimTangent, AnimationClip, Interpolation, Keyframe, TransformTrack};
pub use ik::{solve_two_bone_ik, TwoBoneIkResult};
pub use player::{AnimationPlayer, BlendNode1D, BlendTree1D};

#[cfg(test)]
mod tests {
    use super::*;
    use fornax_math::{Quat, Vec3, FRAC_PI_2};

    fn make_motion_clip(name: &str, start_x: f32, end_x: f32, looping: bool) -> AnimationClip {
        let mut clip = AnimationClip::new(name, 2.0, looping);
        let track = TransformTrack::new("hips")
            .with_interpolation(Interpolation::Linear)
            .with_translation(vec![
                Keyframe::new(0.0, Vec3::new(start_x, 0.0, 0.0)),
                Keyframe::new(2.0, Vec3::new(end_x, 0.0, 0.0)),
            ])
            .with_rotation(vec![
                Keyframe::new(0.0, Quat::IDENTITY),
                Keyframe::new(2.0, Quat::from_rotation_y(FRAC_PI_2)),
            ])
            .with_scale(vec![
                Keyframe::new(0.0, Vec3::ONE),
                Keyframe::new(2.0, Vec3::splat(3.0)),
            ]);
        clip.add_track(track);
        clip
    }

    #[test]
    fn keyframe_linear_slerp_and_cubic_hermite_sampling() {
        let clip = make_motion_clip("walk", 0.0, 4.0, false);

        let mid = clip.sample_track(0, 1.0);
        assert!((mid.translation - Vec3::new(2.0, 0.0, 0.0)).length() < 1e-5);
        assert!((mid.scale - Vec3::splat(2.0)).length() < 1e-5);
        let expected_rot = Quat::from_rotation_y(FRAC_PI_2 * 0.5);
        assert!(mid.rotation.dot(expected_rot).abs() > 0.9999);

        // Non-looping clamps past duration
        let clamped = clip.sample_track(0, 10.0);
        assert!((clamped.translation - Vec3::new(4.0, 0.0, 0.0)).length() < 1e-5);

        // Step interpolation holds left keyframe
        let mut step_clip = AnimationClip::new("step", 1.0, false);
        step_clip.add_track(
            TransformTrack::new("bone")
                .with_interpolation(Interpolation::Step)
                .with_translation(vec![
                    Keyframe::new(0.0, Vec3::ZERO),
                    Keyframe::new(1.0, Vec3::new(10.0, 0.0, 0.0)),
                ]),
        );
        assert_eq!(step_clip.sample_track(0, 0.9).translation, Vec3::ZERO);

        // CubicHermite with flat tangents hits exact midpoint smoothly
        let mut hermite = AnimationClip::new("hermite", 1.0, false);
        hermite.add_track(
            TransformTrack::new("bone")
                .with_interpolation(Interpolation::CubicHermite)
                .with_translation(vec![
                    Keyframe::cubic(0.0, Vec3::ZERO, Vec3::ZERO, Vec3::ZERO),
                    Keyframe::cubic(1.0, Vec3::new(2.0, 0.0, 0.0), Vec3::ZERO, Vec3::ZERO),
                ]),
        );
        let h_mid = hermite.sample_track(0, 0.5);
        assert!((h_mid.translation.x - 1.0).abs() < 1e-5);
    }

    #[test]
    fn looping_wrap_around_sampling() {
        let clip = make_motion_clip("loop", 0.0, 4.0, true);
        // t = 2.5 wraps to 0.5 -> translation.x = 1.0
        let sample = clip.sample_track(0, 2.5);
        assert!((sample.translation.x - 1.0).abs() < 1e-5);

        // Negative wrap-around: t = -0.5 wraps to 1.5 -> translation.x = 3.0
        let neg_sample = clip.sample_track(0, -0.5);
        assert!((neg_sample.translation.x - 3.0).abs() < 1e-5);
    }

    #[test]
    fn crossfade_blend_transition_and_blend_tree_1d() {
        let clip_a = make_motion_clip("idle", 0.0, 0.0, true);
        let clip_b = make_motion_clip("run", 10.0, 10.0, true);

        let mut player = AnimationPlayer::new(clip_a.clone());
        player.crossfade_to(clip_b.clone(), 1.0);
        assert!(player.is_blending());

        // Halfway through 1.0s crossfade: weight = 0.5 -> x = 5.0
        player.advance(0.5);
        assert!(player.is_blending());
        let tf_mid = player.evaluate_track("hips").unwrap();
        assert!((tf_mid.translation.x - 5.0).abs() < 1e-4);

        // Complete crossfade -> target becomes active clip at x = 10.0
        player.advance(0.6);
        assert!(!player.is_blending());
        let tf_done = player.evaluate_track("hips").unwrap();
        assert!((tf_done.translation.x - 10.0).abs() < 1e-4);

        // 1D BlendTree smoothly blends at param = 0.25 -> x = 2.5
        let mut tree = BlendTree1D::new();
        tree.add_node(0.0, clip_a);
        tree.add_node(1.0, clip_b);
        let blended = tree.evaluate_track("hips", 0.25, 0.0).unwrap();
        assert!((blended.translation.x - 2.5).abs() < 1e-4);
    }

    #[test]
    fn two_bone_ik_reaches_reachable_target_and_clamps_unreachable() {
        let root = Vec3::new(0.0, 1.0, 0.0);
        let mid_len = 1.2;
        let end_len = 0.9;
        let pole = Vec3::new(0.0, 1.0, 2.0);

        // Reachable target in 3D
        let target = Vec3::new(0.8, 0.4, 0.6);
        let res = solve_two_bone_ik(root, mid_len, end_len, target, pole);

        assert!(
            (res.end_pos - target).length() < 1e-4,
            "expected end_pos {:?} to match target {:?}",
            res.end_pos,
            target
        );
        assert!(((res.mid_pos - root).length() - mid_len).abs() < 1e-4);
        assert!(((res.end_pos - res.mid_pos).length() - end_len).abs() < 1e-4);

        // Verify computed quaternions reproduce exact joint positions along local +Y
        let recon_mid = root + (res.root_rot * Vec3::Y) * mid_len;
        let recon_end = recon_mid + (res.mid_rot * Vec3::Y) * end_len;
        assert!((recon_mid - res.mid_pos).length() < 1e-4);
        assert!((recon_end - res.end_pos).length() < 1e-4);

        // Unreachable target far beyond max reach -> clamped gracefully along target direction
        let far_target = Vec3::new(10.0, 1.0, 0.0);
        let clamped = solve_two_bone_ik(root, mid_len, end_len, far_target, pole);
        let expected_end = root + Vec3::X * (mid_len + end_len);
        assert!((clamped.end_pos - expected_end).length() < 1e-4);
        assert!(((clamped.mid_pos - root).length() - mid_len).abs() < 1e-4);
        assert!(((clamped.end_pos - clamped.mid_pos).length() - end_len).abs() < 1e-4);

        // Verify pole direction influences bend plane (elbow bends toward +Z pole)
        let bent = solve_two_bone_ik(Vec3::ZERO, 1.0, 1.0, Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.5, 0.0, 2.0));
        assert!(bent.mid_pos.z > 0.5);
        assert!((bent.end_pos - Vec3::new(1.0, 0.0, 0.0)).length() < 1e-4);
    }
}
