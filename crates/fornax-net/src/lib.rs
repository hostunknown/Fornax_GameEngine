//! # `fornax-net`
//!
//! Deterministic bit-packed snapshot serialization, smallest-three 32-bit quaternion compression,
//! delta compression, and rollback prediction/resimulation buffer for **Fornax Game Engine**.

pub mod bitstream;
pub mod rollback;
pub mod snapshot;

pub use bitstream::{BitReader, BitWriter, NetError};
pub use rollback::{InputFrame, RollbackBuffer, RollbackEntry};
pub use snapshot::{
    decode_delta, decode_delta_with_config, encode_delta, encode_delta_with_config,
    NetEntityState, NetSnapshot, SnapshotConfig,
};

#[cfg(test)]
mod tests {
    use super::*;
    use fornax_math::{Quat, Vec3};

    #[test]
    fn bit_packing_arbitrary_widths_round_trip() {
        let mut w = BitWriter::new();
        w.write_bool(true);
        w.write_bool(false);
        w.write_bits(0b101, 3);
        w.write_bits(0x1AB, 9);
        w.write_bits(0xDEAD_BEEF, 32);
        w.write_quantized_f32(3.75, -10.0, 10.0, 14);
        w.write_quantized_vec3(
            Vec3::new(-4.2, 0.0, 8.9),
            Vec3::splat(-10.0),
            Vec3::splat(10.0),
            16,
        );
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        assert!(r.read_bool().unwrap());
        assert!(!r.read_bool().unwrap());
        assert_eq!(r.read_bits(3).unwrap(), 0b101);
        assert_eq!(r.read_bits(9).unwrap(), 0x1AB);
        assert_eq!(r.read_bits(32).unwrap(), 0xDEAD_BEEF);

        let f = r.read_quantized_f32(-10.0, 10.0, 14).unwrap();
        assert!((f - 3.75).abs() < 0.002, "quantized f32 error too large: {f}");

        let v = r
            .read_quantized_vec3(Vec3::splat(-10.0), Vec3::splat(10.0), 16)
            .unwrap();
        assert!((v - Vec3::new(-4.2, 0.0, 8.9)).length() < 0.002);
    }

    #[test]
    fn smallest_three_quaternion_32bit_accuracy() {
        let test_quats = [
            Quat::IDENTITY,
            Quat::from_rotation_x(1.23),
            Quat::from_rotation_y(-2.71),
            Quat::from_rotation_z(3.10),
            Quat::from_euler_yxz(0.7, -0.45, 1.85),
            Quat::from_axis_angle(Vec3::new(1.0, 2.0, -3.0), 2.15),
            -Quat::from_euler_yxz(-1.9, 0.85, -0.6),
        ];

        for q in test_quats {
            let mut w = BitWriter::new();
            w.write_quantized_quat(q);
            assert_eq!(w.bit_len(), 32, "smallest-three quaternion must pack into exactly 32 bits");
            let bytes = w.finish();
            assert_eq!(bytes.len(), 4);

            let mut r = BitReader::new(&bytes);
            let decoded = r.read_quantized_quat().unwrap();
            let dot = q.normalize().dot(decoded).abs().clamp(0.0, 1.0);
            let angle_err = 2.0 * dot.acos();
            assert!(
                angle_err < 0.005,
                "quaternion error {angle_err} rad exceeded 0.005 rad for {q:?} -> {decoded:?}"
            );
        }
    }

    #[test]
    fn delta_compression_exceeds_50_percent_reduction_on_mostly_static_snapshot() {
        let mut base_entities = Vec::with_capacity(64);
        for i in 0..64u32 {
            base_entities.push(NetEntityState {
                net_id: i + 1,
                position: Vec3::new(i as f32 * 2.0, 1.0, -(i as f32)),
                rotation: Quat::from_rotation_y(i as f32 * 0.1),
                linear_velocity: Vec3::ZERO,
                flags: (i % 4) as u8,
            });
        }
        let base = NetSnapshot { tick: 100, entities: base_entities };

        // Only 4 out of 64 entities move on tick 101; 60 remain static.
        let mut current = base.clone();
        current.tick = 101;
        for entity in current.entities.iter_mut().take(4) {
            entity.position += Vec3::new(0.5, 0.0, -0.25);
            entity.linear_velocity = Vec3::new(10.0, 0.0, -5.0);
        }

        let full_bytes = encode_delta(None, &current);
        let delta_bytes = encode_delta(Some(&base), &current);

        assert!(
            delta_bytes.len() * 2 < full_bytes.len(),
            "expected >50% reduction: full={} bytes, delta={} bytes",
            full_bytes.len(),
            delta_bytes.len()
        );

        let reconstructed = decode_delta(Some(&base), &delta_bytes).unwrap();
        assert_eq!(reconstructed.tick, 101);
        assert_eq!(reconstructed.entities.len(), 64);

        for (expected, actual) in current.entities.iter().zip(reconstructed.entities.iter()) {
            assert_eq!(expected.net_id, actual.net_id);
            assert_eq!(expected.flags, actual.flags);
            assert!((expected.position - actual.position).length() < 0.01);
            assert!((expected.linear_velocity - actual.linear_velocity).length() < 0.02);
            let dot = expected.rotation.normalize().dot(actual.rotation.normalize()).abs().clamp(0.0, 1.0);
            assert!(2.0 * dot.acos() < 0.005);
        }

        // Also test spawn + despawn in a delta update
        let mut mutated = current.clone();
        mutated.tick = 102;
        mutated.entities.retain(|e| e.net_id != 10);
        mutated.entities.push(NetEntityState {
            net_id: 999,
            position: Vec3::new(42.0, 5.0, -12.0),
            rotation: Quat::from_rotation_x(0.75),
            linear_velocity: Vec3::new(1.0, 2.0, 3.0),
            flags: 7,
        });
        let delta2 = encode_delta(Some(&current), &mutated);
        let recon2 = decode_delta(Some(&current), &delta2).unwrap();
        assert!(recon2.entities.iter().all(|e| e.net_id != 10));
        let spawned = recon2.entities.iter().find(|e| e.net_id == 999).unwrap();
        assert_eq!(spawned.flags, 7);
        assert!((spawned.position - Vec3::new(42.0, 5.0, -12.0)).length() < 0.01);
    }

    #[test]
    fn rollback_detects_misprediction_and_restores_exact_state() {
        #[derive(Clone, Debug, PartialEq, Eq)]
        struct SimState {
            p1_x: i32,
            p1_y: i32,
            p2_x: i32,
            p2_y: i32,
        }

        let sim_step = |state: &SimState, local: InputFrame, remote: InputFrame| SimState {
            p1_x: state.p1_x + i32::from(local.move_x),
            p1_y: state.p1_y + i32::from(local.move_y) + i32::from(local.buttons & 1),
            p2_x: state.p2_x + i32::from(remote.move_x),
            p2_y: state.p2_y + i32::from(remote.move_y) + i32::from(remote.buttons & 1),
        };

        let initial = SimState { p1_x: 0, p1_y: 0, p2_x: 10, p2_y: 0 };
        let local_inputs = [
            InputFrame::new(0, 1, 0, 0),
            InputFrame::new(1, 2, 1, 1),
            InputFrame::new(2, 1, 0, 0),
            InputFrame::new(3, 0, -1, 0),
        ];
        // Predicted remote inputs (client assumed remote stood still at tick 1 and 2)
        let predicted_remote = [
            InputFrame::new(0, -1, 0, 0),
            InputFrame::new(1, 0, 0, 0),
            InputFrame::new(2, 0, 0, 0),
            InputFrame::new(3, 1, 0, 0),
        ];
        // True remote inputs (remote actually moved +3, +2 and pressed button on tick 1!)
        let true_remote = [
            InputFrame::new(0, -1, 0, 0),
            InputFrame::new(1, 3, 2, 1),
            InputFrame::new(2, 0, 0, 0),
            InputFrame::new(3, 1, 0, 0),
        ];

        // Ground truth simulation knowing true remote inputs from the start
        let mut ground_truth = initial.clone();
        for t in 0..4 {
            ground_truth = sim_step(&ground_truth, local_inputs[t], true_remote[t]);
        }

        // Predicted client simulation recording history in RollbackBuffer
        let mut rb = RollbackBuffer::new(16);
        let mut predicted_state = initial;
        for t in 0..4 {
            rb.record(t as u32, predicted_state.clone(), local_inputs[t], predicted_remote[t]);
            predicted_state = sim_step(&predicted_state, local_inputs[t], predicted_remote[t]);
        }
        assert_ne!(predicted_state, ground_truth);

        // Tick 0 matched prediction -> no rollback
        assert_eq!(rb.detect_misprediction(0, true_remote[0]), None);

        // Tick 1 mispredicted -> returns Some(1)
        let rewind_tick = rb.detect_misprediction(1, true_remote[1]);
        assert_eq!(rewind_tick, Some(1));

        // Rewind to tick 1 and resimulate through tick 3 -> restores exact ground truth!
        let corrected = rb.rewind_and_resimulate(1, sim_step).unwrap();
        assert_eq!(corrected, ground_truth);

        // Confirming tick 1 again now matches with no further misprediction
        assert_eq!(rb.detect_misprediction(1, true_remote[1]), None);
    }
}
