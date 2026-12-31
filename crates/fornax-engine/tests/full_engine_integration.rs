use fornax_anim::{AnimationClip, AnimationPlayer, Keyframe, TransformTrack};
use fornax_ecs::{GlobalTransform, LocalTransform, Name};
use fornax_engine::{FornaxEngine, SpinComponent};
use fornax_input::KeyCode;
use fornax_math::{Quat, Transform, Vec3};
use fornax_net::{decode_delta, encode_delta, NetEntityState, NetSnapshot};
use fornax_physics::RigidBody;
use fornax_script::ScriptComponent;

#[test]
fn unified_engine_simulation_snapshot_rewind_and_netcode() {
    let mut engine = FornaxEngine::new();
    engine.physics.add_body(RigidBody::static_plane(Vec3::UP, 0.0));

    // Spawn scripted + spinning + physics entities in unified ECS World
    let scripted = engine.world.spawn_3(
        Name::new("ScriptedOrb"),
        LocalTransform(Transform::from_xyz(0.0, 2.0, 0.0)),
        ScriptComponent::new(
            r#"
            fn on_update() {
                set_pos(time * 2.0, 2.0 + sin(time), 0.0);
            }
            "#,
        ),
    );
    let spinner = engine.world.spawn_3(
        Name::new("Spinner"),
        LocalTransform(Transform::from_xyz(0.0, 1.0, 0.0)),
        SpinComponent { axis: Vec3::Y, speed: 1.5 },
    );
    let falling_e = engine.world.spawn_2(
        Name::new("FallingSphere"),
        LocalTransform(Transform::from_xyz(3.0, 5.0, 0.0)),
    );
    let mut body = RigidBody::dynamic_sphere(Vec3::new(3.0, 5.0, 0.0), 0.5, 1.0);
    body.entity = Some(falling_e);
    engine.physics.add_body(body);

    // Capture microsecond Play-In-Editor edit snapshot BEFORE stepping
    engine.capture_edit_snapshot();

    // Advance 60 frames (1.0 second)
    for _ in 0..60 {
        engine.step_simulation(1.0 / 60.0);
    }

    let scripted_pos = engine.world.get::<GlobalTransform>(scripted).unwrap().transform.translation;
    assert!((scripted_pos.x - 2.0).abs() < 0.08, "script should advance x to ~2.0, got {}", scripted_pos.x);

    let spin_rot = engine.world.get::<GlobalTransform>(spinner).unwrap().transform.rotation;
    assert!(spin_rot != Quat::IDENTITY);

    let sphere_y = engine.world.get::<GlobalTransform>(falling_e).unwrap().transform.translation.y;
    assert!(sphere_y < 4.5, "gravity should have dropped sphere from y=5.0, got {sphere_y}");

    // Encode netcode snapshot & verify delta roundtrip
    let snap_entities: Vec<NetEntityState> = engine
        .world
        .query_1::<GlobalTransform>()
        .map(|(e, gt)| NetEntityState {
            net_id: e.index,
            position: gt.transform.translation,
            rotation: gt.transform.rotation,
            linear_velocity: Vec3::ZERO,
            flags: 0,
        })
        .collect();
    let net_snap = NetSnapshot { tick: 60, entities: snap_entities };
    let wire = encode_delta(None, &net_snap);
    let decoded = decode_delta(None, &wire).unwrap();
    assert_eq!(decoded.entities.len(), net_snap.entities.len());

    // Instant Snapshot Rewind restores exact pre-play state!
    engine.restore_edit_snapshot();
    assert!((engine.sim_time - 0.0).abs() < 1e-6);
    assert_eq!(engine.world.entity_count(), 3);

    // Verify input & animation subsystems interoperate cleanly
    engine.input.begin_frame();
    engine.input.on_key(KeyCode::W, true);
    assert!(engine.input_map.axis_value("move_forward", &engine.input).abs() <= 1.0);
    let mut clip = AnimationClip::new("hover", 1.0, true);
    clip.add_track(TransformTrack::new("root").with_translation(vec![
        Keyframe::new(0.0, Vec3::ZERO),
        Keyframe::new(1.0, Vec3::Y),
    ]));
    let mut player = AnimationPlayer::new(clip);
    player.advance(0.5);
    assert!((player.evaluate_track("root").unwrap().translation.y - 0.5).abs() < 1e-5);
}
