use fornax_assets::PbrMaterial;
use fornax_engine::{
    export_scene_document, load_scene_document, load_scene_template, FornaxEngine, MeshKind,
    MeshLibrary, PhysicsBodyComponent, SceneTemplate,
};
use fornax_math::{Color, Quat, Ray, Transform, Vec3};
use fornax_render::FornaxRenderer;
use fornax_rhi::{wgpu, GpuContext};

#[test]
fn quat_euler_yxz_roundtrip_and_scene_io_and_picking() {
    // 1. Verify Euler YXZ roundtrip
    for &(yaw, pitch, roll) in &[(0.4f32, 0.25, -0.15), (-1.1, -0.6, 0.8), (0.0, 0.0, 0.0)] {
        let q = Quat::from_euler_yxz(yaw, pitch, roll);
        let (y2, p2, r2) = q.to_euler_yxz();
        let q2 = Quat::from_euler_yxz(y2, p2, r2);
        assert!(q.dot(q2).abs() > 0.9999, "Euler roundtrip mismatch: {q:?} vs {q2:?}");
    }

    // 2. Verify SceneTemplate, Entity CRUD, 3D Picking & .fxscene JSON roundtrip
    let gpu = GpuContext::new_headless().expect("headless GPU");
    let mut renderer = FornaxRenderer::new(&gpu, 320, 180, wgpu::TextureFormat::Rgba8UnormSrgb);
    let mesh_lib = MeshLibrary::new(&mut renderer);
    let mut engine = FornaxEngine::new();

    load_scene_template(&mut engine, &mut renderer, &mesh_lib, SceneTemplate::EmptyScene);
    assert_eq!(engine.world.entity_count(), 2);

    let cube = engine.spawn_entity_primitive(
        &mut renderer,
        &mesh_lib,
        MeshKind::Cube,
        "TestCube",
        Transform::from_xyz(0.0, 2.0, 0.0),
        PbrMaterial::metal("Gold", Color::rgb(1.0, 0.8, 0.3), 0.15),
    );
    engine.world.insert(cube, PhysicsBodyComponent::default());

    // Ray straight at (0, 2, 0) from (0, 2, 5)
    let ray = Ray::new(Vec3::new(0.0, 2.0, 5.0), Vec3::NEG_Z);
    let hit = engine.pick_entity(&ray, &mesh_lib);
    assert_eq!(hit.map(|(e, _)| e), Some(cube));

    // Duplicate + Delete
    let dup = engine.duplicate_entity(&mut renderer, &mesh_lib, cube).expect("duplicate");
    assert_eq!(engine.world.entity_count(), 4);
    assert!(engine.delete_entity(dup));
    assert_eq!(engine.world.entity_count(), 3);

    // Save & Reload .fxscene JSON
    let doc = export_scene_document(&engine, "RoundtripTest");
    let json = doc.to_json().expect("serialize");
    let parsed = fornax_assets::SceneDocument::from_json(&json).expect("parse");
    assert_eq!(parsed.entities.len(), 3);

    load_scene_document(&mut engine, &mut renderer, &mesh_lib, &parsed);
    assert_eq!(engine.world.entity_count(), 3);
    assert_eq!(engine.scene_name, "RoundtripTest");
}
