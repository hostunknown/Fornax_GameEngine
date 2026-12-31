use crate::components::{
    ColliderKind, IkSentinelArm, PhysicsBodyComponent, PointLightComponent, SpinComponent,
};
use crate::mesh_library::{MeshKind, MeshLibrary};
use crate::FornaxEngine;
use fornax_assets::PbrMaterial;
use fornax_ecs::propagate_transforms;
use fornax_math::{Color, Quat, Transform, Vec3, TAU};
use fornax_physics::BodyType;
use fornax_render::{FornaxRenderer, MaterialId, MeshId};
use fornax_script::ScriptComponent;

#[derive(Clone, Debug)]
pub struct ShowcaseHandles {
    pub mesh_lib: MeshLibrary,
    pub sphere_mesh: MeshId,
    pub box_mesh: MeshId,
    pub gold_mat: MaterialId,
    pub cyan_mat: MaterialId,
    pub chrome_mat: MaterialId,
}

/// Builds the **Fornax Celestial Sanctuary** showcase scene with a fresh [`MeshLibrary`].
pub fn build_celestial_sanctuary(
    engine: &mut FornaxEngine,
    renderer: &mut FornaxRenderer,
) -> ShowcaseHandles {
    let mesh_lib = MeshLibrary::new(renderer);
    let handles = build_celestial_sanctuary_with_lib(engine, renderer, &mesh_lib);
    ShowcaseHandles {
        mesh_lib,
        sphere_mesh: handles.0,
        box_mesh: handles.1,
        gold_mat: handles.2,
        cyan_mat: handles.3,
        chrome_mat: handles.4,
    }
}

/// Builds Celestial Sanctuary using an existing GPU-resident [`MeshLibrary`], attaching live
/// editable [`crate::MaterialComponent`], [`crate::MeshKindComponent`], and [`PhysicsBodyComponent`]
/// to every entity so everything can be picked, moved, styled, scripted, and saved cleanly.
pub fn build_celestial_sanctuary_with_lib(
    engine: &mut FornaxEngine,
    renderer: &mut FornaxRenderer,
    mesh_lib: &MeshLibrary,
) -> (MeshId, MeshId, MaterialId, MaterialId, MaterialId) {
    let mat_studio_floor =
        PbrMaterial::dielectric("StudioFloor", Color::rgb(0.84, 0.85, 0.88), 0.26)
            .with_texture(1, 14.0);
    let mat_terrain =
        PbrMaterial::dielectric("AlpineTerrain", Color::WHITE, 0.85).with_texture(4, 1.0);
    let mat_marble =
        PbrMaterial::dielectric("TravertineMarble", Color::rgb(0.95, 0.91, 0.85), 0.32)
            .with_texture(2, 2.5);
    let mat_gold =
        PbrMaterial::metal("LiquidGold", Color::rgb(1.0, 0.77, 0.32), 0.14).with_clearcoat(0.5);
    let mat_titanium =
        PbrMaterial::metal("BrushedTitanium", Color::rgb(0.76, 0.80, 0.86), 0.24)
            .with_texture(3, 3.0);
    let mat_chrome = PbrMaterial::metal("MirrorChrome", Color::rgb(0.95, 0.96, 0.98), 0.06);
    let mat_copper = PbrMaterial::metal("BurnishedCopper", Color::rgb(0.94, 0.48, 0.34), 0.22);
    let mat_ruby = PbrMaterial::dielectric("RubyClearcoat", Color::rgb(0.78, 0.08, 0.12), 0.18)
        .with_clearcoat(0.95);
    let mat_obsidian =
        PbrMaterial::dielectric("ObsidianBasalt", Color::rgb(0.08, 0.09, 0.11), 0.22)
            .with_clearcoat(0.4);
    let mat_porcelain =
        PbrMaterial::dielectric("MattePorcelain", Color::rgb(0.92, 0.90, 0.86), 0.78);
    let mat_emissive_amber =
        PbrMaterial::emissive("SolarAmberCore", Color::rgb(1.0, 0.56, 0.14), 9.5);
    let mat_emissive_cyan =
        PbrMaterial::emissive("StellarCyanCore", Color::rgb(0.14, 0.82, 1.0), 9.5);

    engine.has_ground_plane = true;

    // 1. Courtyard & Alpine Rim Terrain
    engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Plane,
        "Sanctuary_Floor",
        Transform::from_xyz(0.0, 0.0, 0.0),
        mat_studio_floor,
    );
    engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Terrain,
        "Alpine_Rim_Terrain",
        Transform::from_xyz(0.0, -0.06, 0.0),
        mat_terrain,
    );

    // 2. Central Stepped Pedestal & Hero Gold Torus Knot Sculpture
    engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Plinth,
        "Altar_Base",
        Transform::from_xyz(0.0, 0.275, 0.0),
        mat_obsidian.clone(),
    );
    engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Plinth,
        "Altar_Step",
        Transform::from_xyz(0.0, 0.65, 0.0).with_scale(Vec3::new(0.76, 0.65, 0.76)),
        mat_marble.clone(),
    );
    let hero_knot = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::TorusKnot,
        "Hero_Solar_TorusKnot",
        Transform::from_xyz(0.0, 2.75, 0.0),
        mat_gold.clone(),
    );
    engine.world.insert(
        hero_knot,
        SpinComponent { axis: Vec3::new(0.25, 1.0, 0.1).normalize(), speed: 0.45 },
    );

    let gyro_ring = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Torus,
        "Gyro_Titanium_Ring",
        Transform::from_xyz(0.0, 2.75, 0.0)
            .with_rotation(Quat::from_euler_yxz(0.2, 0.55, 0.25)),
        mat_titanium.clone(),
    );
    engine.world.insert(
        gyro_ring,
        SpinComponent { axis: Vec3::new(-0.3, 0.6, 0.7).normalize(), speed: -0.6 },
    );

    // 3. Octagonal Colonnade of 8 Fluted Travertine Marble Columns
    let colonnade_r = 8.4;
    for i in 0..8u32 {
        let ang = (i as f32 / 8.0) * TAU + std::f32::consts::FRAC_PI_8;
        let cx = ang.cos() * colonnade_r;
        let cz = ang.sin() * colonnade_r;
        engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::FlutedColumn,
            format!("Marble_Column_{i}"),
            Transform::from_xyz(cx, 3.1, cz),
            mat_marble.clone(),
        );
        engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Cap,
            format!("Column_Capital_{i}"),
            Transform::from_xyz(cx, 6.3, cz),
            mat_obsidian.clone(),
        );
        engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Cap,
            format!("Column_Plinth_{i}"),
            Transform::from_xyz(cx, 0.22, cz).with_scale(Vec3::new(1.08, 0.9, 1.08)),
            mat_obsidian.clone(),
        );
    }

    // 4. Two Live FornaxScript (.fx) Orbiting Emissive Energy Orbs + Dynamic Point Lights
    let amber_orb_script = r#"fn on_update() {
    let angle = time * 0.72;
    let r = 4.65;
    set_pos(cos(angle) * r, 2.55 + sin(time * 2.1) * 0.55, sin(angle) * r);
}"#;
    let amber_orb = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Sphere,
        "Sentinel_SolarAmber",
        Transform::from_xyz(4.65, 2.55, 0.0).with_scale(Vec3::splat(0.42)),
        mat_emissive_amber,
    );
    engine.world.insert(
        amber_orb,
        PointLightComponent {
            color: Color::rgb(1.0, 0.58, 0.18),
            intensity: 26.0,
            radius: 16.0,
        },
    );
    engine.world.insert(amber_orb, ScriptComponent::new(amber_orb_script));

    let cyan_orb_script = r#"fn on_update() {
    let angle = time * 0.72 + 3.1415926;
    let r = 4.65;
    set_pos(cos(angle) * r, 2.85 + cos(time * 1.8) * 0.55, sin(angle) * r);
}"#;
    let cyan_orb = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Sphere,
        "Sentinel_StellarCyan",
        Transform::from_xyz(-4.65, 2.85, 0.0).with_scale(Vec3::splat(0.42)),
        mat_emissive_cyan.clone(),
    );
    engine.world.insert(
        cyan_orb,
        PointLightComponent {
            color: Color::rgb(0.16, 0.84, 1.0),
            intensity: 26.0,
            radius: 16.0,
        },
    );
    engine.world.insert(cyan_orb, ScriptComponent::new(cyan_orb_script));

    // 5. PBR Material Calibration Gallery Row (6 Distinct Physical Materials)
    let gallery = [
        ("PBR_MirrorChrome", mat_chrome.clone()),
        ("PBR_LiquidGold", mat_gold.clone()),
        ("PBR_BurnishedCopper", mat_copper.clone()),
        ("PBR_RubyClearcoat", mat_ruby.clone()),
        ("PBR_ObsidianBasalt", mat_obsidian.clone()),
        ("PBR_MattePorcelain", mat_porcelain),
    ];
    for (idx, (label, mat)) in gallery.into_iter().enumerate() {
        let x = (idx as f32 - 2.5) * 1.65;
        let z = 6.2;
        engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Sphere,
            label,
            Transform::from_xyz(x, 0.68, z).with_scale(Vec3::splat(0.62)),
            mat,
        );
    }

    // 6. 2-Bone Analytic IK Articulated Sentinel Arm Tracking the Cyan Orb
    let arm_root = Vec3::new(-5.8, 0.3, -2.5);
    let upper_len = 2.4;
    let lower_len = 2.2;
    let upper_e = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::ArmSegment,
        "IK_Arm_Upper",
        Transform::from_translation(arm_root + Vec3::new(0.0, upper_len * 0.5, 0.0))
            .with_scale(Vec3::new(1.0, upper_len, 1.0)),
        mat_titanium,
    );
    let lower_e = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::ArmSegment,
        "IK_Arm_Lower",
        Transform::from_translation(arm_root + Vec3::new(0.0, upper_len + lower_len * 0.5, 0.0))
            .with_scale(Vec3::new(0.85, lower_len, 0.85)),
        mat_gold.clone(),
    );
    let joint_e = engine.spawn_entity_primitive(
        renderer,
        mesh_lib,
        MeshKind::Sphere,
        "IK_Arm_Elbow",
        Transform::from_translation(arm_root + Vec3::new(0.0, upper_len, 0.0))
            .with_scale(Vec3::splat(0.24)),
        mat_emissive_cyan.clone(),
    );
    engine.world.spawn_1(IkSentinelArm {
        root: arm_root,
        upper_len,
        lower_len,
        pole: Vec3::new(-6.0, 5.0, -5.0),
        upper_entity: upper_e,
        lower_entity: lower_e,
        joint_entity: joint_e,
        target_entity: cyan_orb,
    });

    // 7. Dynamic 3D Physics Stack & Bouncing Orbs
    for i in 0..4u32 {
        let y = 0.55 + (i as f32) * 1.02;
        let pos = Vec3::new(5.6, y, 2.8);
        let mat = if i % 2 == 0 { mat_marble.clone() } else { mat_obsidian.clone() };
        let e = engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Cube,
            format!("PhysBox_{i}"),
            Transform::from_translation(pos),
            mat,
        );
        engine.world.insert(
            e,
            PhysicsBodyComponent {
                body_type: BodyType::Dynamic,
                collider: ColliderKind::Box,
                mass: 2.0,
                restitution: 0.2,
                friction: 0.65,
            },
        );
    }

    for (i, (x, y, z, mat)) in [
        (4.2f32, 4.5f32, 4.2f32, mat_copper),
        (5.1, 6.2, 3.8, mat_ruby),
        (-4.5, 5.0, 4.5, mat_chrome.clone()),
    ]
    .into_iter()
    .enumerate()
    {
        let pos = Vec3::new(x, y, z);
        let r = 0.48;
        let e = engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Sphere,
            format!("PhysOrb_Init_{i}"),
            Transform::from_translation(pos).with_scale(Vec3::splat(r)),
            mat,
        );
        engine.world.insert(
            e,
            PhysicsBodyComponent {
                body_type: BodyType::Dynamic,
                collider: ColliderKind::Sphere,
                mass: 1.8,
                restitution: 0.72,
                friction: 0.35,
            },
        );
    }

    propagate_transforms(&mut engine.world);
    engine.rebuild_physics_from_world(mesh_lib);
    engine.capture_edit_snapshot();

    let gold_id = renderer.upload_material(&mat_gold);
    let cyan_id = renderer.upload_material(&mat_emissive_cyan);
    let chrome_id = renderer.upload_material(&mat_chrome);
    (
        mesh_lib.mesh_id(MeshKind::Sphere),
        mesh_lib.mesh_id(MeshKind::Cube),
        gold_id,
        cyan_id,
        chrome_id,
    )
}
