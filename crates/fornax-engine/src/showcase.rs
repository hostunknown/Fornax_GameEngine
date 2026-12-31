use crate::components::{IkSentinelArm, MeshRenderer, PointLightComponent, SpinComponent};
use crate::FornaxEngine;
use fornax_assets::procedural::{
    create_box, create_cylinder, create_plane, create_terrain, create_torus, create_torus_knot,
    create_uv_sphere,
};
use fornax_assets::PbrMaterial;
use fornax_ecs::{propagate_transforms, LocalTransform, Name};
use fornax_math::{Color, Quat, Transform, Vec3, TAU};
use fornax_physics::RigidBody;
use fornax_render::{FornaxRenderer, MaterialId, MeshId};
use fornax_script::ScriptComponent;

#[derive(Copy, Clone, Debug)]
pub struct ShowcaseHandles {
    pub sphere_mesh: MeshId,
    pub box_mesh: MeshId,
    pub gold_mat: MaterialId,
    pub cyan_mat: MaterialId,
    pub chrome_mat: MaterialId,
}

/// Builds the **Fornax Celestial Sanctuary** interactive showcase scene demonstrating every pillar:
/// GPU-driven Meshlet PBR, 3-Cascade Soft Shadows, Nishita Physical Sky, GTAO, Radiance GI color bleed,
/// 3D Rigid Body Physics, Live FornaxScript VM Orbital Sentinels, and 2-Bone Analytic IK!
pub fn build_celestial_sanctuary(
    engine: &mut FornaxEngine,
    renderer: &mut FornaxRenderer,
) -> ShowcaseHandles {
    // ---- Upload Procedural Meshes (all automatically baked into 64v/124t GPU meshlets!) ----
    let floor_mesh = renderer.upload_mesh(&create_plane(32.0, 32.0, 8));
    let terrain_mesh = renderer.upload_mesh(&create_terrain(140.0, 72, 11.5));
    let knot_mesh = renderer.upload_mesh(&create_torus_knot(2.0, 3.0, 1.55, 0.36, 120, 22));
    let ring_mesh = renderer.upload_mesh(&create_torus(2.65, 0.14, 64, 18));
    let column_mesh = renderer.upload_mesh(&create_cylinder(0.58, 6.2, 32, true));
    let plinth_mesh = renderer.upload_mesh(&create_cylinder(2.7, 0.55, 36, false));
    let cap_mesh = renderer.upload_mesh(&create_box(Vec3::new(0.75, 0.25, 0.75)));
    let sphere_mesh = renderer.upload_mesh(&create_uv_sphere(1.0, 36, 20));
    let box_mesh = renderer.upload_mesh(&create_box(Vec3::splat(0.5)));
    let arm_seg_mesh = renderer.upload_mesh(&create_cylinder(0.14, 1.0, 16, false));

    // ---- Upload Physically Based Materials ----
    let mat_studio_floor = renderer.upload_material(
        &PbrMaterial::dielectric("StudioFloor", Color::rgb(0.84, 0.85, 0.88), 0.26)
            .with_texture(1, 14.0),
    );
    let mat_terrain = renderer.upload_material(
        &PbrMaterial::dielectric("AlpineTerrain", Color::WHITE, 0.85).with_texture(4, 1.0),
    );
    let mat_marble = renderer.upload_material(
        &PbrMaterial::dielectric("TravertineMarble", Color::rgb(0.95, 0.91, 0.85), 0.32)
            .with_texture(2, 2.5),
    );
    let mat_gold = renderer.upload_material(
        &PbrMaterial::metal("LiquidGold", Color::rgb(1.0, 0.77, 0.32), 0.14).with_clearcoat(0.5),
    );
    let mat_titanium = renderer.upload_material(
        &PbrMaterial::metal("BrushedTitanium", Color::rgb(0.76, 0.80, 0.86), 0.24)
            .with_texture(3, 3.0),
    );
    let mat_chrome =
        renderer.upload_material(&PbrMaterial::metal("MirrorChrome", Color::rgb(0.95, 0.96, 0.98), 0.06));
    let mat_copper =
        renderer.upload_material(&PbrMaterial::metal("BurnishedCopper", Color::rgb(0.94, 0.48, 0.34), 0.22));
    let mat_ruby = renderer.upload_material(
        &PbrMaterial::dielectric("RubyClearcoat", Color::rgb(0.78, 0.08, 0.12), 0.18)
            .with_clearcoat(0.95),
    );
    let mat_obsidian = renderer.upload_material(
        &PbrMaterial::dielectric("ObsidianBasalt", Color::rgb(0.08, 0.09, 0.11), 0.22)
            .with_clearcoat(0.4),
    );
    let mat_porcelain = renderer
        .upload_material(&PbrMaterial::dielectric("MattePorcelain", Color::rgb(0.92, 0.90, 0.86), 0.78));
    let mat_emissive_amber = renderer.upload_material(&PbrMaterial::emissive(
        "SolarAmberCore",
        Color::rgb(1.0, 0.56, 0.14),
        9.5,
    ));
    let mat_emissive_cyan = renderer.upload_material(&PbrMaterial::emissive(
        "StellarCyanCore",
        Color::rgb(0.14, 0.82, 1.0),
        9.5,
    ));

    // ---- 1. Infinite Physics Ground Plane + Sanctuary Courtyard & Alpine Rim Terrain ----
    engine.physics.add_body(RigidBody::static_plane(Vec3::UP, 0.0).with_friction(0.6));

    engine.world.spawn_3(
        Name::new("Sanctuary_Floor"),
        LocalTransform(Transform::from_xyz(0.0, 0.0, 0.0)),
        MeshRenderer { mesh: floor_mesh, material: mat_studio_floor },
    );
    engine.world.spawn_3(
        Name::new("Alpine_Rim_Terrain"),
        LocalTransform(Transform::from_xyz(0.0, -0.06, 0.0)),
        MeshRenderer { mesh: terrain_mesh, material: mat_terrain },
    );

    // ---- 2. Central Stepped Pedestal & Hero Gold Torus Knot Sculpture ----
    engine.world.spawn_3(
        Name::new("Altar_Base"),
        LocalTransform(Transform::from_xyz(0.0, 0.275, 0.0)),
        MeshRenderer { mesh: plinth_mesh, material: mat_obsidian },
    );
    engine.world.spawn_3(
        Name::new("Altar_Step"),
        LocalTransform(Transform::from_xyz(0.0, 0.65, 0.0).with_scale(Vec3::new(0.76, 0.65, 0.76))),
        MeshRenderer { mesh: plinth_mesh, material: mat_marble },
    );
    let hero_knot = engine.world.spawn_3(
        Name::new("Hero_Solar_TorusKnot"),
        LocalTransform(Transform::from_xyz(0.0, 2.75, 0.0)),
        MeshRenderer { mesh: knot_mesh, material: mat_gold },
    );
    engine.world.insert(
        hero_knot,
        SpinComponent { axis: Vec3::new(0.25, 1.0, 0.1).normalize(), speed: 0.45 },
    );

    let gyro_ring = engine.world.spawn_3(
        Name::new("Gyro_Titanium_Ring"),
        LocalTransform(
            Transform::from_xyz(0.0, 2.75, 0.0)
                .with_rotation(Quat::from_euler_yxz(0.2, 0.55, 0.25)),
        ),
        MeshRenderer { mesh: ring_mesh, material: mat_titanium },
    );
    engine.world.insert(
        gyro_ring,
        SpinComponent { axis: Vec3::new(-0.3, 0.6, 0.7).normalize(), speed: -0.6 },
    );

    // ---- 3. Octagonal Colonnade of 8 Fluted Travertine Marble Columns ----
    let colonnade_r = 8.4;
    for i in 0..8u32 {
        let ang = (i as f32 / 8.0) * TAU + std::f32::consts::FRAC_PI_8;
        let cx = ang.cos() * colonnade_r;
        let cz = ang.sin() * colonnade_r;
        engine.world.spawn_3(
            Name::new(format!("Marble_Column_{i}")),
            LocalTransform(Transform::from_xyz(cx, 3.1, cz)),
            MeshRenderer { mesh: column_mesh, material: mat_marble },
        );
        engine.world.spawn_3(
            Name::new(format!("Column_Capital_{i}")),
            LocalTransform(Transform::from_xyz(cx, 6.3, cz)),
            MeshRenderer { mesh: cap_mesh, material: mat_obsidian },
        );
        engine.world.spawn_3(
            Name::new(format!("Column_Plinth_{i}")),
            LocalTransform(Transform::from_xyz(cx, 0.22, cz).with_scale(Vec3::new(1.08, 0.9, 1.08))),
            MeshRenderer { mesh: cap_mesh, material: mat_obsidian },
        );
    }

    // ---- 4. Two Live FornaxScript (.fx) Orbiting Emissive Energy Orbs + Dynamic Point Lights ----
    let amber_orb_script = r#"
        fn on_update() {
            let angle = time * 0.72;
            let r = 4.65;
            set_pos(cos(angle) * r, 2.55 + sin(time * 2.1) * 0.55, sin(angle) * r);
        }
    "#;
    let amber_orb = engine.world.spawn_3(
        Name::new("Sentinel_SolarAmber"),
        LocalTransform(Transform::from_xyz(4.65, 2.55, 0.0).with_scale(Vec3::splat(0.42))),
        MeshRenderer { mesh: sphere_mesh, material: mat_emissive_amber },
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

    let cyan_orb_script = r#"
        fn on_update() {
            let angle = time * 0.72 + 3.1415926;
            let r = 4.65;
            set_pos(cos(angle) * r, 2.85 + cos(time * 1.8) * 0.55, sin(angle) * r);
        }
    "#;
    let cyan_orb = engine.world.spawn_3(
        Name::new("Sentinel_StellarCyan"),
        LocalTransform(Transform::from_xyz(-4.65, 2.85, 0.0).with_scale(Vec3::splat(0.42))),
        MeshRenderer { mesh: sphere_mesh, material: mat_emissive_cyan },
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

    // ---- 5. PBR Material Calibration Gallery Row (6 Distinct Physical Materials) ----
    let gallery = [
        ("PBR_MirrorChrome", mat_chrome),
        ("PBR_LiquidGold", mat_gold),
        ("PBR_BurnishedCopper", mat_copper),
        ("PBR_RubyClearcoat", mat_ruby),
        ("PBR_ObsidianBasalt", mat_obsidian),
        ("PBR_MattePorcelain", mat_porcelain),
    ];
    for (idx, (label, mat)) in gallery.iter().enumerate() {
        let x = (idx as f32 - 2.5) * 1.65;
        let z = 6.2;
        engine.world.spawn_3(
            Name::new(*label),
            LocalTransform(Transform::from_xyz(x, 0.68, z).with_scale(Vec3::splat(0.62))),
            MeshRenderer { mesh: sphere_mesh, material: *mat },
        );
    }

    // ---- 6. 2-Bone Analytic IK Articulated Sentinel Arm Tracking the Cyan Orb ----
    let arm_root = Vec3::new(-5.8, 0.3, -2.5);
    let upper_len = 2.4;
    let lower_len = 2.2;
    let upper_e = engine.world.spawn_3(
        Name::new("IK_Arm_Upper"),
        LocalTransform(
            Transform::from_translation(arm_root + Vec3::new(0.0, upper_len * 0.5, 0.0))
                .with_scale(Vec3::new(1.0, upper_len, 1.0)),
        ),
        MeshRenderer { mesh: arm_seg_mesh, material: mat_titanium },
    );
    let lower_e = engine.world.spawn_3(
        Name::new("IK_Arm_Lower"),
        LocalTransform(
            Transform::from_translation(arm_root + Vec3::new(0.0, upper_len + lower_len * 0.5, 0.0))
                .with_scale(Vec3::new(0.85, lower_len, 0.85)),
        ),
        MeshRenderer { mesh: arm_seg_mesh, material: mat_gold },
    );
    let joint_e = engine.world.spawn_3(
        Name::new("IK_Arm_Elbow"),
        LocalTransform(
            Transform::from_translation(arm_root + Vec3::new(0.0, upper_len, 0.0))
                .with_scale(Vec3::splat(0.24)),
        ),
        MeshRenderer { mesh: sphere_mesh, material: mat_emissive_cyan },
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

    // ---- 7. Dynamic 3D Physics Stack & Bouncing Orbs ----
    for i in 0..4u32 {
        let y = 0.55 + (i as f32) * 1.02;
        let pos = Vec3::new(5.6, y, 2.8);
        let mat = if i % 2 == 0 { mat_marble } else { mat_obsidian };
        let e = engine.world.spawn_3(
            Name::new(format!("PhysBox_{i}")),
            LocalTransform(Transform::from_translation(pos)),
            MeshRenderer { mesh: box_mesh, material: mat },
        );
        let mut body = RigidBody::dynamic_box(pos, Vec3::splat(0.5), 2.0)
            .with_restitution(0.2)
            .with_friction(0.65);
        body.entity = Some(e);
        engine.physics.add_body(body);
    }

    for (i, &(x, y, z, mat)) in [
        (4.2, 4.5, 4.2, mat_copper),
        (5.1, 6.2, 3.8, mat_ruby),
        (-4.5, 5.0, 4.5, mat_chrome),
    ]
    .iter()
    .enumerate()
    {
        let pos = Vec3::new(x, y, z);
        let r = 0.48;
        let e = engine.world.spawn_3(
            Name::new(format!("PhysOrb_Init_{i}")),
            LocalTransform(Transform::from_translation(pos).with_scale(Vec3::splat(r))),
            MeshRenderer { mesh: sphere_mesh, material: mat },
        );
        let mut body = RigidBody::dynamic_sphere(pos, r, 1.8)
            .with_restitution(0.72)
            .with_friction(0.35);
        body.entity = Some(e);
        engine.physics.add_body(body);
    }

    propagate_transforms(&mut engine.world);
    engine.capture_edit_snapshot();

    ShowcaseHandles {
        sphere_mesh,
        box_mesh,
        gold_mat: mat_gold,
        cyan_mat: mat_emissive_cyan,
        chrome_mat: mat_chrome,
    }
}
