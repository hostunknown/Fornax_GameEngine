use crate::components::{
    ColliderKind, MaterialComponent, MeshKindComponent, PhysicsBodyComponent, PointLightComponent,
    SpinComponent,
};
use crate::mesh_library::{MeshKind, MeshLibrary};
use crate::showcase::build_celestial_sanctuary_with_lib;
use crate::FornaxEngine;
use fornax_assets::{
    PbrMaterial, SceneCameraDesc, SceneDocument, SceneEntityDesc, ScenePhysicsDesc,
    ScenePointLightDesc, SceneSpinDesc,
};
use fornax_core::LogLevel;
use fornax_ecs::{propagate_transforms, LocalTransform, Name};
use fornax_math::{Color, Transform, Vec3};
use fornax_physics::BodyType;
use fornax_render::{Camera, FornaxRenderer, QualityPreset, TonemapMode};
use fornax_script::ScriptComponent;

/// Built-in starter templates in Fornax Studio for creating new games & 3D apps.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum SceneTemplate {
    CelestialSanctuary,
    SandboxArena,
    PhysicsPlayground,
    EmptyScene,
}

impl SceneTemplate {
    pub const ALL: &'static [Self] = &[
        Self::CelestialSanctuary,
        Self::SandboxArena,
        Self::PhysicsPlayground,
        Self::EmptyScene,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::CelestialSanctuary => "Celestial Sanctuary (Showcase)",
            Self::SandboxArena => "3D App Sandbox Arena",
            Self::PhysicsPlayground => "Physics Destruction Tower",
            Self::EmptyScene => "Empty 3D Scene",
        }
    }
}

/// Loads one of the built-in scene templates cleanly into `engine`.
pub fn load_scene_template(
    engine: &mut FornaxEngine,
    renderer: &mut FornaxRenderer,
    mesh_lib: &MeshLibrary,
    template: SceneTemplate,
) {
    engine.clear_scene();
    renderer.clear_materials();

    match template {
        SceneTemplate::CelestialSanctuary => {
            engine.scene_name = "Celestial Sanctuary".into();
            engine.has_ground_plane = true;
            engine.camera = Camera::look_at(Vec3::new(0.0, 5.2, 15.2), Vec3::new(0.0, 2.3, 0.0), 48.0);
            engine.sun.elevation_deg = 22.0;
            engine.sun.azimuth_deg = 36.0;
            engine.sun.intensity = 5.8;
            let _ = build_celestial_sanctuary_with_lib(engine, renderer, mesh_lib);
        }
        SceneTemplate::SandboxArena => {
            engine.scene_name = "Sandbox Arena".into();
            engine.has_ground_plane = true;
            engine.camera = Camera::look_at(Vec3::new(0.0, 6.0, 14.0), Vec3::new(0.0, 1.5, 0.0), 50.0);
            engine.sun.elevation_deg = 34.0;
            engine.sun.azimuth_deg = 45.0;
            engine.sun.intensity = 5.8;

            engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::Plane,
                "Arena_Floor",
                Transform::from_xyz(0.0, 0.0, 0.0),
                PbrMaterial::dielectric("ArenaGrid", Color::rgb(0.82, 0.84, 0.88), 0.30)
                    .with_texture(1, 16.0),
            );

            // Animated scripted hero crystal
            let beacon = engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::TorusKnot,
                "Hero_Artifact",
                Transform::from_xyz(0.0, 2.2, 0.0).with_scale(Vec3::splat(0.75)),
                PbrMaterial::metal("SolarGold", Color::rgb(1.0, 0.76, 0.30), 0.14).with_clearcoat(0.5),
            );
            engine.world.insert(
                beacon,
                ScriptComponent::new(
                    "fn on_update() {\n    set_pos(0.0, 2.2 + sin(time * 2.0) * 0.35, 0.0);\n    set_rot_y(time * 0.85);\n}\n",
                ),
            );

            // Glowing beacon orb with PointLight
            let orb = engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::Sphere,
                "Beacon_Light",
                Transform::from_xyz(3.8, 2.6, 0.0).with_scale(Vec3::splat(0.38)),
                PbrMaterial::emissive("CyanBeacon", Color::rgb(0.15, 0.85, 1.0), 9.0),
            );
            engine.world.insert(
                orb,
                PointLightComponent {
                    color: Color::rgb(0.18, 0.86, 1.0),
                    intensity: 24.0,
                    radius: 16.0,
                },
            );
            engine.world.insert(
                orb,
                ScriptComponent::new(
                    "fn on_update() {\n    let a = time * 0.9;\n    set_pos(cos(a) * 4.0, 2.4 + sin(time * 2.5) * 0.4, sin(a) * 4.0);\n}\n",
                ),
            );

            // 4 corner pedestals + physics crates
            for (i, &(x, z)) in [(-5.0, -5.0), (5.0, -5.0), (-5.0, 5.0), (5.0, 5.0)].iter().enumerate() {
                engine.spawn_entity_primitive(
                    renderer,
                    mesh_lib,
                    MeshKind::Cube,
                    format!("Boundary_Pillar_{i}"),
                    Transform::from_xyz(x, 1.2, z).with_scale(Vec3::new(1.2, 2.4, 1.2)),
                    PbrMaterial::dielectric("ObsidianPillar", Color::rgb(0.12, 0.14, 0.18), 0.25)
                        .with_clearcoat(0.35),
                );
            }
            for i in 0..3u32 {
                let c = engine.spawn_entity_primitive(
                    renderer,
                    mesh_lib,
                    MeshKind::Cube,
                    format!("Physics_Crate_{i}"),
                    Transform::from_xyz(-2.8 + i as f32 * 1.4, 0.55 + i as f32 * 1.05, 3.2),
                    PbrMaterial::dielectric("Crate", Color::rgb(0.88, 0.44, 0.22), 0.45),
                );
                engine.world.insert(c, PhysicsBodyComponent::default());
            }

            propagate_transforms(&mut engine.world);
            engine.rebuild_physics_from_world(mesh_lib);
            engine.capture_edit_snapshot();
        }
        SceneTemplate::PhysicsPlayground => {
            engine.scene_name = "Physics Playground".into();
            engine.has_ground_plane = true;
            engine.camera = Camera::look_at(Vec3::new(8.5, 5.5, 11.5), Vec3::new(0.0, 2.5, 0.0), 50.0);
            engine.sun.elevation_deg = 28.0;
            engine.sun.azimuth_deg = 42.0;
            engine.sun.intensity = 5.8;

            engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::Plane,
                "Lab_Floor",
                Transform::from_xyz(0.0, 0.0, 0.0),
                PbrMaterial::dielectric("LabGrid", Color::rgb(0.85, 0.86, 0.88), 0.28)
                    .with_texture(1, 14.0),
            );

            // 5-layer brick pyramid
            let palette = [
                Color::rgb(0.92, 0.24, 0.22),
                Color::rgb(0.98, 0.62, 0.16),
                Color::rgb(0.20, 0.78, 0.92),
                Color::rgb(0.32, 0.84, 0.48),
                Color::rgb(0.88, 0.86, 0.82),
            ];
            let mut idx = 0usize;
            for row in 0..5usize {
                let count = 5 - row;
                for col in 0..count {
                    let x = (col as f32 - (count as f32 - 1.0) * 0.5) * 1.06;
                    let y = 0.52 + row as f32 * 1.02;
                    let block = engine.spawn_entity_primitive(
                        renderer,
                        mesh_lib,
                        MeshKind::Cube,
                        format!("Tower_Block_{idx}"),
                        Transform::from_xyz(x, y, 0.0),
                        PbrMaterial::dielectric(
                            format!("BlockMat_{idx}"),
                            palette[row % palette.len()],
                            0.32,
                        )
                        .with_clearcoat(0.3),
                    );
                    engine.world.insert(
                        block,
                        PhysicsBodyComponent {
                            body_type: BodyType::Dynamic,
                            collider: ColliderKind::Box,
                            mass: 1.5,
                            restitution: 0.22,
                            friction: 0.6,
                        },
                    );
                    idx += 1;
                }
            }

            // Heavy chrome wrecking balls above
            for (i, &(x, y, z)) in [(-0.4, 8.2, 0.2), (0.6, 10.5, -0.1)].iter().enumerate() {
                let ball = engine.spawn_entity_primitive(
                    renderer,
                    mesh_lib,
                    MeshKind::Sphere,
                    format!("Heavy_Orb_{i}"),
                    Transform::from_xyz(x, y, z).with_scale(Vec3::splat(0.68)),
                    PbrMaterial::metal("MirrorChrome", Color::rgb(0.95, 0.96, 0.98), 0.06),
                );
                engine.world.insert(
                    ball,
                    PhysicsBodyComponent {
                        body_type: BodyType::Dynamic,
                        collider: ColliderKind::Sphere,
                        mass: 8.0,
                        restitution: 0.65,
                        friction: 0.3,
                    },
                );
            }

            propagate_transforms(&mut engine.world);
            engine.rebuild_physics_from_world(mesh_lib);
            engine.capture_edit_snapshot();
        }
        SceneTemplate::EmptyScene => {
            engine.scene_name = "Untitled Scene".into();
            engine.has_ground_plane = true;
            engine.camera = Camera::look_at(Vec3::new(0.0, 3.8, 9.0), Vec3::new(0.0, 0.8, 0.0), 50.0);
            engine.sun.elevation_deg = 32.0;
            engine.sun.azimuth_deg = 40.0;
            engine.sun.intensity = 5.8;

            engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::Plane,
                "Ground_Plane",
                Transform::from_xyz(0.0, 0.0, 0.0),
                PbrMaterial::dielectric("StudioGrid", Color::rgb(0.84, 0.85, 0.88), 0.30)
                    .with_texture(1, 14.0),
            );
            let starter = engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                MeshKind::Cube,
                "Starter_Cube",
                Transform::from_xyz(0.0, 0.5, 0.0),
                PbrMaterial::dielectric("DefaultPBR", Color::rgb(0.88, 0.68, 0.30), 0.35),
            );
            engine.world.insert(starter, PhysicsBodyComponent::default());

            propagate_transforms(&mut engine.world);
            engine.rebuild_physics_from_world(mesh_lib);
            engine.capture_edit_snapshot();
        }
    }

    engine.logs.push(
        LogLevel::Info,
        "scene",
        format!("Loaded template '{}' ({} entities)", engine.scene_name, engine.world.entity_count()),
    );
}

/// Serializes the entire live ECS scene, materials, physics, lights, scripts, camera, and sky into `.fxscene`.
pub fn export_scene_document(engine: &FornaxEngine, name: impl Into<String>) -> SceneDocument {
    let mut entities = Vec::new();
    let mut ids: Vec<_> = engine.world.entities().collect();
    ids.sort_by_key(|e| e.index);

    for entity in ids {
        let Some(local_tf) = engine.world.get::<LocalTransform>(entity) else {
            continue;
        };
        let ent_name = engine
            .world
            .get::<Name>(entity)
            .map(|n| n.0.clone())
            .unwrap_or_else(|| format!("Entity_{}", entity.index));
        let mesh_kind = engine
            .world
            .get::<MeshKindComponent>(entity)
            .map(|k| k.0.key().to_string())
            .unwrap_or_default();
        let material = engine
            .world
            .get::<MaterialComponent>(entity)
            .map(|m| m.data.clone())
            .unwrap_or_default();
        let point_light = engine.world.get::<PointLightComponent>(entity).map(|pl| {
            ScenePointLightDesc {
                color: pl.color,
                intensity: pl.intensity,
                radius: pl.radius,
            }
        });
        let spin = engine
            .world
            .get::<SpinComponent>(entity)
            .map(|sp| SceneSpinDesc { axis: sp.axis, speed: sp.speed });
        let physics = engine.world.get::<PhysicsBodyComponent>(entity).map(|pb| {
            let body_type = match pb.body_type {
                BodyType::Dynamic => "Dynamic",
                BodyType::Static => "Static",
                BodyType::Kinematic => "Kinematic",
            };
            ScenePhysicsDesc {
                body_type: body_type.into(),
                collider: pb.collider.label().into(),
                mass: pb.mass,
                restitution: pb.restitution,
                friction: pb.friction,
            }
        });
        let (script, script_enabled) = engine
            .world
            .get::<ScriptComponent>(entity)
            .map(|sc| (Some(sc.source.clone()), sc.enabled))
            .unwrap_or((None, true));

        entities.push(SceneEntityDesc {
            name: ent_name,
            mesh_kind,
            transform: local_tf.0,
            material,
            point_light,
            spin,
            physics,
            script,
            script_enabled,
        });
    }

    let target = engine.camera.position + engine.camera.forward() * 10.0;
    let quality_u32 = match engine.settings.quality {
        QualityPreset::Performance => 0,
        QualityPreset::High => 1,
        QualityPreset::Ultra => 2,
    };

    SceneDocument {
        version: 2,
        name: name.into(),
        sun_elevation_deg: engine.sun.elevation_deg,
        sun_azimuth_deg: engine.sun.azimuth_deg,
        sun_intensity: engine.sun.intensity,
        sun_color: engine.sun.color,
        exposure: engine.settings.exposure,
        tonemapper: engine.settings.tonemap_mode as u32,
        quality: quality_u32,
        enable_gtao: engine.settings.enable_gtao,
        enable_gi: engine.settings.enable_gi,
        enable_bloom: engine.settings.enable_bloom,
        fog_density: engine.settings.fog_density,
        has_ground_plane: engine.has_ground_plane,
        camera: SceneCameraDesc {
            position: engine.camera.position,
            target,
            yaw: Some(engine.camera.yaw),
            pitch: Some(engine.camera.pitch),
            fov_deg: engine.camera.fov_y_rad.to_degrees(),
            near: engine.camera.near,
            far: engine.camera.far,
        },
        point_lights: Vec::new(),
        entities,
    }
}

/// Restores a complete `.fxscene` document into `engine` and uploads all materials to `renderer`.
pub fn load_scene_document(
    engine: &mut FornaxEngine,
    renderer: &mut FornaxRenderer,
    mesh_lib: &MeshLibrary,
    doc: &SceneDocument,
) {
    engine.clear_scene();
    renderer.clear_materials();

    engine.scene_name = doc.name.clone();
    engine.sun.elevation_deg = doc.sun_elevation_deg;
    engine.sun.azimuth_deg = doc.sun_azimuth_deg;
    engine.sun.intensity = doc.sun_intensity;
    engine.sun.color = doc.sun_color;
    engine.settings.exposure = doc.exposure;
    engine.settings.tonemap_mode = match doc.tonemapper {
        1 => TonemapMode::Aces,
        2 => TonemapMode::Neutral,
        _ => TonemapMode::AgX,
    };
    engine.settings.quality = match doc.quality {
        0 => QualityPreset::Performance,
        2 => QualityPreset::Ultra,
        _ => QualityPreset::High,
    };
    engine.settings.enable_gtao = doc.enable_gtao;
    engine.settings.enable_gi = doc.enable_gi;
    engine.settings.enable_bloom = doc.enable_bloom;
    engine.settings.fog_density = doc.fog_density;
    engine.has_ground_plane = doc.has_ground_plane;

    let mut cam = Camera::look_at(doc.camera.position, doc.camera.target, doc.camera.fov_deg);
    if let (Some(y), Some(p)) = (doc.camera.yaw, doc.camera.pitch) {
        cam.yaw = y;
        cam.pitch = p;
    }
    cam.near = doc.camera.near;
    cam.far = doc.camera.far;
    engine.camera = cam;

    for desc in &doc.entities {
        let entity = if let Some(kind) = MeshKind::from_key(&desc.mesh_kind) {
            engine.spawn_entity_primitive(
                renderer,
                mesh_lib,
                kind,
                desc.name.clone(),
                desc.transform,
                desc.material.clone(),
            )
        } else {
            engine.world.spawn_2(Name::new(desc.name.clone()), LocalTransform(desc.transform))
        };

        if let Some(pl) = &desc.point_light {
            engine.world.insert(
                entity,
                PointLightComponent {
                    color: pl.color,
                    intensity: pl.intensity,
                    radius: pl.radius,
                },
            );
        }
        if let Some(sp) = &desc.spin {
            engine.world.insert(entity, SpinComponent { axis: sp.axis, speed: sp.speed });
        }
        if let Some(pb) = &desc.physics {
            let body_type = match pb.body_type.as_str() {
                "Static" => BodyType::Static,
                "Kinematic" => BodyType::Kinematic,
                _ => BodyType::Dynamic,
            };
            engine.world.insert(
                entity,
                PhysicsBodyComponent {
                    body_type,
                    collider: ColliderKind::from_key(&pb.collider),
                    mass: pb.mass,
                    restitution: pb.restitution,
                    friction: pb.friction,
                },
            );
        }
        if let Some(src) = &desc.script {
            let mut sc = ScriptComponent::new(src.clone());
            sc.enabled = desc.script_enabled;
            engine.world.insert(entity, sc);
        }
    }

    propagate_transforms(&mut engine.world);
    engine.rebuild_physics_from_world(mesh_lib);
    engine.capture_edit_snapshot();
    engine.logs.push(
        LogLevel::Info,
        "scene",
        format!("Loaded scene '{}' ({} entities)", doc.name, engine.world.entity_count()),
    );
}
