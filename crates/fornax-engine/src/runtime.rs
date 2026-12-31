use crate::components::{IkSentinelArm, MeshRenderer, PointLightComponent, SpinComponent};
use fornax_anim::solve_two_bone_ik;
use fornax_audio::{
    synth_ambient_pad, synth_impact_thud, synth_ui_click, AudioEngine, AudioMixer, ClipId,
    Listener,
};
use fornax_core::{
    Clock, FixedTimestep, FrameCounters, JobSystem, LogLevel, LogRing, Pcg64, Profiler,
};
use fornax_ecs::{
    propagate_transforms, Entity, GlobalTransform, LocalTransform, Name, SnapshotRegistry, World,
    WorldSnapshot,
};
use fornax_input::{InputMap, InputState};
use fornax_math::{Quat, Transform, Vec3};
use fornax_physics::{PhysicsWorld, RigidBody};
use fornax_render::{
    Camera, DirectionalLight, FornaxRenderer, MaterialId, MeshId, PointLight, RenderObject,
    RenderSettings, RenderStats,
};
use fornax_rhi::wgpu;
use fornax_script::{step_world_scripts, ScriptComponent, ScriptVm};
use fornax_ui::UiQuad;

/// Core unified Fornax Engine runtime state.
pub struct FornaxEngine {
    pub world: World,
    pub jobs: JobSystem,
    pub physics: PhysicsWorld,
    pub script_vm: ScriptVm,
    pub audio_engine: AudioEngine,
    pub audio_mixer: AudioMixer,
    pub sfx_thud: ClipId,
    pub sfx_click: ClipId,
    pub input: InputState,
    pub input_map: InputMap,
    pub clock: Clock,
    pub fixed: FixedTimestep,
    pub profiler: Profiler,
    pub logs: LogRing,
    pub rng: Pcg64,

    // Scene lighting, camera & render configuration
    pub camera: Camera,
    pub sun: DirectionalLight,
    pub settings: RenderSettings,
    pub playing: bool,
    pub sim_time: f32,

    // Instant Play-In-Editor Snapshot & Rewind
    pub snapshot_registry: SnapshotRegistry,
    pub edit_snapshot: Option<WorldSnapshot>,
    pub edit_physics_snapshot: Option<PhysicsWorld>,

    // Reused render extraction scratch buffers (zero steady-state frame allocs!)
    render_objects: Vec<RenderObject>,
    render_lights: Vec<PointLight>,
    audio_scratch: Vec<f32>,
    pub last_render_stats: RenderStats,
}

impl FornaxEngine {
    pub fn new() -> Self {
        let jobs = JobSystem::new(0);
        let logs = LogRing::new(256);
        logs.push(
            LogLevel::Info,
            "core",
            format!("Fornax Engine v0.1.0 initialized ({} worker threads)", jobs.thread_count()),
        );

        let (audio_engine, audio_mixer) = AudioEngine::new(48_000);
        let sfx_thud = audio_engine.register_clip(synth_impact_thud(115.0, 0.28, 48_000));
        let sfx_click = audio_engine.register_clip(synth_ui_click(48_000));
        let pad_id = audio_engine.register_clip(synth_ambient_pad(110.0, 2.0, 48_000));
        audio_engine.set_reverb_mix(0.24);
        audio_engine.set_master_volume(0.5);
        audio_engine.play_2d(pad_id, 0.15);

        let mut snapshot_registry = SnapshotRegistry::new();
        snapshot_registry.register::<Name>();
        snapshot_registry.register::<LocalTransform>();
        snapshot_registry.register::<GlobalTransform>();
        snapshot_registry.register::<MeshRenderer>();
        snapshot_registry.register::<PointLightComponent>();
        snapshot_registry.register::<SpinComponent>();
        snapshot_registry.register::<ScriptComponent>();
        snapshot_registry.register::<IkSentinelArm>();

        Self {
            world: World::new(),
            jobs,
            physics: PhysicsWorld::new(),
            script_vm: ScriptVm::new(),
            audio_engine,
            audio_mixer,
            sfx_thud,
            sfx_click,
            input: InputState::new(),
            input_map: InputMap::fps_default(),
            clock: Clock::new(),
            fixed: FixedTimestep::new(60.0),
            profiler: Profiler::new(),
            logs,
            rng: Pcg64::new(0xF024_A801),
            camera: Camera::look_at(Vec3::new(0.0, 5.8, 17.5), Vec3::new(0.0, 2.2, 0.0), 52.0),
            sun: DirectionalLight::default(),
            settings: RenderSettings::default(),
            playing: true,
            sim_time: 0.0,
            snapshot_registry,
            edit_snapshot: None,
            edit_physics_snapshot: None,
            render_objects: Vec::with_capacity(512),
            render_lights: Vec::with_capacity(64),
            audio_scratch: vec![0.0; 1024],
            last_render_stats: RenderStats::default(),
        }
    }

    /// Captures the current ECS + Physics world into memory in microseconds for Instant Reset/Rewind.
    pub fn capture_edit_snapshot(&mut self) {
        self.edit_snapshot = Some(self.snapshot_registry.capture(&self.world));
        self.edit_physics_snapshot = Some(self.physics.clone());
        self.logs.push(
            LogLevel::Info,
            "ecs",
            format!("Captured WorldSnapshot ({} entities)", self.world.entity_count()),
        );
    }

    /// Restores the saved ECS + Physics snapshot instantaneously (zero scene reload!).
    pub fn restore_edit_snapshot(&mut self) {
        if let Some(snap) = &self.edit_snapshot {
            let (mut new_world, remap) = self.snapshot_registry.restore_new_world(snap);
            if let Some(phys) = &self.edit_physics_snapshot {
                let mut restored_phys = phys.clone();
                for body in &mut restored_phys.bodies {
                    if let Some(old_e) = body.entity {
                        body.entity = remap.get(&old_e).copied();
                    }
                }
                self.physics = restored_phys;
            }
            // Remap entity references inside IkSentinelArm
            for (_, arm) in new_world.query_1_mut::<IkSentinelArm>() {
                if let Some(&e) = remap.get(&arm.upper_entity) {
                    arm.upper_entity = e;
                }
                if let Some(&e) = remap.get(&arm.lower_entity) {
                    arm.lower_entity = e;
                }
                if let Some(&e) = remap.get(&arm.joint_entity) {
                    arm.joint_entity = e;
                }
                if let Some(&e) = remap.get(&arm.target_entity) {
                    arm.target_entity = e;
                }
            }
            propagate_transforms(&mut new_world);
            self.world = new_world;
            self.sim_time = 0.0;
            self.audio_engine.play_2d(self.sfx_click, 0.7);
            self.logs.push(LogLevel::Info, "ecs", "Restored WorldSnapshot instantaneously");
        }
    }

    /// Spawns a dynamic bouncing physics sphere in front of the camera with spatial impact audio!
    pub fn spawn_physics_orb(&mut self, mesh: MeshId, material: MaterialId) -> Entity {
        let spawn_pos = self.camera.position + self.camera.forward() * 4.5 + Vec3::new(0.0, 0.8, 0.0);
        let vel = self.camera.forward() * 6.5 + Vec3::new(0.0, 2.2, 0.0);
        let radius = self.rng.range_f32(0.38, 0.62);
        let e = self.world.spawn_3(
            Name::new(format!("PhysOrb_{}", self.world.entity_count())),
            LocalTransform(Transform::from_translation(spawn_pos).with_scale(Vec3::splat(radius))),
            MeshRenderer { mesh, material },
        );
        let mut body = RigidBody::dynamic_sphere(spawn_pos, radius, radius * 2.5)
            .with_restitution(0.68)
            .with_friction(0.4)
            .with_linear_velocity(vel);
        body.entity = Some(e);
        self.physics.add_body(body);
        self.audio_engine.play_spatial(self.sfx_thud, spawn_pos, 0.85);
        self.logs.push(LogLevel::Info, "physics", format!("Spawned physics orb {e} at ({:.1}, {:.1}, {:.1})", spawn_pos.x, spawn_pos.y, spawn_pos.z));
        e
    }

    /// Advances simulation systems (FornaxScript, Physics, Spin, 2-Bone IK, Hierarchy, Spatial Audio).
    pub fn step_simulation(&mut self, dt: f32) {
        self.profiler.begin_frame();
        if self.playing {
            self.sim_time += dt;
            let sim_time = self.sim_time;

            // 1. FornaxScript VM execution
            self.profiler.measure_cpu("script_vm", || {
                let _ = step_world_scripts(
                    &mut self.world,
                    &mut self.script_vm,
                    sim_time as f64,
                    dt as f64,
                    Some(&self.logs),
                );
            });

            // 2. Kinetic Spin components
            self.profiler.measure_cpu("ecs_spin", || {
                self.world.for_each_2_mut::<LocalTransform, SpinComponent>(|tfs, spins| {
                    for (tf, sp) in tfs.iter_mut().zip(spins.iter()) {
                        let dq = Quat::from_axis_angle(sp.axis, sp.speed * dt);
                        tf.0.rotation = (dq * tf.0.rotation).normalize();
                    }
                });
            });

            // 3. Deterministic 60Hz Fixed-Timestep 3D Rigid Body Physics
            self.profiler.measure_cpu("physics_step", || {
                self.fixed.advance(dt, |step_dt| {
                    self.physics.step(step_dt);
                });
                self.physics.sync_to_ecs(&mut self.world);
            });

            // 4. 2-Bone Analytic IK Sentinel Arm tracking orbiting energy orb
            self.profiler.measure_cpu("anim_ik", || {
                let arms: Vec<IkSentinelArm> =
                    self.world.query_1::<IkSentinelArm>().map(|(_, a)| *a).collect();
                for arm in arms {
                    let Some(target_tf) = self.world.get::<LocalTransform>(arm.target_entity) else {
                        continue;
                    };
                    let res = solve_two_bone_ik(
                        arm.root,
                        arm.upper_len,
                        arm.lower_len,
                        target_tf.0.translation,
                        arm.pole,
                    );
                    let upper_mid = (arm.root + res.mid_pos) * 0.5;
                    let lower_mid = (res.mid_pos + res.end_pos) * 0.5;
                    if let Some(tf) = self.world.get_mut::<LocalTransform>(arm.upper_entity) {
                        tf.0.translation = upper_mid;
                        tf.0.rotation = res.root_rot;
                    }
                    if let Some(tf) = self.world.get_mut::<LocalTransform>(arm.lower_entity) {
                        tf.0.translation = lower_mid;
                        tf.0.rotation = res.mid_rot;
                    }
                    if let Some(tf) = self.world.get_mut::<LocalTransform>(arm.joint_entity) {
                        tf.0.translation = res.mid_pos;
                    }
                }
            });
        }

        // 5. Scene Graph GlobalTransform propagation
        self.profiler.measure_cpu("hierarchy", || {
            propagate_transforms(&mut self.world);
        });

        // 6. Lock-free 3D Spatial Audio DSP listener & mixer pump
        self.profiler.measure_cpu("audio_dsp", || {
            self.audio_engine.set_listener(Listener {
                position: self.camera.position,
                forward: self.camera.forward(),
                up: Vec3::UP,
                velocity: Vec3::ZERO,
            });
            self.audio_mixer.render_interleaved_stereo(&mut self.audio_scratch);
        });
    }

    /// Extracts visible ECS meshes and lights and submits the 10-pass GPU render frame.
    pub fn extract_and_render(
        &mut self,
        renderer: &mut FornaxRenderer,
        target_view: &wgpu::TextureView,
        ui_quads: &[UiQuad],
    ) -> RenderStats {
        self.extract_render_lists();
        let stats = self.profiler.measure_cpu("gpu_submit", || {
            renderer.render_frame(
                target_view,
                &self.camera,
                &self.sun,
                &self.render_lights,
                &self.render_objects,
                &self.settings,
                ui_quads,
                self.sim_time,
            )
        });
        self.last_render_stats = stats;
        self.profiler.end_frame(FrameCounters {
            frame_index: self.clock.frame,
            draw_calls: stats.draw_calls,
            triangles: stats.triangles,
            meshlets_total: stats.meshlets_total,
            meshlets_visible: stats.meshlets_total,
            entity_count: self.world.entity_count() as u32,
            physics_bodies: self.physics.bodies.len() as u32,
        });
        stats
    }

    pub fn extract_render_lists(&mut self) {
        self.render_objects.clear();
        for (entity, global, mr) in self.world.query_2::<GlobalTransform, MeshRenderer>() {
            self.render_objects.push(RenderObject {
                entity_id: entity.index,
                mesh: mr.mesh,
                material: mr.material,
                transform: global.transform,
            });
        }
        self.render_lights.clear();
        for (_, global, pl) in self.world.query_2::<GlobalTransform, PointLightComponent>() {
            self.render_lights.push(PointLight {
                position: global.transform.translation,
                color: pl.color,
                intensity: pl.intensity,
                radius: pl.radius,
            });
        }
    }

    pub fn extracted_objects(&self) -> &[RenderObject] {
        &self.render_objects
    }

    pub fn extracted_lights(&self) -> &[PointLight] {
        &self.render_lights
    }
}

impl Default for FornaxEngine {
    fn default() -> Self {
        Self::new()
    }
}
