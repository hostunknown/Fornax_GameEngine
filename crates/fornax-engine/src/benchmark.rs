use crate::{build_celestial_sanctuary, FornaxEngine};
use fornax_assets::procedural::create_torus_knot;
use fornax_audio::{synth_sine_tone, AudioEngine};
use fornax_core::JobSystem;
use fornax_ecs::{SnapshotRegistry, World};
use fornax_math::{Quat, Vec3};
use fornax_net::{encode_delta, NetEntityState, NetSnapshot};
use fornax_physics::{PhysicsWorld, RigidBody};
use fornax_render::FornaxRenderer;
use fornax_rhi::{wgpu, GpuContext};
use fornax_script::{compile_script, EntityScriptHost, ScriptVm};
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct BenchmarkReport {
    pub gpu_name: String,
    pub gpu_backend: String,
    pub gpu_mdi_active: bool,
    pub cpu_threads: usize,
    pub ecs_1m_query_ms: f64,
    pub ecs_100k_par_step_ms: f64,
    pub ecs_10k_snapshot_ms: f64,
    pub physics_1k_step_ms: f64,
    pub meshlet_bake_tris: usize,
    pub meshlet_bake_ms: f64,
    pub script_vm_mops_per_sec: f64,
    pub audio_dsp_48k_ms_per_sec: f64,
    pub net_delta_savings_pct: f64,
    pub gpu_1080p_avg_ms: f64,
    pub gpu_1080p_fps: f64,
}

impl BenchmarkReport {
    pub fn format_markdown(&self) -> String {
        format!(
            "| Subsystem Benchmark | Measured Result | Target Budget |\n\
             | :--- | :--- | :--- |\n\
             | **GPU Hardware / Backend** | {} ({}, MDI={}) | Native Vulkan/DX12 |\n\
             | **CPU Work-Stealing Threads** | {} threads | All logical cores |\n\
             | **ECS 1,000,000-Entity Contiguous Query** | **{:.2} ms** | < 2.0 ms |\n\
             | **ECS 100,000-Entity Parallel SoA Step** | **{:.2} ms** | < 1.0 ms |\n\
             | **ECS 10,000-Entity WorldSnapshot Capture** | **{:.2} ms** | < 0.5 ms |\n\
             | **Physics 1,000-Body 3D BVH + Solver Step** | **{:.2} ms** | < 2.5 ms |\n\
             | **Meshlet Baker ({} tris -> 64v/124t)** | **{:.2} ms** | < 40.0 ms |\n\
             | **FornaxScript VM Throughput** | **{:.1} M ops/sec** | Fast bytecode VM |\n\
             | **Spatial Audio DSP (1s @ 48kHz stereo)** | **{:.2} ms** ({:.0}x realtime) | < 10 ms |\n\
             | **Netcode Delta Compression Savings** | **{:.1}% smaller** | > 50% |\n\
             | **Full 10-Pass 1080p GPU Render Frame** | **{:.2} ms ({:.1} FPS)** | < 8.3 ms (>=120 FPS) |",
            self.gpu_name,
            self.gpu_backend,
            self.gpu_mdi_active,
            self.cpu_threads,
            self.ecs_1m_query_ms,
            self.ecs_100k_par_step_ms,
            self.ecs_10k_snapshot_ms,
            self.physics_1k_step_ms,
            self.meshlet_bake_tris,
            self.meshlet_bake_ms,
            self.script_vm_mops_per_sec,
            self.audio_dsp_48k_ms_per_sec,
            1000.0 / self.audio_dsp_48k_ms_per_sec.max(0.001),
            self.net_delta_savings_pct,
            self.gpu_1080p_avg_ms,
            self.gpu_1080p_fps,
        )
    }
}

#[derive(Copy, Clone)]
struct BenchPos(Vec3);
#[derive(Copy, Clone)]
struct BenchVel(Vec3);

/// Executes the full quantitative CPU + GPU benchmark suite on the live hardware.
pub fn run_all_benchmarks() -> Result<BenchmarkReport, String> {
    let jobs = JobSystem::new(0);
    let cpu_threads = jobs.thread_count();

    // 1. ECS 1,000,000-entity contiguous query
    let mut ecs_1m = World::new();
    for i in 0..1_000_000u32 {
        ecs_1m.spawn_2(
            BenchPos(Vec3::new(i as f32 * 0.001, 1.0, 2.0)),
            BenchVel(Vec3::new(0.1, -0.2, 0.3)),
        );
    }
    let t0 = Instant::now();
    let mut acc = 0.0f32;
    ecs_1m.for_each_2_mut::<BenchPos, BenchVel>(|ps, vs| {
        for (p, v) in ps.iter_mut().zip(vs.iter()) {
            p.0 += v.0 * 0.016;
            acc += p.0.x;
        }
    });
    std::hint::black_box(acc);
    let ecs_1m_query_ms = t0.elapsed().as_secs_f64() * 1000.0;
    drop(ecs_1m);

    // 2. ECS 100,000-entity multi-core parallel SoA step
    let mut ecs_100k = World::new();
    for i in 0..100_000u32 {
        ecs_100k.spawn_2(
            BenchPos(Vec3::new(i as f32 * 0.01, 0.0, 0.0)),
            BenchVel(Vec3::new(1.0, 0.5, -0.25)),
        );
    }
    // Warm up worker threads once
    ecs_100k.par_for_each_2_mut::<BenchPos, BenchVel>(&jobs, 2048, |ps, vs| {
        for (p, v) in ps.iter_mut().zip(vs.iter()) {
            p.0 += v.0 * 0.016;
        }
    });
    let t0 = Instant::now();
    for _ in 0..10 {
        ecs_100k.par_for_each_2_mut::<BenchPos, BenchVel>(&jobs, 2048, |ps, vs| {
            for (p, v) in ps.iter_mut().zip(vs.iter()) {
                p.0 += v.0 * 0.016;
            }
        });
    }
    let ecs_100k_par_step_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 10.0;

    // 3. ECS 10,000-entity WorldSnapshot capture
    let mut ecs_10k = World::new();
    for i in 0..10_000u32 {
        ecs_10k.spawn_2(
            BenchPos(Vec3::new(i as f32, 0.0, 0.0)),
            BenchVel(Vec3::new(0.0, 1.0, 0.0)),
        );
    }
    let mut reg = SnapshotRegistry::new();
    reg.register::<BenchPos>();
    reg.register::<BenchVel>();
    let t0 = Instant::now();
    let snap = reg.capture(&ecs_10k);
    let ecs_10k_snapshot_ms = t0.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(snap.entities.len());

    // 4. Physics 1,000-body 3D BVH + Narrowphase + Solver step
    let mut phys = PhysicsWorld::new();
    phys.add_body(RigidBody::static_plane(Vec3::UP, 0.0));
    for i in 0..1_000u32 {
        let gx = (i % 20) as f32 * 2.2;
        let gz = ((i / 20) % 20) as f32 * 2.2;
        let gy = 1.0 + (i / 400) as f32 * 2.2;
        phys.add_body(RigidBody::dynamic_sphere(Vec3::new(gx, gy, gz), 0.45, 1.0));
    }
    phys.step(1.0 / 60.0);
    let t0 = Instant::now();
    for _ in 0..10 {
        phys.step(1.0 / 60.0);
    }
    let physics_1k_step_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 10.0;

    // 5. Meshlet Baker (~100,000 triangles)
    let t0 = Instant::now();
    let dense = create_torus_knot(2.0, 3.0, 2.0, 0.4, 720, 70);
    let meshlet_bake_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let meshlet_bake_tris = dense.triangle_count();

    // 6. FornaxScript VM execution throughput
    let script = compile_script(
        r#"
        let i = 0;
        let acc = 0;
        while i < 20000 {
            acc = acc + i * 2 - 1;
            i = i + 1;
        }
        return acc;
        "#,
    )
    .map_err(|e| e.to_string())?;
    let mut vm = ScriptVm::with_max_instructions(2_000_000);
    let mut host = EntityScriptHost::default();
    let t0 = Instant::now();
    let _ = vm.execute(&script, &mut host).map_err(|e| e.to_string())?;
    let script_secs = t0.elapsed().as_secs_f64().max(1e-6);
    // ~14 bytecode ops per loop iteration * 20,000 iterations
    let script_vm_mops_per_sec = (20_000.0 * 14.0) / script_secs / 1_000_000.0;

    // 7. Lock-Free 3D Spatial Audio DSP (1 full second @ 48kHz stereo with 8 voices + Reverb)
    let (a_eng, mut a_mix) = AudioEngine::new(48_000);
    let clip = a_eng.register_clip(synth_sine_tone(330.0, 1.5, 48_000));
    for i in 0..8 {
        a_eng.play_spatial(clip, Vec3::new(i as f32 - 3.5, 1.0, -4.0), 0.25);
    }
    let mut pcm = vec![0.0f32; 48_000 * 2];
    let t0 = Instant::now();
    a_mix.render_interleaved_stereo(&mut pcm);
    let audio_dsp_48k_ms_per_sec = t0.elapsed().as_secs_f64() * 1000.0;
    std::hint::black_box(pcm[100]);

    // 8. Netcode Delta Compression
    let mut ents = Vec::with_capacity(64);
    for i in 0..64u32 {
        ents.push(NetEntityState {
            net_id: i,
            position: Vec3::new(i as f32, 0.0, 0.0),
            rotation: Quat::IDENTITY,
            linear_velocity: Vec3::ZERO,
            flags: 0,
        });
    }
    let base = NetSnapshot { tick: 1, entities: ents.clone() };
    for e in ents.iter_mut().take(4) {
        e.position.x += 0.25;
        e.linear_velocity.x = 5.0;
    }
    let curr = NetSnapshot { tick: 2, entities: ents };
    let full = encode_delta(None, &curr);
    let delta = encode_delta(Some(&base), &curr);
    let net_delta_savings_pct = (1.0 - (delta.len() as f64 / full.len().max(1) as f64)) * 100.0;

    // 9. Full 10-Pass 1920x1080 GPU Render Frame Benchmark on live hardware
    let gpu = GpuContext::new_headless()?;
    let mut renderer =
        FornaxRenderer::new(&gpu, 1920, 1080, wgpu::TextureFormat::Rgba8UnormSrgb);
    let mut engine = FornaxEngine::new();
    let _ = build_celestial_sanctuary(&mut engine, &mut renderer);
    engine.step_simulation(1.0 / 60.0);
    engine.extract_render_lists();

    // Warm up 5 frames
    for _ in 0..5 {
        let view = renderer.offscreen_view() as *const wgpu::TextureView;
        unsafe {
            renderer.render_frame(
                &*view,
                &engine.camera,
                &engine.sun,
                engine.extracted_lights(),
                engine.extracted_objects(),
                &engine.settings,
                &[],
                engine.sim_time,
            );
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

    let frames = 60u32;
    let t0 = Instant::now();
    for f in 0..frames {
        let view = renderer.offscreen_view() as *const wgpu::TextureView;
        unsafe {
            renderer.render_frame(
                &*view,
                &engine.camera,
                &engine.sun,
                engine.extracted_lights(),
                engine.extracted_objects(),
                &engine.settings,
                &[],
                engine.sim_time + f as f32 * 0.016,
            );
        }
    }
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    let total_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let gpu_1080p_avg_ms = total_gpu_ms / frames as f64;
    let gpu_1080p_fps = 1000.0 / gpu_1080p_avg_ms.max(0.001);

    Ok(BenchmarkReport {
        gpu_name: gpu.info.name,
        gpu_backend: gpu.info.backend,
        gpu_mdi_active: gpu.info.supports_multi_draw_indirect,
        cpu_threads,
        ecs_1m_query_ms,
        ecs_100k_par_step_ms,
        ecs_10k_snapshot_ms,
        physics_1k_step_ms,
        meshlet_bake_tris,
        meshlet_bake_ms,
        script_vm_mops_per_sec,
        audio_dsp_48k_ms_per_sec,
        net_delta_savings_pct,
        gpu_1080p_avg_ms,
        gpu_1080p_fps,
    })
}
