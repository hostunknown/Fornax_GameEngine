mod studio_ui;

use fornax_engine::{build_celestial_sanctuary, run_all_benchmarks, FornaxEngine, ShowcaseHandles};
use fornax_input::{KeyCode as FKey, MouseButton as FMouse};
use fornax_math::{Vec2, Vec3};
use fornax_render::{Camera, DebugViewMode, FornaxRenderer};
use fornax_rhi::{wgpu, GpuContext};
use fornax_ui::{UiContext, UiInput};
use std::path::PathBuf;
use std::sync::Arc;
use studio_ui::{build_studio_ui, StudioState};
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Icon, Window, WindowId};

const FORNAX_ICON_RGBA: &[u8] = include_bytes!("../../../assets/branding/fornax_icon_128.rgba");

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--bench") {
        println!("Running Fornax Engine v0.1.0 Quantitative Benchmark Suite...");
        match run_all_benchmarks() {
            Ok(report) => {
                println!("\n{}", report.format_markdown());
                return;
            }
            Err(e) => {
                eprintln!("Benchmark failed: {e}");
                std::process::exit(1);
            }
        }
    }

    if let Some(pos) = args.iter().position(|a| a == "--capture") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("captures"));
        if let Err(e) = run_headless_capture(&out_dir) {
            eprintln!("Headless capture failed: {e}");
            std::process::exit(1);
        }
        return;
    }

    // Default: Launch interactive desktop Fornax Studio 3D Editor Window
    let event_loop = EventLoop::new().expect("create winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = StudioApp::default();
    event_loop.run_app(&mut app).expect("run Fornax Studio event loop");
}

/// Captures a comprehensive suite of 1920x1080 real GPU-rendered frames across lighting & debug modes.
fn run_headless_capture(out_dir: &PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir capture dir: {e}"))?;
    let gpu = GpuContext::new_headless()?;
    println!(
        "Fornax Studio Headless Capture on {} ({} / {}) | MDI={}",
        gpu.info.name, gpu.info.backend, gpu.info.device_type, gpu.info.supports_multi_draw_indirect
    );

    let (w, h) = (1920u32, 1080u32);
    let mut renderer = FornaxRenderer::new(&gpu, w, h, wgpu::TextureFormat::Rgba8UnormSrgb);
    let mut engine = FornaxEngine::new();
    let handles = build_celestial_sanctuary(&mut engine, &mut renderer);
    let mut ui = UiContext::new();
    let mut studio = StudioState::default();

    // Advance simulation 90 frames (1.5s) so physics orbs bounce, FornaxScript sentinels orbit, and IK tracks!
    for _ in 0..90 {
        engine.step_simulation(1.0 / 60.0);
    }
    engine.extract_render_lists();

    // Measure real GPU frame timings for accurate HUD telemetry & sparkline!
    let hero_cam = Camera::look_at(Vec3::new(0.0, 5.2, 15.2), Vec3::new(0.0, 2.3, 0.0), 48.0);
    let close_cam = Camera::look_at(Vec3::new(1.85, 3.0, 7.2), Vec3::new(-0.2, 2.35, -0.4), 50.0);
    engine.camera = hero_cam.clone();
    engine.sun.elevation_deg = 22.0;
    engine.sun.azimuth_deg = 36.0;
    engine.settings.debug_mode = DebugViewMode::LitPbr;

    for i in 0..40u64 {
        engine.profiler.begin_frame();
        let view = renderer.offscreen_view() as *const wgpu::TextureView;
        let st = unsafe {
            renderer.render_frame(
                &*view,
                &engine.camera,
                &engine.sun,
                engine.extracted_lights(),
                engine.extracted_objects(),
                &engine.settings,
                &[],
                engine.sim_time,
            )
        };
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
        engine.profiler.end_frame(fornax_core::FrameCounters {
            frame_index: i,
            draw_calls: st.draw_calls,
            triangles: st.triangles,
            meshlets_total: st.meshlets_total,
            meshlets_visible: st.meshlets_total,
            entity_count: engine.world.entity_count() as u32,
            physics_bodies: engine.physics.bodies.len() as u32,
        });
    }

    // 1. Golden Hour Hero Shot WITH Full Fornax Studio HUD Overlay
    studio.show_hud = true;
    build_studio_ui(
        &mut ui,
        UiInput { screen_size: Vec2::new(w as f32, h as f32), ..Default::default() },
        &mut engine,
        &mut studio,
        handles,
        &gpu.info,
    );
    let stats = renderer.render_to_png(
        out_dir.join("01_fornax_studio_golden_hour.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        ui.quads(),
        engine.sim_time,
    )?;
    println!(
        "  [1/6] 01_fornax_studio_golden_hour.png ({} tris, {} meshlets, {} draw calls)",
        stats.triangles, stats.meshlets_total, stats.draw_calls
    );

    // 2. Clean HUD-free Cinematic Beauty Shot (Close Architectural Angle)
    engine.camera = close_cam;
    engine.sun.elevation_deg = 26.0;
    engine.sun.azimuth_deg = 52.0;
    renderer.render_to_png(
        out_dir.join("02_fornax_cinematic_beauty.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        &[],
        engine.sim_time,
    )?;
    println!("  [2/6] 02_fornax_cinematic_beauty.png");

    // 3. Dramatic Low-Sun Sunset + Emissive Bloom + Long Soft Shadows
    engine.camera = hero_cam.clone();
    engine.sun.elevation_deg = 7.5;
    engine.sun.azimuth_deg = 205.0;
    engine.settings.exposure = 1.18;
    renderer.render_to_png(
        out_dir.join("03_fornax_sunset_dramatic.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        &[],
        engine.sim_time,
    )?;
    println!("  [3/6] 03_fornax_sunset_dramatic.png");

    // 4. GPU Meshlet Cluster Visualization (64v/124t Clusters!)
    engine.sun.elevation_deg = 28.0;
    engine.sun.azimuth_deg = 36.0;
    engine.settings.exposure = 1.05;
    engine.settings.debug_mode = DebugViewMode::MeshletClusters;
    renderer.render_to_png(
        out_dir.join("04_fornax_meshlet_clusters.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        &[],
        engine.sim_time,
    )?;
    println!("  [4/6] 04_fornax_meshlet_clusters.png");

    // 5. Ground-Truth Ambient Occlusion (GTAO) Debug Pass
    engine.settings.debug_mode = DebugViewMode::GtaoOcclusion;
    renderer.render_to_png(
        out_dir.join("05_fornax_gtao_occlusion.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        &[],
        engine.sim_time,
    )?;
    println!("  [5/6] 05_fornax_gtao_occlusion.png");

    // 6. Real-Time Screen-Space Radiance Cascades GI Pass
    engine.settings.debug_mode = DebugViewMode::RadianceGi;
    renderer.render_to_png(
        out_dir.join("06_fornax_radiance_gi.png"),
        &engine.camera,
        &engine.sun,
        engine.extracted_lights(),
        engine.extracted_objects(),
        &engine.settings,
        &[],
        engine.sim_time,
    )?;
    println!("  [6/6] 06_fornax_radiance_gi.png");

    Ok(())
}

// ---- Interactive Desktop Window App (winit 0.30) ----

struct LiveSession {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    gpu: GpuContext,
    renderer: FornaxRenderer,
    engine: FornaxEngine,
    handles: ShowcaseHandles,
    ui: UiContext,
    studio: StudioState,
}

#[derive(Default)]
struct StudioApp {
    session: Option<LiveSession>,
}

impl ApplicationHandler for StudioApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_some() {
            return;
        }
        let mut attrs = Window::default_attributes()
            .with_title("Fornax Studio v0.1 — Next-Gen Rust Game Engine")
            .with_inner_size(LogicalSize::new(1600.0, 900.0));
        if let Ok(icon) = Icon::from_rgba(FORNAX_ICON_RGBA.to_vec(), 128, 128) {
            attrs = attrs.with_window_icon(Some(icon));
        }
        let window = Arc::new(event_loop.create_window(attrs).expect("create window"));
        let size = window.inner_size();

        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::DX12 | wgpu::Backends::METAL,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let surface = instance.create_surface(Arc::clone(&window)).expect("create surface");
        let gpu = GpuContext::new_for_surface(instance, &surface).expect("init GPU");
        let caps = surface.get_capabilities(&gpu.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| {
                matches!(
                    f,
                    wgpu::TextureFormat::Bgra8UnormSrgb | wgpu::TextureFormat::Rgba8UnormSrgb
                )
            })
            .unwrap_or(caps.formats[0]);
        let present_mode = if caps.present_modes.contains(&wgpu::PresentMode::Mailbox) {
            wgpu::PresentMode::Mailbox
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: size.width.max(64),
            height: size.height.max(64),
            present_mode,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &surface_config);

        let mut renderer = FornaxRenderer::new(&gpu, surface_config.width, surface_config.height, format);
        let mut engine = FornaxEngine::new();
        let handles = build_celestial_sanctuary(&mut engine, &mut renderer);

        self.session = Some(LiveSession {
            window,
            surface,
            surface_config,
            gpu,
            renderer,
            engine,
            handles,
            ui: UiContext::new(),
            studio: StudioState::default(),
        });
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if let Some(s) = &mut self.session
            && let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
        {
            s.engine.input.on_mouse_motion(Vec2::new(dx as f32, dy as f32));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.session else { return };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    s.surface_config.width = new_size.width;
                    s.surface_config.height = new_size.height;
                    s.surface.configure(&s.gpu.device, &s.surface_config);
                    s.renderer.resize(new_size.width, new_size.height);
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                s.engine.input.on_mouse_move(Vec2::new(position.x as f32, position.y as f32));
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => s.engine.input.on_mouse_button(FMouse::Left, pressed),
                    MouseButton::Right => s.engine.input.on_mouse_button(FMouse::Right, pressed),
                    MouseButton::Middle => s.engine.input.on_mouse_button(FMouse::Middle, pressed),
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(fk) = map_key(code)
                {
                    s.engine.input.on_key(fk, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = s.engine.clock.tick();

                // Keyboard shortcuts
                if s.engine.input.key_just_pressed(FKey::Escape) {
                    event_loop.exit();
                    return;
                }
                if s.engine.input.key_just_pressed(FKey::P) {
                    s.engine.playing = !s.engine.playing;
                }
                if s.engine.input.key_just_pressed(FKey::R) {
                    s.engine.restore_edit_snapshot();
                }
                if s.engine.input.key_just_pressed(FKey::H) {
                    s.studio.show_hud = !s.studio.show_hud;
                }
                if s.engine.input.key_just_pressed(FKey::Space) {
                    s.engine.spawn_physics_orb(s.handles.sphere_mesh, s.handles.gold_mat);
                }
                for (i, k) in [
                    FKey::Key1,
                    FKey::Key2,
                    FKey::Key3,
                    FKey::Key4,
                    FKey::Key5,
                    FKey::Key6,
                ]
                .iter()
                .enumerate()
                {
                    if s.engine.input.key_just_pressed(*k) {
                        s.engine.settings.debug_mode = DebugViewMode::from_u32(i as u32);
                    }
                }

                // Build Studio UI first so we know if pointer is hovering HUD widgets
                let ui_in = UiInput {
                    screen_size: Vec2::new(
                        s.surface_config.width as f32,
                        s.surface_config.height as f32,
                    ),
                    mouse_pos: s.engine.input.mouse_position,
                    mouse_down: s.engine.input.mouse_pressed(FMouse::Left),
                    mouse_just_pressed: s.engine.input.mouse_just_pressed(FMouse::Left),
                };
                build_studio_ui(
                    &mut s.ui,
                    ui_in,
                    &mut s.engine,
                    &mut s.studio,
                    s.handles,
                    &s.gpu.info,
                );

                // Smooth 3D Fly Camera (WASD + QE + Right-Click Look)
                if s.engine.input.mouse_pressed(FMouse::Right) {
                    let md = s.engine.input.mouse_delta;
                    s.engine.camera.yaw += md.x * 0.0032;
                    s.engine.camera.pitch = (s.engine.camera.pitch - md.y * 0.0032).clamp(-1.48, 1.48);
                }
                let speed = if s.engine.input.key_pressed(FKey::ShiftLeft) { 22.0 } else { 9.5 };
                let fwd = s.engine.camera.forward();
                let right = s.engine.camera.right();
                let mut move_dir = Vec3::ZERO;
                if s.engine.input.key_pressed(FKey::W) {
                    move_dir += fwd;
                }
                if s.engine.input.key_pressed(FKey::S) {
                    move_dir -= fwd;
                }
                if s.engine.input.key_pressed(FKey::D) {
                    move_dir += right;
                }
                if s.engine.input.key_pressed(FKey::A) {
                    move_dir -= right;
                }
                if s.engine.input.key_pressed(FKey::E) {
                    move_dir += Vec3::UP;
                }
                if s.engine.input.key_pressed(FKey::Q) {
                    move_dir -= Vec3::UP;
                }
                if move_dir.length_squared() > 1e-5 {
                    s.engine.camera.position += move_dir.normalize() * speed * dt;
                }

                s.engine.step_simulation(dt);

                match s.surface.get_current_texture() {
                    wgpu::CurrentSurfaceTexture::Success(frame) => {
                        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                        s.engine.extract_and_render(&mut s.renderer, &view, s.ui.quads());
                        s.gpu.queue.present(frame);
                    }
                    wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                        s.engine.extract_and_render(&mut s.renderer, &view, s.ui.quads());
                        s.gpu.queue.present(frame);
                        s.surface.configure(&s.gpu.device, &s.surface_config);
                    }
                    wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                        s.surface.configure(&s.gpu.device, &s.surface_config);
                    }
                    _ => {}
                }

                s.engine.input.end_frame();
                s.window.request_redraw();
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(s) = &self.session {
            s.window.request_redraw();
        }
    }
}

fn map_key(code: KeyCode) -> Option<FKey> {
    Some(match code {
        KeyCode::KeyW => FKey::W,
        KeyCode::KeyA => FKey::A,
        KeyCode::KeyS => FKey::S,
        KeyCode::KeyD => FKey::D,
        KeyCode::KeyQ => FKey::Q,
        KeyCode::KeyE => FKey::E,
        KeyCode::KeyP => FKey::P,
        KeyCode::KeyR => FKey::R,
        KeyCode::KeyH => FKey::H,
        KeyCode::Space => FKey::Space,
        KeyCode::ShiftLeft => FKey::ShiftLeft,
        KeyCode::Escape => FKey::Escape,
        KeyCode::Digit1 => FKey::Key1,
        KeyCode::Digit2 => FKey::Key2,
        KeyCode::Digit3 => FKey::Key3,
        KeyCode::Digit4 => FKey::Key4,
        KeyCode::Digit5 => FKey::Key5,
        KeyCode::Digit6 => FKey::Key6,
        _ => return None,
    })
}
