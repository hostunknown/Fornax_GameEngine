mod egui_wgpu;
mod exporter;
mod gizmo;
mod ide;

use egui_wgpu::EguiWgpuRenderer;
use fornax_assets::SceneDocument;
use fornax_engine::{
    build_celestial_sanctuary, load_scene_document, run_all_benchmarks, FornaxEngine, MeshKind,
    MeshLibrary, ShowcaseHandles,
};
use fornax_input::{KeyCode as FKey, MouseButton as FMouse};
use fornax_math::{Vec2, Vec3};
use fornax_render::{Camera, DebugViewMode, FornaxRenderer, QualityPreset};
use fornax_rhi::{wgpu, GpuContext};
use ide::StudioIde;
use std::path::PathBuf;
use std::sync::Arc;
use winit::application::ApplicationHandler;
use winit::dpi::LogicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Icon, Window, WindowId};

const FORNAX_ICON_RGBA: &[u8] = include_bytes!("../../../assets/branding/fornax_icon_128.rgba");

/// Launch mode: Full Fornax Studio IDE or Pure Standalone Playable App/Game Runtime.
enum LaunchMode {
    StudioEditor,
    StandaloneApp(PathBuf),
}

fn detect_launch_mode(args: &[String]) -> LaunchMode {
    if let Some(pos) = args.iter().position(|a| a == "--play")
        && let Some(path) = args.get(pos + 1)
    {
        return LaunchMode::StandaloneApp(PathBuf::from(path));
    }
    // Auto-detect exported standalone game package (`fornax_app.fxscene` beside executable!)
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let bundled = dir.join("fornax_app.fxscene");
        if bundled.exists() {
            return LaunchMode::StandaloneApp(bundled);
        }
    }
    LaunchMode::StudioEditor
}

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.iter().any(|a| a == "--bench") {
        println!("Running Fornax Engine v0.2.0 Quantitative Benchmark Suite...");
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

    let mode = detect_launch_mode(&args);
    let event_loop = EventLoop::new().expect("create winit event loop");
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = FornaxApp::new(mode);
    event_loop.run_app(&mut app).expect("run Fornax event loop");
}

/// Captures 1920x1080 real GPU-rendered frames: Full Fornax Studio v0.2 IDE + Clean Beauty + Debug Views.
fn run_headless_capture(out_dir: &PathBuf) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("mkdir capture dir: {e}"))?;
    let gpu = GpuContext::new_headless()?;
    println!(
        "Fornax Studio v0.2 Headless Capture on {} ({} / {}) | MDI={}",
        gpu.info.name, gpu.info.backend, gpu.info.device_type, gpu.info.supports_multi_draw_indirect
    );

    let (w, h) = (1920u32, 1080u32);
    let target_fmt = wgpu::TextureFormat::Rgba8UnormSrgb;
    let mut renderer = FornaxRenderer::new(&gpu, w, h, target_fmt);
    let mut engine = FornaxEngine::new();
    let handles = build_celestial_sanctuary(&mut engine, &mut renderer);

    // Advance simulation 90 frames so physics orbs settle, FornaxScript sentinels orbit, and IK tracks!
    engine.playing = true;
    for _ in 0..90 {
        engine.step_simulation(1.0 / 60.0);
    }
    engine.playing = false;

    let hero_cam = Camera::look_at(Vec3::new(0.0, 5.2, 15.2), Vec3::new(0.0, 2.3, 0.0), 48.0);
    let close_cam = Camera::look_at(Vec3::new(1.85, 3.0, 7.2), Vec3::new(-0.2, 2.35, -0.4), 50.0);
    engine.camera = hero_cam.clone();
    engine.sun.elevation_deg = 22.0;
    engine.sun.azimuth_deg = 36.0;
    engine.settings.apply_preset(QualityPreset::Ultra);
    engine.settings.debug_mode = DebugViewMode::LitPbr;
    engine.settings.show_editor_grid = true;

    // 1. Capture FULL Docked Fornax Studio v0.2 IDE at 1920x1080!
    {
        let egui_ctx = egui::Context::default();
        StudioIde::apply_fornax_theme(&egui_ctx);
        let logo_img = egui::ColorImage::from_rgba_unmultiplied([128, 128], FORNAX_ICON_RGBA);
        let logo_handle = egui_ctx.load_texture("fornax_logo", logo_img, egui::TextureOptions::LINEAR);

        let mut egui_renderer = EguiWgpuRenderer::new(&gpu, target_fmt);
        let vp_tex_id = egui_renderer.register_native_texture(renderer.offscreen_view());
        let mut last_vp_rev = renderer.viewport_revision();

        let mut ide = StudioIde::new();
        // Select the Hero Solar Torus Knot so Inspector + 3D Move Gizmo + Wireframe Box are showcased!
        let hero_e = engine
            .world
            .query_1::<fornax_ecs::Name>()
            .find(|(_, n)| n.0 == "Hero_Solar_TorusKnot")
            .map(|(e, _)| e);
        ide.select_entity(&engine, hero_e);

        // Run layout warmup frames so egui panels & fonts settle to exact center pane pixels!
        let mut final_output = None;
        for _ in 0..4u32 {
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::Vec2::new(w as f32, h as f32),
                )),
                ..Default::default()
            };
            let mut desired_vp = None;
            let out = egui_ctx.run_ui(raw_input, |ui| {
                let acts = ide.show(
                    ui,
                    &mut engine,
                    &mut renderer,
                    &handles.mesh_lib,
                    vp_tex_id,
                    Some(logo_handle.id()),
                    &gpu.info,
                    1.0 / 120.0,
                );
                desired_vp = acts.viewport_desired_px;
            });
            egui_renderer.apply_texture_sets(&out.textures_delta);

            if let Some((dw, dh)) = desired_vp
                && renderer.size() != (dw, dh)
            {
                renderer.resize(dw, dh);
                if renderer.viewport_revision() != last_vp_rev {
                    egui_renderer.update_native_texture(vp_tex_id, renderer.offscreen_view());
                    last_vp_rev = renderer.viewport_revision();
                }
            }
            final_output = Some(out);
        }

        // Render 3 crisp PBR/GI/Hi-Z warmup frames into the FINAL resized viewport texture!
        for _ in 0..3 {
            engine.extract_and_render_viewport(&mut renderer);
        }
        let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());

        let out = final_output.expect("egui frame");
        let clipped = egui_ctx.tessellate(out.shapes, out.pixels_per_point);

        let composite_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("capture_studio_ide_tex"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: target_fmt,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let composite_view = composite_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cap_ide") });
        egui_renderer.render(&mut encoder, &composite_view, w, h, 1.0, &clipped);
        gpu.queue.submit(Some(encoder.finish()));
        egui_renderer.free_textures(&out.textures_delta);
        save_texture_to_png(&gpu, &composite_tex, w, h, out_dir.join("01_fornax_studio_ide.png"))?;
        println!("  [1/6] 01_fornax_studio_ide.png (Full Docked Fornax Studio v0.2 IDE @ 1920x1080)");
    }

    // Restore full 1920x1080 viewport without grid for clean cinematic beauty & debug renders
    renderer.resize(w, h);
    engine.settings.show_editor_grid = false;
    engine.extract_render_lists();

    // 2. Clean Cinematic Beauty Shot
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

    // 3. Dramatic Sunset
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

    // 4. GPU Meshlet Clusters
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

    // 5. GTAO Pass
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

    // 6. Radiance Cascades GI Pass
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

fn save_texture_to_png(
    gpu: &GpuContext,
    tex: &wgpu::Texture,
    width: u32,
    height: u32,
    path: PathBuf,
) -> Result<(), String> {
    let bytes_per_row = (width * 4).div_ceil(256) * 256;
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("capture_staging"),
        size: (bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("copy_png") });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(height),
            },
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    gpu.queue.submit(Some(enc.finish()));

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    let _ = gpu.device.poll(wgpu::PollType::wait_indefinitely());
    rx.recv()
        .map_err(|e| format!("map recv error: {e}"))?
        .map_err(|e| format!("map error: {e:?}"))?;

    let mapped = slice.get_mapped_range().map_err(|e| format!("map range: {e:?}"))?;
    let mut rgba = vec![0u8; (width * height * 4) as usize];
    for y in 0..height as usize {
        let src = y * bytes_per_row as usize;
        let dst = y * (width * 4) as usize;
        rgba[dst..dst + (width * 4) as usize]
            .copy_from_slice(&mapped[src..src + (width * 4) as usize]);
    }
    drop(mapped);
    staging.unmap();

    fornax_render::save_rgba8_png(&path, width, height, &rgba)
}

// ---- Live Desktop Application (Fornax Studio IDE & Standalone App Runtime) ----

struct LiveSession {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    gpu: GpuContext,
    renderer: FornaxRenderer,
    engine: FornaxEngine,
    mesh_lib: MeshLibrary,
    standalone_mode: bool,

    // Studio IDE state (used when standalone_mode == false)
    egui_ctx: egui::Context,
    egui_winit: egui_winit::State,
    egui_renderer: EguiWgpuRenderer,
    viewport_tex_id: egui::TextureId,
    viewport_rev: u64,
    logo_handle: egui::TextureHandle,
    ide: StudioIde,
}

struct FornaxApp {
    launch_mode: LaunchMode,
    session: Option<LiveSession>,
}

impl FornaxApp {
    fn new(launch_mode: LaunchMode) -> Self {
        Self { launch_mode, session: None }
    }
}

impl ApplicationHandler for FornaxApp {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.session.is_some() {
            return;
        }
        let standalone = matches!(self.launch_mode, LaunchMode::StandaloneApp(_));
        let window_title = match &self.launch_mode {
            LaunchMode::StudioEditor => "Fornax Studio v0.2 — 3D Game & App Creation Engine".to_string(),
            LaunchMode::StandaloneApp(p) => {
                let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("Fornax App");
                format!("{stem} — Powered by Fornax Engine")
            }
        };

        let mut attrs = Window::default_attributes()
            .with_title(window_title)
            .with_inner_size(LogicalSize::new(1600.0, 920.0));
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

        // Smooth VSync by default so laptop GPUs stay cool, tear-free & butter-smooth!
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            color_space: wgpu::SurfaceColorSpace::default(),
            width: size.width.max(64),
            height: size.height.max(64),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &surface_config);

        let init_vp_w = if standalone { surface_config.width } else { (surface_config.width / 2).max(320) };
        let init_vp_h = if standalone { surface_config.height } else { (surface_config.height / 2).max(240) };
        let mut renderer = FornaxRenderer::new(&gpu, init_vp_w, init_vp_h, format);
        let mut engine = FornaxEngine::new();
        engine.settings.apply_preset(QualityPreset::High);

        let mesh_lib = match &self.launch_mode {
            LaunchMode::StudioEditor => {
                let ShowcaseHandles { mesh_lib, .. } = build_celestial_sanctuary(&mut engine, &mut renderer);
                engine.playing = false; // Open Studio cleanly in Edit Mode!
                engine.settings.show_editor_grid = true;
                mesh_lib
            }
            LaunchMode::StandaloneApp(scene_path) => {
                let lib = MeshLibrary::new(&mut renderer);
                match SceneDocument::load_file(scene_path) {
                    Ok(doc) => {
                        window.set_title(&format!("{} — Powered by Fornax Engine", doc.name));
                        load_scene_document(&mut engine, &mut renderer, &lib, &doc);
                    }
                    Err(err) => {
                        eprintln!("Failed to load '{}': {err} — falling back to showcase", scene_path.display());
                        let _ = fornax_engine::build_celestial_sanctuary_with_lib(
                            &mut engine,
                            &mut renderer,
                            &lib,
                        );
                    }
                }
                engine.playing = true;
                engine.settings.show_editor_grid = false;
                lib
            }
        };

        let egui_ctx = egui::Context::default();
        StudioIde::apply_fornax_theme(&egui_ctx);
        let egui_winit = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );

        let logo_img = egui::ColorImage::from_rgba_unmultiplied([128, 128], FORNAX_ICON_RGBA);
        let logo_handle = egui_ctx.load_texture("fornax_logo", logo_img, egui::TextureOptions::LINEAR);

        let mut egui_renderer = EguiWgpuRenderer::new(&gpu, format);
        let viewport_tex_id = egui_renderer.register_native_texture(renderer.offscreen_view());
        let viewport_rev = renderer.viewport_revision();

        let mut ide = StudioIde::new();
        if !standalone {
            let hero_e = engine
                .world
                .query_1::<fornax_ecs::Name>()
                .find(|(_, n)| n.0 == "Hero_Solar_TorusKnot")
                .map(|(e, _)| e);
            ide.select_entity(&engine, hero_e);
        }

        self.session = Some(LiveSession {
            window,
            surface,
            surface_config,
            gpu,
            renderer,
            engine,
            mesh_lib,
            standalone_mode: standalone,
            egui_ctx,
            egui_winit,
            egui_renderer,
            viewport_tex_id,
            viewport_rev,
            logo_handle,
            ide,
        });
    }

    fn device_event(
        &mut self,
        _event_loop: &ActiveEventLoop,
        _device_id: winit::event::DeviceId,
        event: DeviceEvent,
    ) {
        if let Some(s) = &mut self.session
            && s.standalone_mode
            && let DeviceEvent::MouseMotion { delta: (dx, dy) } = event
        {
            s.engine.input.on_mouse_motion(Vec2::new(dx as f32, dy as f32));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(s) = &mut self.session else { return };

        if !s.standalone_mode {
            let _ = s.egui_winit.on_window_event(&s.window, &event);
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(new_size) => {
                if new_size.width > 0 && new_size.height > 0 {
                    s.surface_config.width = new_size.width;
                    s.surface_config.height = new_size.height;
                    s.surface.configure(&s.gpu.device, &s.surface_config);
                    if s.standalone_mode {
                        s.renderer.resize(new_size.width, new_size.height);
                    }
                }
            }
            WindowEvent::MouseInput { state, button, .. } if s.standalone_mode => {
                let pressed = state == ElementState::Pressed;
                match button {
                    MouseButton::Left => s.engine.input.on_mouse_button(FMouse::Left, pressed),
                    MouseButton::Right => s.engine.input.on_mouse_button(FMouse::Right, pressed),
                    MouseButton::Middle => s.engine.input.on_mouse_button(FMouse::Middle, pressed),
                    _ => {}
                }
            }
            WindowEvent::KeyboardInput { event, .. } if s.standalone_mode => {
                if let PhysicalKey::Code(code) = event.physical_key
                    && let Some(fk) = map_key(code)
                {
                    s.engine.input.on_key(fk, event.state == ElementState::Pressed);
                }
            }
            WindowEvent::RedrawRequested => {
                let dt = s.engine.clock.tick();

                if s.standalone_mode {
                    run_standalone_frame(s, dt, event_loop);
                } else {
                    run_studio_ide_frame(s, dt, event_loop);
                }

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

fn run_studio_ide_frame(s: &mut LiveSession, dt: f32, event_loop: &ActiveEventLoop) {
    // 1. Run Studio IDE layout & input
    let raw_input = s.egui_winit.take_egui_input(&s.window);
    let mut actions = ide::IdeActions::default();
    let full_output = s.egui_ctx.run_ui(raw_input, |ui| {
        actions = s.ide.show(
            ui,
            &mut s.engine,
            &mut s.renderer,
            &s.mesh_lib,
            s.viewport_tex_id,
            Some(s.logo_handle.id()),
            &s.gpu.info,
            dt,
        );
    });
    s.egui_winit.handle_platform_output(&s.window, full_output.platform_output);
    s.egui_renderer.apply_texture_sets(&full_output.textures_delta);

    if actions.request_exit {
        event_loop.exit();
        return;
    }

    if let Some(vsync) = actions.toggle_vsync {
        s.surface_config.present_mode = if vsync {
            wgpu::PresentMode::AutoVsync
        } else {
            wgpu::PresentMode::AutoNoVsync
        };
        s.surface.configure(&s.gpu.device, &s.surface_config);
    }

    // 2. Resize 3D PBR Viewport strictly to exact center pane pixels (zero wasted pixels!)
    if let Some((dw, dh)) = actions.viewport_desired_px
        && s.renderer.size() != (dw, dh)
    {
        s.renderer.resize(dw, dh);
        if s.renderer.viewport_revision() != s.viewport_rev {
            s.egui_renderer
                .update_native_texture(s.viewport_tex_id, s.renderer.offscreen_view());
            s.viewport_rev = s.renderer.viewport_revision();
        }
    }

    // 3. Step simulation (or single-frame step if requested)
    if actions.step_one_frame {
        let was_playing = s.engine.playing;
        s.engine.playing = true;
        s.engine.step_simulation(1.0 / 60.0);
        s.engine.playing = was_playing;
    } else {
        s.engine.step_simulation(dt);
    }

    // 4. Render 3D scene directly into offscreen viewport texture
    s.engine.extract_and_render_viewport(&mut s.renderer);

    // 5. Composite Studio IDE (including live 3D Viewport texture) onto window swapchain
    let clipped = s.egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
    match s.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(frame) => {
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = s
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("studio_present") });
            s.egui_renderer.render(
                &mut encoder,
                &view,
                s.surface_config.width,
                s.surface_config.height,
                full_output.pixels_per_point,
                &clipped,
            );
            s.gpu.queue.submit(Some(encoder.finish()));
            s.gpu.queue.present(frame);
        }
        wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            let mut encoder = s
                .gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("studio_present") });
            s.egui_renderer.render(
                &mut encoder,
                &view,
                s.surface_config.width,
                s.surface_config.height,
                full_output.pixels_per_point,
                &clipped,
            );
            s.gpu.queue.submit(Some(encoder.finish()));
            s.gpu.queue.present(frame);
            s.surface.configure(&s.gpu.device, &s.surface_config);
        }
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
            s.surface.configure(&s.gpu.device, &s.surface_config);
        }
        _ => {}
    }
    s.egui_renderer.free_textures(&full_output.textures_delta);
}

fn run_standalone_frame(s: &mut LiveSession, dt: f32, event_loop: &ActiveEventLoop) {
    if s.engine.input.key_just_pressed(FKey::Escape) {
        event_loop.exit();
        return;
    }
    if s.engine.input.key_just_pressed(FKey::R) {
        s.engine.restore_edit_snapshot();
    }
    if s.engine.input.key_just_pressed(FKey::Space) {
        let mat = s.renderer.upload_material(
            &fornax_assets::PbrMaterial::metal(
                "OrbGold",
                fornax_math::Color::rgb(1.0, 0.78, 0.30),
                0.14,
            )
            .with_clearcoat(0.5),
        );
        s.engine.spawn_physics_orb(s.mesh_lib.mesh_id(MeshKind::Sphere), mat);
    }
    for (i, k) in [FKey::Key1, FKey::Key2, FKey::Key3, FKey::Key4, FKey::Key5, FKey::Key6]
        .iter()
        .enumerate()
    {
        if s.engine.input.key_just_pressed(*k) {
            s.engine.settings.debug_mode = DebugViewMode::from_u32(i as u32);
        }
    }

    if s.engine.input.mouse_pressed(FMouse::Right) {
        let md = s.engine.input.mouse_delta;
        s.engine.camera.yaw += md.x * 0.0032;
        s.engine.camera.pitch = (s.engine.camera.pitch - md.y * 0.0032).clamp(-1.48, 1.48);
    }
    let speed = if s.engine.input.key_pressed(FKey::ShiftLeft) { 22.0 } else { 9.5 };
    let fwd = s.engine.camera.forward();
    let right = s.engine.camera.right();
    let mut mv = Vec3::ZERO;
    if s.engine.input.key_pressed(FKey::W) {
        mv += fwd;
    }
    if s.engine.input.key_pressed(FKey::S) {
        mv -= fwd;
    }
    if s.engine.input.key_pressed(FKey::D) {
        mv += right;
    }
    if s.engine.input.key_pressed(FKey::A) {
        mv -= right;
    }
    if s.engine.input.key_pressed(FKey::E) {
        mv += Vec3::UP;
    }
    if s.engine.input.key_pressed(FKey::Q) {
        mv -= Vec3::UP;
    }
    if mv.length_squared() > 1e-5 {
        s.engine.camera.position += mv.normalize() * speed * dt;
    }

    s.engine.step_simulation(dt);

    match s.surface.get_current_texture() {
        wgpu::CurrentSurfaceTexture::Success(frame) => {
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            s.engine.extract_and_render(&mut s.renderer, &view, &[]);
            s.gpu.queue.present(frame);
        }
        wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
            let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
            s.engine.extract_and_render(&mut s.renderer, &view, &[]);
            s.gpu.queue.present(frame);
            s.surface.configure(&s.gpu.device, &s.surface_config);
        }
        wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
            s.surface.configure(&s.gpu.device, &s.surface_config);
        }
        _ => {}
    }

    s.engine.input.end_frame();
}

fn map_key(code: KeyCode) -> Option<FKey> {
    Some(match code {
        KeyCode::KeyW => FKey::W,
        KeyCode::KeyA => FKey::A,
        KeyCode::KeyS => FKey::S,
        KeyCode::KeyD => FKey::D,
        KeyCode::KeyQ => FKey::Q,
        KeyCode::KeyE => FKey::E,
        KeyCode::KeyR => FKey::R,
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
