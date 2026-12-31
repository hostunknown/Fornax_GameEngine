use fornax_ecs::{Entity, GlobalTransform, Name};
use fornax_engine::{FornaxEngine, PointLightComponent, ShowcaseHandles};
use fornax_math::Color;
use fornax_render::{DebugViewMode, TonemapMode};
use fornax_rhi::GpuInfo;
use fornax_ui::{UiContext, UiInput, UiRect};

pub struct StudioState {
    pub show_hud: bool,
    pub selected_entity: Option<Entity>,
    pub frame_history: Vec<f32>,
}

impl Default for StudioState {
    fn default() -> Self {
        Self {
            show_hud: true,
            selected_entity: None,
            frame_history: Vec::with_capacity(256),
        }
    }
}

/// Emits the full Fornax Studio GPU-batched SDF HUD for the current frame.
pub fn build_studio_ui(
    ui: &mut UiContext,
    input: UiInput,
    engine: &mut FornaxEngine,
    state: &mut StudioState,
    handles: ShowcaseHandles,
    gpu_info: &GpuInfo,
) {
    ui.begin_frame(input);
    if !state.show_hud {
        return;
    }

    let w = input.screen_size.x;
    let h = input.screen_size.y;
    let theme = ui.theme;

    // ---- 1. Top Studio Toolbar ----
    let bar = UiRect::new(12.0, 10.0, w - 24.0, 42.0);
    ui.draw_rect(bar, theme.panel_header, theme.panel_border, 8.0, 1.2);
    ui.draw_rect(UiRect::new(22.0, 18.0, 6.0, 26.0), theme.accent, Color::TRANSPARENT, 3.0, 0.0);
    ui.draw_text(36.0, 24.0, "FORNAX STUDIO v0.1", 1.5, theme.text_primary);

    // Simulation Playback Controls (Zero-Reload Instant ECS Snapshot!)
    let mut cx = 278.0;
    let play_lbl = if engine.playing { "PAUSE" } else { "PLAY" };
    if ui.button(UiRect::new(cx, 17.0, 74.0, 28.0), play_lbl, engine.playing) {
        engine.playing = !engine.playing;
    }
    cx += 82.0;
    if ui.button(UiRect::new(cx, 17.0, 96.0, 28.0), "SNAPSHOT", false) {
        engine.restore_edit_snapshot();
    }
    cx += 104.0;
    if ui.button(UiRect::new(cx, 17.0, 88.0, 28.0), "+ORB", false) {
        let mat = if engine.clock.frame.is_multiple_of(2) {
            handles.gold_mat
        } else {
            handles.chrome_mat
        };
        engine.spawn_physics_orb(handles.sphere_mesh, mat);
    }

    // Debug View Modes
    cx += 104.0;
    let modes = [
        (DebugViewMode::LitPbr, "LIT"),
        (DebugViewMode::WorldNormals, "NORM"),
        (DebugViewMode::GtaoOcclusion, "GTAO"),
        (DebugViewMode::RadianceGi, "GI"),
        (DebugViewMode::MeshletClusters, "MESH"),
        (DebugViewMode::ShadowCascades, "CSM"),
    ];
    for (mode, lbl) in modes {
        if ui.button(UiRect::new(cx, 17.0, 62.0, 28.0), lbl, engine.settings.debug_mode == mode) {
            engine.settings.debug_mode = mode;
        }
        cx += 68.0;
    }

    // Tone Mapper Toggle
    cx += 14.0;
    let tms = [
        (TonemapMode::AgX, "AgX"),
        (TonemapMode::Aces, "ACES"),
        (TonemapMode::Neutral, "NEUT"),
    ];
    for (tm, lbl) in tms {
        if ui.button(UiRect::new(cx, 17.0, 58.0, 28.0), lbl, engine.settings.tonemap_mode == tm) {
            engine.settings.tonemap_mode = tm;
        }
        cx += 64.0;
    }

    // Right-side Hardware Pill
    let gpu_short = gpu_info
        .name
        .replace("NVIDIA GeForce ", "")
        .replace(" Laptop GPU", "");
    let hw_text = format!(
        "{} | {} | MDI:{}",
        gpu_short,
        gpu_info.backend,
        if gpu_info.supports_multi_draw_indirect { "ON" } else { "OFF" }
    );
    let hw_w = hw_text.len() as f32 * 8.0 * 1.15 + 22.0;
    if w - hw_w - 20.0 > cx {
        let pill = UiRect::new(w - hw_w - 20.0, 17.0, hw_w, 28.0);
        ui.draw_rect(pill, Color::rgba(0.08, 0.12, 0.16, 0.95), theme.accent_alt, 6.0, 1.0);
        ui.draw_text(pill.x + 11.0, pill.y + 9.0, &hw_text, 1.15, theme.accent_alt);
    }

    // ---- 2. Left Panel: Scene Hierarchy ----
    let left_h = (h - 118.0).clamp(200.0, 520.0);
    let hier = ui.panel(UiRect::new(12.0, 62.0, 248.0, left_h), "SCENE HIERARCHY");
    let mut named: Vec<(Entity, String, bool)> = engine
        .world
        .query_1::<Name>()
        .map(|(e, n)| (e, n.0.clone(), engine.world.has::<PointLightComponent>(e)))
        .collect();
    named.sort_by_key(|(e, _, _)| e.index);

    if state.selected_entity.is_none()
        && let Some((e, _, _)) = named.iter().find(|(_, n, _)| n.contains("Hero"))
    {
        state.selected_entity = Some(*e);
    }

    let max_rows = ((hier.h - 10.0) / 23.0).floor().max(1.0) as usize;
    for (row_idx, (entity, name, is_light)) in named.iter().take(max_rows).enumerate() {
        let y = hier.y + row_idx as f32 * 23.0;
        let selected = state.selected_entity == Some(*entity);
        let row_rect = UiRect::new(hier.x, y, hier.w, 20.0);
        let prefix = if *is_light { "* " } else { "> " };
        let short_name: String = name.chars().take(21).collect();
        if ui.button(row_rect, &format!("{prefix}{short_name}"), selected) {
            state.selected_entity = Some(*entity);
        }
    }

    // ---- 3. Right Top Panel: Inspector & Physical Atmosphere ----
    let right_x = w - 284.0;
    let insp = ui.panel(UiRect::new(right_x, 62.0, 272.0, 320.0), "INSPECTOR & SKY");
    let mut iy = insp.y;
    if let Some(sel) = state.selected_entity {
        let sel_name = engine
            .world
            .get::<Name>(sel)
            .map(|n| n.0.as_str())
            .unwrap_or("Entity");
        ui.draw_text(insp.x, iy, &format!("SEL: {sel_name}"), 1.25, theme.accent);
        iy += 18.0;
        if let Some(gt) = engine.world.get::<GlobalTransform>(sel) {
            let p = gt.transform.translation;
            let s = gt.transform.scale;
            ui.draw_text(
                insp.x,
                iy,
                &format!("POS: {:6.2} {:6.2} {:6.2}", p.x, p.y, p.z),
                1.15,
                theme.text_primary,
            );
            iy += 16.0;
            ui.draw_text(
                insp.x,
                iy,
                &format!("SCL: {:6.2} {:6.2} {:6.2}", s.x, s.y, s.z),
                1.15,
                theme.text_muted,
            );
            iy += 22.0;
        }
    }

    ui.draw_rect(UiRect::new(insp.x, iy, insp.w, 1.0), theme.panel_border, Color::TRANSPARENT, 0.0, 0.0);
    iy += 10.0;
    ui.slider(
        UiRect::new(insp.x, iy, insp.w, 30.0),
        "SUN ELEVATION",
        &mut engine.sun.elevation_deg,
        3.0,
        78.0,
    );
    iy += 36.0;
    ui.slider(
        UiRect::new(insp.x, iy, insp.w, 30.0),
        "SUN AZIMUTH",
        &mut engine.sun.azimuth_deg,
        0.0,
        360.0,
    );
    iy += 36.0;
    ui.slider(
        UiRect::new(insp.x, iy, insp.w, 30.0),
        "EXPOSURE",
        &mut engine.settings.exposure,
        0.4,
        2.2,
    );
    iy += 36.0;
    ui.slider(
        UiRect::new(insp.x, iy, insp.w, 30.0),
        "RADIANCE GI",
        &mut engine.settings.gi_strength,
        0.0,
        2.5,
    );
    iy += 36.0;
    ui.slider(
        UiRect::new(insp.x, iy, insp.w, 30.0),
        "HEIGHT FOG",
        &mut engine.settings.fog_density,
        0.0,
        0.02,
    );

    // ---- 4. Right Bottom Panel: Real-Time Telemetry & Frame-Time Sparkline ----
    let prof = ui.panel(UiRect::new(right_x, 394.0, 272.0, 242.0), "TELEMETRY & PROFILER");
    let m = &engine.profiler.latest;
    let fps_col = if m.fps >= 90.0 {
        theme.good
    } else if m.fps >= 55.0 {
        theme.accent
    } else {
        theme.warn
    };
    ui.draw_text(
        prof.x,
        prof.y,
        &format!("{:5.1} FPS | {:.2}ms", m.fps.min(999.9), m.frame_ms),
        1.35,
        fps_col,
    );
    ui.draw_text(
        prof.x,
        prof.y + 22.0,
        &format!("AVG {:5.1} | 1% {:5.1}", m.avg_fps.min(999.9), m.low_1pct_fps.min(999.9)),
        1.15,
        theme.text_muted,
    );
    ui.draw_text(
        prof.x,
        prof.y + 42.0,
        &format!("DRAW CALLS : {}  (GPU MDI)", m.draw_calls),
        1.15,
        theme.accent_alt,
    );
    ui.draw_text(
        prof.x,
        prof.y + 58.0,
        &format!("TRIANGLES  : {}", m.triangles),
        1.15,
        theme.text_primary,
    );
    ui.draw_text(
        prof.x,
        prof.y + 74.0,
        &format!("MESHLETS   : {} (64v/124t)", m.meshlets_total),
        1.15,
        theme.text_primary,
    );
    ui.draw_text(
        prof.x,
        prof.y + 90.0,
        &format!("ECS / PHYS : {} / {}", m.entity_count, m.physics_bodies),
        1.15,
        theme.text_primary,
    );
    ui.draw_text(
        prof.x,
        prof.y + 106.0,
        &format!(
            "MODE: {} | TM: {}",
            engine.settings.debug_mode.label(),
            engine.settings.tonemap_mode.label()
        ),
        1.15,
        theme.accent,
    );

    engine.profiler.frame_history_ordered(&mut state.frame_history);
    ui.sparkline(UiRect::new(prof.x, prof.y + 128.0, prof.w, 64.0), &state.frame_history, 20.0);

    // ---- 5. Bottom Status & Live Console Bar ----
    let status = UiRect::new(12.0, h - 36.0, w - 24.0, 26.0);
    ui.draw_rect(status, theme.panel_bg, theme.panel_border, 6.0, 1.0);
    ui.draw_text(
        status.x + 12.0,
        status.y + 8.0,
        "WASD/QE: FLY  |  RMB: LOOK  |  SPACE: SPAWN ORB  |  1-6: DEBUG  |  P: PLAY  |  R: SNAPSHOT  |  H: HUD",
        1.1,
        theme.text_muted,
    );
    let logs = engine.logs.snapshot(1);
    if let Some(last) = logs.last() {
        let msg: String = format!("[{}] {}", last.subsystem, last.message)
            .chars()
            .take(44)
            .collect();
        let msg_w = msg.len() as f32 * 8.0 * 1.1;
        if w - msg_w - 28.0 > 790.0 {
            ui.draw_text(w - msg_w - 24.0, status.y + 8.0, &msg, 1.1, theme.accent);
        }
    }
}
