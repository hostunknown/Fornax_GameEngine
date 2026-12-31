use crate::exporter::{export_standalone_app, sanitize_app_name};
use crate::gizmo::{draw_and_interact_gizmo, GizmoMode, GizmoState};
use egui::{
    Align, Color32, CornerRadius, FontId, Frame, Layout, Margin, Pos2, Rect, RichText, ScrollArea,
    Sense, Stroke, TextureId, Ui, Vec2 as EguiVec2,
};
use fornax_assets::{PbrMaterial, SceneDocument};
use fornax_core::LogLevel;
use fornax_ecs::{propagate_transforms, Entity, GlobalTransform, LocalTransform, Name};
use fornax_engine::{
    export_scene_document, load_scene_document, load_scene_template, ColliderKind, FornaxEngine,
    MaterialComponent, MeshKind, MeshKindComponent, MeshLibrary, MeshRenderer,
    PhysicsBodyComponent, PointLightComponent, SceneTemplate, SpinComponent,
};
use fornax_math::{Color, Quat, Transform, Vec2, Vec3};
use fornax_physics::BodyType;
use fornax_render::{DebugViewMode, FornaxRenderer, QualityPreset, TonemapMode};
use fornax_rhi::GpuInfo;
use fornax_script::ScriptComponent;
use std::path::PathBuf;

// ---- Fornax Obsidian / Solar Amber / Stellar Cyan Palette ----
const BG_DEEP: Color32 = Color32::from_rgb(13, 16, 23);
const BG_PANEL: Color32 = Color32::from_rgb(18, 22, 31);
const BG_CARD: Color32 = Color32::from_rgb(24, 29, 41);
const BG_INPUT: Color32 = Color32::from_rgb(28, 34, 48);
const BORDER_SUBTLE: Color32 = Color32::from_rgb(40, 48, 66);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(234, 239, 248);
const TEXT_MUTED: Color32 = Color32::from_rgb(142, 154, 178);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 166, 35);
const ACCENT_CYAN: Color32 = Color32::from_rgb(34, 211, 238);
const ACCENT_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
const ACCENT_RED: Color32 = Color32::from_rgb(239, 68, 68);

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RightTab {
    Inspector,
    World,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BottomTab {
    Content,
    Script,
    Console,
    Profiler,
}

/// Output actions requested by the IDE UI to be applied by the window host.
#[derive(Default)]
pub struct IdeActions {
    pub viewport_desired_px: Option<(u32, u32)>,
    pub request_exit: bool,
    pub toggle_vsync: Option<bool>,
    pub step_one_frame: bool,
}

/// Persistent state of the Fornax Studio IDE.
pub struct StudioIde {
    pub selected: Option<Entity>,
    pub gizmo_mode: GizmoMode,
    pub gizmo: GizmoState,
    pub right_tab: RightTab,
    pub bottom_tab: BottomTab,
    pub show_outliner: bool,
    pub show_inspector: bool,
    pub show_bottom: bool,
    pub outliner_filter: String,
    pub fly_speed: f32,
    pub vsync_enabled: bool,
    pub orbit_target: Vec3,

    // Viewport interaction tracking
    pub viewport_rect: Rect,
    pub viewport_hovered: bool,
    pub fly_look_active: bool,
    pub orbit_active: bool,
    lmb_press_pos: Option<Pos2>,

    // Script editor state
    script_entity: Option<Entity>,
    script_buffer: String,
    script_status: Option<(bool, String)>,

    // Save / Load / Export modals
    pub show_save_modal: bool,
    pub save_path_input: String,
    pub show_export_modal: bool,
    pub export_app_name: String,
    pub export_dir_input: String,
    pub export_result: Option<Result<String, String>>,
    pub saved_scenes_cache: Vec<PathBuf>,

    // Status toast message & timer
    pub toast_msg: Option<(String, f32)>,
    pub fps_smooth: f32,
    pub frame_ms_smooth: f32,
}

impl StudioIde {
    pub fn new() -> Self {
        let mut s = Self {
            selected: None,
            gizmo_mode: GizmoMode::Move,
            gizmo: GizmoState::new(),
            right_tab: RightTab::Inspector,
            bottom_tab: BottomTab::Content,
            show_outliner: true,
            show_inspector: true,
            show_bottom: true,
            outliner_filter: String::new(),
            fly_speed: 10.0,
            vsync_enabled: true,
            orbit_target: Vec3::new(0.0, 2.0, 0.0),
            viewport_rect: Rect::from_min_size(Pos2::ZERO, EguiVec2::new(1024.0, 600.0)),
            viewport_hovered: false,
            fly_look_active: false,
            orbit_active: false,
            lmb_press_pos: None,
            script_entity: None,
            script_buffer: String::new(),
            script_status: None,
            show_save_modal: false,
            save_path_input: "scenes/my_scene.fxscene".into(),
            show_export_modal: false,
            export_app_name: "MyFornaxGame".into(),
            export_dir_input: "exports/MyFornaxGame".into(),
            export_result: None,
            saved_scenes_cache: Vec::new(),
            toast_msg: None,
            fps_smooth: 60.0,
            frame_ms_smooth: 16.6,
        };
        s.refresh_saved_scenes();
        s
    }

    pub fn toast(&mut self, msg: impl Into<String>) {
        self.toast_msg = Some((msg.into(), 4.0));
    }

    pub fn refresh_saved_scenes(&mut self) {
        self.saved_scenes_cache.clear();
        if let Ok(entries) = std::fs::read_dir("scenes") {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("fxscene") {
                    self.saved_scenes_cache.push(p);
                }
            }
        }
        self.saved_scenes_cache.sort();
    }

    /// Selects an entity and synchronizes the Script Editor buffer if it holds a script.
    pub fn select_entity(&mut self, engine: &FornaxEngine, entity: Option<Entity>) {
        self.selected = entity;
        if let Some(e) = entity {
            if let Some(sc) = engine.world.get::<ScriptComponent>(e) {
                self.script_entity = Some(e);
                self.script_buffer = sc.source.clone();
                self.script_status = None;
            } else {
                self.script_entity = None;
            }
        } else {
            self.script_entity = None;
        }
    }

    /// Smoothly frames the viewport camera on the currently selected entity.
    pub fn focus_selected(&mut self, engine: &mut FornaxEngine, mesh_lib: &MeshLibrary) {
        let Some(e) = self.selected else { return };
        let Some(tf) = engine.world.get::<GlobalTransform>(e).map(|g| g.transform) else {
            return;
        };
        let radius = engine
            .world
            .get::<MeshRenderer>(e)
            .map(|mr| {
                let ext = mesh_lib.local_aabb_by_id(mr.mesh).half_extents() * tf.scale.abs();
                ext.length().clamp(1.2, 22.0)
            })
            .unwrap_or(2.2);
        let center = tf.translation;
        let dir = engine.camera.forward();
        engine.camera.position = center - dir * (radius * 2.8);
        self.orbit_target = center;
    }

    /// Configures crisp obsidian/amber/cyan visuals on the `egui::Context`.
    pub fn apply_fornax_theme(ctx: &egui::Context) {
        let mut visuals = egui::Visuals::dark();
        visuals.dark_mode = true;
        visuals.override_text_color = Some(TEXT_PRIMARY);
        visuals.panel_fill = BG_PANEL;
        visuals.window_fill = BG_PANEL;
        visuals.extreme_bg_color = BG_DEEP;
        visuals.faint_bg_color = BG_CARD;

        visuals.window_corner_radius = CornerRadius::same(6);
        visuals.menu_corner_radius = CornerRadius::same(5);
        visuals.window_stroke = Stroke::new(1.0, BORDER_SUBTLE);

        visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(245, 166, 35, 58);
        visuals.selection.stroke = Stroke::new(1.0, ACCENT_AMBER);

        visuals.widgets.noninteractive.bg_fill = BG_PANEL;
        visuals.widgets.noninteractive.weak_bg_fill = BG_CARD;
        visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.noninteractive.corner_radius = CornerRadius::same(4);

        visuals.widgets.inactive.bg_fill = BG_INPUT;
        visuals.widgets.inactive.weak_bg_fill = BG_CARD;
        visuals.widgets.inactive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
        visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
        visuals.widgets.inactive.corner_radius = CornerRadius::same(4);

        visuals.widgets.hovered.bg_fill = Color32::from_rgb(38, 46, 66);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(34, 42, 60);
        visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_AMBER);
        visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, Color32::WHITE);
        visuals.widgets.hovered.corner_radius = CornerRadius::same(4);

        visuals.widgets.active.bg_fill = Color32::from_rgb(56, 44, 24);
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(48, 38, 22);
        visuals.widgets.active.bg_stroke = Stroke::new(1.2, ACCENT_AMBER);
        visuals.widgets.active.fg_stroke = Stroke::new(1.0, Color32::WHITE);
        visuals.widgets.active.corner_radius = CornerRadius::same(4);

        ctx.set_visuals(visuals);

        ctx.global_style_mut(|style| {
            style.spacing.item_spacing = EguiVec2::new(7.0, 5.0);
            style.spacing.button_padding = EguiVec2::new(8.0, 4.0);
            style.spacing.window_margin = Margin::same(10);
            style.spacing.indent = 14.0;
        });
    }

    /// Runs one complete frame of the docked Fornax Studio IDE.
    #[allow(clippy::too_many_arguments)]
    pub fn show(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
        viewport_tex_id: TextureId,
        logo_tex_id: Option<TextureId>,
        gpu_info: &GpuInfo,
        dt: f32,
    ) -> IdeActions {
        let mut actions = IdeActions::default();

        // Update smoothed FPS & toast decay
        let inst_ms = (dt * 1000.0).clamp(0.1, 250.0);
        self.frame_ms_smooth = self.frame_ms_smooth * 0.9 + inst_ms * 0.1;
        self.fps_smooth = 1000.0 / self.frame_ms_smooth.max(0.1);
        if let Some((_, ttl)) = &mut self.toast_msg {
            *ttl -= dt;
            if *ttl <= 0.0 {
                self.toast_msg = None;
            }
        }

        // Keep selection valid
        if let Some(sel) = self.selected
            && !engine.world.is_alive(sel)
        {
            self.selected = None;
        }

        // Handle global editor keyboard shortcuts (only when not typing in a TextEdit!)
        let wants_kb = ui.ctx().egui_wants_keyboard_input();
        if !wants_kb {
            let (ctrl, key_q, key_w, key_e, key_r, key_f, key_g, key_del, key_d, key_s, key_space) =
                ui.input(|i| {
                    (
                        i.modifiers.command || i.modifiers.ctrl,
                        i.key_pressed(egui::Key::Q),
                        i.key_pressed(egui::Key::W),
                        i.key_pressed(egui::Key::E),
                        i.key_pressed(egui::Key::R),
                        i.key_pressed(egui::Key::F),
                        i.key_pressed(egui::Key::G),
                        i.key_pressed(egui::Key::Delete),
                        i.key_pressed(egui::Key::D),
                        i.key_pressed(egui::Key::S),
                        i.key_pressed(egui::Key::Space),
                    )
                });
            if ctrl && key_s {
                self.quick_save_scene(engine);
            } else if ctrl && key_d {
                if let Some(sel) = self.selected
                    && let Some(dup) = engine.duplicate_entity(renderer, mesh_lib, sel)
                {
                    self.select_entity(engine, Some(dup));
                    self.toast("Duplicated entity");
                }
            } else if !self.fly_look_active {
                if key_q {
                    self.gizmo_mode = GizmoMode::Select;
                }
                if key_w {
                    self.gizmo_mode = GizmoMode::Move;
                }
                if key_e {
                    self.gizmo_mode = GizmoMode::Rotate;
                }
                if key_r {
                    self.gizmo_mode = GizmoMode::Scale;
                }
                if key_f {
                    self.focus_selected(engine, mesh_lib);
                }
                if key_g {
                    engine.settings.show_editor_grid = !engine.settings.show_editor_grid;
                }
                if key_del && let Some(sel) = self.selected {
                    engine.delete_entity(sel);
                    self.selected = None;
                    self.toast("Deleted entity");
                }
                if key_space && engine.playing {
                    let mat = renderer.upload_material(
                        &PbrMaterial::metal("OrbGold", Color::rgb(1.0, 0.78, 0.30), 0.14)
                            .with_clearcoat(0.5),
                    );
                    engine.spawn_physics_orb(mesh_lib.mesh_id(MeshKind::Sphere), mat);
                }
            }
        }

        // ---- 1. TOP MENU BAR + PRIMARY TOOLBAR ----
        egui::Panel::top("fornax_top_bar")
            .frame(
                Frame::NONE
                    .fill(BG_DEEP)
                    .inner_margin(Margin::symmetric(10, 5))
                    .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
            )
            .show(ui, |ui| {
                self.draw_menu_and_toolbar(
                    ui,
                    engine,
                    renderer,
                    mesh_lib,
                    logo_tex_id,
                    gpu_info,
                    &mut actions,
                );
            });

        // ---- 2. LEFT RESIZABLE PANEL — SCENE OUTLINER ----
        if self.show_outliner {
            egui::Panel::left("fornax_outliner")
                .resizable(true)
                .default_size(245.0)
                .min_size(180.0)
                .max_size(420.0)
                .frame(
                    Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(Margin::same(8))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| {
                    self.draw_outliner(ui, engine, renderer, mesh_lib);
                });
        }

        // ---- 3. RIGHT RESIZABLE PANEL — INSPECTOR & WORLD SETTINGS ----
        if self.show_inspector {
            egui::Panel::right("fornax_inspector")
                .resizable(true)
                .default_size(348.0)
                .min_size(285.0)
                .max_size(500.0)
                .frame(
                    Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(Margin::same(10))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| {
                    self.draw_right_panel(ui, engine, renderer, mesh_lib, &mut actions);
                });
        }

        // ---- 4. BOTTOM RESIZABLE DRAWER — CONTENT / SCRIPT / CONSOLE / PROFILER ----
        if self.show_bottom {
            egui::Panel::bottom("fornax_bottom_drawer")
                .resizable(true)
                .default_size(226.0)
                .min_size(145.0)
                .max_size(420.0)
                .frame(
                    Frame::NONE
                        .fill(BG_PANEL)
                        .inner_margin(Margin::same(8))
                        .stroke(Stroke::new(1.0, BORDER_SUBTLE)),
                )
                .show(ui, |ui| {
                    self.draw_bottom_drawer(ui, engine, renderer, mesh_lib, gpu_info);
                });
        }

        // ---- 5. CENTER PANEL — LIVE 3D PBR/GI VIEWPORT + 3D GIZMOS ----
        egui::CentralPanel::default().frame(Frame::NONE.fill(BG_DEEP)).show(ui, |ui| {
            self.draw_center_viewport(
                ui,
                engine,
                mesh_lib,
                viewport_tex_id,
                dt,
                &mut actions,
            );
        });

        // ---- 6. MODALS & TOAST ----
        self.draw_modals(ui.ctx(), engine);
        self.draw_toast(ui.ctx());

        actions
    }

    #[allow(clippy::too_many_arguments)]
    fn draw_menu_and_toolbar(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
        logo_tex_id: Option<TextureId>,
        gpu_info: &GpuInfo,
        actions: &mut IdeActions,
    ) {
        // Row 1: Brand + Menus + Live Telemetry Pill
        egui::MenuBar::new().ui(ui, |ui| {
            if let Some(tid) = logo_tex_id {
                ui.add(
                    egui::Image::new(egui::load::SizedTexture::new(tid, EguiVec2::splat(20.0)))
                        .corner_radius(4.0),
                );
            }
            ui.label(
                RichText::new("FORNAX STUDIO")
                    .strong()
                    .size(13.5)
                    .color(ACCENT_AMBER),
            );
            ui.label(RichText::new("v0.2").size(11.0).color(TEXT_MUTED));
            ui.separator();

            // FILE MENU
            ui.menu_button("File", |ui| {
                ui.menu_button("New Scene from Template", |ui| {
                    for &tpl in SceneTemplate::ALL {
                        if ui.button(tpl.label()).clicked() {
                            load_scene_template(engine, renderer, mesh_lib, tpl);
                            engine.playing = false;
                            self.selected = None;
                            self.toast(format!("Loaded {}", tpl.label()));
                            ui.close();
                        }
                    }
                });
                ui.separator();
                if ui.button("Save Scene  (Ctrl+S)").clicked() {
                    self.quick_save_scene(engine);
                    ui.close();
                }
                if ui.button("Save Scene As...").clicked() {
                    let stem = sanitize_app_name(&engine.scene_name).to_lowercase();
                    self.save_path_input = format!("scenes/{stem}.fxscene");
                    self.show_save_modal = true;
                    ui.close();
                }
                ui.menu_button("Load Scene (.fxscene)", |ui| {
                    if self.saved_scenes_cache.is_empty() {
                        ui.label(RichText::new("No saved scenes in scenes/").color(TEXT_MUTED));
                    } else {
                        let paths = self.saved_scenes_cache.clone();
                        for p in paths {
                            let label = p
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("scene.fxscene");
                            if ui.button(label).clicked() {
                                match SceneDocument::load_file(&p) {
                                    Ok(doc) => {
                                        load_scene_document(engine, renderer, mesh_lib, &doc);
                                        engine.playing = false;
                                        self.selected = None;
                                        self.toast(format!("Loaded {}", p.display()));
                                    }
                                    Err(err) => self.toast(format!("Load failed: {err}")),
                                }
                                ui.close();
                            }
                        }
                    }
                });
                ui.separator();
                if ui
                    .button(RichText::new("Export Standalone App (.exe)...").color(ACCENT_AMBER))
                    .clicked()
                {
                    let safe = sanitize_app_name(&engine.scene_name);
                    self.export_app_name = safe.clone();
                    self.export_dir_input = format!("exports/{safe}");
                    self.export_result = None;
                    self.show_export_modal = true;
                    ui.close();
                }
                ui.separator();
                if ui.button("Exit").clicked() {
                    actions.request_exit = true;
                    ui.close();
                }
            });

            // CREATE MENU
            ui.menu_button("Create", |ui| {
                for &kind in MeshKind::SPAWNABLE {
                    if ui.button(kind.label()).clicked() {
                        self.spawn_at_camera_focus(engine, renderer, mesh_lib, kind);
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Dynamic Physics Crate").clicked() {
                    let e = self.spawn_at_camera_focus(engine, renderer, mesh_lib, MeshKind::Cube);
                    engine.world.insert(e, PhysicsBodyComponent::default());
                    engine.rebuild_physics_from_world(mesh_lib);
                    ui.close();
                }
                if ui.button("Glowing Point Light").clicked() {
                    let e = self.spawn_point_light(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                    ui.close();
                }
                if ui.button("Scripted Floating Orb").clicked() {
                    let e = self.spawn_scripted_orb(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                    ui.close();
                }
            });

            // EDIT MENU
            ui.menu_button("Edit", |ui| {
                if ui
                    .add_enabled(self.selected.is_some(), egui::Button::new("Duplicate  (Ctrl+D)"))
                    .clicked()
                {
                    if let Some(sel) = self.selected
                        && let Some(dup) = engine.duplicate_entity(renderer, mesh_lib, sel)
                    {
                        self.select_entity(engine, Some(dup));
                    }
                    ui.close();
                }
                if ui
                    .add_enabled(self.selected.is_some(), egui::Button::new("Delete  (Del)"))
                    .clicked()
                {
                    if let Some(sel) = self.selected {
                        engine.delete_entity(sel);
                        self.selected = None;
                    }
                    ui.close();
                }
                if ui
                    .add_enabled(self.selected.is_some(), egui::Button::new("Focus Selected  (F)"))
                    .clicked()
                {
                    self.focus_selected(engine, mesh_lib);
                    ui.close();
                }
                ui.separator();
                if ui.button("Capture Edit Snapshot").clicked() {
                    engine.capture_edit_snapshot();
                    self.toast("Captured WorldSnapshot");
                    ui.close();
                }
                if ui.button("Restore Edit Snapshot").clicked() {
                    engine.restore_edit_snapshot();
                    self.toast("Restored WorldSnapshot");
                    ui.close();
                }
            });

            // VIEW MENU
            ui.menu_button("View", |ui| {
                ui.checkbox(&mut self.show_outliner, "Scene Outliner");
                ui.checkbox(&mut self.show_inspector, "Inspector & World");
                ui.checkbox(&mut self.show_bottom, "Bottom Drawer");
                ui.separator();
                ui.checkbox(&mut engine.settings.show_editor_grid, "3D World Grid  (G)");
                if ui.checkbox(&mut self.vsync_enabled, "VSync (Smooth & Cool)").changed() {
                    actions.toggle_vsync = Some(self.vsync_enabled);
                }
                ui.separator();
                ui.menu_button("Viewport Shading", |ui| {
                    for mode in [
                        DebugViewMode::LitPbr,
                        DebugViewMode::WorldNormals,
                        DebugViewMode::GtaoOcclusion,
                        DebugViewMode::RadianceGi,
                        DebugViewMode::MeshletClusters,
                        DebugViewMode::ShadowCascades,
                    ] {
                        if ui
                            .selectable_label(engine.settings.debug_mode == mode, mode.label())
                            .clicked()
                        {
                            engine.settings.debug_mode = mode;
                            ui.close();
                        }
                    }
                });
            });

            // Right side status pill
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                let short_gpu = gpu_info.name.replace("NVIDIA GeForce ", "");
                ui.label(RichText::new(short_gpu).size(11.0).color(TEXT_MUTED));
                ui.separator();
                let fps_col = if self.fps_smooth >= 55.0 {
                    ACCENT_GREEN
                } else if self.fps_smooth >= 30.0 {
                    ACCENT_AMBER
                } else {
                    ACCENT_RED
                };
                ui.label(
                    RichText::new(format!(
                        "{:.0} FPS  ({:.1} ms)",
                        self.fps_smooth, self.frame_ms_smooth
                    ))
                    .monospace()
                    .size(11.5)
                    .color(fps_col),
                );
                ui.separator();
                ui.label(RichText::new(&engine.scene_name).strong().size(11.5).color(TEXT_PRIMARY));
            });
        });

        ui.add_space(4.0);

        // Row 2: Primary Action Toolbar (Gizmos | Play Transport | Add / Save / Export / Quality)
        ui.horizontal(|ui| {
            // Gizmo tool strip
            for mode in [GizmoMode::Select, GizmoMode::Move, GizmoMode::Rotate, GizmoMode::Scale] {
                let active = self.gizmo_mode == mode;
                let btn = egui::Button::new(
                    RichText::new(format!("{} [{}]", mode.label(), mode.shortcut()))
                        .size(11.5)
                        .color(if active { Color32::BLACK } else { TEXT_PRIMARY }),
                )
                .fill(if active { ACCENT_AMBER } else { BG_CARD });
                if ui.add(btn).clicked() {
                    self.gizmo_mode = mode;
                }
            }
            let snap_active = self.gizmo.snap_enabled;
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Snap")
                            .size(11.5)
                            .color(if snap_active { Color32::BLACK } else { TEXT_MUTED }),
                    )
                    .fill(if snap_active { ACCENT_CYAN } else { BG_CARD }),
                )
                .on_hover_text("Snap transforms to 0.25m / 15° increments")
                .clicked()
            {
                self.gizmo.snap_enabled = !self.gizmo.snap_enabled;
            }

            ui.separator();

            // Play-In-Editor Transport
            if !engine.playing {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Play").strong().size(12.0).color(Color32::BLACK),
                        )
                        .fill(ACCENT_GREEN),
                    )
                    .on_hover_text("Capture WorldSnapshot & start live physics + scripts")
                    .clicked()
                {
                    engine.rebuild_physics_from_world(mesh_lib);
                    engine.capture_edit_snapshot();
                    engine.playing = true;
                    self.toast("Play Mode active — Press Stop to rewind instantaneously");
                }
            } else {
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Pause").strong().size(12.0).color(Color32::BLACK),
                        )
                        .fill(ACCENT_AMBER),
                    )
                    .clicked()
                {
                    engine.playing = false;
                }
            }

            if ui
                .add(egui::Button::new(RichText::new("Step").size(11.5)).fill(BG_CARD))
                .on_hover_text("Advance simulation by 1 fixed frame")
                .clicked()
            {
                actions.step_one_frame = true;
            }

            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Stop").size(11.5).color(if engine.playing || engine.sim_time > 0.0 {
                            Color32::WHITE
                        } else {
                            TEXT_MUTED
                        }),
                    )
                    .fill(if engine.playing || engine.sim_time > 0.0 {
                        Color32::from_rgb(138, 36, 40)
                    } else {
                        BG_CARD
                    }),
                )
                .on_hover_text("Stop & rewind scene via WorldSnapshot in microseconds")
                .clicked()
            {
                engine.playing = false;
                engine.restore_edit_snapshot();
                self.toast("Stopped & rewound to Edit snapshot");
            }

            if engine.playing {
                ui.label(RichText::new("LIVE").strong().size(11.5).color(ACCENT_GREEN));
            }

            // Right-side Quick Actions: + Add, Save, Export App, Quality Preset
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                // Quality Preset selector
                for &q in &[QualityPreset::Ultra, QualityPreset::High, QualityPreset::Performance] {
                    let active = engine.settings.quality == q;
                    let short = match q {
                        QualityPreset::Performance => "Perf",
                        QualityPreset::High => "High",
                        QualityPreset::Ultra => "Ultra",
                    };
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new(short)
                                    .size(11.0)
                                    .color(if active { Color32::BLACK } else { TEXT_MUTED }),
                            )
                            .fill(if active { ACCENT_CYAN } else { BG_CARD }),
                        )
                        .clicked()
                    {
                        engine.settings.apply_preset(q);
                    }
                }
                ui.label(RichText::new("Quality:").size(11.0).color(TEXT_MUTED));
                ui.separator();

                if ui
                    .add(
                        egui::Button::new(
                            RichText::new("Export App").strong().size(11.5).color(Color32::BLACK),
                        )
                        .fill(ACCENT_AMBER),
                    )
                    .on_hover_text("Package this scene into a standalone playable .exe")
                    .clicked()
                {
                    let safe = sanitize_app_name(&engine.scene_name);
                    self.export_app_name = safe.clone();
                    self.export_dir_input = format!("exports/{safe}");
                    self.export_result = None;
                    self.show_export_modal = true;
                }

                if ui
                    .add(egui::Button::new(RichText::new("Save").size(11.5)).fill(BG_CARD))
                    .clicked()
                {
                    self.quick_save_scene(engine);
                }

                ui.menu_button(RichText::new("+ Add").strong().size(11.5).color(ACCENT_CYAN), |ui| {
                    for &kind in MeshKind::SPAWNABLE {
                        if ui.button(kind.label()).clicked() {
                            self.spawn_at_camera_focus(engine, renderer, mesh_lib, kind);
                            ui.close();
                        }
                    }
                    ui.separator();
                    if ui.button("Point Light").clicked() {
                        let e = self.spawn_point_light(engine, renderer, mesh_lib);
                        self.select_entity(engine, Some(e));
                        ui.close();
                    }
                    if ui.button("Scripted Orb").clicked() {
                        let e = self.spawn_scripted_orb(engine, renderer, mesh_lib);
                        self.select_entity(engine, Some(e));
                        ui.close();
                    }
                });
            });
        });
    }

    fn draw_outliner(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
    ) {
        ui.horizontal(|ui| {
            ui.label(RichText::new("SCENE OUTLINER").strong().size(11.5).color(ACCENT_AMBER));
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.label(
                    RichText::new(format!("{} entities", engine.world.entity_count()))
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
            });
        });
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.add(
                egui::TextEdit::singleline(&mut self.outliner_filter)
                    .hint_text("Search entities...")
                    .desired_width(ui.available_width() - 34.0),
            );
            ui.menu_button("+", |ui| {
                for &kind in MeshKind::SPAWNABLE {
                    if ui.button(kind.label()).clicked() {
                        self.spawn_at_camera_focus(engine, renderer, mesh_lib, kind);
                        ui.close();
                    }
                }
                ui.separator();
                if ui.button("Point Light").clicked() {
                    let e = self.spawn_point_light(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                    ui.close();
                }
                if ui.button("Scripted Orb").clicked() {
                    let e = self.spawn_scripted_orb(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                    ui.close();
                }
            });
        });
        ui.separator();

        let filter_lower = self.outliner_filter.to_lowercase();
        let mut items: Vec<(Entity, String, bool, bool, bool, bool)> = engine
            .world
            .entities()
            .filter_map(|e| {
                let name = engine.world.get::<Name>(e).map(|n| n.0.clone())?;
                if !filter_lower.is_empty() && !name.to_lowercase().contains(&filter_lower) {
                    return None;
                }
                Some((
                    e,
                    name,
                    engine.world.has::<MeshRenderer>(e),
                    engine.world.has::<PointLightComponent>(e),
                    engine.world.has::<PhysicsBodyComponent>(e),
                    engine.world.has::<ScriptComponent>(e),
                ))
            })
            .collect();
        items.sort_by_key(|(e, _, _, _, _, _)| e.index);

        let mut action_focus: Option<Entity> = None;
        let mut action_dup: Option<Entity> = None;
        let mut action_del: Option<Entity> = None;

        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            for (entity, name, has_mesh, has_light, has_phys, has_script) in items {
                let is_sel = self.selected == Some(entity);
                let row_bg = if is_sel {
                    Color32::from_rgba_unmultiplied(245, 166, 35, 38)
                } else {
                    Color32::TRANSPARENT
                };

                let resp = Frame::NONE
                    .fill(row_bg)
                    .corner_radius(4.0)
                    .inner_margin(Margin::symmetric(6, 3))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let (badge, badge_col) = if has_light {
                                ("LT", ACCENT_AMBER)
                            } else if has_script {
                                ("FX", ACCENT_CYAN)
                            } else if has_phys {
                                ("PH", ACCENT_GREEN)
                            } else if has_mesh {
                                ("3D", TEXT_MUTED)
                            } else {
                                ("--", TEXT_MUTED)
                            };
                            ui.label(RichText::new(badge).monospace().size(11.0).color(badge_col));
                            ui.label(
                                RichText::new(&name)
                                    .size(12.0)
                                    .color(if is_sel { Color32::WHITE } else { TEXT_PRIMARY }),
                            );
                        });
                    })
                    .response
                    .interact(Sense::click());

                if resp.clicked() {
                    self.select_entity(engine, Some(entity));
                }
                if resp.double_clicked() {
                    self.select_entity(engine, Some(entity));
                    action_focus = Some(entity);
                }
                resp.context_menu(|ui| {
                    if ui.button("Focus Camera  (F)").clicked() {
                        action_focus = Some(entity);
                        ui.close();
                    }
                    if ui.button("Duplicate  (Ctrl+D)").clicked() {
                        action_dup = Some(entity);
                        ui.close();
                    }
                    ui.separator();
                    if ui.button(RichText::new("Delete  (Del)").color(ACCENT_RED)).clicked() {
                        action_del = Some(entity);
                        ui.close();
                    }
                });
            }
        });

        if let Some(e) = action_focus {
            self.select_entity(engine, Some(e));
            self.focus_selected(engine, mesh_lib);
        }
        if let Some(e) = action_dup
            && let Some(dup) = engine.duplicate_entity(renderer, mesh_lib, e)
        {
            self.select_entity(engine, Some(dup));
        }
        if let Some(e) = action_del {
            engine.delete_entity(e);
            if self.selected == Some(e) {
                self.selected = None;
            }
        }
    }

    fn draw_right_panel(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
        actions: &mut IdeActions,
    ) {
        ui.horizontal(|ui| {
            for (tab, label) in [(RightTab::Inspector, "Inspector"), (RightTab::World, "World & Sky")] {
                let active = self.right_tab == tab;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(label)
                                .strong()
                                .size(12.0)
                                .color(if active { Color32::BLACK } else { TEXT_PRIMARY }),
                        )
                        .fill(if active { ACCENT_AMBER } else { BG_CARD }),
                    )
                    .clicked()
                {
                    self.right_tab = tab;
                }
            }
        });
        ui.separator();

        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| match self.right_tab {
            RightTab::Inspector => self.draw_inspector_tab(ui, engine, renderer, mesh_lib),
            RightTab::World => self.draw_world_tab(ui, engine, mesh_lib, actions),
        });
    }

    fn draw_inspector_tab(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
    ) {
        let Some(entity) = self.selected else {
            ui.add_space(24.0);
            ui.vertical_centered(|ui| {
                ui.label(RichText::new("No Entity Selected").strong().size(13.0).color(TEXT_MUTED));
                ui.add_space(6.0);
                ui.label(
                    RichText::new(
                        "Click any object in the 3D Viewport\nor choose one from the Scene Outliner.",
                    )
                    .size(11.5)
                    .color(TEXT_MUTED),
                );
            });
            return;
        };

        // ---- Entity Header: Editable Name + Actions ----
        let mut hdr_focus = false;
        let mut hdr_dup = false;
        let mut hdr_del = false;
        if let Some(name) = engine.world.get_mut::<Name>(entity) {
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut name.0)
                        .desired_width((ui.available_width() - 154.0).max(90.0)),
                );
                if ui.button("Focus").clicked() {
                    hdr_focus = true;
                }
                if ui.button("Dup").clicked() {
                    hdr_dup = true;
                }
                if ui
                    .add(egui::Button::new(RichText::new("Del").color(ACCENT_RED)))
                    .clicked()
                {
                    hdr_del = true;
                }
            });
        }
        if hdr_focus {
            self.focus_selected(engine, mesh_lib);
        }
        if hdr_dup
            && let Some(dup) = engine.duplicate_entity(renderer, mesh_lib, entity)
        {
            self.select_entity(engine, Some(dup));
            return;
        }
        if hdr_del {
            engine.delete_entity(entity);
            self.selected = None;
            return;
        }
        ui.add_space(6.0);

        let mut physics_dirty = false;

        // ---- Transform Card ----
        egui::CollapsingHeader::new(RichText::new("Transform").strong().color(ACCENT_AMBER))
            .default_open(true)
            .show(ui, |ui| {
                if let Some(tf) = engine.world.get_mut::<LocalTransform>(entity) {
                    let mut changed = false;
                    // Position
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Pos").size(11.5).color(TEXT_MUTED));
                        changed |= axis_drag(ui, "X", &mut tf.0.translation.x, 0.05, Color32::from_rgb(240, 90, 90));
                        changed |= axis_drag(ui, "Y", &mut tf.0.translation.y, 0.05, Color32::from_rgb(80, 215, 120));
                        changed |= axis_drag(ui, "Z", &mut tf.0.translation.z, 0.05, Color32::from_rgb(80, 160, 245));
                    });

                    // Rotation (Euler degrees)
                    let (yaw, pitch, roll) = tf.0.rotation.to_euler_yxz();
                    let mut rx = pitch.to_degrees();
                    let mut ry = yaw.to_degrees();
                    let mut rz = roll.to_degrees();
                    let mut rot_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Rot").size(11.5).color(TEXT_MUTED));
                        rot_changed |= axis_drag(ui, "X", &mut rx, 0.5, Color32::from_rgb(240, 90, 90));
                        rot_changed |= axis_drag(ui, "Y", &mut ry, 0.5, Color32::from_rgb(80, 215, 120));
                        rot_changed |= axis_drag(ui, "Z", &mut rz, 0.5, Color32::from_rgb(80, 160, 245));
                    });
                    if rot_changed {
                        tf.0.rotation =
                            Quat::from_euler_yxz(ry.to_radians(), rx.to_radians(), rz.to_radians());
                        changed = true;
                    }

                    // Scale
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Scl").size(11.5).color(TEXT_MUTED));
                        changed |= axis_drag(ui, "X", &mut tf.0.scale.x, 0.02, Color32::from_rgb(240, 90, 90));
                        changed |= axis_drag(ui, "Y", &mut tf.0.scale.y, 0.02, Color32::from_rgb(80, 215, 120));
                        changed |= axis_drag(ui, "Z", &mut tf.0.scale.z, 0.02, Color32::from_rgb(80, 160, 245));
                        tf.0.scale = tf.0.scale.max(Vec3::splat(0.05));
                    });

                    if ui.small_button("Reset Transform").clicked() {
                        tf.0 = Transform::from_xyz(0.0, 1.0, 0.0);
                        changed = true;
                    }
                    if changed {
                        physics_dirty = true;
                    }
                }
            });

        // ---- Mesh & Live PBR Material Card ----
        egui::CollapsingHeader::new(RichText::new("Mesh & PBR Material").strong().color(ACCENT_AMBER))
            .default_open(true)
            .show(ui, |ui| {
                // Mesh archetype selector
                if let Some(current_kind) = engine.world.get::<MeshKindComponent>(entity).map(|k| k.0) {
                    let mut chosen = current_kind;
                    egui::ComboBox::from_label("Mesh")
                        .selected_text(chosen.label())
                        .show_ui(ui, |ui| {
                            for &k in MeshKind::ALL {
                                ui.selectable_value(&mut chosen, k, k.label());
                            }
                        });
                    if chosen != current_kind {
                        if let Some(mk) = engine.world.get_mut::<MeshKindComponent>(entity) {
                            mk.0 = chosen;
                        }
                        if let Some(mr) = engine.world.get_mut::<MeshRenderer>(entity) {
                            mr.mesh = mesh_lib.mesh_id(chosen);
                        }
                        physics_dirty = true;
                    }
                }

                // Live PBR Material editing
                if let Some(mat_comp) = engine.world.get_mut::<MaterialComponent>(entity) {
                    let m = &mut mat_comp.data;
                    let mut dirty = false;

                    ui.horizontal(|ui| {
                        ui.label("Base Color");
                        let mut rgb = [m.base_color.r, m.base_color.g, m.base_color.b];
                        if ui.color_edit_button_rgb(&mut rgb).changed() {
                            m.base_color = Color::rgb(rgb[0], rgb[1], rgb[2]);
                            dirty = true;
                        }
                    });

                    dirty |= ui.add(egui::Slider::new(&mut m.metallic, 0.0..=1.0).text("Metallic")).changed();
                    dirty |= ui.add(egui::Slider::new(&mut m.roughness, 0.04..=1.0).text("Roughness")).changed();
                    dirty |= ui.add(egui::Slider::new(&mut m.clearcoat, 0.0..=1.0).text("Clearcoat")).changed();

                    ui.horizontal(|ui| {
                        ui.label("Emissive");
                        let mut em = [m.emissive.x, m.emissive.y, m.emissive.z];
                        if ui.color_edit_button_rgb(&mut em).changed() {
                            m.emissive = Vec3::new(em[0], em[1], em[2]);
                            dirty = true;
                        }
                    });
                    dirty |= ui
                        .add(egui::Slider::new(&mut m.emissive_strength, 0.0..=18.0).text("Glow Strength"))
                        .changed();

                    let tex_names = [
                        "Smooth",
                        "Studio Grid",
                        "Travertine Marble",
                        "Brushed Titanium",
                        "Basalt Terrain",
                    ];
                    let cur_idx = (m.texture_id as usize).min(tex_names.len() - 1);
                    let mut next_tex = cur_idx;
                    egui::ComboBox::from_label("Surface")
                        .selected_text(tex_names[cur_idx])
                        .show_ui(ui, |ui| {
                            for (i, label) in tex_names.iter().enumerate() {
                                ui.selectable_value(&mut next_tex, i, *label);
                            }
                        });
                    if next_tex != cur_idx {
                        m.texture_id = next_tex as u32;
                        dirty = true;
                    }
                    if m.texture_id != 0 {
                        dirty |= ui
                            .add(egui::Slider::new(&mut m.uv_scale, 0.25..=24.0).text("UV Scale"))
                            .changed();
                    }

                    // 1-click PBR Material Presets
                    ui.add_space(4.0);
                    ui.label(RichText::new("Quick Material Presets").size(10.5).color(TEXT_MUTED));
                    ui.horizontal_wrapped(|ui| {
                        let presets: [(&str, PbrMaterial); 6] = [
                            ("Gold", PbrMaterial::metal("LiquidGold", Color::rgb(1.0, 0.77, 0.32), 0.14).with_clearcoat(0.5)),
                            ("Chrome", PbrMaterial::metal("Chrome", Color::rgb(0.95, 0.96, 0.98), 0.06)),
                            ("Ruby", PbrMaterial::dielectric("Ruby", Color::rgb(0.78, 0.08, 0.12), 0.18).with_clearcoat(0.95)),
                            ("Marble", PbrMaterial::dielectric("Marble", Color::rgb(0.95, 0.91, 0.85), 0.32).with_texture(2, 2.5)),
                            ("Obsidian", PbrMaterial::dielectric("Obsidian", Color::rgb(0.08, 0.09, 0.11), 0.22).with_clearcoat(0.4)),
                            ("Cyan Glow", PbrMaterial::emissive("CyanCore", Color::rgb(0.14, 0.82, 1.0), 9.0)),
                        ];
                        for (label, preset) in presets {
                            if ui.small_button(label).clicked() {
                                *m = preset;
                                dirty = true;
                            }
                        }
                    });

                    if dirty {
                        mat_comp.dirty = true;
                    }
                } else if ui.button("+ Add Mesh & PBR Material").clicked() {
                    let mat = PbrMaterial::default();
                    let mat_id = renderer.upload_material(&mat);
                    engine.world.insert(
                        entity,
                        MeshRenderer { mesh: mesh_lib.mesh_id(MeshKind::Cube), material: mat_id },
                    );
                    engine.world.insert(entity, MeshKindComponent(MeshKind::Cube));
                    engine.world.insert(entity, MaterialComponent::new(mat));
                }
            });

        // ---- Physics RigidBody Card ----
        egui::CollapsingHeader::new(RichText::new("Physics RigidBody").strong().color(ACCENT_GREEN))
            .default_open(engine.world.has::<PhysicsBodyComponent>(entity))
            .show(ui, |ui| {
                if let Some(pb) = engine.world.get_mut::<PhysicsBodyComponent>(entity) {
                    let mut remove = false;
                    let mut ch = false;
                    egui::ComboBox::from_label("Body Type")
                        .selected_text(format!("{:?}", pb.body_type))
                        .show_ui(ui, |ui| {
                            ch |= ui.selectable_value(&mut pb.body_type, BodyType::Dynamic, "Dynamic").changed();
                            ch |= ui.selectable_value(&mut pb.body_type, BodyType::Static, "Static").changed();
                            ch |= ui.selectable_value(&mut pb.body_type, BodyType::Kinematic, "Kinematic").changed();
                        });
                    egui::ComboBox::from_label("Collider")
                        .selected_text(pb.collider.label())
                        .show_ui(ui, |ui| {
                            ch |= ui.selectable_value(&mut pb.collider, ColliderKind::Box, "Box").changed();
                            ch |= ui.selectable_value(&mut pb.collider, ColliderKind::Sphere, "Sphere").changed();
                            ch |= ui.selectable_value(&mut pb.collider, ColliderKind::Capsule, "Capsule").changed();
                        });
                    ch |= ui.add(egui::Slider::new(&mut pb.mass, 0.1..=50.0).text("Mass (kg)")).changed();
                    ch |= ui.add(egui::Slider::new(&mut pb.restitution, 0.0..=1.0).text("Bounciness")).changed();
                    ch |= ui.add(egui::Slider::new(&mut pb.friction, 0.0..=1.5).text("Friction")).changed();
                    if ui.small_button(RichText::new("Remove RigidBody").color(ACCENT_RED)).clicked() {
                        remove = true;
                    }
                    if ch {
                        physics_dirty = true;
                    }
                    if remove {
                        engine.world.remove::<PhysicsBodyComponent>(entity);
                        physics_dirty = true;
                    }
                } else if ui.button("+ Add Physics RigidBody").clicked() {
                    engine.world.insert(entity, PhysicsBodyComponent::default());
                    physics_dirty = true;
                }
            });

        // ---- Point Light Card ----
        egui::CollapsingHeader::new(RichText::new("Point Light").strong().color(ACCENT_AMBER))
            .default_open(engine.world.has::<PointLightComponent>(entity))
            .show(ui, |ui| {
                if let Some(pl) = engine.world.get_mut::<PointLightComponent>(entity) {
                    let mut remove = false;
                    ui.horizontal(|ui| {
                        ui.label("Light Color");
                        let mut rgb = [pl.color.r, pl.color.g, pl.color.b];
                        if ui.color_edit_button_rgb(&mut rgb).changed() {
                            pl.color = Color::rgb(rgb[0], rgb[1], rgb[2]);
                        }
                    });
                    ui.add(egui::Slider::new(&mut pl.intensity, 0.0..=80.0).text("Intensity"));
                    ui.add(egui::Slider::new(&mut pl.radius, 1.0..=40.0).text("Radius"));
                    if ui.small_button(RichText::new("Remove Point Light").color(ACCENT_RED)).clicked() {
                        remove = true;
                    }
                    if remove {
                        engine.world.remove::<PointLightComponent>(entity);
                    }
                } else if ui.button("+ Add Point Light").clicked() {
                    engine.world.insert(
                        entity,
                        PointLightComponent {
                            color: Color::rgb(1.0, 0.8, 0.45),
                            intensity: 20.0,
                            radius: 14.0,
                        },
                    );
                }
            });

        // ---- Kinetic Spin Card ----
        egui::CollapsingHeader::new(RichText::new("Kinetic Spin").strong().color(TEXT_PRIMARY))
            .default_open(engine.world.has::<SpinComponent>(entity))
            .show(ui, |ui| {
                if let Some(sp) = engine.world.get_mut::<SpinComponent>(entity) {
                    let mut remove = false;
                    ui.add(egui::Slider::new(&mut sp.speed, -6.0..=6.0).text("Speed (rad/s)"));
                    ui.horizontal(|ui| {
                        ui.label("Axis");
                        axis_drag(ui, "X", &mut sp.axis.x, 0.05, Color32::from_rgb(240, 90, 90));
                        axis_drag(ui, "Y", &mut sp.axis.y, 0.05, Color32::from_rgb(80, 215, 120));
                        axis_drag(ui, "Z", &mut sp.axis.z, 0.05, Color32::from_rgb(80, 160, 245));
                    });
                    if ui.small_button(RichText::new("Remove Spin").color(ACCENT_RED)).clicked() {
                        remove = true;
                    }
                    if remove {
                        engine.world.remove::<SpinComponent>(entity);
                    }
                } else if ui.button("+ Add Kinetic Spin").clicked() {
                    engine.world.insert(entity, SpinComponent { axis: Vec3::Y, speed: 0.75 });
                }
            });

        // ---- FornaxScript (.fx) Card ----
        egui::CollapsingHeader::new(RichText::new("FornaxScript (.fx)").strong().color(ACCENT_CYAN))
            .default_open(engine.world.has::<ScriptComponent>(entity))
            .show(ui, |ui| {
                if let Some(sc) = engine.world.get_mut::<ScriptComponent>(entity) {
                    let mut remove = false;
                    let mut open_editor = false;
                    ui.checkbox(&mut sc.enabled, "Enabled");
                    ui.horizontal(|ui| {
                        if ui.button("Open in Script Editor").clicked() {
                            open_editor = true;
                        }
                        if ui.small_button(RichText::new("Remove").color(ACCENT_RED)).clicked() {
                            remove = true;
                        }
                    });
                    if open_editor {
                        self.script_entity = Some(entity);
                        self.script_buffer = sc.source.clone();
                        self.show_bottom = true;
                        self.bottom_tab = BottomTab::Script;
                    }
                    if remove {
                        engine.world.remove::<ScriptComponent>(entity);
                        if self.script_entity == Some(entity) {
                            self.script_entity = None;
                        }
                    }
                } else if ui.button("+ Attach FornaxScript (.fx)").clicked() {
                    let starter = "fn on_update() {\n    set_rot_y(time * 1.2);\n    set_pos(get_pos_x(), 1.5 + sin(time * 2.5) * 0.35, get_pos_z());\n}\n";
                    engine.world.insert(entity, ScriptComponent::new(starter));
                    self.script_entity = Some(entity);
                    self.script_buffer = starter.into();
                    self.show_bottom = true;
                    self.bottom_tab = BottomTab::Script;
                }
            });

        if physics_dirty {
            propagate_transforms(&mut engine.world);
            if !engine.playing {
                engine.rebuild_physics_from_world(mesh_lib);
            }
        }
    }

    fn draw_world_tab(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        mesh_lib: &MeshLibrary,
        actions: &mut IdeActions,
    ) {
        egui::CollapsingHeader::new(RichText::new("Performance & Graphics").strong().color(ACCENT_CYAN))
            .default_open(true)
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    for &q in &[QualityPreset::Performance, QualityPreset::High, QualityPreset::Ultra] {
                        let active = engine.settings.quality == q;
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new(q.label())
                                        .color(if active { Color32::BLACK } else { TEXT_PRIMARY }),
                                )
                                .fill(if active { ACCENT_CYAN } else { BG_CARD }),
                            )
                            .clicked()
                        {
                            engine.settings.apply_preset(q);
                        }
                    }
                });
                ui.add_space(4.0);
                if ui.checkbox(&mut self.vsync_enabled, "VSync (Recommended on Laptops)").changed() {
                    actions.toggle_vsync = Some(self.vsync_enabled);
                }
                ui.checkbox(&mut engine.settings.enable_gtao, "Ground-Truth AO (GTAO)");
                ui.checkbox(&mut engine.settings.enable_gi, "Radiance Cascades GI");
                ui.checkbox(&mut engine.settings.enable_bloom, "Physically-Based Bloom");
                ui.checkbox(&mut engine.settings.show_editor_grid, "Infinite 3D Editor Grid");
            });

        egui::CollapsingHeader::new(RichText::new("Nishita Sky & Sun").strong().color(ACCENT_AMBER))
            .default_open(true)
            .show(ui, |ui| {
                ui.add(egui::Slider::new(&mut engine.sun.elevation_deg, 2.0..=85.0).text("Elevation (°)"));
                ui.add(egui::Slider::new(&mut engine.sun.azimuth_deg, 0.0..=360.0).text("Azimuth (°)"));
                ui.add(egui::Slider::new(&mut engine.sun.intensity, 0.5..=14.0).text("Sun Intensity"));
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("Dawn").clicked() {
                        engine.sun.elevation_deg = 8.0;
                        engine.sun.azimuth_deg = 78.0;
                        engine.settings.exposure = 1.15;
                    }
                    if ui.small_button("Golden Hour").clicked() {
                        engine.sun.elevation_deg = 22.0;
                        engine.sun.azimuth_deg = 36.0;
                        engine.settings.exposure = 1.05;
                    }
                    if ui.small_button("High Noon").clicked() {
                        engine.sun.elevation_deg = 66.0;
                        engine.sun.azimuth_deg = 145.0;
                        engine.settings.exposure = 0.95;
                    }
                    if ui.small_button("Sunset").clicked() {
                        engine.sun.elevation_deg = 6.5;
                        engine.sun.azimuth_deg = 210.0;
                        engine.settings.exposure = 1.22;
                    }
                });
            });

        egui::CollapsingHeader::new(RichText::new("Post-Processing & Camera").strong().color(TEXT_PRIMARY))
            .default_open(true)
            .show(ui, |ui| {
                ui.add(egui::Slider::new(&mut engine.settings.exposure, 0.3..=2.5).text("Exposure"));
                ui.add(egui::Slider::new(&mut engine.settings.fog_density, 0.0..=0.015).text("Fog Density"));
                ui.add(egui::Slider::new(&mut engine.settings.gi_strength, 0.0..=2.0).text("GI Bounce"));
                ui.add(
                    egui::Slider::new(&mut engine.settings.fog_height_falloff, 0.02..=0.5)
                        .text("Fog Falloff"),
                );

                egui::ComboBox::from_label("Tonemapper")
                    .selected_text(engine.settings.tonemap_mode.label())
                    .show_ui(ui, |ui| {
                        for tm in [TonemapMode::AgX, TonemapMode::Aces, TonemapMode::Neutral] {
                            ui.selectable_value(&mut engine.settings.tonemap_mode, tm, tm.label());
                        }
                    });
                egui::ComboBox::from_label("Debug Pass")
                    .selected_text(engine.settings.debug_mode.label())
                    .show_ui(ui, |ui| {
                        for mode in [
                            DebugViewMode::LitPbr,
                            DebugViewMode::WorldNormals,
                            DebugViewMode::GtaoOcclusion,
                            DebugViewMode::RadianceGi,
                            DebugViewMode::MeshletClusters,
                            DebugViewMode::ShadowCascades,
                        ] {
                            ui.selectable_value(&mut engine.settings.debug_mode, mode, mode.label());
                        }
                    });

                let mut fov_deg = engine.camera.fov_y_rad.to_degrees();
                if ui.add(egui::Slider::new(&mut fov_deg, 28.0..=95.0).text("Camera FOV")).changed() {
                    engine.camera.fov_y_rad = fov_deg.to_radians();
                }
                ui.add(egui::Slider::new(&mut self.fly_speed, 2.0..=40.0).text("Fly Speed"));
            });

        egui::CollapsingHeader::new(RichText::new("Physics World").strong().color(ACCENT_GREEN))
            .default_open(false)
            .show(ui, |ui| {
                if ui.checkbox(&mut engine.has_ground_plane, "Infinite Ground Plane (Y = 0)").changed() {
                    engine.rebuild_physics_from_world(mesh_lib);
                }
                ui.add(egui::Slider::new(&mut engine.physics.gravity.y, -25.0..=5.0).text("Gravity Y"));
            });
    }

    fn draw_bottom_drawer(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
        gpu_info: &GpuInfo,
    ) {
        ui.horizontal(|ui| {
            for (tab, label) in [
                (BottomTab::Content, "Content Browser"),
                (BottomTab::Script, "Script Editor (.fx)"),
                (BottomTab::Console, "Console"),
                (BottomTab::Profiler, "Profiler"),
            ] {
                let active = self.bottom_tab == tab;
                if ui
                    .add(
                        egui::Button::new(
                            RichText::new(label)
                                .strong()
                                .size(11.5)
                                .color(if active { Color32::BLACK } else { TEXT_PRIMARY }),
                        )
                        .fill(if active { ACCENT_AMBER } else { BG_CARD }),
                    )
                    .clicked()
                {
                    self.bottom_tab = tab;
                }
            }
        });
        ui.separator();

        match self.bottom_tab {
            BottomTab::Content => self.draw_content_browser(ui, engine, renderer, mesh_lib),
            BottomTab::Script => self.draw_script_editor(ui, engine),
            BottomTab::Console => self.draw_console(ui, engine),
            BottomTab::Profiler => self.draw_profiler(ui, engine, gpu_info),
        }
    }

    fn draw_content_browser(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
    ) {
        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.label(
                RichText::new("CLICK TO SPAWN 3D PRIMITIVES & PREFABS")
                    .strong()
                    .size(10.5)
                    .color(TEXT_MUTED),
            );
            ui.add_space(4.0);
            ui.horizontal_wrapped(|ui| {
                for &kind in MeshKind::SPAWNABLE {
                    if ui
                        .add_sized(
                            EguiVec2::new(108.0, 32.0),
                            egui::Button::new(RichText::new(kind.label()).size(11.5)).fill(BG_CARD),
                        )
                        .clicked()
                    {
                        self.spawn_at_camera_focus(engine, renderer, mesh_lib, kind);
                    }
                }
                if ui
                    .add_sized(
                        EguiVec2::new(112.0, 32.0),
                        egui::Button::new(RichText::new("Physics Crate").color(ACCENT_GREEN).size(11.5))
                            .fill(BG_CARD),
                    )
                    .clicked()
                {
                    let e = self.spawn_at_camera_focus(engine, renderer, mesh_lib, MeshKind::Cube);
                    engine.world.insert(e, PhysicsBodyComponent::default());
                    engine.rebuild_physics_from_world(mesh_lib);
                }
                if ui
                    .add_sized(
                        EguiVec2::new(108.0, 32.0),
                        egui::Button::new(RichText::new("Point Light").color(ACCENT_AMBER).size(11.5))
                            .fill(BG_CARD),
                    )
                    .clicked()
                {
                    let e = self.spawn_point_light(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                }
                if ui
                    .add_sized(
                        EguiVec2::new(112.0, 32.0),
                        egui::Button::new(RichText::new("Scripted Orb").color(ACCENT_CYAN).size(11.5))
                            .fill(BG_CARD),
                    )
                    .clicked()
                {
                    let e = self.spawn_scripted_orb(engine, renderer, mesh_lib);
                    self.select_entity(engine, Some(e));
                }
            });

            ui.add_space(8.0);
            ui.horizontal(|ui| {
                ui.label(
                    RichText::new("STARTER TEMPLATES & SAVED SCENES (.fxscene)")
                        .strong()
                        .size(10.5)
                        .color(TEXT_MUTED),
                );
                if ui.small_button("Refresh").clicked() {
                    self.refresh_saved_scenes();
                }
            });
            ui.add_space(3.0);
            ui.horizontal_wrapped(|ui| {
                for &tpl in SceneTemplate::ALL {
                    if ui
                        .add(
                            egui::Button::new(RichText::new(tpl.label()).size(11.0).color(ACCENT_AMBER))
                                .fill(BG_INPUT),
                        )
                        .clicked()
                    {
                        load_scene_template(engine, renderer, mesh_lib, tpl);
                        engine.playing = false;
                        self.selected = None;
                        self.toast(format!("Loaded {}", tpl.label()));
                    }
                }
                let saved = self.saved_scenes_cache.clone();
                for p in saved {
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("scene.fxscene");
                    if ui
                        .add(
                            egui::Button::new(RichText::new(fname).size(11.0).color(ACCENT_CYAN))
                                .fill(BG_INPUT),
                        )
                        .clicked()
                        && let Ok(doc) = SceneDocument::load_file(&p)
                    {
                        load_scene_document(engine, renderer, mesh_lib, &doc);
                        engine.playing = false;
                        self.selected = None;
                        self.toast(format!("Loaded {fname}"));
                    }
                }
            });
        });
    }

    fn draw_script_editor(&mut self, ui: &mut Ui, engine: &mut FornaxEngine) {
        let target = self.selected.filter(|&e| engine.world.has::<ScriptComponent>(e));
        let Some(entity) = target else {
            ui.vertical_centered(|ui| {
                ui.add_space(16.0);
                if let Some(sel) = self.selected {
                    ui.label(
                        RichText::new("Selected entity has no FornaxScript (.fx) attached.")
                            .color(TEXT_MUTED),
                    );
                    ui.add_space(6.0);
                    if ui
                        .add(
                            egui::Button::new(
                                RichText::new("+ Attach Script to Selected Entity")
                                    .color(Color32::BLACK),
                            )
                            .fill(ACCENT_CYAN),
                        )
                        .clicked()
                    {
                        let starter = "fn on_update() {\n    set_rot_y(time * 1.4);\n    set_pos(get_pos_x(), 1.8 + sin(time * 2.5) * 0.4, get_pos_z());\n}\n";
                        engine.world.insert(sel, ScriptComponent::new(starter));
                        self.script_entity = Some(sel);
                        self.script_buffer = starter.into();
                        self.script_status = Some((true, "Compiled & attached!".into()));
                    }
                } else {
                    ui.label(
                        RichText::new(
                            "Select a scripted entity (e.g. Sentinel_SolarAmber) or attach a script in the Inspector.",
                        )
                        .color(TEXT_MUTED),
                    );
                }
            });
            return;
        };

        // Sync buffer if entity selection changed
        if self.script_entity != Some(entity)
            && let Some(sc) = engine.world.get::<ScriptComponent>(entity)
        {
            self.script_buffer = sc.source.clone();
            self.script_entity = Some(entity);
            self.script_status = None;
        }

        let ent_name = engine
            .world
            .get::<Name>(entity)
            .map(|n| n.0.clone())
            .unwrap_or_else(|| format!("{entity}"));

        ui.horizontal(|ui| {
            ui.label(RichText::new(format!("Script: {ent_name}.fx")).strong().color(ACCENT_CYAN));
            ui.separator();
            if ui
                .add(
                    egui::Button::new(
                        RichText::new("Compile & Hot-Reload").strong().color(Color32::BLACK),
                    )
                    .fill(ACCENT_GREEN),
                )
                .clicked()
                && let Some(sc) = engine.world.get_mut::<ScriptComponent>(entity)
            {
                match sc.reload(self.script_buffer.clone()) {
                    Ok(()) => {
                        self.script_status = Some((true, "Compiled OK — live hot-reloaded!".into()));
                        self.toast("FornaxScript compiled & hot-reloaded");
                    }
                    Err(err) => {
                        self.script_status = Some((false, format!("Compile Error: {err}")));
                    }
                }
            }
            ui.separator();
            ui.label(RichText::new("Snippets:").size(11.0).color(TEXT_MUTED));
            if ui.small_button("Orbit").clicked() {
                self.script_buffer = "fn on_update() {\n    let a = time * 1.1;\n    set_pos(cos(a) * 4.5, 2.2 + sin(time * 2.5) * 0.4, sin(a) * 4.5);\n}\n".into();
            }
            if ui.small_button("Hover & Spin").clicked() {
                self.script_buffer = "fn on_update() {\n    set_pos(get_pos_x(), 1.8 + sin(time * 2.2) * 0.5, get_pos_z());\n    set_rot_y(time * 1.5);\n}\n".into();
            }
            if ui.small_button("Pulse Scale").clicked() {
                self.script_buffer = "fn on_update() {\n    let s = 1.0 + sin(time * 3.5) * 0.25;\n    set_scale(s);\n    set_rot_y(time);\n}\n".into();
            }
            if let Some((ok, msg)) = &self.script_status {
                ui.separator();
                ui.label(
                    RichText::new(msg)
                        .size(11.5)
                        .color(if *ok { ACCENT_GREEN } else { ACCENT_RED }),
                );
            }
        });

        ui.add_space(4.0);
        ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
            ui.add(
                egui::TextEdit::multiline(&mut self.script_buffer)
                    .code_editor()
                    .desired_width(f32::INFINITY)
                    .desired_rows(6),
            );
        });
    }

    fn draw_console(&mut self, ui: &mut Ui, engine: &FornaxEngine) {
        let entries = engine.logs.snapshot(120);
        ScrollArea::vertical()
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for entry in &entries {
                    let (lvl, col) = match entry.level {
                        LogLevel::Debug => ("DBG", TEXT_MUTED),
                        LogLevel::Info => ("INF", ACCENT_CYAN),
                        LogLevel::Warn => ("WRN", ACCENT_AMBER),
                        LogLevel::Error => ("ERR", ACCENT_RED),
                    };
                    ui.horizontal(|ui| {
                        ui.label(RichText::new(format!("[{lvl}]")).monospace().size(11.0).color(col));
                        ui.label(
                            RichText::new(format!("[{}]", entry.subsystem))
                                .monospace()
                                .size(11.0)
                                .color(TEXT_MUTED),
                        );
                        ui.label(RichText::new(&entry.message).monospace().size(11.0).color(TEXT_PRIMARY));
                    });
                }
            });
    }

    fn draw_profiler(&mut self, ui: &mut Ui, engine: &FornaxEngine, gpu_info: &GpuInfo) {
        let st = engine.last_render_stats;
        ui.horizontal(|ui| {
            metric_chip(ui, "FPS", &format!("{:.1}", self.fps_smooth), ACCENT_GREEN);
            metric_chip(ui, "FRAME", &format!("{:.2} ms", self.frame_ms_smooth), ACCENT_CYAN);
            metric_chip(ui, "DRAWS", &format!("{}", st.draw_calls), ACCENT_AMBER);
            metric_chip(ui, "TRIS", &format!("{}", st.triangles), TEXT_PRIMARY);
            metric_chip(ui, "MESHLETS", &format!("{}", st.meshlets_total), TEXT_PRIMARY);
            metric_chip(ui, "ENTITIES", &format!("{}", engine.world.entity_count()), TEXT_PRIMARY);
            metric_chip(ui, "BODIES", &format!("{}", engine.physics.bodies.len()), ACCENT_GREEN);
            metric_chip(
                ui,
                "GPU MDI",
                if st.gpu_mdi_active { "ACTIVE" } else { "FALLBACK" },
                if st.gpu_mdi_active { ACCENT_CYAN } else { ACCENT_AMBER },
            );
            ui.label(RichText::new(format!("{} ({})", gpu_info.name, gpu_info.backend)).size(11.0).color(TEXT_MUTED));
        });

        ui.add_space(6.0);

        // Live Frame-Time Sparkline
        let mut history = Vec::with_capacity(240);
        engine.profiler.frame_history_ordered(&mut history);
        let desired = EguiVec2::new(ui.available_width(), (ui.available_height() - 6.0).max(56.0));
        let (rect, _) = ui.allocate_exact_size(desired, Sense::hover());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 4.0, BG_DEEP);
        painter.rect_stroke(rect, 4.0, Stroke::new(1.0, BORDER_SUBTLE), egui::StrokeKind::Inside);

        let max_ms = 33.3f32;
        // 60 FPS (16.67ms) reference line
        let y_60 = rect.max.y - (16.67 / max_ms) * rect.height();
        painter.line_segment(
            [Pos2::new(rect.min.x, y_60), Pos2::new(rect.max.x, y_60)],
            Stroke::new(1.0, Color32::from_rgba_unmultiplied(34, 197, 94, 80)),
        );
        painter.text(
            Pos2::new(rect.min.x + 6.0, y_60 - 11.0),
            egui::Align2::LEFT_TOP,
            "16.6 ms (60 FPS)",
            FontId::monospace(10.0),
            Color32::from_rgba_unmultiplied(34, 197, 94, 170),
        );

        if history.len() >= 2 {
            let n = history.len();
            let pts: Vec<Pos2> = history
                .iter()
                .enumerate()
                .map(|(i, &ms)| {
                    let x = rect.min.x + (i as f32 / (n - 1) as f32) * rect.width();
                    let y = rect.max.y - (ms / max_ms).clamp(0.0, 1.0) * (rect.height() - 4.0) - 2.0;
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(egui::Shape::line(pts, Stroke::new(1.8, ACCENT_CYAN)));
        }
    }

    fn draw_center_viewport(
        &mut self,
        ui: &mut Ui,
        engine: &mut FornaxEngine,
        mesh_lib: &MeshLibrary,
        viewport_tex_id: TextureId,
        dt: f32,
        actions: &mut IdeActions,
    ) {
        let rect = ui.available_rect_before_wrap();
        self.viewport_rect = rect;

        let ppp = ui.ctx().pixels_per_point();
        let target_w = ((rect.width() * ppp).round() as u32).max(64);
        let target_h = ((rect.height() * ppp).round() as u32).max(64);
        actions.viewport_desired_px = Some((target_w, target_h));

        // 1. Paint live 3D PBR/GI offscreen texture filling exact center pane
        let response = ui.allocate_rect(rect, Sense::click_and_drag());
        self.viewport_hovered = response.hovered();
        ui.painter().image(
            viewport_tex_id,
            rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            Color32::WHITE,
        );

        // 2. Interactive 3D Gizmos + Selection Wireframe Box
        let (gizmo_consumed, gizmo_modified) = draw_and_interact_gizmo(
            ui,
            rect,
            engine,
            mesh_lib,
            self.selected,
            self.gizmo_mode,
            &mut self.gizmo,
        );
        if gizmo_modified {
            propagate_transforms(&mut engine.world);
            if !engine.playing {
                engine.rebuild_physics_from_world(mesh_lib);
            }
        }

        // 3. Viewport Camera Controls (RMB+WASD Fly, MMB / Alt+LMB Orbit, Scroll Zoom) & LMB Picking
        let (
            pointer_pos,
            pointer_delta,
            scroll_y,
            lmb_pressed,
            lmb_released,
            lmb_down,
            rmb_down,
            mmb_down,
            alt_down,
            shift_down,
            w,
            a,
            s,
            d,
            q,
            e,
        ) = ui.input(|i| {
            (
                i.pointer.interact_pos(),
                i.pointer.delta(),
                i.smooth_scroll_delta.y,
                i.pointer.primary_pressed(),
                i.pointer.primary_released(),
                i.pointer.primary_down(),
                i.pointer.secondary_down(),
                i.pointer.middle_down(),
                i.modifiers.alt,
                i.modifiers.shift,
                i.key_down(egui::Key::W),
                i.key_down(egui::Key::A),
                i.key_down(egui::Key::S),
                i.key_down(egui::Key::D),
                i.key_down(egui::Key::Q),
                i.key_down(egui::Key::E),
            )
        });

        // Begin/end fly look (RMB) & orbit (MMB or Alt+LMB)
        if !rmb_down {
            self.fly_look_active = false;
        } else if self.viewport_hovered {
            self.fly_look_active = true;
        }
        if !(mmb_down || (alt_down && lmb_down)) {
            self.orbit_active = false;
        } else if self.viewport_hovered && !gizmo_consumed {
            self.orbit_active = true;
        }

        if self.fly_look_active {
            engine.camera.yaw += pointer_delta.x * 0.0045;
            engine.camera.pitch = (engine.camera.pitch - pointer_delta.y * 0.0045).clamp(-1.48, 1.48);

            let speed = if shift_down { self.fly_speed * 2.4 } else { self.fly_speed };
            let fwd = engine.camera.forward();
            let right = engine.camera.right();
            let mut mv = Vec3::ZERO;
            if w {
                mv += fwd;
            }
            if s {
                mv -= fwd;
            }
            if d {
                mv += right;
            }
            if a {
                mv -= right;
            }
            if e {
                mv += Vec3::UP;
            }
            if q {
                mv -= Vec3::UP;
            }
            if mv.length_squared() > 1e-5 {
                engine.camera.position += mv.normalize() * speed * dt;
            }
        } else if self.orbit_active {
            if let Some(sel) = self.selected
                && let Some(g) = engine.world.get::<GlobalTransform>(sel)
            {
                self.orbit_target = g.transform.translation;
            }
            let dist = (engine.camera.position - self.orbit_target).length().max(1.5);
            engine.camera.yaw += pointer_delta.x * 0.0055;
            engine.camera.pitch = (engine.camera.pitch - pointer_delta.y * 0.0055).clamp(-1.45, 1.45);
            engine.camera.position = self.orbit_target - engine.camera.forward() * dist;
        }

        // Scroll zoom when hovering viewport
        if self.viewport_hovered && scroll_y.abs() > 0.01 {
            let fwd = engine.camera.forward();
            engine.camera.position += fwd * (scroll_y * 0.018);
        }

        // LMB Click Raycast Picking (only if click-and-release without drag and not touching gizmo!)
        if lmb_pressed && self.viewport_hovered && !gizmo_consumed && !alt_down {
            self.lmb_press_pos = pointer_pos;
        }
        if lmb_released
            && let Some(start_p) = self.lmb_press_pos.take()
            && let Some(end_p) = pointer_pos
            && start_p.distance(end_p) < 5.0
            && rect.contains(end_p)
            && !gizmo_consumed
        {
            let uv = Vec2::new(
                (end_p.x - rect.min.x) / rect.width().max(1.0),
                (end_p.y - rect.min.y) / rect.height().max(1.0),
            );
            let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
            let ray = engine.camera.screen_uv_to_ray(uv, aspect);
            let picked = engine.pick_entity(&ray, mesh_lib).map(|(e, _)| e);
            self.select_entity(engine, picked);
        }

        // 4. Compact Floating Viewport Overlay Pill (Top-Right) & Controls Hint (Bottom-Left)
        let pill_area = Rect::from_min_size(
            Pos2::new(rect.max.x - 294.0, rect.min.y + 10.0),
            EguiVec2::new(284.0, 28.0),
        );
        ui.scope_builder(egui::UiBuilder::new().max_rect(pill_area), |ui| {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(13, 16, 23, 205))
                .stroke(Stroke::new(1.0, BORDER_SUBTLE))
                .corner_radius(6.0)
                .inner_margin(Margin::symmetric(8, 3))
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let mode_lbl = if engine.playing { "PLAY" } else { "EDIT" };
                        let mode_col = if engine.playing { ACCENT_GREEN } else { ACCENT_AMBER };
                        ui.label(RichText::new(mode_lbl).strong().size(10.5).color(mode_col));
                        ui.separator();
                        egui::ComboBox::from_id_salt("vp_shading")
                            .width(92.0)
                            .selected_text(engine.settings.debug_mode.label())
                            .show_ui(ui, |ui| {
                                for m in [
                                    DebugViewMode::LitPbr,
                                    DebugViewMode::WorldNormals,
                                    DebugViewMode::GtaoOcclusion,
                                    DebugViewMode::RadianceGi,
                                    DebugViewMode::MeshletClusters,
                                    DebugViewMode::ShadowCascades,
                                ] {
                                    ui.selectable_value(&mut engine.settings.debug_mode, m, m.label());
                                }
                            });
                        ui.separator();
                        let grid_on = engine.settings.show_editor_grid;
                        if ui
                            .selectable_label(grid_on, RichText::new("Grid").size(11.0))
                            .clicked()
                        {
                            engine.settings.show_editor_grid = !grid_on;
                        }
                    });
                });
        });

        let hint_pos = Pos2::new(rect.min.x + 12.0, rect.max.y - 24.0);
        let hint_text = if engine.playing {
            "RMB+WASD: Fly   |   Space: Launch Physics Orb   |   Stop: Instant Rewind"
        } else {
            "LMB: Pick   |   RMB+WASD: Fly   |   MMB/Alt+LMB: Orbit   |   Scroll: Zoom   |   Q/W/E/R: Gizmos   |   F: Focus"
        };
        let painter = ui.painter().with_clip_rect(rect);
        let galley = painter.layout_no_wrap(
            hint_text.into(),
            FontId::proportional(11.0),
            Color32::from_rgba_unmultiplied(220, 228, 242, 200),
        );
        let bg_r = Rect::from_min_size(
            Pos2::new(hint_pos.x - 6.0, hint_pos.y - 3.0),
            EguiVec2::new(galley.size().x + 12.0, galley.size().y + 6.0),
        );
        painter.rect_filled(bg_r, 4.0, Color32::from_rgba_unmultiplied(13, 16, 23, 175));
        painter.galley(hint_pos, galley, Color32::WHITE);
    }

    fn draw_modals(&mut self, ctx: &egui::Context, engine: &mut FornaxEngine) {
        if self.show_save_modal {
            let mut open = self.show_save_modal;
            egui::Window::new("Save Scene (.fxscene)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, EguiVec2::ZERO)
                .show(ctx, |ui| {
                    ui.label("Scene Name:");
                    ui.text_edit_singleline(&mut engine.scene_name);
                    ui.add_space(4.0);
                    ui.label("Output File Path:");
                    ui.text_edit_singleline(&mut self.save_path_input);
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(RichText::new("Save Scene").color(Color32::BLACK))
                                    .fill(ACCENT_AMBER),
                            )
                            .clicked()
                        {
                            let doc = export_scene_document(engine, engine.scene_name.clone());
                            match doc.save_file(&self.save_path_input) {
                                Ok(()) => {
                                    self.refresh_saved_scenes();
                                    self.toast(format!("Saved {}", self.save_path_input));
                                    self.show_save_modal = false;
                                }
                                Err(e) => self.toast(format!("Save error: {e}")),
                            }
                        }
                        if ui.button("Cancel").clicked() {
                            self.show_save_modal = false;
                        }
                    });
                });
            if !open {
                self.show_save_modal = false;
            }
        }

        if self.show_export_modal {
            let mut open = self.show_export_modal;
            egui::Window::new("Export Standalone App / Game (.exe)")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .default_width(420.0)
                .anchor(egui::Align2::CENTER_CENTER, EguiVec2::ZERO)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new(
                            "Packages your live 3D scene, PBR materials, physics, lights, and FornaxScript (.fx) logic into a self-contained standalone Windows executable!",
                        )
                        .size(11.5)
                        .color(TEXT_MUTED),
                    );
                    ui.add_space(8.0);
                    ui.label("Application Name:");
                    if ui.text_edit_singleline(&mut self.export_app_name).changed() {
                        let safe = sanitize_app_name(&self.export_app_name);
                        self.export_dir_input = format!("exports/{safe}");
                    }
                    ui.add_space(4.0);
                    ui.label("Export Output Folder:");
                    ui.text_edit_singleline(&mut self.export_dir_input);
                    ui.add_space(8.0);

                    if let Some(res) = &self.export_result {
                        match res {
                            Ok(msg) => {
                                ui.label(RichText::new(msg).color(ACCENT_GREEN).size(11.5));
                            }
                            Err(err) => {
                                ui.label(RichText::new(err).color(ACCENT_RED).size(11.5));
                            }
                        }
                        ui.add_space(6.0);
                    }

                    ui.horizontal(|ui| {
                        if ui
                            .add(
                                egui::Button::new(
                                    RichText::new("Export Standalone .exe")
                                        .strong()
                                        .color(Color32::BLACK),
                                )
                                .fill(ACCENT_AMBER),
                            )
                            .clicked()
                        {
                            let out_dir = PathBuf::from(&self.export_dir_input);
                            match export_standalone_app(engine, &self.export_app_name, &out_dir) {
                                Ok(sum) => {
                                    let msg = format!(
                                        "Exported {} ({} entities) -> {}",
                                        sum.exe_path.display(),
                                        sum.entity_count,
                                        sum.scene_path.display()
                                    );
                                    engine.logs.push(LogLevel::Info, "export", msg.clone());
                                    self.toast("Standalone app exported!");
                                    self.export_result = Some(Ok(msg));
                                }
                                Err(err) => {
                                    self.export_result = Some(Err(err));
                                }
                            }
                        }
                        if ui.button("Close").clicked() {
                            self.show_export_modal = false;
                        }
                    });
                });
            if !open {
                self.show_export_modal = false;
            }
        }
    }

    fn draw_toast(&self, ctx: &egui::Context) {
        if let Some((msg, _)) = &self.toast_msg {
            egui::Area::new(egui::Id::unique("fornax_toast"))
                .anchor(egui::Align2::RIGHT_BOTTOM, EguiVec2::new(-16.0, -16.0))
                .interactable(false)
                .show(ctx, |ui| {
                    Frame::NONE
                        .fill(Color32::from_rgba_unmultiplied(18, 24, 36, 235))
                        .stroke(Stroke::new(1.0, ACCENT_AMBER))
                        .corner_radius(6.0)
                        .inner_margin(Margin::symmetric(12, 7))
                        .show(ui, |ui| {
                            ui.label(RichText::new(msg).size(12.0).color(TEXT_PRIMARY));
                        });
                });
        }
    }

    fn quick_save_scene(&mut self, engine: &mut FornaxEngine) {
        let stem = sanitize_app_name(&engine.scene_name).to_lowercase();
        let path = format!("scenes/{stem}.fxscene");
        let doc = export_scene_document(engine, engine.scene_name.clone());
        match doc.save_file(&path) {
            Ok(()) => {
                self.refresh_saved_scenes();
                engine.logs.push(LogLevel::Info, "scene", format!("Saved scene to {path}"));
                self.toast(format!("Saved {path}"));
            }
            Err(e) => self.toast(format!("Save failed: {e}")),
        }
    }

    fn spawn_at_camera_focus(
        &mut self,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
        kind: MeshKind,
    ) -> Entity {
        let pos = engine.camera.position + engine.camera.forward() * 5.0;
        let clamped_pos = Vec3::new(pos.x, pos.y.max(0.6), pos.z);
        let idx = engine.world.entity_count();
        let e = engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            kind,
            format!("{}_{idx}", kind.key()),
            Transform::from_translation(clamped_pos),
            PbrMaterial::dielectric("NewMaterial", Color::rgb(0.82, 0.84, 0.88), 0.32),
        );
        self.select_entity(engine, Some(e));
        self.toast(format!("Created {}", kind.label()));
        e
    }

    fn spawn_point_light(
        &mut self,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
    ) -> Entity {
        let pos = engine.camera.position + engine.camera.forward() * 4.5;
        let e = engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Sphere,
            format!("PointLight_{}", engine.world.entity_count()),
            Transform::from_translation(Vec3::new(pos.x, pos.y.max(1.2), pos.z))
                .with_scale(Vec3::splat(0.28)),
            PbrMaterial::emissive("LightBulb", Color::rgb(1.0, 0.72, 0.28), 8.5),
        );
        engine.world.insert(
            e,
            PointLightComponent {
                color: Color::rgb(1.0, 0.76, 0.35),
                intensity: 24.0,
                radius: 16.0,
            },
        );
        self.toast("Created Point Light");
        e
    }

    fn spawn_scripted_orb(
        &mut self,
        engine: &mut FornaxEngine,
        renderer: &mut FornaxRenderer,
        mesh_lib: &MeshLibrary,
    ) -> Entity {
        let pos = engine.camera.position + engine.camera.forward() * 5.0;
        let e = engine.spawn_entity_primitive(
            renderer,
            mesh_lib,
            MeshKind::Sphere,
            format!("ScriptOrb_{}", engine.world.entity_count()),
            Transform::from_translation(Vec3::new(pos.x, pos.y.max(1.8), pos.z))
                .with_scale(Vec3::splat(0.42)),
            PbrMaterial::emissive("ScriptOrbGlow", Color::rgb(0.16, 0.85, 1.0), 8.5),
        );
        let script = format!(
            "fn on_update() {{\n    let a = time * 1.1;\n    set_pos({:.2} + cos(a) * 2.0, {:.2} + sin(time * 2.4) * 0.45, {:.2} + sin(a) * 2.0);\n}}\n",
            pos.x,
            pos.y.max(1.8),
            pos.z
        );
        engine.world.insert(e, ScriptComponent::new(script));
        self.toast("Created Scripted Orb");
        e
    }
}

fn axis_drag(ui: &mut Ui, label: &str, value: &mut f32, speed: f32, color: Color32) -> bool {
    ui.label(RichText::new(label).strong().size(11.0).color(color));
    ui.add(egui::DragValue::new(value).speed(speed).max_decimals(2)).changed()
}

fn metric_chip(ui: &mut Ui, label: &str, value: &str, color: Color32) {
    Frame::NONE
        .fill(BG_CARD)
        .stroke(Stroke::new(1.0, BORDER_SUBTLE))
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new(label).size(9.5).color(TEXT_MUTED));
                ui.label(RichText::new(value).monospace().strong().size(11.5).color(color));
            });
        });
}
