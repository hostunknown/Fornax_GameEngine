use egui::{Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};
use fornax_ecs::{Entity, GlobalTransform, LocalTransform};
use fornax_engine::{FornaxEngine, MeshLibrary, MeshRenderer};
use fornax_math::{Quat, Vec3, TAU};
use fornax_render::Camera;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GizmoMode {
    Select,
    Move,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub const fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
        }
    }

    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Select => "Q",
            Self::Move => "W",
            Self::Rotate => "E",
            Self::Scale => "R",
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GizmoAxis {
    X,
    Y,
    Z,
}

impl GizmoAxis {
    const ALL: [Self; 3] = [Self::X, Self::Y, Self::Z];

    const fn unit_vec(self) -> Vec3 {
        match self {
            Self::X => Vec3::X,
            Self::Y => Vec3::Y,
            Self::Z => Vec3::Z,
        }
    }

    const fn color(self, active: bool) -> Color32 {
        if active {
            return Color32::from_rgb(255, 226, 110);
        }
        match self {
            Self::X => Color32::from_rgb(240, 82, 82),
            Self::Y => Color32::from_rgb(76, 214, 118),
            Self::Z => Color32::from_rgb(76, 154, 245),
        }
    }
}

#[derive(Default)]
pub struct GizmoState {
    pub active_axis: Option<GizmoAxis>,
    pub drag_start_mouse: Pos2,
    pub start_pos: Vec3,
    pub start_rot: Quat,
    pub start_scale: Vec3,
    pub snap_enabled: bool,
    pub snap_step: f32,
}

impl GizmoState {
    pub fn new() -> Self {
        Self { snap_enabled: false, snap_step: 0.25, ..Self::default() }
    }
}

fn project(cam: &Camera, aspect: f32, rect: Rect, world: Vec3) -> Option<Pos2> {
    let (uv, depth) = cam.project_world_to_uv(world, aspect)?;
    if depth <= 0.0 {
        return None;
    }
    Some(Pos2::new(rect.min.x + uv.x * rect.width(), rect.min.y + uv.y * rect.height()))
}

fn dist_point_to_segment(p: Pos2, a: Pos2, b: Pos2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-4 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

/// Draws the 3D wireframe bounding box & interactive Move/Rotate/Scale gizmo over the viewport.
/// Returns `(consumed_pointer, transform_modified)`.
#[allow(clippy::too_many_arguments)]
pub fn draw_and_interact_gizmo(
    ui: &egui::Ui,
    viewport_rect: Rect,
    engine: &mut FornaxEngine,
    mesh_lib: &MeshLibrary,
    selected: Option<Entity>,
    mode: GizmoMode,
    gizmo: &mut GizmoState,
) -> (bool, bool) {
    let Some(entity) = selected else {
        gizmo.active_axis = None;
        return (false, false);
    };
    if !engine.world.is_alive(entity) {
        gizmo.active_axis = None;
        return (false, false);
    }

    let aspect = (viewport_rect.width() / viewport_rect.height().max(1.0)).max(0.1);
    let painter = ui.painter().with_clip_rect(viewport_rect);

    // 1. Draw subtle amber oriented wireframe bounding box for the selected entity.
    if let (Some(global), Some(mr)) = (
        engine.world.get::<GlobalTransform>(entity),
        engine.world.get::<MeshRenderer>(entity),
    ) {
        let aabb = mesh_lib.local_aabb_by_id(mr.mesh);
        let tf = global.transform;
        let corners_local = [
            Vec3::new(aabb.min.x, aabb.min.y, aabb.min.z),
            Vec3::new(aabb.max.x, aabb.min.y, aabb.min.z),
            Vec3::new(aabb.max.x, aabb.max.y, aabb.min.z),
            Vec3::new(aabb.min.x, aabb.max.y, aabb.min.z),
            Vec3::new(aabb.min.x, aabb.min.y, aabb.max.z),
            Vec3::new(aabb.max.x, aabb.min.y, aabb.max.z),
            Vec3::new(aabb.max.x, aabb.max.y, aabb.max.z),
            Vec3::new(aabb.min.x, aabb.max.y, aabb.max.z),
        ];
        let projected: [Option<Pos2>; 8] =
            core::array::from_fn(|i| project(&engine.camera, aspect, viewport_rect, tf.transform_point(corners_local[i])));
        const EDGES: [(usize, usize); 12] = [
            (0, 1), (1, 2), (2, 3), (3, 0),
            (4, 5), (5, 6), (6, 7), (7, 4),
            (0, 4), (1, 5), (2, 6), (3, 7),
        ];
        let box_stroke = Stroke::new(1.3, Color32::from_rgba_unmultiplied(245, 166, 35, 165));
        for (a, b) in EDGES {
            if let (Some(pa), Some(pb)) = (projected[a], projected[b]) {
                painter.line_segment([pa, pb], box_stroke);
            }
        }
    }

    if mode == GizmoMode::Select {
        gizmo.active_axis = None;
        return (false, false);
    }

    let Some(local_tf) = engine.world.get::<LocalTransform>(entity).copied() else {
        return (false, false);
    };
    let origin = local_tf.0.translation;
    let Some(origin_2d) = project(&engine.camera, aspect, viewport_rect, origin) else {
        gizmo.active_axis = None;
        return (false, false);
    };

    // Scale gizmo smoothly by distance so handles remain consistent screen size (~18% of camera distance).
    let cam_dist = (origin - engine.camera.position).length().max(1.0);
    let gizmo_len = cam_dist * 0.16;

    let (pointer_pos, primary_down, primary_pressed) = ui.input(|i| {
        (
            i.pointer.interact_pos(),
            i.pointer.primary_down(),
            i.pointer.primary_pressed(),
        )
    });

    let mut hovered_axis: Option<GizmoAxis> = None;
    let mut axis_tips: [(GizmoAxis, Option<Pos2>); 3] = [
        (GizmoAxis::X, None),
        (GizmoAxis::Y, None),
        (GizmoAxis::Z, None),
    ];

    for (idx, axis) in GizmoAxis::ALL.iter().enumerate() {
        let tip_w = origin + axis.unit_vec() * gizmo_len;
        axis_tips[idx].1 = project(&engine.camera, aspect, viewport_rect, tip_w);
    }

    // Hover detection
    if let Some(mpos) = pointer_pos
        && viewport_rect.contains(mpos)
        && gizmo.active_axis.is_none()
    {
        let mut best_d = 14.0f32;
        if mode == GizmoMode::Rotate {
            for axis in GizmoAxis::ALL {
                let (u_ax, v_ax) = match axis {
                    GizmoAxis::X => (Vec3::Y, Vec3::Z),
                    GizmoAxis::Y => (Vec3::X, Vec3::Z),
                    GizmoAxis::Z => (Vec3::X, Vec3::Y),
                };
                let segs = 28usize;
                for s in 0..segs {
                    let a0 = (s as f32 / segs as f32) * TAU;
                    let a1 = ((s + 1) as f32 / segs as f32) * TAU;
                    let p0 = origin + (u_ax * a0.cos() + v_ax * a0.sin()) * (gizmo_len * 0.9);
                    let p1 = origin + (u_ax * a1.cos() + v_ax * a1.sin()) * (gizmo_len * 0.9);
                    if let (Some(s0), Some(s1)) = (
                        project(&engine.camera, aspect, viewport_rect, p0),
                        project(&engine.camera, aspect, viewport_rect, p1),
                    ) {
                        let d = dist_point_to_segment(mpos, s0, s1);
                        if d < best_d {
                            best_d = d;
                            hovered_axis = Some(axis);
                        }
                    }
                }
            }
        } else {
            for (axis, tip_opt) in axis_tips {
                if let Some(tip) = tip_opt {
                    let d = dist_point_to_segment(mpos, origin_2d, tip);
                    if d < best_d {
                        best_d = d;
                        hovered_axis = Some(axis);
                    }
                }
            }
        }
    }

    // Begin / Update / End Drag
    let mut modified = false;
    if primary_pressed
        && let Some(ax) = hovered_axis
        && let Some(mpos) = pointer_pos
    {
        gizmo.active_axis = Some(ax);
        gizmo.drag_start_mouse = mpos;
        gizmo.start_pos = local_tf.0.translation;
        gizmo.start_rot = local_tf.0.rotation;
        gizmo.start_scale = local_tf.0.scale;
    }

    if !primary_down {
        gizmo.active_axis = None;
    }

    if let (Some(active_ax), Some(mpos)) = (gizmo.active_axis, pointer_pos) {
        let delta_px = mpos - gizmo.drag_start_mouse;
        let axis_vec = active_ax.unit_vec();
        match mode {
            GizmoMode::Move => {
                if let Some(tip_2d) = project(
                    &engine.camera,
                    aspect,
                    viewport_rect,
                    gizmo.start_pos + axis_vec * gizmo_len,
                ) && let Some(start_2d) =
                    project(&engine.camera, aspect, viewport_rect, gizmo.start_pos)
                {
                    let screen_axis = tip_2d - start_2d;
                    let screen_len = screen_axis.length().max(1.0);
                    let screen_dir = screen_axis / screen_len;
                    let proj_px = delta_px.dot(screen_dir);
                    let mut world_delta = (proj_px / screen_len) * gizmo_len;
                    if gizmo.snap_enabled && gizmo.snap_step > 1e-4 {
                        world_delta = (world_delta / gizmo.snap_step).round() * gizmo.snap_step;
                    }
                    if let Some(tf) = engine.world.get_mut::<LocalTransform>(entity) {
                        tf.0.translation = gizmo.start_pos + axis_vec * world_delta;
                        modified = true;
                    }
                }
            }
            GizmoMode::Rotate => {
                let mut angle = (delta_px.x - delta_px.y) * 0.012;
                if gizmo.snap_enabled {
                    let step = 15.0f32.to_radians();
                    angle = (angle / step).round() * step;
                }
                let dq = Quat::from_axis_angle(axis_vec, angle);
                if let Some(tf) = engine.world.get_mut::<LocalTransform>(entity) {
                    tf.0.rotation = (dq * gizmo.start_rot).normalize();
                    modified = true;
                }
            }
            GizmoMode::Scale => {
                if let Some(tip_2d) = project(
                    &engine.camera,
                    aspect,
                    viewport_rect,
                    gizmo.start_pos + axis_vec * gizmo_len,
                ) && let Some(start_2d) =
                    project(&engine.camera, aspect, viewport_rect, gizmo.start_pos)
                {
                    let screen_axis = tip_2d - start_2d;
                    let screen_len = screen_axis.length().max(1.0);
                    let proj_px = delta_px.dot(screen_axis / screen_len);
                    let mut delta_s = (proj_px / screen_len) * 1.6;
                    if gizmo.snap_enabled {
                        delta_s = (delta_s / 0.1).round() * 0.1;
                    }
                    if let Some(tf) = engine.world.get_mut::<LocalTransform>(entity) {
                        let mut sc = gizmo.start_scale;
                        match active_ax {
                            GizmoAxis::X => sc.x = (sc.x + delta_s).max(0.05),
                            GizmoAxis::Y => sc.y = (sc.y + delta_s).max(0.05),
                            GizmoAxis::Z => sc.z = (sc.z + delta_s).max(0.05),
                        }
                        tf.0.scale = sc;
                        modified = true;
                    }
                }
            }
            GizmoMode::Select => {}
        }
    }

    // 2. Render Gizmo visual handles cleanly
    let highlight = gizmo.active_axis.or(hovered_axis);
    match mode {
        GizmoMode::Move | GizmoMode::Scale => {
            for (axis, tip_opt) in axis_tips {
                let Some(tip) = tip_opt else { continue };
                let is_hi = highlight == Some(axis);
                let col = axis.color(is_hi);
                let width = if is_hi { 3.4 } else { 2.4 };
                painter.line_segment([origin_2d, tip], Stroke::new(width, col));

                let dir = (tip - origin_2d).normalized();
                let perp = EguiVec2::new(-dir.y, dir.x);
                if mode == GizmoMode::Move {
                    let base = tip - dir * 13.0;
                    let tri = vec![tip + dir * 2.0, base + perp * 5.2, base - perp * 5.2];
                    painter.add(egui::Shape::convex_polygon(tri, col, Stroke::NONE));
                } else {
                    let r = Rect::from_center_size(tip, EguiVec2::splat(if is_hi { 11.0 } else { 9.0 }));
                    painter.rect_filled(r, 2.0, col);
                }

                let label = match axis {
                    GizmoAxis::X => "X",
                    GizmoAxis::Y => "Y",
                    GizmoAxis::Z => "Z",
                };
                painter.text(
                    tip + dir * 12.0,
                    egui::Align2::CENTER_CENTER,
                    label,
                    egui::FontId::proportional(11.0),
                    col,
                );
            }
            painter.circle_filled(origin_2d, 4.5, Color32::WHITE);
            painter.circle_stroke(origin_2d, 5.5, Stroke::new(1.5, Color32::from_rgb(20, 24, 34)));
        }
        GizmoMode::Rotate => {
            for axis in GizmoAxis::ALL {
                let is_hi = highlight == Some(axis);
                let col = axis.color(is_hi);
                let stroke = Stroke::new(if is_hi { 3.2 } else { 2.0 }, col);
                let (u_ax, v_ax) = match axis {
                    GizmoAxis::X => (Vec3::Y, Vec3::Z),
                    GizmoAxis::Y => (Vec3::X, Vec3::Z),
                    GizmoAxis::Z => (Vec3::X, Vec3::Y),
                };
                let segs = 32usize;
                for s in 0..segs {
                    let a0 = (s as f32 / segs as f32) * TAU;
                    let a1 = ((s + 1) as f32 / segs as f32) * TAU;
                    let p0 = origin + (u_ax * a0.cos() + v_ax * a0.sin()) * (gizmo_len * 0.9);
                    let p1 = origin + (u_ax * a1.cos() + v_ax * a1.sin()) * (gizmo_len * 0.9);
                    if let (Some(s0), Some(s1)) = (
                        project(&engine.camera, aspect, viewport_rect, p0),
                        project(&engine.camera, aspect, viewport_rect, p1),
                    ) {
                        painter.line_segment([s0, s1], stroke);
                    }
                }
            }
            painter.circle_filled(origin_2d, 4.0, Color32::WHITE);
        }
        GizmoMode::Select => {}
    }

    let consumed = gizmo.active_axis.is_some() || hovered_axis.is_some();
    (consumed, modified)
}
