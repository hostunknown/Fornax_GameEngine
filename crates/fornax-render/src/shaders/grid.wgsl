// Fornax Studio — Depth-Tested Infinite Anti-Aliased World Editor Grid (Y = 0 plane)

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    screen_params: vec4<f32>,
    render_flags: vec4<u32>,
    frustum_planes: array<vec4<f32>, 6>,
    cascade_splits: vec4<f32>,
    cascade_vp: array<mat4x4<f32>, 3>,
    fog_params: vec4<f32>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32((vid << 1u) & 2u);
    let y = f32(vid & 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, y);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ndc_x = in.uv.x * 2.0 - 1.0;
    let ndc_y = (1.0 - in.uv.y) * 2.0 - 1.0;
    let near_h = frame.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    let far_h  = frame.inv_view_proj * vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    let near_p = near_h.xyz / near_h.w;
    let far_p  = far_h.xyz / far_h.w;

    let denom = far_p.y - near_p.y;
    if (abs(denom) < 1e-6) {
        discard;
    }
    let t = -near_p.y / denom;
    if (t <= 0.0) {
        discard;
    }

    let world = near_p + t * (far_p - near_p);
    let clip = frame.view_proj * vec4<f32>(world, 1.0);
    let grid_z = clip.z / clip.w;
    if (grid_z <= 0.0 || grid_z >= 1.0) {
        discard;
    }

    // Depth test against scene depth buffer (slight bias so grid rests cleanly on y=0 ground)
    let dims = textureDimensions(depth_tex);
    let px = min(vec2<i32>(in.pos.xy), vec2<i32>(dims) - vec2<i32>(1));
    let scene_z = textureLoad(depth_tex, px, 0);
    if (grid_z > scene_z + 0.00025) {
        discard;
    }

    let dist = length(world.xz - frame.camera_pos.xz);
    let fade = clamp(1.0 - dist / 85.0, 0.0, 1.0);
    let fade2 = fade * fade;
    if (fade2 < 0.01) {
        discard;
    }

    // 1m minor grid + 10m major grid + X (red) and Z (blue) world axes
    let coord1 = world.xz;
    let deriv1 = fwidth(coord1);
    let g1 = abs(fract(coord1 - 0.5) - 0.5) / max(deriv1, vec2<f32>(1e-4));
    let line1 = 1.0 - min(min(g1.x, g1.y), 1.0);

    let coord10 = world.xz * 0.1;
    let deriv10 = fwidth(coord10);
    let g10 = abs(fract(coord10 - 0.5) - 0.5) / max(deriv10, vec2<f32>(1e-4));
    let line10 = 1.0 - min(min(g10.x, g10.y), 1.0);

    var color = vec3<f32>(0.24, 0.27, 0.34);
    var alpha = max(line1 * 0.24, line10 * 0.48);

    // Highlight World X axis (Z == 0) in crisp red & World Z axis (X == 0) in crisp blue
    let z_axis_dist = abs(world.x) / max(deriv1.x, 1e-4);
    let x_axis_dist = abs(world.z) / max(deriv1.y, 1e-4);
    if (x_axis_dist < 1.6) {
        color = vec3<f32>(0.92, 0.22, 0.20);
        alpha = max(alpha, (1.0 - x_axis_dist / 1.6) * 0.85);
    }
    if (z_axis_dist < 1.6) {
        color = vec3<f32>(0.20, 0.46, 0.96);
        alpha = max(alpha, (1.0 - z_axis_dist / 1.6) * 0.85);
    }

    alpha = alpha * fade2;
    if (alpha < 0.015) {
        discard;
    }
    return vec4<f32>(color, alpha);
}
