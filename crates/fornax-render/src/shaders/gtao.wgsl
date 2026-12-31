// Fornax Engine — Fast Ground-Truth Ambient Occlusion (GTAO) Compute Shader (4 dirs x 3 steps)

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
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var out_ao: texture_storage_2d<rgba16float, write>;

fn reconstruct_world(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, (1.0 - uv.y) * 2.0 - 1.0, depth, 1.0);
    let w = frame.inv_view_proj * ndc;
    return w.xyz / max(w.w, 1e-5);
}

fn ign(pixel: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel, vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_ao);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    if (frame.sky_zenith.w < 0.5) {
        textureStore(out_ao, vec2<i32>(gid.xy), vec4<f32>(1.0));
        return;
    }

    let full_dims = textureDimensions(depth_tex);
    let scale = vec2<f32>(full_dims) / vec2<f32>(dims);
    let full_px = min(vec2<i32>(vec2<f32>(gid.xy) * scale + 0.5), vec2<i32>(full_dims) - vec2<i32>(1));
    let depth = textureLoad(depth_tex, full_px, 0);

    if (depth >= 0.99995) {
        textureStore(out_ao, vec2<i32>(gid.xy), vec4<f32>(1.0));
        return;
    }

    let uv = (vec2<f32>(full_px) + 0.5) / vec2<f32>(full_dims);
    let world_p = reconstruct_world(uv, depth);
    let world_n = normalize(textureLoad(normal_tex, full_px, 0).xyz);
    let cam_dist = length(frame.camera_pos.xyz - world_p);

    let radius_world = 1.6;
    let radius_px = clamp((radius_world / max(cam_dist, 0.5)) * f32(full_dims.y) * 0.5, 5.0, 42.0);
    let jitter = ign(vec2<f32>(gid.xy));

    var occlusion = 0.0;
    let num_dirs = 4;
    let num_steps = 3;

    for (var d: i32 = 0; d < num_dirs; d = d + 1) {
        let angle = (f32(d) + jitter) * (6.2831853 / f32(num_dirs));
        let dir = vec2<f32>(cos(angle), sin(angle));
        var max_h = 0.0;

        for (var s: i32 = 1; s <= num_steps; s = s + 1) {
            let frac = (f32(s) - 0.3 + jitter * 0.3) / f32(num_steps);
            let step_px = vec2<i32>(vec2<f32>(full_px) + dir * (frac * frac * radius_px));
            if (step_px.x < 0 || step_px.y < 0 || step_px.x >= i32(full_dims.x) || step_px.y >= i32(full_dims.y)) {
                continue;
            }
            let s_depth = textureLoad(depth_tex, step_px, 0);
            if (s_depth >= 0.99995) {
                continue;
            }
            let s_uv = (vec2<f32>(step_px) + 0.5) / vec2<f32>(full_dims);
            let s_world = reconstruct_world(s_uv, s_depth);
            let delta = s_world - world_p;
            let dist = length(delta);
            if (dist > 0.02 && dist < radius_world) {
                let elev = dot(delta / dist, world_n) - 0.06;
                let falloff = 1.0 - smoothstep(radius_world * 0.35, radius_world, dist);
                max_h = max(max_h, clamp(elev, 0.0, 1.0) * falloff);
            }
        }
        occlusion = occlusion + max_h;
    }

    let ao = pow(clamp(1.0 - (occlusion / f32(num_dirs)) * 1.12, 0.14, 1.0), 1.3);
    textureStore(out_ao, vec2<i32>(gid.xy), vec4<f32>(ao, ao, ao, 1.0));
}
