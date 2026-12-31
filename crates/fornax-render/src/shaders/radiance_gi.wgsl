// Fornax Engine — Screen-Space Radiance Cascades / Multi-Interval Indirect Diffuse GI Compute Shader
// Evaluates near-field high-spatial and far-field broad-angle indirect diffuse bounces from
// previous-frame HDR radiance + current G-Buffer depth/normals with zero-noise stability.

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
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var normal_tex: texture_2d<f32>;
@group(0) @binding(3) var prev_hdr_tex: texture_2d<f32>;
@group(0) @binding(4) var out_gi: texture_storage_2d<rgba16float, write>;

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
    let dims = textureDimensions(out_gi);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let full_dims = textureDimensions(depth_tex);
    let scale = vec2<f32>(full_dims) / vec2<f32>(dims);
    let full_px = min(vec2<i32>(vec2<f32>(gid.xy) * scale + 0.5), vec2<i32>(full_dims) - vec2<i32>(1));
    let depth = textureLoad(depth_tex, full_px, 0);

    if (depth >= 0.99995) {
        textureStore(out_gi, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let uv = (vec2<f32>(full_px) + 0.5) / vec2<f32>(full_dims);
    let world_p = reconstruct_world(uv, depth);
    let world_n = normalize(textureLoad(normal_tex, full_px, 0).xyz);
    let jitter = ign(vec2<f32>(gid.xy));

    // Dual-interval Radiance Cascade sampling:
    // Cascade 0 (short range: 12..48px) captures crisp emissive/albedo color bleeding.
    // Cascade 1 (medium range: 52..160px) captures wide indirect room/courtyard bounce.
    var accum_rad = vec3<f32>(0.0);
    var weight_sum = 0.001;
    let rays = 8;

    for (var r: i32 = 0; r < rays; r = r + 1) {
        let ang = (f32(r) + jitter) * (6.2831853 / f32(rays));
        let dir2 = vec2<f32>(cos(ang), sin(ang));

        for (var c: i32 = 0; c < 3; c = c + 1) {
            let rad_px = select(select(18.0, 56.0, c == 1), 135.0, c == 2) * (0.75 + 0.5 * jitter);
            let s_px = vec2<i32>(vec2<f32>(full_px) + dir2 * rad_px);
            if (s_px.x < 0 || s_px.y < 0 || s_px.x >= i32(full_dims.x) || s_px.y >= i32(full_dims.y)) {
                continue;
            }
            let s_depth = textureLoad(depth_tex, s_px, 0);
            if (s_depth >= 0.99995) {
                continue;
            }
            let s_uv = (vec2<f32>(s_px) + 0.5) / vec2<f32>(full_dims);
            let s_world = reconstruct_world(s_uv, s_depth);
            let to_s = s_world - world_p;
            let dist = length(to_s);
            if (dist < 0.08 || dist > 14.0) {
                continue;
            }
            let l_dir = to_s / dist;
            let ndotl = max(dot(world_n, l_dir), 0.0);
            if (ndotl <= 0.02) {
                continue;
            }
            let s_n = normalize(textureLoad(normal_tex, s_px, 0).xyz);
            let back_facing = max(dot(s_n, -l_dir), 0.12);
            let raw_rad = max(textureLoad(prev_hdr_tex, s_px, 0).rgb, vec3<f32>(0.0));
            // Soft energy-conserving compression prevents multi-frame feedback blowout
            let radiance = raw_rad / (vec3<f32>(1.0) + raw_rad * 0.65);
            let atten = 1.0 / (1.0 + dist * dist * 0.35);
            let w = ndotl * back_facing * atten;
            accum_rad = accum_rad + radiance * w;
            weight_sum = weight_sum + w;
        }
    }

    let gi = (accum_rad / max(weight_sum + 1.25, 1.25)) * frame.fog_params.w * 0.62;
    textureStore(out_gi, vec2<i32>(gid.xy), vec4<f32>(gi, 1.0));
}
