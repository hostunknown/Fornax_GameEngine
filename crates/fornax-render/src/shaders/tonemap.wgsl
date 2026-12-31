// Fornax Engine — HDR Composite + AgX / ACES Filmic Tone Mapping + Luma FXAA + Vignette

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
@group(0) @binding(1) var hdr_tex: texture_2d<f32>;
@group(0) @binding(2) var bloom_tex: texture_2d<f32>;
@group(0) @binding(3) var lin_sampler: sampler;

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

// Troy Sobotka's AgX analytical tone mapper (punchy, hue-preserving highlights!)
fn agx_default_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return  15.5     * x4 * x2
          - 40.14    * x4 * x
          + 31.96    * x4
          - 6.868    * x2 * x
          + 0.4298   * x2
          + 0.1191   * x
          - 0.00232;
}

fn tonemap_agx(col: vec3<f32>) -> vec3<f32> {
    let agx_mat = mat3x3<f32>(
        vec3<f32>(0.84247906, 0.04232824, 0.04237565),
        vec3<f32>(0.07843360, 0.87846864, 0.07843360),
        vec3<f32>(0.07922375, 0.07916613, 0.87914297),
    );
    let agx_mat_inv = mat3x3<f32>(
        vec3<f32>( 1.19687900, -0.05289685, -0.05297163),
        vec3<f32>(-0.09802088,  1.15190313, -0.09804345),
        vec3<f32>(-0.09902974, -0.09896118,  1.15107367),
    );
    var v = agx_mat * max(col, vec3<f32>(1e-5));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_default_contrast(v);
    v = agx_mat_inv * v;
    // Subtle Punchy AgX look (slight saturation & contrast lift)
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.08));
    v = mix(vec3<f32>(luma), v, 1.12);
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn sample_graded(uv: vec2<f32>) -> vec3<f32> {
    let hdr = textureSampleLevel(hdr_tex, lin_sampler, uv, 0.0).rgb;
    let bloom = textureSampleLevel(bloom_tex, lin_sampler, uv, 0.0).rgb;
    let debug_mode = frame.render_flags.x;
    if (debug_mode != 0u) {
        return clamp(hdr, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    let exposure = frame.fog_params.z;
    let combined = (hdr + bloom * 0.22) * exposure;
    let tm_mode = frame.render_flags.y;
    if (tm_mode == 1u) {
        return tonemap_aces(combined);
    } else if (tm_mode == 2u) {
        return clamp(combined / (vec3<f32>(1.0) + combined), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return tonemap_agx(combined);
}

fn luma_of(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let inv = frame.screen_params.zw;

    // Fast Luma-guided FXAA 3.11 edge smoothing in linear post-tonemap space
    let c_m  = sample_graded(in.uv);
    let c_nw = sample_graded(in.uv + vec2<f32>(-inv.x, -inv.y));
    let c_ne = sample_graded(in.uv + vec2<f32>( inv.x, -inv.y));
    let c_sw = sample_graded(in.uv + vec2<f32>(-inv.x,  inv.y));
    let c_se = sample_graded(in.uv + vec2<f32>( inv.x,  inv.y));

    let l_m  = luma_of(c_m);
    let l_nw = luma_of(c_nw);
    let l_ne = luma_of(c_ne);
    let l_sw = luma_of(c_sw);
    let l_se = luma_of(c_se);

    let l_min = min(l_m, min(min(l_nw, l_ne), min(l_sw, l_se)));
    let l_max = max(l_m, max(max(l_nw, l_ne), max(l_sw, l_se)));
    let l_range = l_max - l_min;

    var final_col = c_m;
    if (l_range > max(0.0312, l_max * 0.125)) {
        var dir = vec2<f32>(
            -((l_nw + l_ne) - (l_sw + l_se)),
            ((l_nw + l_sw) - (l_ne + l_se))
        );
        let dir_reduce = max((l_nw + l_ne + l_sw + l_se) * 0.03125, 1.0 / 128.0);
        let rcp_dir_min = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_reduce);
        dir = clamp(dir * rcp_dir_min, vec2<f32>(-6.0), vec2<f32>(6.0)) * inv;

        let rgb_a = 0.5 * (
            sample_graded(in.uv + dir * (1.0 / 3.0 - 0.5)) +
            sample_graded(in.uv + dir * (2.0 / 3.0 - 0.5))
        );
        let rgb_b = rgb_a * 0.5 + 0.25 * (
            sample_graded(in.uv + dir * -0.5) +
            sample_graded(in.uv + dir *  0.5)
        );
        let l_b = luma_of(rgb_b);
        if (l_b < l_min || l_b > l_max) {
            final_col = rgb_a;
        } else {
            final_col = rgb_b;
        }
    }

    // Subtle photographic vignette (disabled in debug modes)
    if (frame.render_flags.x == 0u) {
        let centered = in.uv * 2.0 - 1.0;
        let vig = 1.0 - dot(centered, centered) * 0.12;
        final_col = final_col * clamp(vig, 0.70, 1.0);
        // Convert display-space AgX/ACES sRGB output to linear so the sRGB target encodes ONCE cleanly
        let linear_out = pow(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
        return vec4<f32>(linear_out, 1.0);
    }

    // Debug visualizations are already in linear space for the sRGB render target!
    return vec4<f32>(clamp(final_col, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
}
