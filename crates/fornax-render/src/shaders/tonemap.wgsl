// Fornax Engine — High-Speed Single-Pass AgX / ACES Filmic Tone Mapping + Fast Edge AA
// Evaluates AgX ONCE per pixel (9x faster than redundant multi-tap tonemapping!).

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
    let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
    v = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.08));
    v = mix(vec3<f32>(luma), v, 1.12);
    return clamp(v, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn tonemap_aces(x: vec3<f32>) -> vec3<f32> {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn fast_luma(c: vec3<f32>) -> f32 {
    let tm = c / (vec3<f32>(1.0) + c);
    return dot(tm, vec3<f32>(0.299, 0.587, 0.114));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let debug_mode = frame.render_flags.x;
    let hdr_c = textureSampleLevel(hdr_tex, lin_sampler, in.uv, 0.0).rgb;
    if (debug_mode != 0u) {
        return vec4<f32>(clamp(hdr_c, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0);
    }

    // Fast pre-tonemap 4-tap luma-guided edge anti-aliasing (ONE AgX pass per pixel!)
    let inv = frame.screen_params.zw;
    let nw = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-inv.x, -inv.y), 0.0).rgb;
    let ne = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( inv.x, -inv.y), 0.0).rgb;
    let sw = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>(-inv.x,  inv.y), 0.0).rgb;
    let se = textureSampleLevel(hdr_tex, lin_sampler, in.uv + vec2<f32>( inv.x,  inv.y), 0.0).rgb;

    let lm = fast_luma(hdr_c);
    let lnw = fast_luma(nw);
    let lne = fast_luma(ne);
    let lsw = fast_luma(sw);
    let lse = fast_luma(se);
    let lmin = min(lm, min(min(lnw, lne), min(lsw, lse)));
    let lmax = max(lm, max(max(lnw, lne), max(lsw, lse)));

    var hdr = hdr_c;
    if ((lmax - lmin) > max(0.04, lmax * 0.14)) {
        var dir = vec2<f32>(-((lnw + lne) - (lsw + lse)), ((lnw + lsw) - (lne + lse)));
        let dir_red = max((lnw + lne + lsw + lse) * 0.03125, 1.0 / 128.0);
        let rcp = 1.0 / (min(abs(dir.x), abs(dir.y)) + dir_red);
        dir = clamp(dir * rcp, vec2<f32>(-4.0), vec2<f32>(4.0)) * inv;
        let a = textureSampleLevel(hdr_tex, lin_sampler, in.uv + dir * -0.25, 0.0).rgb;
        let b = textureSampleLevel(hdr_tex, lin_sampler, in.uv + dir *  0.25, 0.0).rgb;
        hdr = (hdr_c + a + b) * (1.0 / 3.0);
    }

    let bloom = textureSampleLevel(bloom_tex, lin_sampler, in.uv, 0.0).rgb;
    let combined = (hdr + bloom * 0.20) * frame.fog_params.z;

    let tm_mode = frame.render_flags.y;
    var graded: vec3<f32>;
    if (tm_mode == 1u) {
        graded = tonemap_aces(combined);
    } else if (tm_mode == 2u) {
        graded = clamp(combined / (vec3<f32>(1.0) + combined), vec3<f32>(0.0), vec3<f32>(1.0));
    } else {
        graded = tonemap_agx(combined);
    }

    let centered = in.uv * 2.0 - 1.0;
    let vig = 1.0 - dot(centered, centered) * 0.09;
    graded = graded * clamp(vig, 0.76, 1.0);

    let linear_out = pow(clamp(graded, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    return vec4<f32>(linear_out, 1.0);
}
