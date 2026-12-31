// Fornax Engine — Hardware-Accelerated Single-Draw-Call SDF 2D UI, Brand Emblem & Crisp Font Shader

struct UiUniforms {
    screen_size: vec4<f32>, // width, height, inv_w, inv_h
};

struct UiQuad {
    rect: vec4<f32>,
    uv: vec4<f32>,
    color: vec4<f32>,
    border_color: vec4<f32>,
    params: vec4<f32>, // corner_radius, border_width, mode (0=SDF rect, 1=glyph, 2=logo), softness
};

@group(0) @binding(0) var<uniform> ui: UiUniforms;
@group(0) @binding(1) var<storage, read> quads: array<UiQuad>;
@group(0) @binding(2) var font_tex: texture_2d<f32>;
@group(0) @binding(3) var font_sampler: sampler;
@group(0) @binding(4) var logo_tex: texture_2d<f32>;
@group(0) @binding(5) var logo_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) quad_size: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) quad_idx: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VsOut {
    let q = quads[iid];
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid];
    let px = q.rect.xy + c * q.rect.zw;
    let ndc = vec2<f32>(
        (px.x * ui.screen_size.z) * 2.0 - 1.0,
        1.0 - (px.y * ui.screen_size.w) * 2.0,
    );
    var out: VsOut;
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.local_px = c * q.rect.zw;
    out.quad_size = q.rect.zw;
    out.uv = mix(q.uv.xy, q.uv.zw, c);
    out.quad_idx = iid;
    return out;
}

fn rounded_box_sdf(p: vec2<f32>, half_size: vec2<f32>, radius: f32) -> f32 {
    let q = abs(p) - half_size + vec2<f32>(radius);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - radius;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return pow(max(c, vec3<f32>(0.0)), vec3<f32>(2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let q = quads[in.quad_idx];
    let glyph_alpha = textureSampleLevel(font_tex, font_sampler, in.uv, 0.0).a;
    let logo_sample = textureSampleLevel(logo_tex, logo_sampler, in.uv, 0.0);

    let mode = q.params.z;
    if (mode > 0.5 && mode < 1.5) {
        let a = glyph_alpha * q.color.a;
        if (a < 0.02) {
            discard;
        }
        return vec4<f32>(srgb_to_linear(q.color.rgb), a);
    }

    let half_sz = in.quad_size * 0.5;
    let p = in.local_px - half_sz;
    let r = min(q.params.x, min(half_sz.x, half_sz.y));
    let d = rounded_box_sdf(p, half_sz, r);
    let aa = clamp(0.5 - d, 0.0, 1.0);
    if (aa <= 0.001) {
        discard;
    }

    let border_w = q.params.y;
    if (mode >= 1.5) {
        // Brand Logo Emblem (already uploaded as Rgba8UnormSrgb so logo_sample.rgb is linear!)
        var rgb = logo_sample.rgb;
        if (border_w > 0.05) {
            let border_t = smoothstep(-border_w - 0.5, -border_w + 0.5, d);
            rgb = mix(rgb, srgb_to_linear(q.border_color.rgb), border_t * 0.75);
        }
        return vec4<f32>(rgb, logo_sample.a * aa);
    }

    var col = q.color;
    if (border_w > 0.05) {
        let border_t = smoothstep(-border_w - 0.5, -border_w + 0.5, d);
        col = mix(q.color, q.border_color, border_t * q.border_color.a);
    }
    return vec4<f32>(srgb_to_linear(col.rgb), col.a * aa);
}
