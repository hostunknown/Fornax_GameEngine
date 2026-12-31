// Fornax Engine — Multi-Mip Dual-Filter Kawase HDR Bloom (Bright Pass, Downsample, Upsample)

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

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
fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(src_tex));
    let px = 1.0 / dims;
    let c0 = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let c1 = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0, -1.0), 0.0).rgb;
    let c2 = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0,  1.0), 0.0).rgb;
    let c3 = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0,  1.0), 0.0).rgb;
    let c = (c0 + c1 + c2 + c3) * 0.25;

    // Soft-knee Karis threshold (eliminates harsh fireflies while letting emissives & sun glow smoothly)
    let luma = max(c.r, max(c.g, c.b));
    let threshold = 1.05;
    let knee = 0.5;
    let soft = clamp(luma - threshold + knee, 0.0, 2.0 * knee);
    let contrib = max(luma - threshold, (soft * soft) / (4.0 * knee + 1e-5)) / max(luma, 1e-4);
    return vec4<f32>(min(c * contrib, vec3<f32>(8.0)), 1.0);
}

@fragment
fn fs_downsample(in: VsOut) -> @location(0) vec4<f32> {
    let px = 1.0 / vec2<f32>(textureDimensions(src_tex));
    let c  = textureSampleLevel(src_tex, src_sampler, in.uv, 0.0).rgb * 4.0;
    let tl = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    let tr = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0, -1.0), 0.0).rgb;
    let bl = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0,  1.0), 0.0).rgb;
    let br = textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0,  1.0), 0.0).rgb;
    return vec4<f32>((c + tl + tr + bl + br) * 0.125, 1.0);
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let px = 1.5 / vec2<f32>(textureDimensions(src_tex));
    var sum = vec3<f32>(0.0);
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0,  0.0), 0.0).rgb * 2.0;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0,  0.0), 0.0).rgb * 2.0;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 0.0, -1.0), 0.0).rgb * 2.0;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 0.0,  1.0), 0.0).rgb * 2.0;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0, -1.0), 0.0).rgb;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0, -1.0), 0.0).rgb;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>(-1.0,  1.0), 0.0).rgb;
    sum = sum + textureSampleLevel(src_tex, src_sampler, in.uv + px * vec2<f32>( 1.0,  1.0), 0.0).rgb;
    return vec4<f32>(sum * (1.0 / 12.0), 1.0);
}
