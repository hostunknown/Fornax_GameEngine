// Fornax Engine — Deferred Cook-Torrance GGX PBR + Kulla-Conty Multi-Scatter + 3-Cascade CSM
// + Nishita Physical Atmospheric Sky + GTAO + Radiance Cascades GI + Height Fog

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

struct GpuPointLight {
    pos_radius: vec4<f32>,    // xyz = world pos, w = radius
    color_intensity: vec4<f32>, // rgb = linear color, w = intensity
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var g_albedo_metal: texture_2d<f32>;
@group(0) @binding(2) var g_normal_rough: texture_2d<f32>;
@group(0) @binding(3) var g_emissive_coat: texture_2d<f32>;
@group(0) @binding(4) var depth_tex: texture_depth_2d;
@group(0) @binding(5) var shadow_tex: texture_depth_2d_array;
@group(0) @binding(6) var shadow_sampler: sampler_comparison;
@group(0) @binding(7) var gtao_tex: texture_2d<f32>;
@group(0) @binding(8) var gi_tex: texture_2d<f32>;
@group(0) @binding(9) var linear_sampler: sampler;
@group(0) @binding(10) var<storage, read> point_lights: array<GpuPointLight>;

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

const PI: f32 = 3.14159265359;

// ---- Analytical Nishita-Inspired Physical Atmospheric Scattering ----
fn eval_physical_sky(dir: vec3<f32>, sun_dir: vec3<f32>) -> vec3<f32> {
    let y = max(dir.y, 0.0);
    let sun_elev = sun_dir.y;
    let day_factor = smoothstep(-0.12, 0.25, sun_elev);
    let sunset_factor = exp(-abs(sun_elev - 0.08) * 6.5);

    // Rayleigh zenith-to-horizon gradient
    let zenith_day = vec3<f32>(0.09, 0.26, 0.68);
    let zenith_sunset = vec3<f32>(0.14, 0.16, 0.36);
    let zenith_night = vec3<f32>(0.008, 0.015, 0.042);
    let zenith = mix(zenith_night, mix(zenith_day, zenith_sunset, sunset_factor * 0.75), day_factor);

    let horizon_day = vec3<f32>(0.54, 0.73, 0.94);
    let horizon_sunset = vec3<f32>(1.15, 0.48, 0.22);
    let horizon_night = vec3<f32>(0.025, 0.04, 0.08);
    let horizon = mix(horizon_night, mix(horizon_day, horizon_sunset, sunset_factor), day_factor);

    let optical_airmass = exp(-pow(y, 0.58) * 3.1);
    var sky = mix(zenith, horizon, optical_airmass);

    // Mie forward scattering halo around sun
    let cos_theta = dot(dir, sun_dir);
    let g = 0.78;
    let g2 = g * g;
    let mie_phase = (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * cos_theta, 0.004), 1.5));
    let sun_tint = mix(vec3<f32>(1.0, 0.42, 0.16), vec3<f32>(1.0, 0.95, 0.86), smoothstep(0.0, 0.38, sun_elev));
    sky = sky + sun_tint * mie_phase * (0.14 + 0.35 * sunset_factor) * day_factor;

    // Crisp HDR solar disk
    let sun_disk = smoothstep(0.99935, 0.99982, cos_theta);
    sky = sky + sun_tint * sun_disk * 24.0 * day_factor;

    // High-altitude wispy atmospheric cirrus ribbons
    if (dir.y > 0.02) {
        let cloud_uv = dir.xz / (dir.y + 0.18) * 1.4 + vec2<f32>(frame.sun_color.w * 0.012, 0.0);
        let wave = sin(cloud_uv.x * 2.1 + sin(cloud_uv.y * 1.7)) * cos(cloud_uv.y * 2.4 - sin(cloud_uv.x * 1.3));
        let cloud = smoothstep(0.32, 0.85, wave * 0.5 + 0.5) * smoothstep(0.02, 0.25, dir.y) * smoothstep(0.92, 0.35, dir.y);
        let cloud_col = mix(horizon * 1.15, sun_tint * 1.6, pow(max(cos_theta, 0.0), 4.0) * 0.65);
        sky = mix(sky, cloud_col, cloud * 0.28 * day_factor);
    }

    // Subtle ground hemisphere reflection below horizon
    if (dir.y < 0.0) {
        let ground = mix(horizon * 0.45, vec3<f32>(0.04, 0.045, 0.055), clamp(-dir.y * 3.0, 0.0, 1.0));
        sky = ground;
    }

    return sky;
}

// ---- Cook-Torrance GGX PBR + Kulla-Conty Multi-Scattering ----
fn d_ggx(ndoth: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = ndoth * ndoth * (a2 - 1.0) + 1.0;
    return a2 / max(PI * d * d, 1e-6);
}

fn v_smith_ggx(ndotv: f32, ndotl: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = ndotl * sqrt(ndotv * ndotv * (1.0 - a2) + a2);
    let gl = ndotv * sqrt(ndotl * ndotl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>) -> vec3<f32> {
    let f = pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}

fn eval_pbr_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    radiance: vec3<f32>,
    albedo: vec3<f32>,
    metallic: f32,
    roughness: f32,
    clearcoat: f32,
) -> vec3<f32> {
    let ndotl = max(dot(n, l), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n, v), 1e-4);
    let h = normalize(v + l);
    let ndoth = max(dot(n, h), 0.0);
    let vdoth = max(dot(v, h), 0.0);

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let a = max(roughness * roughness, 0.002);

    let d = d_ggx(ndoth, a);
    let vis = v_smith_ggx(ndotv, ndotl, a);
    let f = fresnel_schlick(vdoth, f0);

    // Kulla-Conty energy compensation approximation for rough metals
    let energy_comp = vec3<f32>(1.0) + f0 * (roughness * 0.42);
    let spec = (d * vis) * f * energy_comp;
    let kd = (vec3<f32>(1.0) - f) * (1.0 - metallic);
    let diff = kd * albedo / PI;

    var brdf = diff + spec;

    // Optional physical clearcoat lobe (dielectric coat IOR 1.5, roughness 0.08)
    if (clearcoat > 0.01) {
        let cc_d = d_ggx(ndoth, 0.012);
        let cc_v = v_smith_ggx(ndotv, ndotl, 0.012);
        let cc_f = fresnel_schlick(vdoth, vec3<f32>(0.04)).r * clearcoat;
        brdf = brdf * (1.0 - cc_f * 0.5) + vec3<f32>(cc_d * cc_v * cc_f);
    }

    return brdf * radiance * ndotl;
}

// ---- 3-Cascade 12-Tap Rotated Vogel Disk PCF Soft Shadows ----
fn sample_csm_shadow(world_pos: vec3<f32>, world_n: vec3<f32>, view_dist: f32, pixel_pos: vec2<f32>) -> vec2<f32> {
    var cascade: i32 = 2;
    if (view_dist < frame.cascade_splits.x) {
        cascade = 0;
    } else if (view_dist < frame.cascade_splits.y) {
        cascade = 1;
    }

    let normal_bias = select(select(0.035, 0.075, cascade == 1), 0.16, cascade == 2);
    let biased_pos = world_pos + world_n * normal_bias;
    let light_clip = frame.cascade_vp[cascade] * vec4<f32>(biased_pos, 1.0);
    let proj = light_clip.xyz / max(light_clip.w, 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let z = proj.z - 0.00045;

    let in_bounds = uv.x >= 0.01 && uv.x <= 0.99 && uv.y >= 0.01 && uv.y <= 0.99 && z >= 0.0 && z <= 1.0;
    let texel = 1.0 / 2048.0;
    let radius = select(select(1.8, 2.3, cascade == 1), 2.8, cascade == 2) * texel;
    let rot_ang = fract(52.9829189 * fract(dot(pixel_pos, vec2<f32>(0.06711056, 0.00583715)))) * 6.2831853;

    var sum = 0.0;
    for (var i: i32 = 0; i < 12; i = i + 1) {
        let r = sqrt((f32(i) + 0.5) / 12.0) * radius;
        let theta = f32(i) * 2.3999632 + rot_ang;
        let offset = vec2<f32>(cos(theta), sin(theta)) * r;
        let s = textureSampleCompareLevel(
            shadow_tex,
            shadow_sampler,
            clamp(uv + offset, vec2<f32>(0.001), vec2<f32>(0.999)),
            cascade,
            clamp(z, 0.0, 1.0)
        );
        sum = sum + s;
    }
    let vis = select(1.0, sum / 12.0, in_bounds);
    return vec2<f32>(vis, f32(cascade));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = textureDimensions(depth_tex);
    let px = min(vec2<i32>(in.pos.xy), vec2<i32>(dims) - vec2<i32>(1));
    let depth = textureLoad(depth_tex, px, 0);

    let ndc = vec4<f32>(in.uv.x * 2.0 - 1.0, (1.0 - in.uv.y) * 2.0 - 1.0, depth, 1.0);
    let world_h = frame.inv_view_proj * ndc;
    let world_pos = world_h.xyz / max(world_h.w, 1e-5);
    let view_vec = world_pos - frame.camera_pos.xyz;
    let view_dist = length(view_vec);
    let ray_dir = view_vec / max(view_dist, 1e-5);
    let sun_dir = normalize(frame.sun_dir.xyz);

    // Sky pixels -> Full Nishita Physical Sky
    if (depth >= 0.99995) {
        let sky = eval_physical_sky(ray_dir, sun_dir);
        return vec4<f32>(sky, 1.0);
    }

    let alb_met = textureLoad(g_albedo_metal, px, 0);
    let nrm_rgh = textureLoad(g_normal_rough, px, 0);
    let emi_cct = textureLoad(g_emissive_coat, px, 0);

    let albedo = alb_met.rgb;
    let metallic = alb_met.a;
    let n = normalize(nrm_rgh.xyz);
    let roughness = clamp(nrm_rgh.w, 0.04, 1.0);
    let emissive = emi_cct.rgb;
    let clearcoat = emi_cct.w;

    let ao = textureSampleLevel(gtao_tex, linear_sampler, in.uv, 0.0).r;
    let gi = textureSampleLevel(gi_tex, linear_sampler, in.uv, 0.0).rgb;
    let v = -ray_dir;

    let debug_mode = frame.render_flags.x;
    if (debug_mode == 1u) {
        return vec4<f32>(n * 0.5 + 0.5, 1.0);
    }
    if (debug_mode == 2u) {
        return vec4<f32>(vec3<f32>(ao), 1.0);
    }
    if (debug_mode == 3u) {
        return vec4<f32>(gi * 1.45, 1.0);
    }
    if (debug_mode == 4u) {
        // Meshlet Cluster Visualization with light directional shading for crisp readability
        let shade = 0.35 + 0.65 * max(dot(n, sun_dir), 0.0);
        return vec4<f32>(albedo * shade * ao, 1.0);
    }

    // 1. Direct Directional Sun Light + 3-Cascade Soft Shadows
    let shadow_info = sample_csm_shadow(world_pos, n, view_dist, in.pos.xy);
    let shadow_vis = shadow_info.x;
    let sun_radiance = frame.sun_color.rgb * frame.sun_dir.w * smoothstep(-0.08, 0.14, sun_dir.y);
    var color = eval_pbr_light(n, v, sun_dir, sun_radiance, albedo, metallic, roughness, clearcoat) * shadow_vis;

    if (debug_mode == 5u) {
        let c_idx = i32(shadow_info.y + 0.5);
        let tint = select(select(vec3<f32>(0.2, 0.95, 0.35), vec3<f32>(0.98, 0.82, 0.18), c_idx == 1), vec3<f32>(0.95, 0.28, 0.25), c_idx == 2);
        return vec4<f32>(tint * (0.3 + 0.7 * shadow_vis), 1.0);
    }

    // 2. Dynamic Point Lights
    let num_lights = arrayLength(&point_lights);
    for (var i: u32 = 0u; i < num_lights; i = i + 1u) {
        let pl = point_lights[i];
        if (pl.color_intensity.w <= 0.001) {
            continue;
        }
        let to_l = pl.pos_radius.xyz - world_pos;
        let dist_sq = dot(to_l, to_l);
        let radius = max(pl.pos_radius.w, 0.1);
        if (dist_sq < radius * radius) {
            let dist = sqrt(dist_sq);
            let l_dir = to_l / max(dist, 1e-4);
            let window = pow(clamp(1.0 - pow(dist / radius, 4.0), 0.0, 1.0), 2.0);
            let atten = window / (dist_sq + 0.35);
            let rad = pl.color_intensity.rgb * pl.color_intensity.w * atten;
            color = color + eval_pbr_light(n, v, l_dir, rad, albedo, metallic, roughness, clearcoat);
        }
    }

    // 3. Procedural Sky-Matched Split-Sum IBL (Hemisphere Diffuse + Roughness-Blurred Sky Specular)
    let sky_up = eval_physical_sky(vec3<f32>(0.0, 0.85, 0.0), sun_dir);
    let sky_hor = eval_physical_sky(normalize(vec3<f32>(n.x, 0.12, n.z)), sun_dir);
    let ground_bounce = mix(sky_hor * 0.28, vec3<f32>(0.10, 0.09, 0.08), 0.5);
    let hemi_irradiance = mix(ground_bounce, mix(sky_hor, sky_up, 0.55), n.y * 0.5 + 0.5);

    let ndotv = max(dot(n, v), 0.001);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f_ibl = f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(clamp(1.0 - ndotv, 0.0, 1.0), 5.0);
    let kd_ibl = (vec3<f32>(1.0) - f_ibl) * (1.0 - metallic);

    let r_dir = reflect(-v, n);
    let spec_sky = mix(eval_physical_sky(r_dir, sun_dir), hemi_irradiance, roughness * roughness);
    let spec_env = spec_sky * f_ibl * (1.0 - roughness * 0.55);

    // Multi-bounce AO (prevents over-darkening bright surfaces)
    let multi_ao = ao / (1.0 - albedo * (1.0 - ao) * 0.55);
    let spec_ao = clamp(pow(ndotv + ao, exp2(-16.0 * roughness - 1.0)) - 1.0 + ao, 0.15, 1.0);

    let ambient_diffuse = kd_ibl * albedo * (hemi_irradiance * 0.42 + gi * 0.95) * multi_ao;
    let ambient_specular = spec_env * spec_ao * 0.72;

    color = color + ambient_diffuse + ambient_specular + emissive;

    // 4. Aerial Perspective & Exponential Height Fog blending into Nishita Horizon
    let fog_density = frame.fog_params.x;
    let height_falloff = frame.fog_params.y;
    let height_factor = exp(-max(world_pos.y, 0.0) * height_falloff);
    let fog_amount = clamp(1.0 - exp(-view_dist * fog_density * (0.45 + 0.55 * height_factor)), 0.0, 0.88);
    let fog_color = eval_physical_sky(normalize(vec3<f32>(ray_dir.x, max(ray_dir.y, 0.04), ray_dir.z)), sun_dir);
    color = mix(color, fog_color, fog_amount);

    return vec4<f32>(color, 1.0);
}
