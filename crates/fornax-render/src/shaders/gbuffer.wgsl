// Fornax Engine — GPU-Driven Compact G-Buffer Geometry Pass with Procedural PBR Micro-Detail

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

struct GpuInstance {
    model: mat4x4<f32>,
    inv_model_t: mat4x4<f32>,
    material_id: u32,
    entity_id: u32,
    flags: u32,
    _pad: u32,
};

struct GpuMeshletTask {
    instance_id: u32,
    index_offset: u32,
    index_count: u32,
    base_vertex: i32,
    bounds_center: vec4<f32>,
    cone_axis: vec4<f32>,
    cluster_color: vec4<f32>,
};

struct GpuMaterial {
    base_color: vec4<f32>,
    emissive: vec4<f32>,   // rgb = emissive * strength, w = clearcoat
    pbr_params: vec4<f32>, // x = metallic, y = roughness, z = texture_id (as f32), w = uv_scale
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(2) var<storage, read> tasks: array<GpuMeshletTask>;
@group(0) @binding(3) var<storage, read> materials: array<GpuMaterial>;
@group(0) @binding(4) var grid_albedo_tex: texture_2d<f32>;
@group(0) @binding(5) var grid_normal_tex: texture_2d<f32>;
@group(0) @binding(6) var marble_albedo_tex: texture_2d<f32>;
@group(0) @binding(7) var marble_normal_tex: texture_2d<f32>;
@group(0) @binding(8) var mat_sampler: sampler;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) world_tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) material_id: u32,
    @location(5) @interpolate(flat) cluster_color: vec3<f32>,
};

@vertex
fn vs_main(v: VertexInput, @builtin(instance_index) task_idx: u32) -> VertexOutput {
    let task = tasks[task_idx];
    let inst = instances[task.instance_id];
    let world_pos = inst.model * vec4<f32>(v.position, 1.0);
    let world_normal = normalize((inst.inv_model_t * vec4<f32>(v.normal, 0.0)).xyz);
    let world_tangent = normalize((inst.model * vec4<f32>(v.tangent.xyz, 0.0)).xyz);

    var out: VertexOutput;
    out.clip_pos = frame.view_proj * world_pos;
    out.world_pos = world_pos.xyz;
    out.world_normal = world_normal;
    out.world_tangent = vec4<f32>(world_tangent, v.tangent.w);
    out.uv = v.uv;
    out.material_id = inst.material_id;
    out.cluster_color = task.cluster_color.rgb;
    return out;
}

struct GBufferOutput {
    @location(0) albedo_metal: vec4<f32>,   // rgb = albedo, a = metallic
    @location(1) normal_rough: vec4<f32>,   // xyz = world normal, w = roughness
    @location(2) emissive_coat: vec4<f32>,  // rgb = HDR emissive, w = clearcoat
};

fn hash21(p: vec2<f32>) -> f32 {
    let h = dot(p, vec2<f32>(127.1, 311.7));
    return fract(sin(h) * 43758.5453123);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

@fragment
fn fs_main(in: VertexOutput) -> GBufferOutput {
    let mat = materials[in.material_id];
    let tex_id = u32(mat.pbr_params.z + 0.5);
    let uv = in.uv * mat.pbr_params.w;

    // Sample both procedural textures uniformly outside dynamic branches for clean WGSL uniformity.
    let grid_alb = textureSample(grid_albedo_tex, mat_sampler, uv).rgb;
    let grid_nrm = textureSample(grid_normal_tex, mat_sampler, uv).rgb * 2.0 - 1.0;
    let marble_alb = textureSample(marble_albedo_tex, mat_sampler, uv).rgb;
    let marble_nrm = textureSample(marble_normal_tex, mat_sampler, uv).rgb * 2.0 - 1.0;

    var albedo = mat.base_color.rgb;
    var metallic = mat.pbr_params.x;
    var roughness = mat.pbr_params.y;
    var ts_normal = vec3<f32>(0.0, 0.0, 1.0);

    if (tex_id == 1u) {
        // Architectural studio tile grid
        albedo = albedo * grid_alb;
        ts_normal = grid_nrm;
        roughness = clamp(roughness + (1.0 - grid_alb.r) * 0.28, 0.06, 0.95);
    } else if (tex_id == 2u) {
        // Travertine veined marble
        albedo = albedo * marble_alb;
        ts_normal = marble_nrm;
        roughness = clamp(roughness + (1.0 - marble_alb.g) * 0.22, 0.08, 0.92);
    } else if (tex_id == 3u) {
        // Brushed titanium micro-anisotropic streaks
        let streak = value_noise(vec2<f32>(uv.x * 48.0, uv.y * 4.0));
        albedo = albedo * (0.90 + 0.14 * streak);
        roughness = clamp(roughness + (streak - 0.5) * 0.12, 0.05, 0.85);
        ts_normal = normalize(vec3<f32>((streak - 0.5) * 0.18, 0.0, 1.0));
    } else if (tex_id == 4u) {
        // Alpine basalt & terraced stone terrain
        let n1 = value_noise(in.world_pos.xz * 0.22);
        let n2 = value_noise(in.world_pos.xz * 1.15);
        let slope = 1.0 - clamp(in.world_normal.y, 0.0, 1.0);
        let grass_tint = vec3<f32>(0.16, 0.24, 0.14);
        let rock_tint = vec3<f32>(0.24, 0.22, 0.21);
        let snow_tint = vec3<f32>(0.78, 0.81, 0.86);
        var terrain_col = mix(grass_tint, rock_tint, smoothstep(0.12, 0.42, slope + n1 * 0.22));
        terrain_col = mix(terrain_col, snow_tint, smoothstep(3.8, 6.2, in.world_pos.y + n2 * 0.9));
        albedo = terrain_col * (0.85 + 0.3 * n2);
        roughness = clamp(0.68 + 0.24 * n2 - smoothstep(4.2, 6.5, in.world_pos.y) * 0.2, 0.25, 0.96);
        ts_normal = normalize(vec3<f32>((n2 - 0.5) * 0.35, (n1 - 0.5) * 0.35, 1.0));
    }

    // Build orthonormal TBN basis
    let N = normalize(in.world_normal);
    let T = normalize(in.world_tangent.xyz - N * dot(N, in.world_tangent.xyz));
    let B = cross(N, T) * in.world_tangent.w;
    let world_n = normalize(T * ts_normal.x + B * ts_normal.y + N * ts_normal.z);

    // If Meshlet Debug View (mode == 4), pass vibrant cluster color cleanly in albedo!
    if (frame.render_flags.x == 4u) {
        albedo = in.cluster_color;
    }

    var out: GBufferOutput;
    out.albedo_metal = vec4<f32>(albedo, metallic);
    out.normal_rough = vec4<f32>(world_n, roughness);
    out.emissive_coat = mat.emissive;
    return out;
}
