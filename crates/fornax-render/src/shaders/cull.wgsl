// Fornax Engine — GPU-Driven Meshlet Frustum, Backface-Cone & Hi-Z Occlusion Culling Compute Shader

struct FrameUniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,       // xyz = toward sun, w = sun intensity
    sun_color: vec4<f32>,     // rgb = sun tint, w = time
    screen_params: vec4<f32>, // width, height, inv_w, inv_h
    render_flags: vec4<u32>,  // x = debug_mode, y = tonemap_mode, z = hiz_enabled, w = task_count
    frustum_planes: array<vec4<f32>, 6>,
    cascade_splits: vec4<f32>,
    cascade_vp: array<mat4x4<f32>, 3>,
    fog_params: vec4<f32>,    // density, height_falloff, exposure, gi_strength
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
    bounds_center: vec4<f32>, // xyz = local sphere center, w = radius
    cone_axis: vec4<f32>,     // xyz = local cone axis, w = cone_cutoff
    cluster_color: vec4<f32>, // rgb = vibrant meshlet debug color, w = cluster_id
};

struct DrawIndexedIndirectArgs {
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    base_vertex: i32,
    first_instance: u32,
};

struct CullStats {
    visible_meshlets: atomic<u32>,
    frustum_culled: atomic<u32>,
    cone_culled: atomic<u32>,
    hiz_culled: atomic<u32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(2) var<storage, read> tasks: array<GpuMeshletTask>;
@group(0) @binding(3) var<storage, read_write> indirect_args: array<DrawIndexedIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> stats: CullStats;
@group(0) @binding(5) var hiz_tex: texture_2d<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let total = frame.render_flags.w;
    if (idx >= total) {
        return;
    }

    let task = tasks[idx];
    let inst = instances[task.instance_id];

    // Transform bounding sphere into world space.
    let world_center = (inst.model * vec4<f32>(task.bounds_center.xyz, 1.0)).xyz;
    let sx = length(inst.model[0].xyz);
    let sy = length(inst.model[1].xyz);
    let sz = length(inst.model[2].xyz);
    let max_scale = max(sx, max(sy, sz));
    let world_radius = task.bounds_center.w * max_scale;

    var visible = true;

    // 1. 6-Plane Camera Frustum Culling
    for (var i: u32 = 0u; i < 6u; i = i + 1u) {
        let p = frame.frustum_planes[i];
        let dist = dot(p.xyz, world_center) + p.w;
        if (dist < -world_radius) {
            visible = false;
            atomicAdd(&stats.frustum_culled, 1u);
            break;
        }
    }

    // 2. Conservative Normal-Cone Backface Cluster Culling
    if (visible && task.cone_axis.w < 0.70) {
        let world_cone = normalize((inst.inv_model_t * vec4<f32>(task.cone_axis.xyz, 0.0)).xyz);
        let to_center = world_center - frame.camera_pos.xyz;
        let dist = length(to_center);
        if (dist > world_radius * 2.0) {
            let view_dir = to_center / dist;
            if (dot(view_dir, world_cone) >= task.cone_axis.w + (world_radius * 1.5) / dist + 0.25) {
                visible = false;
                atomicAdd(&stats.cone_culled, 1u);
            }
        }
    }

    // 3. Conservative 4-Tap Footprint Hierarchical-Z (Hi-Z) Occlusion Culling
    if (visible && frame.render_flags.z == 1u) {
        let clip_c = frame.prev_view_proj * vec4<f32>(world_center, 1.0);
        if (clip_c.w > world_radius * 1.8) {
            let ndc = clip_c.xyz / clip_c.w;
            if (abs(ndc.x) < 0.90 && abs(ndc.y) < 0.90) {
                let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
                let hiz_dims = textureDimensions(hiz_tex, 0);
                let r_uv = (world_radius / clip_c.w) * 1.25;
                let proj_diam_px = r_uv * f32(hiz_dims.y) * 2.0;
                let max_mip = i32(textureNumLevels(hiz_tex)) - 1;
                let mip = clamp(i32(ceil(log2(max(proj_diam_px, 1.0)))), 0, max_mip);
                let mip_dims = textureDimensions(hiz_tex, mip);
                let max_c = vec2<i32>(mip_dims) - vec2<i32>(1);
                let c00 = clamp(vec2<i32>((uv + vec2<f32>(-r_uv, -r_uv)) * vec2<f32>(mip_dims)), vec2<i32>(0), max_c);
                let c10 = clamp(vec2<i32>((uv + vec2<f32>( r_uv, -r_uv)) * vec2<f32>(mip_dims)), vec2<i32>(0), max_c);
                let c01 = clamp(vec2<i32>((uv + vec2<f32>(-r_uv,  r_uv)) * vec2<f32>(mip_dims)), vec2<i32>(0), max_c);
                let c11 = clamp(vec2<i32>((uv + vec2<f32>( r_uv,  r_uv)) * vec2<f32>(mip_dims)), vec2<i32>(0), max_c);
                let d00 = textureLoad(hiz_tex, c00, mip).r;
                let d10 = textureLoad(hiz_tex, c10, mip).r;
                let d01 = textureLoad(hiz_tex, c01, mip).r;
                let d11 = textureLoad(hiz_tex, c11, mip).r;
                let hiz_depth = max(max(d00, d10), max(d01, d11));

                let view_dir = normalize(frame.camera_pos.xyz - world_center);
                let near_pt = world_center + view_dir * (world_radius * 1.15);
                let near_clip = frame.prev_view_proj * vec4<f32>(near_pt, 1.0);
                if (near_clip.w > 0.05) {
                    let sphere_near_z = near_clip.z / near_clip.w;
                    if (sphere_near_z > hiz_depth + 0.004) {
                        visible = false;
                        atomicAdd(&stats.hiz_culled, 1u);
                    }
                }
            }
        }
    }

    var inst_count: u32 = 0u;
    if (visible) {
        inst_count = 1u;
        atomicAdd(&stats.visible_meshlets, 1u);
    }

    indirect_args[idx] = DrawIndexedIndirectArgs(
        task.index_count,
        inst_count,
        task.index_offset,
        task.base_vertex,
        idx,
    );
}
