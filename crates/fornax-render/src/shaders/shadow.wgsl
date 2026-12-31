// Fornax Engine — Cascaded Shadow Map (CSM) Depth Pass

struct ShadowUniforms {
    light_vp: mat4x4<f32>,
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

@group(0) @binding(0) var<uniform> shadow: ShadowUniforms;
@group(0) @binding(1) var<storage, read> instances: array<GpuInstance>;
@group(0) @binding(2) var<storage, read> tasks: array<GpuMeshletTask>;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
};

@vertex
fn vs_main(v: VertexInput, @builtin(instance_index) task_idx: u32) -> @builtin(position) vec4<f32> {
    let task = tasks[task_idx];
    let inst = instances[task.instance_id];
    let world_pos = inst.model * vec4<f32>(v.position, 1.0);
    return shadow.light_vp * world_pos;
}
