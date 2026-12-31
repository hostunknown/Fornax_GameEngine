use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct FrameUniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub prev_view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 4],
    pub sun_dir: [f32; 4],       // xyz = toward sun, w = intensity
    pub sun_color: [f32; 4],     // rgb = sun tint, w = elapsed time
    pub screen_params: [f32; 4], // w, h, 1/w, 1/h
    pub render_flags: [u32; 4],  // debug_mode, tonemap_mode, hiz_enabled, task_count
    pub frustum_planes: [[f32; 4]; 6],
    pub cascade_splits: [f32; 4],
    pub cascade_vp: [[[f32; 4]; 4]; 3],
    pub fog_params: [f32; 4],    // density, height_falloff, exposure, gi_strength
    pub sky_zenith: [f32; 4],    // precomputed sky zenith rgb, w = enable_gtao (0/1)
    pub sky_horizon: [f32; 4],   // precomputed sky horizon rgb, w = enable_gi (0/1)
    pub sky_ground: [f32; 4],    // precomputed ground bounce rgb, w = active_cascades
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct ShadowUniforms {
    pub light_vp: [[f32; 4]; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuInstance {
    pub model: [[f32; 4]; 4],
    pub inv_model_t: [[f32; 4]; 4],
    pub material_id: u32,
    pub entity_id: u32,
    pub flags: u32,
    pub _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuMeshletTask {
    pub instance_id: u32,
    pub index_offset: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    pub bounds_center: [f32; 4],
    pub cone_axis: [f32; 4],
    pub cluster_color: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuMaterial {
    pub base_color: [f32; 4],
    pub emissive: [f32; 4],   // rgb = emissive * strength, w = clearcoat
    pub pbr_params: [f32; 4], // metallic, roughness, texture_id, uv_scale
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct GpuPointLight {
    pub pos_radius: [f32; 4],
    pub color_intensity: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct DrawIndexedIndirectArgs {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub base_vertex: i32,
    pub first_instance: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct CullStatsGpu {
    pub visible_meshlets: u32,
    pub frustum_culled: u32,
    pub cone_culled: u32,
    pub hiz_culled: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct UiUniforms {
    pub screen_size: [f32; 4],
}
