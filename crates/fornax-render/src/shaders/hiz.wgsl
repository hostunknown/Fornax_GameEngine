// Fornax Engine — Hierarchical-Z (Hi-Z) Depth Pyramid Compute Generator

@group(0) @binding(0) var src_depth: texture_depth_2d;
@group(0) @binding(1) var dst_mip: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn copy_depth(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_mip);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }
    let src_dims = textureDimensions(src_depth);
    let base = vec2<i32>(gid.xy * 2u);
    let max_c = vec2<i32>(src_dims) - vec2<i32>(1);
    let d0 = textureLoad(src_depth, min(base + vec2<i32>(0, 0), max_c), 0);
    let d1 = textureLoad(src_depth, min(base + vec2<i32>(1, 0), max_c), 0);
    let d2 = textureLoad(src_depth, min(base + vec2<i32>(0, 1), max_c), 0);
    let d3 = textureLoad(src_depth, min(base + vec2<i32>(1, 1), max_c), 0);
    let far_z = max(max(d0, d1), max(d2, d3));
    textureStore(dst_mip, vec2<i32>(gid.xy), vec4<f32>(far_z, 0.0, 0.0, 0.0));
}

@group(0) @binding(0) var src_hiz: texture_2d<f32>;
@group(0) @binding(1) var dst_hiz: texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn downsample_hiz(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(dst_hiz);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y) {
        return;
    }
    let src_dims = textureDimensions(src_hiz);
    let base = vec2<i32>(gid.xy * 2u);
    let max_c = vec2<i32>(src_dims) - vec2<i32>(1);
    let d0 = textureLoad(src_hiz, min(base + vec2<i32>(0, 0), max_c), 0).r;
    let d1 = textureLoad(src_hiz, min(base + vec2<i32>(1, 0), max_c), 0).r;
    let d2 = textureLoad(src_hiz, min(base + vec2<i32>(0, 1), max_c), 0).r;
    let d3 = textureLoad(src_hiz, min(base + vec2<i32>(1, 1), max_c), 0).r;
    let far_z = max(max(d0, d1), max(d2, d3));
    textureStore(dst_hiz, vec2<i32>(gid.xy), vec4<f32>(far_z, 0.0, 0.0, 0.0));
}
