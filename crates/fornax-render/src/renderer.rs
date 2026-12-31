use crate::gpu_types::{
    CullStatsGpu, DrawIndexedIndirectArgs, FrameUniforms, GpuInstance, GpuMaterial, GpuMeshletTask,
    GpuPointLight, ShadowUniforms, UiUniforms,
};
use crate::{
    Camera, DirectionalLight, MaterialId, MeshId, PointLight, QualityPreset, RenderObject,
    RenderSettings,
};
use fornax_assets::{MeshData, PbrMaterial, ProceduralTextureSet, Vertex};
use fornax_math::{Color, Frustum, Mat4, Vec3};
use fornax_rhi::{wgpu, CompiledGraph, GpuContext, PassKind, RenderGraph};
use fornax_ui::{generate_font_atlas_rgba8, UiQuad, ATLAS_HEIGHT, ATLAS_WIDTH};
use std::path::Path;
use std::sync::Arc;

const MAX_VERTICES: usize = 262_144;
const MAX_INDICES: usize = 1_048_576;
const MAX_INSTANCES: usize = 16_384;
const MAX_MESHLET_TASKS: usize = 65_536;
const MAX_MATERIALS: usize = 1_024;
const MAX_POINT_LIGHTS: usize = 64;
const MAX_UI_QUADS: usize = 16_384;
const SHADOW_MAP_SIZE: u32 = 1536;
const BLOOM_LEVELS: usize = 4;

#[derive(Clone, Debug)]
struct UploadedMesh {
    base_vertex: i32,
    meshlets: Vec<fornax_assets::Meshlet>,
    global_index_offset: u32,
    triangle_count: u32,
}

#[derive(Copy, Clone, Debug, Default)]
pub struct RenderStats {
    pub draw_calls: u32,
    pub triangles: u32,
    pub meshlets_total: u32,
    pub instances: u32,
    pub gpu_mdi_active: bool,
    pub graph_passes: u32,
}

struct FrameTargets {
    width: u32,
    height: u32,
    _g_albedo_metal: wgpu::Texture,
    g_albedo_metal_view: wgpu::TextureView,
    _g_normal_rough: wgpu::Texture,
    g_normal_rough_view: wgpu::TextureView,
    _g_emissive_coat: wgpu::Texture,
    g_emissive_coat_view: wgpu::TextureView,
    _depth: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _hiz: wgpu::Texture,
    hiz_full_view: wgpu::TextureView,
    hiz_mip_views: Vec<wgpu::TextureView>,
    hiz_mip_sizes: Vec<(u32, u32)>,
    _gtao: wgpu::Texture,
    gtao_view: wgpu::TextureView,
    gtao_size: (u32, u32),
    _gi: wgpu::Texture,
    gi_view: wgpu::TextureView,
    gi_size: (u32, u32),
    _hdr_pair: [wgpu::Texture; 2],
    hdr_views: [wgpu::TextureView; 2],
    _bloom_mips: Vec<wgpu::Texture>,
    bloom_views: Vec<wgpu::TextureView>,
    _offscreen: wgpu::Texture,
    offscreen_view: wgpu::TextureView,
}

/// Pre-allocated GPU Bind Groups rebuilt ONLY on initialization or viewport resize
/// (ZERO Vulkan/DX12 descriptor allocations during live rendering!).
struct CachedBindGroups {
    cull_bg: wgpu::BindGroup,
    shadow_bgs: [wgpu::BindGroup; 3],
    gbuf_bg: wgpu::BindGroup,
    hiz_mip0_bg: wgpu::BindGroup,
    hiz_down_bgs: Vec<wgpu::BindGroup>,
    gtao_bg: wgpu::BindGroup,
    gi_bgs: [wgpu::BindGroup; 2],
    lighting_bgs: [wgpu::BindGroup; 2],
    bloom_prefilter_bgs: [wgpu::BindGroup; 2],
    bloom_down_bgs: Vec<wgpu::BindGroup>,
    bloom_up_bgs: Vec<wgpu::BindGroup>,
    tonemap_bgs: [wgpu::BindGroup; 2],
    grid_bg: wgpu::BindGroup,
    ui_bg: wgpu::BindGroup,
}

/// Zero-stutter GPU-Driven PBR + CSM + Nishita Sky + GTAO + Radiance GI + Bloom + AgX + Grid Renderer.
pub struct FornaxRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    supports_mdi: bool,
    surface_format: wgpu::TextureFormat,
    compiled_graph: CompiledGraph,

    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    vertex_cursor: u32,
    index_cursor: u32,
    meshes: Vec<UploadedMesh>,
    materials: Vec<GpuMaterial>,

    frame_uniform_buf: wgpu::Buffer,
    shadow_uniform_bufs: [wgpu::Buffer; 3],
    instance_buf: wgpu::Buffer,
    task_buf: wgpu::Buffer,
    indirect_args_buf: wgpu::Buffer,
    shadow_indirect_args_buf: wgpu::Buffer,
    cull_stats_buf: wgpu::Buffer,
    material_buf: wgpu::Buffer,
    point_light_buf: wgpu::Buffer,
    ui_uniform_buf: wgpu::Buffer,
    ui_quad_buf: wgpu::Buffer,

    _shadow_tex: wgpu::Texture,
    shadow_array_view: wgpu::TextureView,
    shadow_layer_views: [wgpu::TextureView; 3],
    shadow_sampler: wgpu::Sampler,
    linear_sampler: wgpu::Sampler,
    repeat_sampler: wgpu::Sampler,
    nearest_sampler: wgpu::Sampler,

    _grid_albedo: wgpu::Texture,
    grid_albedo_view: wgpu::TextureView,
    _grid_normal: wgpu::Texture,
    grid_normal_view: wgpu::TextureView,
    _marble_albedo: wgpu::Texture,
    marble_albedo_view: wgpu::TextureView,
    _marble_normal: wgpu::Texture,
    marble_normal_view: wgpu::TextureView,
    _font_tex: wgpu::Texture,
    font_view: wgpu::TextureView,
    _logo_tex: wgpu::Texture,
    logo_view: wgpu::TextureView,

    cull_pipeline: wgpu::ComputePipeline,
    hiz_copy_pipeline: wgpu::ComputePipeline,
    hiz_down_pipeline: wgpu::ComputePipeline,
    shadow_pipeline: wgpu::RenderPipeline,
    gbuffer_pipeline: wgpu::RenderPipeline,
    gtao_pipeline: wgpu::ComputePipeline,
    gi_pipeline: wgpu::ComputePipeline,
    lighting_pipeline: wgpu::RenderPipeline,
    bloom_prefilter_pipeline: wgpu::RenderPipeline,
    bloom_down_pipeline: wgpu::RenderPipeline,
    bloom_up_pipeline: wgpu::RenderPipeline,
    tonemap_pipeline: wgpu::RenderPipeline,
    grid_pipeline: wgpu::RenderPipeline,
    ui_pipeline: wgpu::RenderPipeline,

    targets: FrameTargets,
    bind_groups: CachedBindGroups,
    hdr_index: usize,
    prev_view_proj: Mat4,
    has_prev_frame: bool,
    viewport_revision: u64,

    cpu_instances: Vec<GpuInstance>,
    cpu_tasks: Vec<GpuMeshletTask>,
    cpu_lights: Vec<GpuPointLight>,
}

impl FornaxRenderer {
    pub fn new(
        gpu: &GpuContext,
        width: u32,
        height: u32,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let device = Arc::clone(&gpu.device);
        let queue = Arc::clone(&gpu.queue);
        let compiled_graph = build_engine_render_graph();

        let make_buf = |label: &str, size: usize, usage: wgpu::BufferUsages| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: (size.max(64)) as u64,
                usage,
                mapped_at_creation: false,
            })
        };

        let vertex_buf = make_buf(
            "Fornax Unified Vertex MegaBuffer",
            MAX_VERTICES * core::mem::size_of::<Vertex>(),
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let index_buf = make_buf(
            "Fornax Unified Meshlet Index MegaBuffer",
            MAX_INDICES * core::mem::size_of::<u32>(),
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
        );
        let frame_uniform_buf = make_buf(
            "Fornax FrameUniforms",
            core::mem::size_of::<FrameUniforms>(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_uniform_bufs = std::array::from_fn(|i| {
            make_buf(
                &format!("CSM Cascade {i} Uniform"),
                core::mem::size_of::<ShadowUniforms>(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
        });
        let instance_buf = make_buf(
            "Fornax GpuInstances",
            MAX_INSTANCES * core::mem::size_of::<GpuInstance>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let task_buf = make_buf(
            "Fornax GpuMeshletTasks",
            MAX_MESHLET_TASKS * core::mem::size_of::<GpuMeshletTask>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let indirect_args_buf = make_buf(
            "Fornax IndirectDrawArgs",
            MAX_MESHLET_TASKS * core::mem::size_of::<DrawIndexedIndirectArgs>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        );
        let shadow_indirect_args_buf = make_buf(
            "Fornax ShadowIndirectDrawArgs",
            MAX_MESHLET_TASKS * core::mem::size_of::<DrawIndexedIndirectArgs>(),
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_DST,
        );
        let cull_stats_buf = make_buf(
            "Fornax CullStats",
            core::mem::size_of::<CullStatsGpu>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let material_buf = make_buf(
            "Fornax GpuMaterials",
            MAX_MATERIALS * core::mem::size_of::<GpuMaterial>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let point_light_buf = make_buf(
            "Fornax GpuPointLights",
            MAX_POINT_LIGHTS * core::mem::size_of::<GpuPointLight>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        let ui_uniform_buf = make_buf(
            "Fornax UiUniforms",
            core::mem::size_of::<UiUniforms>(),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let ui_quad_buf = make_buf(
            "Fornax UiQuads",
            MAX_UI_QUADS * core::mem::size_of::<UiQuad>(),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Fornax CSM Shadow Array"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 3,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let shadow_array_view = shadow_tex.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            base_array_layer: 0,
            array_layer_count: Some(3),
            ..Default::default()
        });
        let shadow_layer_views = std::array::from_fn(|layer| {
            shadow_tex.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer as u32,
                array_layer_count: Some(1),
                ..Default::default()
            })
        });

        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("CSM Comparison Sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Linear Clamp Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let repeat_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Repeat Linear Sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let nearest_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("UI Font Nearest Sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });

        let grid_set = ProceduralTextureSet::studio_grid(256);
        let marble_set = ProceduralTextureSet::travertine_marble(256);
        let (grid_albedo, grid_albedo_view) = upload_rgba8_tex(
            &device,
            &queue,
            "StudioGrid Albedo",
            grid_set.albedo.width,
            grid_set.albedo.height,
            &grid_set.albedo.rgba8,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (grid_normal, grid_normal_view) = upload_rgba8_tex(
            &device,
            &queue,
            "StudioGrid Normal",
            grid_set.normal.width,
            grid_set.normal.height,
            &grid_set.normal.rgba8,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let (marble_albedo, marble_albedo_view) = upload_rgba8_tex(
            &device,
            &queue,
            "Travertine Albedo",
            marble_set.albedo.width,
            marble_set.albedo.height,
            &marble_set.albedo.rgba8,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );
        let (marble_normal, marble_normal_view) = upload_rgba8_tex(
            &device,
            &queue,
            "Travertine Normal",
            marble_set.normal.width,
            marble_set.normal.height,
            &marble_set.normal.rgba8,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let font_rgba = generate_font_atlas_rgba8();
        let (font_tex, font_view) = upload_rgba8_tex(
            &device,
            &queue,
            "Fornax UI Font Atlas",
            ATLAS_WIDTH,
            ATLAS_HEIGHT,
            &font_rgba,
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let logo_rgba = include_bytes!("../../../assets/branding/fornax_icon_128.rgba");
        let (logo_tex, logo_view) = upload_rgba8_tex(
            &device,
            &queue,
            "Fornax Brand Emblem",
            128,
            128,
            logo_rgba,
            wgpu::TextureFormat::Rgba8UnormSrgb,
        );

        let cull_shader = create_wgsl(&device, "cull.wgsl", include_str!("shaders/cull.wgsl"));
        let hiz_shader = create_wgsl(&device, "hiz.wgsl", include_str!("shaders/hiz.wgsl"));
        let shadow_shader = create_wgsl(&device, "shadow.wgsl", include_str!("shaders/shadow.wgsl"));
        let gbuf_shader = create_wgsl(&device, "gbuffer.wgsl", include_str!("shaders/gbuffer.wgsl"));
        let gtao_shader = create_wgsl(&device, "gtao.wgsl", include_str!("shaders/gtao.wgsl"));
        let gi_shader =
            create_wgsl(&device, "radiance_gi.wgsl", include_str!("shaders/radiance_gi.wgsl"));
        let light_shader =
            create_wgsl(&device, "lighting.wgsl", include_str!("shaders/lighting.wgsl"));
        let bloom_shader = create_wgsl(&device, "bloom.wgsl", include_str!("shaders/bloom.wgsl"));
        let tonemap_shader =
            create_wgsl(&device, "tonemap.wgsl", include_str!("shaders/tonemap.wgsl"));
        let grid_shader = create_wgsl(&device, "grid.wgsl", include_str!("shaders/grid.wgsl"));
        let ui_shader = create_wgsl(&device, "ui.wgsl", include_str!("shaders/ui.wgsl"));

        let cull_pipeline = create_compute_pipeline(&device, "GPU Cull Pipeline", &cull_shader, "main");
        let hiz_copy_pipeline =
            create_compute_pipeline(&device, "Hi-Z Copy Pipeline", &hiz_shader, "copy_depth");
        let hiz_down_pipeline =
            create_compute_pipeline(&device, "Hi-Z Down Pipeline", &hiz_shader, "downsample_hiz");
        let gtao_pipeline = create_compute_pipeline(&device, "GTAO Pipeline", &gtao_shader, "main");
        let gi_pipeline =
            create_compute_pipeline(&device, "Radiance GI Pipeline", &gi_shader, "main");

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
                wgpu::VertexAttribute {
                    offset: 40,
                    shader_location: 3,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("CSM Shadow Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shadow_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Front),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState { constant: 2, slope_scale: 1.75, clamp: 0.0 },
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });

        let gbuffer_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("G-Buffer Geometry Pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &gbuf_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout)],
                compilation_options: Default::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &gbuf_shader,
                entry_point: Some("fs_main"),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: Default::default(),
            }),
            multiview_mask: None,
            cache: None,
        });

        let lighting_pipeline = create_fullscreen_pipeline(
            &device,
            "Deferred PBR + Nishita Sky Pipeline",
            &light_shader,
            "fs_main",
            wgpu::TextureFormat::Rgba16Float,
            None,
        );
        let bloom_prefilter_pipeline = create_fullscreen_pipeline(
            &device,
            "Bloom Prefilter Pipeline",
            &bloom_shader,
            "fs_prefilter",
            wgpu::TextureFormat::Rgba16Float,
            None,
        );
        let bloom_down_pipeline = create_fullscreen_pipeline(
            &device,
            "Bloom Downsample Pipeline",
            &bloom_shader,
            "fs_downsample",
            wgpu::TextureFormat::Rgba16Float,
            None,
        );
        let bloom_up_pipeline = create_fullscreen_pipeline(
            &device,
            "Bloom Additive Upsample Pipeline",
            &bloom_shader,
            "fs_upsample",
            wgpu::TextureFormat::Rgba16Float,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent::OVER,
            }),
        );
        let tonemap_pipeline = create_fullscreen_pipeline(
            &device,
            "AgX Tonemap + AA Pipeline",
            &tonemap_shader,
            "fs_main",
            surface_format,
            None,
        );
        let grid_pipeline = create_fullscreen_pipeline(
            &device,
            "Infinite 3D World Editor Grid Pipeline",
            &grid_shader,
            "fs_main",
            surface_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );
        let ui_pipeline = create_fullscreen_pipeline(
            &device,
            "Fornax Runtime SDF UI Pipeline",
            &ui_shader,
            "fs_main",
            surface_format,
            Some(wgpu::BlendState::ALPHA_BLENDING),
        );

        let targets = create_frame_targets(&device, width.max(64), height.max(64), surface_format);
        let bind_groups = build_cached_bind_groups(
            &device,
            &targets,
            &frame_uniform_buf,
            &shadow_uniform_bufs,
            &instance_buf,
            &task_buf,
            &indirect_args_buf,
            &shadow_indirect_args_buf,
            &cull_stats_buf,
            &material_buf,
            &point_light_buf,
            &ui_uniform_buf,
            &ui_quad_buf,
            &shadow_array_view,
            &shadow_sampler,
            &linear_sampler,
            &repeat_sampler,
            &nearest_sampler,
            &grid_albedo_view,
            &grid_normal_view,
            &marble_albedo_view,
            &marble_normal_view,
            &font_view,
            &logo_view,
            &cull_pipeline,
            &hiz_copy_pipeline,
            &hiz_down_pipeline,
            &shadow_pipeline,
            &gbuffer_pipeline,
            &gtao_pipeline,
            &gi_pipeline,
            &lighting_pipeline,
            &bloom_prefilter_pipeline,
            &bloom_down_pipeline,
            &bloom_up_pipeline,
            &tonemap_pipeline,
            &grid_pipeline,
            &ui_pipeline,
        );

        let mut renderer = Self {
            device,
            queue,
            supports_mdi: gpu.info.supports_multi_draw_indirect,
            surface_format,
            compiled_graph,
            vertex_buf,
            index_buf,
            vertex_cursor: 0,
            index_cursor: 0,
            meshes: Vec::new(),
            materials: Vec::new(),
            frame_uniform_buf,
            shadow_uniform_bufs,
            instance_buf,
            task_buf,
            indirect_args_buf,
            shadow_indirect_args_buf,
            cull_stats_buf,
            material_buf,
            point_light_buf,
            ui_uniform_buf,
            ui_quad_buf,
            _shadow_tex: shadow_tex,
            shadow_array_view,
            shadow_layer_views,
            shadow_sampler,
            linear_sampler,
            repeat_sampler,
            nearest_sampler,
            _grid_albedo: grid_albedo,
            grid_albedo_view,
            _grid_normal: grid_normal,
            grid_normal_view,
            _marble_albedo: marble_albedo,
            marble_albedo_view,
            _marble_normal: marble_normal,
            marble_normal_view,
            _font_tex: font_tex,
            font_view,
            _logo_tex: logo_tex,
            logo_view,
            cull_pipeline,
            hiz_copy_pipeline,
            hiz_down_pipeline,
            shadow_pipeline,
            gbuffer_pipeline,
            gtao_pipeline,
            gi_pipeline,
            lighting_pipeline,
            bloom_prefilter_pipeline,
            bloom_down_pipeline,
            bloom_up_pipeline,
            tonemap_pipeline,
            grid_pipeline,
            ui_pipeline,
            targets,
            bind_groups,
            hdr_index: 0,
            prev_view_proj: Mat4::IDENTITY,
            has_prev_frame: false,
            viewport_revision: 1,
            cpu_instances: Vec::with_capacity(1024),
            cpu_tasks: Vec::with_capacity(4096),
            cpu_lights: Vec::with_capacity(MAX_POINT_LIGHTS),
        };

        renderer.upload_material(&PbrMaterial::default());
        renderer
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let w = width.max(64);
        let h = height.max(64);
        if w == self.targets.width && h == self.targets.height {
            return;
        }
        self.targets = create_frame_targets(&self.device, w, h, self.surface_format);
        self.bind_groups = build_cached_bind_groups(
            &self.device,
            &self.targets,
            &self.frame_uniform_buf,
            &self.shadow_uniform_bufs,
            &self.instance_buf,
            &self.task_buf,
            &self.indirect_args_buf,
            &self.shadow_indirect_args_buf,
            &self.cull_stats_buf,
            &self.material_buf,
            &self.point_light_buf,
            &self.ui_uniform_buf,
            &self.ui_quad_buf,
            &self.shadow_array_view,
            &self.shadow_sampler,
            &self.linear_sampler,
            &self.repeat_sampler,
            &self.nearest_sampler,
            &self.grid_albedo_view,
            &self.grid_normal_view,
            &self.marble_albedo_view,
            &self.marble_normal_view,
            &self.font_view,
            &self.logo_view,
            &self.cull_pipeline,
            &self.hiz_copy_pipeline,
            &self.hiz_down_pipeline,
            &self.shadow_pipeline,
            &self.gbuffer_pipeline,
            &self.gtao_pipeline,
            &self.gi_pipeline,
            &self.lighting_pipeline,
            &self.bloom_prefilter_pipeline,
            &self.bloom_down_pipeline,
            &self.bloom_up_pipeline,
            &self.tonemap_pipeline,
            &self.grid_pipeline,
            &self.ui_pipeline,
        );
        self.has_prev_frame = false;
        self.viewport_revision += 1;
    }

    pub fn size(&self) -> (u32, u32) {
        (self.targets.width, self.targets.height)
    }

    pub fn viewport_revision(&self) -> u64 {
        self.viewport_revision
    }

    pub fn compiled_graph(&self) -> &CompiledGraph {
        &self.compiled_graph
    }

    pub fn upload_mesh(&mut self, mesh: &MeshData) -> MeshId {
        let base_vertex = self.vertex_cursor as i32;
        let global_index_offset = self.index_cursor;

        assert!(
            (self.vertex_cursor as usize) + mesh.vertices.len() <= MAX_VERTICES,
            "Unified vertex mega-buffer capacity exceeded"
        );
        assert!(
            (self.index_cursor as usize) + mesh.meshlet_indices.len() <= MAX_INDICES,
            "Unified meshlet index mega-buffer capacity exceeded"
        );

        let v_byte_off = (self.vertex_cursor as u64) * (core::mem::size_of::<Vertex>() as u64);
        let i_byte_off = (self.index_cursor as u64) * (core::mem::size_of::<u32>() as u64);

        self.queue.write_buffer(&self.vertex_buf, v_byte_off, bytemuck::cast_slice(&mesh.vertices));
        self.queue
            .write_buffer(&self.index_buf, i_byte_off, bytemuck::cast_slice(&mesh.meshlet_indices));

        self.vertex_cursor += mesh.vertices.len() as u32;
        self.index_cursor += mesh.meshlet_indices.len() as u32;

        let id = MeshId(self.meshes.len() as u32);
        self.meshes.push(UploadedMesh {
            base_vertex,
            meshlets: mesh.meshlets.clone(),
            global_index_offset,
            triangle_count: mesh.triangle_count() as u32,
        });
        id
    }

    pub fn upload_material(&mut self, mat: &PbrMaterial) -> MaterialId {
        let gpu_mat = to_gpu_material(mat);
        if self.materials.len() >= MAX_MATERIALS {
            let last = MAX_MATERIALS - 1;
            self.materials[last] = gpu_mat;
            let byte_off = (last * core::mem::size_of::<GpuMaterial>()) as u64;
            self.queue.write_buffer(&self.material_buf, byte_off, bytemuck::bytes_of(&gpu_mat));
            return MaterialId(last as u32);
        }
        let idx = self.materials.len();
        let id = MaterialId(idx as u32);
        self.materials.push(gpu_mat);
        let byte_off = (idx * core::mem::size_of::<GpuMaterial>()) as u64;
        self.queue.write_buffer(&self.material_buf, byte_off, bytemuck::bytes_of(&gpu_mat));
        id
    }

    /// Resets the GPU material table (call before loading a brand-new scene).
    pub fn clear_materials(&mut self) {
        self.materials.clear();
    }

    /// Updates an already-uploaded PBR material directly on the GPU in O(1) (live Inspector editing!).
    pub fn update_material(&mut self, id: MaterialId, mat: &PbrMaterial) {
        let idx = id.0 as usize;
        if idx < self.materials.len() {
            let gpu_mat = to_gpu_material(mat);
            self.materials[idx] = gpu_mat;
            let byte_off = (idx * core::mem::size_of::<GpuMaterial>()) as u64;
            self.queue.write_buffer(&self.material_buf, byte_off, bytemuck::bytes_of(&gpu_mat));
        }
    }

    /// Renders directly into the renderer's own offscreen viewport texture (ready to embed inside Fornax Studio's IDE pane!).
    #[allow(clippy::too_many_arguments)]
    pub fn render_to_viewport(
        &mut self,
        camera: &Camera,
        sun: &DirectionalLight,
        lights: &[PointLight],
        objects: &[RenderObject],
        settings: &RenderSettings,
        ui_quads: &[UiQuad],
        elapsed_time: f32,
    ) -> RenderStats {
        let view_ptr = &self.targets.offscreen_view as *const wgpu::TextureView;
        unsafe {
            self.render_frame(&*view_ptr, camera, sun, lights, objects, settings, ui_quads, elapsed_time)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_frame(
        &mut self,
        target_view: &wgpu::TextureView,
        camera: &Camera,
        sun: &DirectionalLight,
        lights: &[PointLight],
        objects: &[RenderObject],
        settings: &RenderSettings,
        ui_quads: &[UiQuad],
        elapsed_time: f32,
    ) -> RenderStats {
        let (w, h) = (self.targets.width, self.targets.height);
        let aspect = w as f32 / h as f32;
        let view_proj = camera.view_proj(aspect);
        let inv_view_proj = view_proj.inverse();
        let frustum = Frustum::from_view_proj(&view_proj);
        let sun_dir = sun.direction_toward_sun();

        self.cpu_instances.clear();
        self.cpu_tasks.clear();
        let mut total_tris = 0u32;

        for obj in objects.iter().take(MAX_INSTANCES) {
            let Some(mesh) = self.meshes.get(obj.mesh.0 as usize) else { continue };
            let inst_id = self.cpu_instances.len() as u32;
            let model = obj.transform.to_mat4();
            let inv_model_t = model.inverse().transpose();
            self.cpu_instances.push(GpuInstance {
                model: model.to_cols_array_2d(),
                inv_model_t: inv_model_t.to_cols_array_2d(),
                material_id: obj.material.0.min((self.materials.len().saturating_sub(1)) as u32),
                entity_id: obj.entity_id,
                flags: 0,
                _pad: 0,
            });
            total_tris += mesh.triangle_count;

            for (m_i, m) in mesh.meshlets.iter().enumerate() {
                if self.cpu_tasks.len() >= MAX_MESHLET_TASKS {
                    break;
                }
                let cluster_id =
                    (inst_id.wrapping_mul(73856093) ^ (m_i as u32).wrapping_mul(19349663)) & 0xFFFF;
                let hue = ((cluster_id % 360) as f32) + ((m_i * 47) % 360) as f32;
                let cc = Color::from_hsv(hue, 0.78, 0.92);
                self.cpu_tasks.push(GpuMeshletTask {
                    instance_id: inst_id,
                    index_offset: mesh.global_index_offset + m.index_offset,
                    index_count: m.index_count,
                    base_vertex: mesh.base_vertex,
                    bounds_center: [
                        m.bounds_center[0],
                        m.bounds_center[1],
                        m.bounds_center[2],
                        m.bounds_radius,
                    ],
                    cone_axis: [m.cone_axis[0], m.cone_axis[1], m.cone_axis[2], m.cone_cutoff],
                    cluster_color: [cc.r, cc.g, cc.b, cluster_id as f32],
                });
            }
        }

        let task_count = self.cpu_tasks.len() as u32;
        if !self.cpu_instances.is_empty() {
            self.queue.write_buffer(&self.instance_buf, 0, bytemuck::cast_slice(&self.cpu_instances));
        }
        if !self.cpu_tasks.is_empty() {
            self.queue.write_buffer(&self.task_buf, 0, bytemuck::cast_slice(&self.cpu_tasks));
        }

        self.cpu_lights.clear();
        for l in lights.iter().take(MAX_POINT_LIGHTS) {
            self.cpu_lights.push(GpuPointLight {
                pos_radius: [l.position.x, l.position.y, l.position.z, l.radius],
                color_intensity: [l.color.r, l.color.g, l.color.b, l.intensity],
            });
        }
        if self.cpu_lights.is_empty() {
            self.cpu_lights.push(GpuPointLight::default());
        }
        self.queue.write_buffer(&self.point_light_buf, 0, bytemuck::cast_slice(&self.cpu_lights));

        let active_cascades: usize = match settings.quality {
            QualityPreset::Performance => 1,
            QualityPreset::High => 2,
            QualityPreset::Ultra => 3,
        };
        let cascade_splits = [18.0f32, 56.0, 140.0, 400.0];
        let cascade_extents = [20.0f32, 55.0, 130.0];
        let mut cascade_vp_arr = [[[0.0f32; 4]; 4]; 3];
        let shadow_up = if sun_dir.y.abs() > 0.96 { Vec3::Z } else { Vec3::UP };
        for c in 0..active_cascades {
            let ext = cascade_extents[c];
            let focus = camera.position + camera.forward() * (ext * 0.45);
            let light_pos = focus + sun_dir * 85.0;
            let light_view = Mat4::look_at_rh(light_pos, focus, shadow_up);
            let texel_world = (ext * 2.0) / SHADOW_MAP_SIZE as f32;
            let origin_ls = light_view.transform_point3(Vec3::ZERO);
            let snap_x = (origin_ls.x / texel_world).round() * texel_world - origin_ls.x;
            let snap_y = (origin_ls.y / texel_world).round() * texel_world - origin_ls.y;
            let light_proj =
                Mat4::orthographic_rh(-ext + snap_x, ext + snap_x, -ext + snap_y, ext + snap_y, 1.0, 210.0);
            let lvp = light_proj * light_view;
            cascade_vp_arr[c] = lvp.to_cols_array_2d();
            let su = ShadowUniforms { light_vp: cascade_vp_arr[c] };
            self.queue.write_buffer(&self.shadow_uniform_bufs[c], 0, bytemuck::bytes_of(&su));
        }

        // Precompute Sky Zenith / Horizon / Ground ONCE on CPU!
        let (sky_z, sky_h, sky_g) = precompute_sky_ambient(sun_dir.y);

        let mut frustum_planes = [[0.0f32; 4]; 6];
        for i in 0..6 {
            let p = frustum.planes[i];
            frustum_planes[i] = [p.normal[0], p.normal[1], p.normal[2], p.d];
        }
        let prev_vp = if self.has_prev_frame { self.prev_view_proj } else { view_proj };
        let cam_cut = (view_proj.w_axis - prev_vp.w_axis).length_squared() > 0.25
            || (view_proj.z_axis - prev_vp.z_axis).length_squared() > 0.05;
        let hiz_ok = settings.enable_hiz_culling && self.has_prev_frame && !cam_cut;
        let frame_u = FrameUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            inv_view_proj: inv_view_proj.to_cols_array_2d(),
            prev_view_proj: prev_vp.to_cols_array_2d(),
            camera_pos: [camera.position.x, camera.position.y, camera.position.z, 1.0],
            sun_dir: [sun_dir.x, sun_dir.y, sun_dir.z, sun.intensity],
            sun_color: [sun.color.r, sun.color.g, sun.color.b, elapsed_time],
            screen_params: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            render_flags: [
                settings.debug_mode as u32,
                settings.tonemap_mode as u32,
                u32::from(hiz_ok),
                task_count,
            ],
            frustum_planes,
            cascade_splits,
            cascade_vp: cascade_vp_arr,
            fog_params: [
                settings.fog_density,
                settings.fog_height_falloff,
                settings.exposure,
                settings.gi_strength,
            ],
            sky_zenith: [sky_z.x, sky_z.y, sky_z.z, if settings.enable_gtao { 1.0 } else { 0.0 }],
            sky_horizon: [sky_h.x, sky_h.y, sky_h.z, if settings.enable_gi { 1.0 } else { 0.0 }],
            sky_ground: [sky_g.x, sky_g.y, sky_g.z, active_cascades as f32],
        };
        self.queue.write_buffer(&self.frame_uniform_buf, 0, bytemuck::bytes_of(&frame_u));
        self.queue.write_buffer(&self.cull_stats_buf, 0, bytemuck::bytes_of(&CullStatsGpu::default()));

        let ui_count = ui_quads.len().min(MAX_UI_QUADS);
        if ui_count > 0 {
            let ui_u = UiUniforms {
                screen_size: [w as f32, h as f32, 1.0 / w as f32, 1.0 / h as f32],
            };
            self.queue.write_buffer(&self.ui_uniform_buf, 0, bytemuck::bytes_of(&ui_u));
            self.queue.write_buffer(&self.ui_quad_buf, 0, bytemuck::cast_slice(&ui_quads[..ui_count]));
        }

        let curr_hdr = self.hdr_index;
        let prev_hdr = 1 - self.hdr_index;

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Fornax Frame Encoder"),
        });

        let mut draw_calls = 0u32;

        // ---- PASS 1: GPU-Driven Meshlet Culling + Shadow Indirect Generation ----
        if task_count > 0 {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 1: GPU Meshlet Culling"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.cull_pipeline);
            cpass.set_bind_group(0, &self.bind_groups.cull_bg, &[]);
            cpass.dispatch_workgroups(task_count.div_ceil(64), 1, 1);
        }

        // ---- PASS 2: GPU-Indirect Cascaded Shadow Maps (1 draw call per cascade!) ----
        if task_count > 0 {
            for c in 0..active_cascades {
                let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("Pass 2: CSM Shadow Cascade"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_layer_views[c],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&self.shadow_pipeline);
                rpass.set_bind_group(0, &self.bind_groups.shadow_bgs[c], &[]);
                rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                if self.supports_mdi {
                    rpass.multi_draw_indexed_indirect(&self.shadow_indirect_args_buf, 0, task_count);
                    draw_calls += 1;
                } else {
                    for (t_idx, task) in self.cpu_tasks.iter().enumerate() {
                        rpass.draw_indexed(
                            task.index_offset..(task.index_offset + task.index_count),
                            task.base_vertex,
                            (t_idx as u32)..(t_idx as u32 + 1),
                        );
                    }
                    draw_calls += task_count;
                }
            }
        }

        // ---- PASS 3: GPU-Driven G-Buffer Geometry Pass (1 single MDI draw call!) ----
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 3: GPU-Driven G-Buffer"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.g_albedo_metal_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.g_normal_rough_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.g_emissive_coat_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            if task_count > 0 {
                rpass.set_pipeline(&self.gbuffer_pipeline);
                rpass.set_bind_group(0, &self.bind_groups.gbuf_bg, &[]);
                rpass.set_vertex_buffer(0, self.vertex_buf.slice(..));
                rpass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                if self.supports_mdi {
                    rpass.multi_draw_indexed_indirect(&self.indirect_args_buf, 0, task_count);
                    draw_calls += 1;
                } else {
                    for (t_idx, task) in self.cpu_tasks.iter().enumerate() {
                        rpass.draw_indexed(
                            task.index_offset..(task.index_offset + task.index_count),
                            task.base_vertex,
                            (t_idx as u32)..(t_idx as u32 + 1),
                        );
                    }
                    draw_calls += task_count;
                }
            }
        }

        // ---- PASS 4: Hierarchical-Z Depth Pyramid Build ----
        if settings.enable_hiz_culling {
            let (mw, mh) = self.targets.hiz_mip_sizes[0];
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Pass 4a: Hi-Z Mip 0"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.hiz_copy_pipeline);
                cpass.set_bind_group(0, &self.bind_groups.hiz_mip0_bg, &[]);
                cpass.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
            }
            for (idx, bg) in self.bind_groups.hiz_down_bgs.iter().enumerate() {
                let (dw, dh) = self.targets.hiz_mip_sizes[idx + 1];
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Pass 4b: Hi-Z Downsample"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.hiz_down_pipeline);
                cpass.set_bind_group(0, bg, &[]);
                cpass.dispatch_workgroups(dw.div_ceil(8), dh.div_ceil(8), 1);
            }
        }

        // ---- PASS 5: Ground-Truth Ambient Occlusion (GTAO) ----
        {
            let (gw, gh) = self.targets.gtao_size;
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 5: GTAO Compute"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.gtao_pipeline);
            cpass.set_bind_group(0, &self.bind_groups.gtao_bg, &[]);
            cpass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
        }

        // ---- PASS 6: Screen-Space Radiance Cascades GI ----
        {
            let (gw, gh) = self.targets.gi_size;
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 6: Radiance Cascades GI"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.gi_pipeline);
            cpass.set_bind_group(0, &self.bind_groups.gi_bgs[prev_hdr], &[]);
            cpass.dispatch_workgroups(gw.div_ceil(8), gh.div_ceil(8), 1);
        }

        // ---- PASS 7: Deferred PBR + Nishita Physical Sky + CSM + Height Fog ----
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 7: Deferred PBR + Sky"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.hdr_views[curr_hdr],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.lighting_pipeline);
            rpass.set_bind_group(0, &self.bind_groups.lighting_bgs[curr_hdr], &[]);
            rpass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // ---- PASS 8: Dual-Filter Kawase HDR Bloom ----
        if settings.enable_bloom {
            encode_cached_bloom(
                &mut encoder,
                &self.bloom_prefilter_pipeline,
                &self.bind_groups.bloom_prefilter_bgs[curr_hdr],
                &self.targets.bloom_views[0],
                wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                "Pass 8a: Bloom Prefilter",
            );
            for (i, bg) in self.bind_groups.bloom_down_bgs.iter().enumerate() {
                encode_cached_bloom(
                    &mut encoder,
                    &self.bloom_down_pipeline,
                    bg,
                    &self.targets.bloom_views[i + 1],
                    wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    "Pass 8b: Bloom Downsample",
                );
            }
            for (step, bg) in self.bind_groups.bloom_up_bgs.iter().enumerate() {
                let dst_lvl = (BLOOM_LEVELS - 2) - step;
                encode_cached_bloom(
                    &mut encoder,
                    &self.bloom_up_pipeline,
                    bg,
                    &self.targets.bloom_views[dst_lvl],
                    wgpu::LoadOp::Load,
                    "Pass 8c: Bloom Upsample",
                );
            }
            draw_calls += (1 + 2 * (BLOOM_LEVELS - 1)) as u32;
        } else {
            // Clear bloom mip 0 so tonemap reads zero bloom when disabled
            let _ = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Clear Bloom Mip0"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.bloom_views[0],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
        }

        // ---- PASS 9: Single-Pass AgX / ACES Filmic Tone Mapping + Fast Edge AA ----
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 9: AgX Tonemap + AA"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.tonemap_pipeline);
            rpass.set_bind_group(0, &self.bind_groups.tonemap_bgs[curr_hdr], &[]);
            rpass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // ---- PASS 9b: Optional Depth-Tested Infinite 3D World Editor Grid ----
        if settings.show_editor_grid {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 9b: Infinite 3D Editor Grid"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.grid_pipeline);
            rpass.set_bind_group(0, &self.bind_groups.grid_bg, &[]);
            rpass.draw(0..3, 0..1);
            draw_calls += 1;
        }

        // ---- PASS 10: Optional Runtime SDF 2D UI Overlay ----
        if ui_count > 0 {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 10: Runtime SDF UI"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&self.ui_pipeline);
            rpass.set_bind_group(0, &self.bind_groups.ui_bg, &[]);
            rpass.draw(0..6, 0..(ui_count as u32));
            draw_calls += 1;
        }

        self.queue.submit(Some(encoder.finish()));

        self.hdr_index = prev_hdr;
        self.prev_view_proj = view_proj;
        self.has_prev_frame = true;

        RenderStats {
            draw_calls,
            triangles: total_tris,
            meshlets_total: task_count,
            instances: self.cpu_instances.len() as u32,
            gpu_mdi_active: self.supports_mdi,
            graph_passes: self.compiled_graph.ordered_passes.len() as u32,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn render_to_png(
        &mut self,
        output_path: impl AsRef<Path>,
        camera: &Camera,
        sun: &DirectionalLight,
        lights: &[PointLight],
        objects: &[RenderObject],
        settings: &RenderSettings,
        ui_quads: &[UiQuad],
        elapsed_time: f32,
    ) -> Result<RenderStats, String> {
        let mut lit_warmup = *settings;
        lit_warmup.debug_mode = crate::DebugViewMode::LitPbr;
        for _ in 0..2 {
            let _ = self.render_to_viewport(camera, sun, lights, objects, &lit_warmup, &[], elapsed_time);
        }
        let last_stats =
            self.render_to_viewport(camera, sun, lights, objects, settings, ui_quads, elapsed_time);

        let (w, h) = (self.targets.width, self.targets.height);
        let unpadded_row = w * 4;
        let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let padded_row = unpadded_row.div_ceil(align) * align;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Screenshot Readback Staging"),
            size: (padded_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Screenshot Copy Encoder"),
        });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &self.targets._offscreen,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        );
        self.queue.submit(Some(encoder.finish()));

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        rx.recv()
            .map_err(|e| format!("GPU readback channel error: {e}"))?
            .map_err(|e| format!("GPU buffer map failed: {e:?}"))?;

        let mapped = slice.get_mapped_range().map_err(|e| format!("GPU map range failed: {e:?}"))?;
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        let is_bgra = matches!(
            self.surface_format,
            wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        for row in 0..h {
            let start = (row * padded_row) as usize;
            let row_slice = &mapped[start..start + unpadded_row as usize];
            if is_bgra {
                for px in row_slice.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                }
            } else {
                for px in row_slice.as_chunks::<4>().0 {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        drop(mapped);
        staging.unmap();

        if let Some(parent) = output_path.as_ref().parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
        let file = std::fs::File::create(output_path.as_ref())
            .map_err(|e| format!("create png failed: {e}"))?;
        let mut png_enc = png::Encoder::new(std::io::BufWriter::new(file), w, h);
        png_enc.set_color(png::ColorType::Rgba);
        png_enc.set_depth(png::BitDepth::Eight);
        let mut writer = png_enc.write_header().map_err(|e| format!("png header error: {e}"))?;
        writer.write_image_data(&rgba).map_err(|e| format!("png write error: {e}"))?;
        Ok(last_stats)
    }

    pub fn offscreen_view(&self) -> &wgpu::TextureView {
        &self.targets.offscreen_view
    }
}

fn to_gpu_material(mat: &PbrMaterial) -> GpuMaterial {
    GpuMaterial {
        base_color: mat.base_color.to_array(),
        emissive: [
            mat.emissive.x * mat.emissive_strength,
            mat.emissive.y * mat.emissive_strength,
            mat.emissive.z * mat.emissive_strength,
            mat.clearcoat,
        ],
        pbr_params: [mat.metallic, mat.roughness, mat.texture_id as f32, mat.uv_scale],
    }
}

fn precompute_sky_ambient(sun_elev: f32) -> (Vec3, Vec3, Vec3) {
    let day = fornax_math::smoothstep(-0.12, 0.25, sun_elev);
    let sunset = (-((sun_elev - 0.08).abs() * 6.5)).exp();
    let zenith_day = Vec3::new(0.09, 0.26, 0.68);
    let zenith_sunset = Vec3::new(0.14, 0.16, 0.36);
    let zenith_night = Vec3::new(0.008, 0.015, 0.042);
    let zenith = zenith_night.lerp(zenith_day.lerp(zenith_sunset, sunset * 0.75), day);

    let horizon_day = Vec3::new(0.54, 0.73, 0.94);
    let horizon_sunset = Vec3::new(1.15, 0.48, 0.22);
    let horizon_night = Vec3::new(0.025, 0.04, 0.08);
    let horizon = horizon_night.lerp(horizon_day.lerp(horizon_sunset, sunset), day);

    let ground = (horizon * 0.28).lerp(Vec3::new(0.10, 0.09, 0.08), 0.5);
    (zenith, horizon, ground)
}

#[allow(clippy::too_many_arguments)]
fn build_cached_bind_groups(
    device: &wgpu::Device,
    targets: &FrameTargets,
    frame_uniform_buf: &wgpu::Buffer,
    shadow_uniform_bufs: &[wgpu::Buffer; 3],
    instance_buf: &wgpu::Buffer,
    task_buf: &wgpu::Buffer,
    indirect_args_buf: &wgpu::Buffer,
    shadow_indirect_args_buf: &wgpu::Buffer,
    cull_stats_buf: &wgpu::Buffer,
    material_buf: &wgpu::Buffer,
    point_light_buf: &wgpu::Buffer,
    ui_uniform_buf: &wgpu::Buffer,
    ui_quad_buf: &wgpu::Buffer,
    shadow_array_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    linear_sampler: &wgpu::Sampler,
    repeat_sampler: &wgpu::Sampler,
    nearest_sampler: &wgpu::Sampler,
    grid_albedo_view: &wgpu::TextureView,
    grid_normal_view: &wgpu::TextureView,
    marble_albedo_view: &wgpu::TextureView,
    marble_normal_view: &wgpu::TextureView,
    font_view: &wgpu::TextureView,
    logo_view: &wgpu::TextureView,
    cull_pipeline: &wgpu::ComputePipeline,
    hiz_copy_pipeline: &wgpu::ComputePipeline,
    hiz_down_pipeline: &wgpu::ComputePipeline,
    shadow_pipeline: &wgpu::RenderPipeline,
    gbuffer_pipeline: &wgpu::RenderPipeline,
    gtao_pipeline: &wgpu::ComputePipeline,
    gi_pipeline: &wgpu::ComputePipeline,
    lighting_pipeline: &wgpu::RenderPipeline,
    bloom_prefilter_pipeline: &wgpu::RenderPipeline,
    bloom_down_pipeline: &wgpu::RenderPipeline,
    bloom_up_pipeline: &wgpu::RenderPipeline,
    tonemap_pipeline: &wgpu::RenderPipeline,
    grid_pipeline: &wgpu::RenderPipeline,
    ui_pipeline: &wgpu::RenderPipeline,
) -> CachedBindGroups {
    let cull_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached Cull BG"),
        layout: &cull_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: task_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: indirect_args_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: cull_stats_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&targets.hiz_full_view) },
            wgpu::BindGroupEntry { binding: 6, resource: shadow_indirect_args_buf.as_entire_binding() },
        ],
    });

    let shadow_bgs = std::array::from_fn(|c| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Shadow BG"),
            layout: &shadow_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: shadow_uniform_bufs[c].as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: task_buf.as_entire_binding() },
            ],
        })
    });

    let gbuf_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached GBuffer BG"),
        layout: &gbuffer_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: instance_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: task_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 3, resource: material_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(grid_albedo_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(grid_normal_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(marble_albedo_view) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(marble_normal_view) },
            wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(repeat_sampler) },
        ],
    });

    let hiz_mip0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached HiZ Mip0 BG"),
        layout: &hiz_copy_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.hiz_mip_views[0]) },
        ],
    });

    let hiz_down_bgs: Vec<wgpu::BindGroup> = (1..targets.hiz_mip_views.len())
        .map(|m| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Cached HiZ Down BG"),
                layout: &hiz_down_pipeline.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&targets.hiz_mip_views[m - 1]) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.hiz_mip_views[m]) },
                ],
            })
        })
        .collect();

    let gtao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached GTAO BG"),
        layout: &gtao_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.g_normal_rough_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.gtao_view) },
        ],
    });

    let gi_bgs = std::array::from_fn(|prev_idx| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Radiance GI BG"),
            layout: &gi_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.g_normal_rough_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.hdr_views[prev_idx]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&targets.gi_view) },
            ],
        })
    });

    let lighting_bgs = std::array::from_fn(|_| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Lighting BG"),
            layout: &lighting_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.g_albedo_metal_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.g_normal_rough_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&targets.g_emissive_coat_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(shadow_array_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::Sampler(shadow_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&targets.gtao_view) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&targets.gi_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::Sampler(linear_sampler) },
                wgpu::BindGroupEntry { binding: 10, resource: point_light_buf.as_entire_binding() },
            ],
        })
    });

    let make_bloom_bg = |pipeline: &wgpu::RenderPipeline, src: &wgpu::TextureView| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Bloom BG"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(src) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            ],
        })
    };

    let bloom_prefilter_bgs = std::array::from_fn(|curr| {
        make_bloom_bg(bloom_prefilter_pipeline, &targets.hdr_views[curr])
    });
    let bloom_down_bgs: Vec<wgpu::BindGroup> = (1..BLOOM_LEVELS)
        .map(|i| make_bloom_bg(bloom_down_pipeline, &targets.bloom_views[i - 1]))
        .collect();
    let bloom_up_bgs: Vec<wgpu::BindGroup> = (1..BLOOM_LEVELS)
        .rev()
        .map(|i| make_bloom_bg(bloom_up_pipeline, &targets.bloom_views[i]))
        .collect();

    let tonemap_bgs = std::array::from_fn(|curr| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Cached Tonemap BG"),
            layout: &tonemap_pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.hdr_views[curr]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&targets.bloom_views[0]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(linear_sampler) },
            ],
        })
    });

    let grid_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached World Grid BG"),
        layout: &grid_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: frame_uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&targets.depth_view) },
        ],
    });

    let ui_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Cached Runtime UI BG"),
        layout: &ui_pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: ui_uniform_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: ui_quad_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(font_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(nearest_sampler) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(logo_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(linear_sampler) },
        ],
    });

    CachedBindGroups {
        cull_bg,
        shadow_bgs,
        gbuf_bg,
        hiz_mip0_bg,
        hiz_down_bgs,
        gtao_bg,
        gi_bgs,
        lighting_bgs,
        bloom_prefilter_bgs,
        bloom_down_bgs,
        bloom_up_bgs,
        tonemap_bgs,
        grid_bg,
        ui_bg,
    }
}

fn encode_cached_bloom(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::RenderPipeline,
    bg: &wgpu::BindGroup,
    dst_view: &wgpu::TextureView,
    load_op: wgpu::LoadOp<wgpu::Color>,
    label: &str,
) {
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: dst_view,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: load_op, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    rpass.set_pipeline(pipeline);
    rpass.set_bind_group(0, bg, &[]);
    rpass.draw(0..3, 0..1);
}

fn build_engine_render_graph() -> CompiledGraph {
    let mut g = RenderGraph::new();
    let indirect = g.add_resource("indirect_args");
    let shadows = g.add_resource("csm_shadows");
    let gbuf = g.add_resource("gbuffer");
    let depth = g.add_resource("depth");
    let hiz = g.add_resource("hiz_pyramid");
    let gtao = g.add_resource("gtao");
    let gi = g.add_resource("radiance_gi");
    let hdr = g.add_resource("hdr_lit");
    let bloom = g.add_resource("bloom");
    let swapchain = g.add_resource("swapchain");

    g.add_pass("gpu_meshlet_cull", PassKind::Compute, &[], &[indirect], false);
    g.add_pass("csm_shadows", PassKind::Graphics, &[indirect], &[shadows], false);
    g.add_pass("gbuffer_geometry", PassKind::Graphics, &[indirect], &[gbuf, depth], false);
    g.add_pass("build_hiz_pyramid", PassKind::Compute, &[depth], &[hiz], true);
    g.add_pass("gtao_compute", PassKind::Compute, &[gbuf, depth], &[gtao], false);
    g.add_pass("radiance_cascades_gi", PassKind::Compute, &[gbuf, depth], &[gi], false);
    g.add_pass("deferred_pbr_sky", PassKind::Graphics, &[gbuf, depth, shadows, gtao, gi], &[hdr], false);
    g.add_pass("dual_kawase_bloom", PassKind::Graphics, &[hdr], &[bloom], false);
    g.add_pass("agx_tonemap_aa", PassKind::Graphics, &[hdr, bloom], &[swapchain], true);
    g.add_pass("world_grid_and_ui", PassKind::Graphics, &[swapchain], &[swapchain], true);

    g.compile().expect("Fornax engine RenderGraph is acyclic")
}

fn create_wgsl(device: &wgpu::Device, label: &str, src: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(src.into()),
    })
}

fn create_compute_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
) -> wgpu::ComputePipeline {
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: None,
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn create_fullscreen_pipeline(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    fs_entry: &str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: None,
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}

fn upload_rgba8_tex(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    label: &str,
    width: u32,
    height: u32,
    rgba: &[u8],
    format: wgpu::TextureFormat,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        rgba,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width * 4),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

fn create_frame_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    surface_format: wgpu::TextureFormat,
) -> FrameTargets {
    let make_2d = |label: &str, w: u32, h: u32, format: wgpu::TextureFormat, usage: wgpu::TextureUsages| {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
        (tex, view)
    };

    let rt_bind = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
    let st_bind = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;

    let (g_albedo_metal, g_albedo_metal_view) =
        make_2d("G-AlbedoMetal", width, height, wgpu::TextureFormat::Rgba8Unorm, rt_bind);
    let (g_normal_rough, g_normal_rough_view) =
        make_2d("G-NormalRough", width, height, wgpu::TextureFormat::Rgba16Float, rt_bind);
    let (g_emissive_coat, g_emissive_coat_view) =
        make_2d("G-EmissiveCoat", width, height, wgpu::TextureFormat::Rgba16Float, rt_bind);
    let (depth, depth_view) =
        make_2d("Main Depth", width, height, wgpu::TextureFormat::Depth32Float, rt_bind);

    let hiz_w = (width / 2).max(16);
    let hiz_h = (height / 2).max(16);
    let max_mips = ((hiz_w.min(hiz_h) as f32).log2().floor() as u32 + 1).clamp(1, 5);
    let hiz = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Hi-Z Depth Pyramid"),
        size: wgpu::Extent3d { width: hiz_w, height: hiz_h, depth_or_array_layers: 1 },
        mip_level_count: max_mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: st_bind,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let hiz_full_view = hiz.create_view(&wgpu::TextureViewDescriptor::default());
    let mut hiz_mip_views = Vec::with_capacity(max_mips as usize);
    let mut hiz_mip_sizes = Vec::with_capacity(max_mips as usize);
    for m in 0..max_mips {
        hiz_mip_sizes.push(((hiz_w >> m).max(1), (hiz_h >> m).max(1)));
        hiz_mip_views.push(hiz.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: m,
            mip_level_count: Some(1),
            ..Default::default()
        }));
    }

    let half_w = (width / 2).max(1);
    let half_h = (height / 2).max(1);
    let (gtao, gtao_view) =
        make_2d("GTAO HalfRes", half_w, half_h, wgpu::TextureFormat::Rgba16Float, st_bind);
    let (gi, gi_view) =
        make_2d("RadianceGI HalfRes", half_w, half_h, wgpu::TextureFormat::Rgba16Float, st_bind);

    let (hdr_a, hdr_a_view) =
        make_2d("HDR A", width, height, wgpu::TextureFormat::Rgba16Float, rt_bind);
    let (hdr_b, hdr_b_view) =
        make_2d("HDR B", width, height, wgpu::TextureFormat::Rgba16Float, rt_bind);

    let mut bloom_mips = Vec::with_capacity(BLOOM_LEVELS);
    let mut bloom_views = Vec::with_capacity(BLOOM_LEVELS);
    for lvl in 0..BLOOM_LEVELS {
        let bw = (width >> (lvl + 1)).max(2);
        let bh = (height >> (lvl + 1)).max(2);
        let (t, v) = make_2d("Bloom Mip", bw, bh, wgpu::TextureFormat::Rgba16Float, rt_bind);
        bloom_mips.push(t);
        bloom_views.push(v);
    }

    let (offscreen, offscreen_view) = make_2d(
        "Offscreen Viewport Target",
        width,
        height,
        surface_format,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );

    FrameTargets {
        width,
        height,
        _g_albedo_metal: g_albedo_metal,
        g_albedo_metal_view,
        _g_normal_rough: g_normal_rough,
        g_normal_rough_view,
        _g_emissive_coat: g_emissive_coat,
        g_emissive_coat_view,
        _depth: depth,
        depth_view,
        _hiz: hiz,
        hiz_full_view,
        hiz_mip_views,
        hiz_mip_sizes,
        _gtao: gtao,
        gtao_view,
        gtao_size: (half_w, half_h),
        _gi: gi,
        gi_view,
        gi_size: (half_w, half_h),
        _hdr_pair: [hdr_a, hdr_b],
        hdr_views: [hdr_a_view, hdr_b_view],
        _bloom_mips: bloom_mips,
        bloom_views,
        _offscreen: offscreen,
        offscreen_view,
    }
}
