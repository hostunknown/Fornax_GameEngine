use bytemuck::{Pod, Zeroable};
use fornax_rhi::{wgpu, GpuContext};
use std::collections::HashMap;
use std::sync::Arc;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct EguiUniforms {
    screen_size_points: [f32; 2],
    _pad: [f32; 2],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct TexFlags {
    is_linear_texture: u32,
    _pad: [u32; 3],
}

const EGUI_WGSL: &str = r#"
struct Uniforms {
    screen_size_points: vec2<f32>,
    _pad: vec2<f32>,
};

struct TexFlags {
    is_linear_texture: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u_screen: Uniforms;
@group(1) @binding(0) var t_color: texture_2d<f32>;
@group(1) @binding(1) var s_color: sampler;
@group(1) @binding(2) var<uniform> u_tex: TexFlags;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_channel_to_linear(rgb.x),
        srgb_channel_to_linear(rgb.y),
        srgb_channel_to_linear(rgb.z),
    );
}

fn premul_srgb_to_linear(c: vec4<f32>) -> vec4<f32> {
    let a = c.a;
    if a <= 1e-5 {
        return vec4<f32>(0.0);
    }
    let straight = clamp(c.rgb / a, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(srgb_to_linear(straight) * a, a);
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let ndc_x = (in.pos.x / max(u_screen.screen_size_points.x, 1.0)) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / max(u_screen.screen_size_points.y, 1.0)) * 2.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = premul_srgb_to_linear(in.color);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sampled = textureSample(t_color, s_color, in.uv);
    var tex_lin = sampled;
    if u_tex.is_linear_texture == 0u {
        tex_lin = premul_srgb_to_linear(sampled);
    }
    return in.color * tex_lin;
}
"#;

struct ManagedTexture {
    texture: wgpu::Texture,
    bind_group: wgpu::BindGroup,
}

struct NativeTexture {
    bind_group: wgpu::BindGroup,
}

/// Zero-bloat native `egui 0.38` renderer targeting `wgpu 31` directly.
/// Supports managed `egui` textures, sub-region font atlas updates, AND zero-copy native
/// `wgpu::TextureView` embedding (for the live 3D PBR viewport pane!).
pub struct EguiWgpuRenderer {
    device: Arc<wgpu::Device>,
    queue: Arc<wgpu::Queue>,
    pipeline: wgpu::RenderPipeline,
    uniform_buf: wgpu::Buffer,
    uniform_bg: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    sampler_linear: wgpu::Sampler,
    sampler_nearest: wgpu::Sampler,
    flags_srgb_buf: wgpu::Buffer,
    flags_linear_buf: wgpu::Buffer,
    managed_textures: HashMap<egui::TextureId, ManagedTexture>,
    native_textures: HashMap<egui::TextureId, NativeTexture>,
    next_user_id: u64,
    vertex_buf: wgpu::Buffer,
    vertex_cap: usize,
    index_buf: wgpu::Buffer,
    index_cap: usize,
}

impl EguiWgpuRenderer {
    pub fn new(gpu: &GpuContext, target_format: wgpu::TextureFormat) -> Self {
        let device = Arc::clone(&gpu.device);
        let queue = Arc::clone(&gpu.queue);

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fornax_egui_wgsl"),
            source: wgpu::ShaderSource::Wgsl(EGUI_WGSL.into()),
        });

        let uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("egui_uniform_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("egui_tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("egui_pipeline_layout"),
            bind_group_layouts: &[Some(&uniform_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<egui::epaint::Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x2,
                },
                wgpu::VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Unorm8x4,
                },
            ],
        };

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("egui_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                buffers: &[Some(vertex_layout)],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState {
                        color: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::One,
                            dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                            operation: wgpu::BlendOperation::Add,
                        },
                        alpha: wgpu::BlendComponent {
                            src_factor: wgpu::BlendFactor::OneMinusDstAlpha,
                            dst_factor: wgpu::BlendFactor::One,
                            operation: wgpu::BlendOperation::Add,
                        },
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_uniform_buf"),
            size: core::mem::size_of::<EguiUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("egui_uniform_bg"),
            layout: &uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            }],
        });

        let sampler_linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("egui_sampler_linear"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let sampler_nearest = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("egui_sampler_nearest"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let flags_srgb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_tex_flags_srgb"),
            size: core::mem::size_of::<TexFlags>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &flags_srgb_buf,
            0,
            bytemuck::bytes_of(&TexFlags { is_linear_texture: 0, _pad: [0; 3] }),
        );

        let flags_linear_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_tex_flags_linear"),
            size: core::mem::size_of::<TexFlags>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(
            &flags_linear_buf,
            0,
            bytemuck::bytes_of(&TexFlags { is_linear_texture: 1, _pad: [0; 3] }),
        );

        let init_vtx = 65_536usize;
        let init_idx = 131_072usize;
        let vertex_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_vtx_buf"),
            size: (init_vtx * core::mem::size_of::<egui::epaint::Vertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let index_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("egui_idx_buf"),
            size: (init_idx * core::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            device,
            queue,
            pipeline,
            uniform_buf,
            uniform_bg,
            tex_bgl,
            sampler_linear,
            sampler_nearest,
            flags_srgb_buf,
            flags_linear_buf,
            managed_textures: HashMap::new(),
            native_textures: HashMap::new(),
            next_user_id: 1,
            vertex_buf,
            vertex_cap: init_vtx,
            index_buf,
            index_cap: init_idx,
        }
    }

    /// Registers an external `wgpu::TextureView` (e.g. our live 3D PBR offscreen target) for zero-copy display inside `egui`.
    pub fn register_native_texture(&mut self, view: &wgpu::TextureView) -> egui::TextureId {
        let id = egui::TextureId::User(self.next_user_id);
        self.next_user_id += 1;
        let bind_group = self.create_tex_bind_group(view, true, true);
        self.native_textures.insert(id, NativeTexture { bind_group });
        id
    }

    /// Updates an already-registered native `TextureId` after the 3D viewport resizes.
    pub fn update_native_texture(&mut self, id: egui::TextureId, view: &wgpu::TextureView) {
        let bind_group = self.create_tex_bind_group(view, true, true);
        self.native_textures.insert(id, NativeTexture { bind_group });
    }

    fn create_tex_bind_group(
        &self,
        view: &wgpu::TextureView,
        linear_filter: bool,
        is_linear_texture: bool,
    ) -> wgpu::BindGroup {
        let sampler = if linear_filter { &self.sampler_linear } else { &self.sampler_nearest };
        let flags_buf = if is_linear_texture { &self.flags_linear_buf } else { &self.flags_srgb_buf };
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("egui_tex_bg"),
            layout: &self.tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: flags_buf.as_entire_binding(),
                },
            ],
        })
    }

    /// Uploads new/updated `egui` textures (call BEFORE `render`).
    pub fn apply_texture_sets(&mut self, delta: &egui::TexturesDelta) {
        for (id, deltas) in &delta.set {
            for image_delta in deltas {
                let egui::ImageData::Color(color_img) = &image_delta.image;
                let [w, h] = color_img.resolution();
                let raw_bytes = color_img.as_raw();
                let linear_filter =
                    image_delta.options.magnification == egui::TextureFilter::Linear;

                if let Some(pos) = image_delta.pos
                    && let Some(existing) = self.managed_textures.get(id)
                {
                    self.queue.write_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &existing.texture,
                            mip_level: 0,
                            origin: wgpu::Origin3d {
                                x: pos[0] as u32,
                                y: pos[1] as u32,
                                z: 0,
                            },
                            aspect: wgpu::TextureAspect::All,
                        },
                        raw_bytes,
                        wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some((w * 4) as u32),
                            rows_per_image: Some(h as u32),
                        },
                        wgpu::Extent3d {
                            width: w as u32,
                            height: h as u32,
                            depth_or_array_layers: 1,
                        },
                    );
                    continue;
                }

                let texture = self.device.create_texture(&wgpu::TextureDescriptor {
                    label: Some("egui_managed_tex"),
                    size: wgpu::Extent3d {
                        width: (w as u32).max(1),
                        height: (h as u32).max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                    texture_binding_view_dimension: None,
                });
                self.queue.write_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    raw_bytes,
                    wgpu::TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some((w * 4) as u32),
                        rows_per_image: Some(h as u32),
                    },
                    wgpu::Extent3d {
                        width: w as u32,
                        height: h as u32,
                        depth_or_array_layers: 1,
                    },
                );
                let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
                let bind_group = self.create_tex_bind_group(&view, linear_filter, false);
                self.managed_textures.insert(*id, ManagedTexture { texture, bind_group });
            }
        }
    }

    /// Frees released `egui` textures (call AFTER `render` & queue submit).
    pub fn free_textures(&mut self, delta: &egui::TexturesDelta) {
        for id in &delta.free {
            self.managed_textures.remove(id);
        }
    }

    /// Uploads tessellated `egui` meshes and records a single render pass onto `target_view`.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        target_view: &wgpu::TextureView,
        width_px: u32,
        height_px: u32,
        pixels_per_point: f32,
        primitives: &[egui::ClippedPrimitive],
    ) {
        if width_px == 0 || height_px == 0 {
            return;
        }

        let ppp = pixels_per_point.max(0.5);
        let uniforms = EguiUniforms {
            screen_size_points: [width_px as f32 / ppp, height_px as f32 / ppp],
            _pad: [0.0; 2],
        };
        self.queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        // Pack all meshes into contiguous vertex/index uploads (zero GPU allocations in steady state).
        struct DrawCmd {
            tex_id: egui::TextureId,
            scissor: [u32; 4],
            index_start: u32,
            index_count: u32,
            base_vertex: i32,
        }

        let mut all_verts: Vec<egui::epaint::Vertex> = Vec::with_capacity(8192);
        let mut all_indices: Vec<u32> = Vec::with_capacity(16384);
        let mut draws: Vec<DrawCmd> = Vec::with_capacity(primitives.len());

        for prim in primitives {
            let egui::epaint::Primitive::Mesh(mesh) = &prim.primitive else {
                continue;
            };
            if mesh.vertices.is_empty() || mesh.indices.is_empty() {
                continue;
            }
            let min_x = (prim.clip_rect.min.x * ppp).round().max(0.0) as u32;
            let min_y = (prim.clip_rect.min.y * ppp).round().max(0.0) as u32;
            let max_x = (prim.clip_rect.max.x * ppp).round().max(0.0) as u32;
            let max_y = (prim.clip_rect.max.y * ppp).round().max(0.0) as u32;
            let sx = min_x.min(width_px);
            let sy = min_y.min(height_px);
            let ex = max_x.min(width_px);
            let ey = max_y.min(height_px);
            if ex <= sx || ey <= sy {
                continue;
            }

            let base_vertex = all_verts.len() as i32;
            let index_start = all_indices.len() as u32;
            all_verts.extend_from_slice(&mesh.vertices);
            all_indices.extend_from_slice(&mesh.indices);
            draws.push(DrawCmd {
                tex_id: mesh.texture_id,
                scissor: [sx, sy, ex - sx, ey - sy],
                index_start,
                index_count: mesh.indices.len() as u32,
                base_vertex,
            });
        }

        if all_verts.len() > self.vertex_cap {
            self.vertex_cap = all_verts.len().next_power_of_two();
            self.vertex_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("egui_vtx_buf"),
                size: (self.vertex_cap * core::mem::size_of::<egui::epaint::Vertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if all_indices.len() > self.index_cap {
            self.index_cap = all_indices.len().next_power_of_two();
            self.index_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("egui_idx_buf"),
                size: (self.index_cap * core::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }

        if !all_verts.is_empty() {
            self.queue.write_buffer(&self.vertex_buf, 0, bytemuck::cast_slice(&all_verts));
        }
        if !all_indices.is_empty() {
            self.queue.write_buffer(&self.index_buf, 0, bytemuck::cast_slice(&all_indices));
        }

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("fornax_studio_egui_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target_view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.011,
                        g: 0.014,
                        b: 0.022,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_bg, &[]);
        pass.set_vertex_buffer(0, self.vertex_buf.slice(..));
        pass.set_index_buffer(self.index_buf.slice(..), wgpu::IndexFormat::Uint32);

        for d in &draws {
            let bg = match d.tex_id {
                egui::TextureId::Managed(_) => {
                    self.managed_textures.get(&d.tex_id).map(|t| &t.bind_group)
                }
                egui::TextureId::User(_) => {
                    self.native_textures.get(&d.tex_id).map(|t| &t.bind_group)
                }
            };
            let Some(bg) = bg else { continue };
            pass.set_scissor_rect(d.scissor[0], d.scissor[1], d.scissor[2], d.scissor[3]);
            pass.set_bind_group(1, bg, &[]);
            pass.draw_indexed(d.index_start..(d.index_start + d.index_count), d.base_vertex, 0..1);
        }
    }
}
