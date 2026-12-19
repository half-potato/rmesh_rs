//! Render pass that draws opaque primitives to their own color + depth targets.

use crate::geometry::{PrimitiveGeometry, PrimitiveVertex};
use crate::material::MaterialRegistry;
use bytemuck::{Pod, Zeroable};
use rmesh_interact::Primitive;

static PRIMITIVE_WGSL: rmesh_util::HotShader = rmesh_util::hot_shader!("wgsl/primitive.wgsl");
static PRIMITIVE_MRT_WGSL: rmesh_util::HotShader =
    rmesh_util::hot_shader!("wgsl/primitive_mrt.wgsl");
static CONTACT_SHADOW_WGSL: rmesh_util::HotShader =
    rmesh_util::hot_shader!("wgsl/contact_shadow.wgsl");
static SHADOW_DEPTH_WGSL: rmesh_util::HotShader =
    rmesh_util::hot_shader!("wgsl/shadow_depth.wgsl");

/// A single dynamic point or spot light passed to the PBR primitive shader.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct SceneLamp {
    /// `xyz` = world position, `w > 0.5` indicates a spotlight.
    pub position: [f32; 4],
    /// `rgb` = linear color, `w` = effective intensity (including optional shadow attenuation).
    pub color: [f32; 4],
    /// `xyz` = unit spotlight direction, `w` = cos(outer cone angle).
    pub direction: [f32; 4],
}

/// Shared scene lighting uniform for PBR primitives (HDRI + up to 16 dynamic lights).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct SceneLightUniforms {
    pub eye_pos: [f32; 4],
    pub env_params0: [f32; 4], // (intensity, cos_yaw, sin_yaw, max_mip)
    pub env_params1: [f32; 4], // (diffuse_scale, specular_scale, ao_strength, fallback_ambient)
    pub counts: [u32; 4],      // x = lamp_count
    pub lamps: [SceneLamp; 16],
}

impl Default for SceneLightUniforms {
    fn default() -> Self {
        Self {
            eye_pos: [0.0, 0.0, -2.0, 0.0],
            env_params0: [0.0, 1.0, 0.0, 7.0],
            env_params1: [1.0, 1.0, 1.0, 1.0],
            counts: [0; 4],
            lamps: [SceneLamp::default(); 16],
        }
    }
}

/// Ground-projected soft contact shadow descriptor for a standing/walking character.
#[derive(Copy, Clone, Debug)]
pub struct ContactShadow {
    pub center: glam::Vec3,
    pub normal: glam::Vec3,
    pub radius: f32,
    pub opacity: f32,
    pub softness: f32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ContactShadowUniformsPadded {
    vp: [[f32; 4]; 4],
    center_radius: [f32; 4],
    axis_u: [f32; 4],
    axis_v: [f32; 4],
    _pad: [f32; 36], // pad to 256 bytes
}

const MAX_CONTACT_SHADOWS: u64 = 16;

/// Uniform data for one primitive draw call, padded to 256 bytes for dynamic offsets.
#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub struct PrimitiveUniformsPadded {
    pub vp: [[f32; 4]; 4],       // 64 bytes
    pub model: [[f32; 4]; 4],    // 64 bytes
    pub color: [f32; 4],         // 16 bytes (base_color_factor RGBA)
    pub roughness_factor: f32,   // 4 bytes
    pub metallic_factor: f32,    // 4 bytes
    pub occlusion_strength: f32, // 4 bytes
    pub normal_scale: f32,       // 4 bytes
    pub tex_flags: u32, // 4 bytes (bit0=base_color, bit1=metal_rough, bit2=normal, bit3=occlusion)
    pub _pad2: u32,     // 4 bytes (alignment)
    pub _pad: [f32; 22], // 88 bytes → total 256
}

const UNIFORM_ALIGN: u64 = 256;
const MAX_PRIMITIVES: u64 = 256;

/// Default primitive colors (indexed by PrimitiveKind::index()).
const PRIMITIVE_COLORS: [[f32; 4]; 4] = [
    [0.8, 0.3, 0.2, 1.0], // Cube: red-ish
    [0.2, 0.5, 0.8, 1.0], // Sphere: blue-ish
    [0.3, 0.7, 0.3, 1.0], // Plane: green-ish
    [0.7, 0.5, 0.2, 1.0], // Cylinder: orange-ish
];

/// Offscreen color + depth targets for primitive rendering.
pub struct PrimitiveTargets {
    pub color_texture: wgpu::Texture,
    pub color_view: wgpu::TextureView,
    pub depth_texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

impl PrimitiveTargets {
    pub fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let color_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("prim_color"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let color_view = color_texture.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("prim_depth"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());

        Self {
            color_texture,
            color_view,
            depth_texture,
            depth_view,
        }
    }
}

/// Additional MRT target views for primitive rendering when deferred shading is active.
pub struct MrtViews<'a> {
    pub aux0_view: &'a wgpu::TextureView,
    pub normals_view: &'a wgpu::TextureView,
    pub albedo_view: &'a wgpu::TextureView,
}

/// Pipeline and resources for rendering primitives.
pub struct PrimitivePipeline {
    pub pipeline: wgpu::RenderPipeline,
    pub pipeline_mrt: wgpu::RenderPipeline,
    pub contact_shadow_pipeline: wgpu::RenderPipeline,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub scene_light_bgl: wgpu::BindGroupLayout,
    pub uniform_buffer: wgpu::Buffer,
    pub bind_group: wgpu::BindGroup,
    pub scene_light_uniform: wgpu::Buffer,
    pub default_scene_light_bg: wgpu::BindGroup,
    contact_shadow_uniform: wgpu::Buffer,
    contact_shadow_bg: wgpu::BindGroup,
}

fn create_fallback_cubemap(device: &wgpu::Device) -> (wgpu::TextureView, wgpu::Sampler) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("prim_fallback_env_cube"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::Cube),
        ..Default::default()
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("prim_fallback_env_sampler"),
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        mipmap_filter: wgpu::MipmapFilterMode::Linear,
        ..Default::default()
    });
    (view, sampler)
}

impl PrimitivePipeline {
    /// `formats` must match the `RenderTargets` these primitives composite
    /// into — primitives and volumes render into the same G-buffer.
    pub fn new(
        device: &wgpu::Device,
        material_bgl: &wgpu::BindGroupLayout,
        formats: rmesh_util::shared::GBufferFormats,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("primitive.wgsl"),
            source: wgpu::ShaderSource::Wgsl(PRIMITIVE_WGSL.as_str().into()),
        });
        let shader_mrt = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("primitive_mrt.wgsl"),
            source: wgpu::ShaderSource::Wgsl(PRIMITIVE_MRT_WGSL.as_str().into()),
        });
        let shader_shadow = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("contact_shadow.wgsl"),
            source: wgpu::ShaderSource::Wgsl(CONTACT_SHADOW_WGSL.as_str().into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prim_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                        PrimitiveUniformsPadded,
                    >() as u64),
                },
                count: None,
            }],
        });

        let scene_light_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("prim_scene_light_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<SceneLightUniforms>() as u64,
                        ),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // Forward PBR pipeline uses 3 bind groups:
        // group 0 = per-primitive uniforms, group 1 = material textures, group 2 = scene HDRI + lamps
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prim_layout"),
            bind_group_layouts: &[&bind_group_layout, material_bgl, &scene_light_bgl],
            immediate_size: 0,
        });
        // MRT pipeline retains the 2-bind-group layout
        let pipeline_mrt_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("prim_mrt_layout"),
            bind_group_layouts: &[&bind_group_layout, material_bgl],
            immediate_size: 0,
        });

        // The compositor's OWN HDR colour target (`PrimitiveTargets::color_texture`),
        // used by the non-MRT `prim_pipeline` below. This is deliberately NOT one of
        // the G-buffer attachments — it used to share a local with them, so narrowing
        // the G-buffer would have silently narrowed this unrelated HDR texture too.
        let color_format = wgpu::TextureFormat::Rgba16Float;

        let vertex_state = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PrimitiveVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0, // position
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1, // normal
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2, // uv
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 3, // tangent
                },
            ],
        };

        let depth_stencil = wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: true,
            depth_compare: wgpu::CompareFunction::Less,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        };

        let primitive_state = wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: Some(wgpu::Face::Back),
            ..Default::default()
        };

        // Single-target pipeline (non-MRT)
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prim_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: std::slice::from_ref(&vertex_state),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: color_format,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: primitive_state,
            depth_stencil: Some(depth_stencil.clone()),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // MRT pipeline — the four targets must match the volume path's
        // G-buffer attachment-for-attachment, so they come from the same
        // `formats` set rather than a shared local. Slots 0, 1 and 3 used to
        // share one `opaque_target`, which silently coupled them.
        let mrt_target = |format: wgpu::TextureFormat| {
            Some(wgpu::ColorTargetState {
                format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })
        };
        let pipeline_mrt = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("prim_pipeline_mrt"),
            layout: Some(&pipeline_mrt_layout),
            vertex: wgpu::VertexState {
                module: &shader_mrt,
                entry_point: Some("vs_main"),
                buffers: &[vertex_state],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader_mrt,
                entry_point: Some("fs_main"),
                targets: &[
                    mrt_target(formats.color),   // location(0): albedo
                    mrt_target(formats.aux0),    // location(1): roughness, 0, metallic
                    mrt_target(formats.normals), // location(2): normals
                    mrt_target(formats.depth),   // location(3): depth, occlusion, 0
                ],
                compilation_options: Default::default(),
            }),
            primitive: primitive_state,
            depth_stencil: Some(depth_stencil),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prim_uniforms"),
            size: UNIFORM_ALIGN * MAX_PRIMITIVES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prim_bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &uniform_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(
                        std::mem::size_of::<PrimitiveUniformsPadded>() as u64
                    ),
                }),
            }],
        });

        let scene_light_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("prim_scene_light_uniform"),
            size: std::mem::size_of::<SceneLightUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let (fallback_cube, fallback_sampler) = create_fallback_cubemap(device);
        let default_scene_light_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prim_default_scene_light_bg"),
            layout: &scene_light_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene_light_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&fallback_cube),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&fallback_cube),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&fallback_sampler),
                },
            ],
        });

        // Contact shadow pipeline (multiplicative ground darkening drawn after volumes)
        let contact_shadow_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("contact_shadow_bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                            ContactShadowUniformsPadded,
                        >() as u64),
                    },
                    count: None,
                }],
            });
        let contact_shadow_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("contact_shadow_layout"),
                bind_group_layouts: &[&contact_shadow_bgl],
                immediate_size: 0,
            });
        let contact_shadow_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("contact_shadow_pipeline"),
                layout: Some(&contact_shadow_layout),
                vertex: wgpu::VertexState {
                    module: &shader_shadow,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader_shadow,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: color_format,
                        blend: Some(wgpu::BlendState {
                            color: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                                operation: wgpu::BlendOperation::Add,
                            },
                            alpha: wgpu::BlendComponent {
                                src_factor: wgpu::BlendFactor::Zero,
                                dst_factor: wgpu::BlendFactor::One,
                                operation: wgpu::BlendOperation::Add,
                            },
                        }),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    cull_mode: None,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: false,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });
        let contact_shadow_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contact_shadow_uniforms"),
            size: UNIFORM_ALIGN * MAX_CONTACT_SHADOWS,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let contact_shadow_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("contact_shadow_bg"),
            layout: &contact_shadow_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &contact_shadow_uniform,
                    offset: 0,
                    size: wgpu::BufferSize::new(
                        std::mem::size_of::<ContactShadowUniformsPadded>() as u64,
                    ),
                }),
            }],
        });

        Self {
            pipeline,
            pipeline_mrt,
            contact_shadow_pipeline,
            bind_group_layout,
            scene_light_bgl,
            uniform_buffer,
            bind_group,
            scene_light_uniform,
            default_scene_light_bg,
            contact_shadow_uniform,
            contact_shadow_bg,
        }
    }

    /// Update the scene lighting uniform buffer (HDRI settings, eye position, dynamic lights).
    pub fn update_scene_lighting(&self, queue: &wgpu::Queue, lighting: &SceneLightUniforms) {
        queue.write_buffer(&self.scene_light_uniform, 0, bytemuck::bytes_of(lighting));
    }

    /// Create a scene lighting bind group referencing live HDRI cubemaps (prefiltered + irradiance).
    pub fn create_scene_light_bind_group(
        &self,
        device: &wgpu::Device,
        env_cube: &wgpu::TextureView,
        env_irradiance: &wgpu::TextureView,
        env_sampler: &wgpu::Sampler,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("prim_scene_light_bg"),
            layout: &self.scene_light_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.scene_light_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(env_cube),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(env_irradiance),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(env_sampler),
                },
            ],
        })
    }
}

/// Record a primitive render pass using the default scene lighting bind group.
///
/// When `mrt_views` is `Some`, renders to 4 MRT targets (color + aux0 + normals + depth)
/// for deferred shading. Otherwise renders to a single color target.
#[allow(clippy::too_many_arguments)]
pub fn record_primitive_pass(
    encoder: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    pipeline: &PrimitivePipeline,
    geometry: &PrimitiveGeometry,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    primitives: &[Primitive],
    vp: &glam::Mat4,
    mrt_views: Option<MrtViews>,
    material_registry: Option<&MaterialRegistry>,
) {
    record_primitive_pass_lit(
        encoder,
        queue,
        pipeline,
        geometry,
        color_view,
        depth_view,
        primitives,
        vp,
        mrt_views,
        material_registry,
        None,
    );
}

/// Record a primitive render pass with an optional HDRI + dynamic-lamp lighting bind group.
#[allow(clippy::too_many_arguments)]
pub fn record_primitive_pass_lit(
    encoder: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    pipeline: &PrimitivePipeline,
    geometry: &PrimitiveGeometry,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    primitives: &[Primitive],
    vp: &glam::Mat4,
    mrt_views: Option<MrtViews>,
    material_registry: Option<&MaterialRegistry>,
    scene_light_bg: Option<&wgpu::BindGroup>,
) {
    let clear_ops = wgpu::Operations {
        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
        store: wgpu::StoreOp::Store,
    };

    let color_attachment = Some(wgpu::RenderPassColorAttachment {
        view: color_view,
        resolve_target: None,
        ops: clear_ops,
        depth_slice: None,
    });

    // Build color attachments based on MRT mode
    let mrt_attachments;
    let single_attachments;
    let color_attachments: &[Option<wgpu::RenderPassColorAttachment>] =
        if let Some(ref mrt) = mrt_views {
            mrt_attachments = [
                color_attachment,
                Some(wgpu::RenderPassColorAttachment {
                    view: mrt.aux0_view,
                    resolve_target: None,
                    ops: clear_ops,
                    depth_slice: None,
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: mrt.normals_view,
                    resolve_target: None,
                    ops: clear_ops,
                    depth_slice: None,
                }),
                Some(wgpu::RenderPassColorAttachment {
                    view: mrt.albedo_view,
                    resolve_target: None,
                    ops: clear_ops,
                    depth_slice: None,
                }),
            ];
            &mrt_attachments
        } else {
            single_attachments = [color_attachment];
            &single_attachments
        };

    if primitives.is_empty() {
        // Still clear the targets
        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("prim_clear"),
            color_attachments,
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        return;
    }

    // Write uniforms for each primitive
    let vp_cols = vp.to_cols_array_2d();
    let count = primitives.len().min(MAX_PRIMITIVES as usize);

    use rmesh_interact::PrimitiveKind;

    for (i, prim) in primitives.iter().take(count).enumerate() {
        let model = prim.transform.model_matrix();
        let model_cols = model.to_cols_array_2d();
        let color = prim.color.unwrap_or_else(|| {
            if prim.kind.is_custom_mesh() {
                [0.7, 0.7, 0.7, 1.0]
            } else {
                PRIMITIVE_COLORS[prim.kind.index()]
            }
        });

        // Get material properties for texture flags
        let mat_props = material_registry
            .and_then(|reg| prim.material_index.map(|i| reg.properties_for(Some(i))))
            .unwrap_or_default();

        let u = PrimitiveUniformsPadded {
            vp: vp_cols,
            model: model_cols,
            color,
            roughness_factor: prim.roughness,
            metallic_factor: prim.metallic,
            occlusion_strength: mat_props.occlusion_strength,
            normal_scale: mat_props.normal_scale,
            tex_flags: mat_props.tex_flags(),
            _pad2: 0,
            _pad: [0.0; 22],
        };

        queue.write_buffer(
            &pipeline.uniform_buffer,
            i as u64 * UNIFORM_ALIGN,
            bytemuck::bytes_of(&u),
        );
    }

    // Record render pass
    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("primitives"),
        color_attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });

    let active_pipeline = if mrt_views.is_some() {
        &pipeline.pipeline_mrt
    } else {
        &pipeline.pipeline
    };
    rpass.set_pipeline(active_pipeline);
    if mrt_views.is_none() {
        rpass.set_bind_group(
            2,
            scene_light_bg.unwrap_or(&pipeline.default_scene_light_bg),
            &[],
        );
    }
    rpass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
    if let Some(ref cib) = geometry.custom_index_buffer {
        rpass.set_index_buffer(cib.slice(..), wgpu::IndexFormat::Uint32);
    }
    let mut using_custom_vb = false;

    for (i, prim) in primitives.iter().take(count).enumerate() {
        let offset = (i as u64 * UNIFORM_ALIGN) as u32;
        rpass.set_bind_group(0, &pipeline.bind_group, &[offset]);

        // Set material bind group (group 1)
        if let Some(reg) = material_registry {
            rpass.set_bind_group(1, reg.bind_group_for(prim.material_index), &[]);
        }

        if let PrimitiveKind::CustomMesh(mesh_id) = prim.kind {
            if let (Some(ref cvb), Some(slice)) = (
                &geometry.custom_vertex_buffer,
                geometry.custom_meshes.get(mesh_id),
            ) {
                if !using_custom_vb {
                    rpass.set_vertex_buffer(0, cvb.slice(..));
                    using_custom_vb = true;
                }
                if let Some(Some(idx_slice)) = geometry.custom_mesh_indices.get(mesh_id) {
                    rpass.draw_indexed(idx_slice.offset..(idx_slice.offset + idx_slice.count), 0, 0..1);
                } else {
                    rpass.draw(slice.offset..(slice.offset + slice.count), 0..1);
                }
            }
        } else {
            if using_custom_vb {
                rpass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
                using_custom_vb = false;
            }
            let slice = &geometry.kinds[prim.kind.index()];
            rpass.draw(slice.offset..(slice.offset + slice.count), 0..1);
        }
    }
}

/// Render soft ground-projected contact shadows on top of the HDR color target
/// (after volumetric tets), occluded by the opaque primitive depth buffer.
#[allow(clippy::too_many_arguments)]
pub fn record_contact_shadow_pass(
    encoder: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    pipeline: &PrimitivePipeline,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: &glam::Mat4,
    shadows: &[ContactShadow],
) {
    if shadows.is_empty() {
        return;
    }
    let count = shadows.len().min(MAX_CONTACT_SHADOWS as usize);
    let vp_cols = vp.to_cols_array_2d();
    for (i, s) in shadows.iter().take(count).enumerate() {
        let n = s.normal.normalize_or_zero();
        let n = if n.length_squared() > 1e-6 {
            n
        } else {
            glam::Vec3::new(0.0, 0.0, -1.0)
        };
        let ref_axis = if n.x.abs() < 0.9 {
            glam::Vec3::X
        } else {
            glam::Vec3::Y
        };
        let u_vec = n.cross(ref_axis).normalize() * s.radius;
        let v_vec = n.cross(u_vec).normalize() * s.radius;
        // Lift slightly along normal so it sits cleanly on top of ground without z-fighting
        let lifted = s.center + n * (s.radius * 0.04).max(0.01);
        let uniform = ContactShadowUniformsPadded {
            vp: vp_cols,
            center_radius: [lifted.x, lifted.y, lifted.z, s.radius],
            axis_u: [u_vec.x, u_vec.y, u_vec.z, s.opacity],
            axis_v: [v_vec.x, v_vec.y, v_vec.z, s.softness],
            _pad: [0.0; 36],
        };
        queue.write_buffer(
            &pipeline.contact_shadow_uniform,
            i as u64 * UNIFORM_ALIGN,
            bytemuck::bytes_of(&uniform),
        );
    }

    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("contact_shadows"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    rpass.set_pipeline(&pipeline.contact_shadow_pipeline);
    for i in 0..count {
        let offset = (i as u64 * UNIFORM_ALIGN) as u32;
        rpass.set_bind_group(0, &pipeline.contact_shadow_bg, &[offset]);
        rpass.draw(0..6, 0..1);
    }
}

/// Render the collision debug mesh as a single draw with identity transform and fixed color.
/// Renders into an existing color+depth target using LoadOp::Load (preserves prior content).
pub fn record_collision_debug_pass(
    encoder: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    pipeline: &PrimitivePipeline,
    geometry: &PrimitiveGeometry,
    color_view: &wgpu::TextureView,
    depth_view: &wgpu::TextureView,
    vp: &glam::Mat4,
    materials: &MaterialRegistry,
) {
    let vb = match geometry.collision_vertex_buffer {
        Some(ref vb) => vb,
        None => return,
    };
    if geometry.collision_vertex_count == 0 {
        return;
    }

    let model = glam::Mat4::IDENTITY;
    let u = PrimitiveUniformsPadded {
        vp: vp.to_cols_array_2d(),
        model: model.to_cols_array_2d(),
        color: [0.0, 1.0, 0.5, 0.4], // semi-transparent green
        roughness_factor: 1.0,
        metallic_factor: 0.0,
        occlusion_strength: 1.0,
        normal_scale: 1.0,
        tex_flags: 0,
        _pad2: 0,
        _pad: [0.0; 22],
    };

    // Write to the last uniform slot to avoid conflicts with regular primitives
    let offset = (MAX_PRIMITIVES - 1) * UNIFORM_ALIGN;
    queue.write_buffer(&pipeline.uniform_buffer, offset, bytemuck::bytes_of(&u));

    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("collision_debug"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color_view,
            resolve_target: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            },
            depth_slice: None,
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Load,
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });

    rpass.set_pipeline(&pipeline.pipeline);
    rpass.set_vertex_buffer(0, vb.slice(..));
    rpass.set_bind_group(0, &pipeline.bind_group, &[offset as u32]);
    rpass.set_bind_group(1, materials.bind_group_for(None), &[]);
    rpass.set_bind_group(2, &pipeline.default_scene_light_bg, &[]);
    rpass.draw(0..geometry.collision_vertex_count, 0..1);
}

/// Shared shadow-receiver uniform sampled by the Radiance Mesh interval shaders
/// to project real-time animated character shadows + 3D boot contact AO onto the scene.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CharShadowUniforms {
    /// World -> light clip space matrix (`glam::Mat4` RH `[0, 1]` depth).
    pub shadow_vp: [[f32; 4]; 4],
    /// `(strength, bias, texel_size, enabled)`
    pub params: [f32; 4],
    /// `(feet_x, feet_y, feet_z, contact_radius)` for 3D ground contact AO.
    pub contact: [f32; 4],
    /// `(contact_strength, light_is_spot, pcf_radius_texels, sky_tint)`
    pub extra: [f32; 4],
}

impl Default for CharShadowUniforms {
    fn default() -> Self {
        Self {
            shadow_vp: glam::Mat4::IDENTITY.to_cols_array_2d(),
            params: [0.0, 0.0008, 1.0 / 1024.0, 0.0],
            contact: [0.0, 0.0, 0.0, 0.45],
            extra: [0.0, 0.0, 1.5, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ShadowDrawUniformsPadded {
    vp: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    _pad: [f32; 32], // 128 + 128 = 256 bytes
}

/// Real-time depth shadow map (default 1024x1024) rendered from the dominant light
/// (HDRI sun or dynamic flashlight/flare) for opaque characters and props.
pub struct CharacterShadowMap {
    pub resolution: u32,
    pub depth_texture: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
    pub comparison_sampler: wgpu::Sampler,
    pub uniform_buffer: wgpu::Buffer,
    depth_pipeline: wgpu::RenderPipeline,
    draw_uniform_buffer: wgpu::Buffer,
    draw_bg: wgpu::BindGroup,
}

impl CharacterShadowMap {
    pub fn new(device: &wgpu::Device, resolution: u32) -> Self {
        let resolution = resolution.max(64);
        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("char_shadow_depth"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let depth_view = depth_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let comparison_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("char_shadow_cmp_sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("char_shadow_uniform"),
            size: std::mem::size_of::<CharShadowUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let draw_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("char_shadow_draw_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<
                        ShadowDrawUniformsPadded,
                    >() as u64),
                },
                count: None,
            }],
        });
        let draw_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("char_shadow_draw_layout"),
            bind_group_layouts: &[&draw_bgl],
            immediate_size: 0,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shadow_depth.wgsl"),
            source: wgpu::ShaderSource::Wgsl(SHADOW_DEPTH_WGSL.as_str().into()),
        });
        let vertex_state = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<PrimitiveVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 0,
                    shader_location: 0,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x3,
                    offset: 12,
                    shader_location: 1,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x2,
                    offset: 24,
                    shader_location: 2,
                },
                wgpu::VertexAttribute {
                    format: wgpu::VertexFormat::Float32x4,
                    offset: 32,
                    shader_location: 3,
                },
            ],
        };
        let depth_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("char_shadow_depth_pipeline"),
            layout: Some(&draw_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[vertex_state],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let draw_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("char_shadow_draw_uniforms"),
            size: UNIFORM_ALIGN * MAX_PRIMITIVES,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let draw_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char_shadow_draw_bg"),
            layout: &draw_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &draw_uniform_buffer,
                    offset: 0,
                    size: wgpu::BufferSize::new(
                        std::mem::size_of::<ShadowDrawUniformsPadded>() as u64,
                    ),
                }),
            }],
        });

        Self {
            resolution,
            depth_texture,
            depth_view,
            comparison_sampler,
            uniform_buffer,
            depth_pipeline,
            draw_uniform_buffer,
            draw_bg,
        }
    }

    /// Create the shadow-receiver bind group matching `ComputeIntervalPipelines::char_shadow_bgl()`.
    pub fn create_receiver_bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("char_shadow_receiver_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: self.uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&self.depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.comparison_sampler),
                },
            ],
        })
    }

    pub fn update_uniforms(&self, queue: &wgpu::Queue, uniforms: &CharShadowUniforms) {
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(uniforms));
    }

    pub fn disable(&self, queue: &wgpu::Queue) {
        let mut u = CharShadowUniforms::default();
        u.params[2] = 1.0 / self.resolution as f32;
        self.update_uniforms(queue, &u);
    }
}

/// Render opaque shadow-casting primitives (e.g. skinned character meshes) into `shadow_map`.
pub fn record_character_shadow_pass(
    encoder: &mut wgpu::CommandEncoder,
    queue: &wgpu::Queue,
    shadow_map: &CharacterShadowMap,
    geometry: &PrimitiveGeometry,
    primitives: &[Primitive],
    shadow_vp: &glam::Mat4,
) {
    let vp_cols = shadow_vp.to_cols_array_2d();
    let count = primitives.len().min(MAX_PRIMITIVES as usize);
    for (i, prim) in primitives.iter().take(count).enumerate() {
        let u = ShadowDrawUniformsPadded {
            vp: vp_cols,
            model: prim.transform.model_matrix().to_cols_array_2d(),
            _pad: [0.0; 32],
        };
        queue.write_buffer(
            &shadow_map.draw_uniform_buffer,
            i as u64 * UNIFORM_ALIGN,
            bytemuck::bytes_of(&u),
        );
    }

    let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("char_shadow_depth_pass"),
        color_attachments: &[],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: &shadow_map.depth_view,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Store,
            }),
            stencil_ops: None,
        }),
        ..Default::default()
    });
    if count == 0 {
        return;
    }

    use rmesh_interact::PrimitiveKind;
    rpass.set_pipeline(&shadow_map.depth_pipeline);
    rpass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
    if let Some(ref cib) = geometry.custom_index_buffer {
        rpass.set_index_buffer(cib.slice(..), wgpu::IndexFormat::Uint32);
    }
    let mut using_custom_vb = false;
    for (i, prim) in primitives.iter().take(count).enumerate() {
        let offset = (i as u64 * UNIFORM_ALIGN) as u32;
        rpass.set_bind_group(0, &shadow_map.draw_bg, &[offset]);
        if let PrimitiveKind::CustomMesh(mesh_id) = prim.kind {
            if let (Some(ref cvb), Some(slice)) = (
                &geometry.custom_vertex_buffer,
                geometry.custom_meshes.get(mesh_id),
            ) {
                if !using_custom_vb {
                    rpass.set_vertex_buffer(0, cvb.slice(..));
                    using_custom_vb = true;
                }
                if let Some(Some(idx_slice)) = geometry.custom_mesh_indices.get(mesh_id) {
                    rpass.draw_indexed(
                        idx_slice.offset..(idx_slice.offset + idx_slice.count),
                        0,
                        0..1,
                    );
                } else {
                    rpass.draw(slice.offset..(slice.offset + slice.count), 0..1);
                }
            }
        } else {
            if using_custom_vb {
                rpass.set_vertex_buffer(0, geometry.vertex_buffer.slice(..));
                using_custom_vb = false;
            }
            let slice = &geometry.kinds[prim.kind.index()];
            rpass.draw(slice.offset..(slice.offset + slice.count), 0..1);
        }
    }
}
