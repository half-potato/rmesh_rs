//! rmesh-viewer-web: WebAssembly viewer for .rmesh files.
//!
//! Exposes a `WebViewer` struct to JavaScript via wasm-bindgen.
//! Uses the same rendering pipeline as the native rmesh-viewer.

#![allow(dead_code)]

use rmesh_viewer_core::quality::{QualityPreset, SortMode};
use wasm_bindgen::prelude::*;
use wgpu::util::DeviceExt;

use rmesh_compositor::{
    record_character_shadow_pass, record_primitive_pass_lit, CharacterShadowMap, MaterialRegistry,
    PrimitiveGeometry, PrimitivePipeline, PrimitiveTargets,
};
use rmesh_viewer_core::{
    assets::{update_skinned_model, SkinningScratch},
    game::{
        build_primitive_scene_lighting, compute_character_shadow_uniforms, AiWalker,
        FirstPersonPlayer, MoveInput, ThirdPersonController,
    },
    light_bake::BakeQuality,
};
use rmesh_interact::{InteractEvent, InteractResult, PrimitiveKind};
use rmesh_render::{
    create_blit_bind_group, create_compute_bind_group, create_compute_interval_gen_bind_group,
    create_compute_interval_indirect_convert_bind_group, create_compute_interval_render_bind_group,
    create_hw_compute_bind_group, create_render_bind_group, create_skybox_blit_bind_group,
    BlitPipeline, ComputeIntervalPipelines, ForwardComputeBindGroups, ForwardHwComputeBindGroups,
    ForwardPipelines, MaterialBuffers, RenderTargets, SceneBuffers, SkyboxBlitPipeline,
    SkyboxBlitUniform,
};
use rmesh_render::{
    record_blit, record_compute_interval_after_sort, record_compute_interval_project,
    record_skybox_blit,
};
use rmesh_sort::CpuSorter;
use rmesh_util::camera::Camera;
use rmesh_util::shared::{GBufferFormats, Uniforms};
use rmesh_viewer_core::{
    flare::FlareSystem,
    hdri::{HdriPreset, HdriSettings},
    light_bake::{default_light, LightBake},
};
use std::sync::Arc;

use glam::Vec3;

use rmesh_interact::{InteractContext, InteractKey, Primitive, TransformInteraction};

#[wasm_bindgen(start)]
pub fn main() {
    console_error_panic_hook::set_once();
    console_log::init_with_level(log::Level::Info).ok();
}

/// Internal state for a loaded scene (separated so `WebViewer` can exist without a scene).
#[allow(dead_code)]
struct SceneState {
    buffers: SceneBuffers,
    material: MaterialBuffers,
    /// Legacy projection bindings required by the shared recorder signature.
    /// Both web sort precisions use the lean HW projection bindings below.
    compute_bg: ForwardComputeBindGroups,
    /// Baked geometry projection bindings fit the baseline eight-buffer cap.
    hw_compute_bg: ForwardHwComputeBindGroups,
    /// Interval gen bind group reading from `buffers.sort_values`. The web
    /// viewer overwrites `sort_values` with CPU-sorted indices between the
    /// project and after-sort submits, so we never need the B (ping-pong)
    /// variant.
    gen_bg_a: wgpu::BindGroup,
    /// Forward render bind groups (legacy HW-raster path). The A variant
    /// references `buffers.sort_values`; in the forward path it also reads
    /// the CPU-sorted indices we write before the render pass.
    render_bg: wgpu::BindGroup,
    quad_render_bg: wgpu::BindGroup,
    prepass_bg: wgpu::BindGroup,
    #[allow(dead_code)]
    /// Interval render bind group (non-PBR: aux_data + tet_indices are dummy).
    ci_render_bg: wgpu::BindGroup,
    /// Indirect convert bind group (turns instance_count into a mesh dispatch).
    ci_convert_bg: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    skybox_blit_bg: Option<wgpu::BindGroup>,
    sh_coeffs_buf: wgpu::Buffer,
    sh_degree: u32,
    tet_count: u32,
    /// CPU sorter workspace + scene arrays. Per-frame cull+sort produces
    /// `sorted_indices` which we upload to `buffers.sort_values` before the
    /// interval gen step when the CPU fallback is selected.
    cpu_sorter: CpuSorter,
    importance_mask: Vec<u32>,
    importance_kept: u32,
    importance_scores: Vec<f32>,
    max_od: Vec<f32>,
    opacity: Vec<f32>,
    neighbors: Vec<i32>,
    topology: Option<rmesh_pbd::MeshTopology>,
    vertex_density: Option<Vec<f32>>,
    arrays: Arc<rmesh_data::SceneData>,
    light_bake: LightBake,
    material_min_t: f32,
    shell: rmesh_render::ShellBuffers,
    shell_bg: wgpu::BindGroup,
    last_sort_vp: Option<[f32; 16]>,
    visible_count: usize,
    gpu_sort: Option<rmesh_sort::RadixSortState>,
    active_cap: u32,
    base_tet_count: u32,
    lod_cut: Option<rmesh_viewer_core::lod::LodCut>,
    lod_data: Option<rmesh_data::LodData>,
    lod_active_mask: Vec<u32>,
    lod_active_count: u32,
}

struct VertexGrab {
    solver: rmesh_pbd::PbdSolver,
    initial: Vec<(u32, [f32; 3])>,
    original: Vec<f32>,
    delta: [f32; 2],
    readback: Option<rmesh_viewer_core::vertices::VertexReadback>,
    restore_gpu_sort: bool,
}

#[wasm_bindgen]
pub struct WebViewer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    camera: Camera,
    pipelines: ForwardPipelines,
    compute_interval_pipelines: ComputeIntervalPipelines,
    /// Persistent staging-buffer pool for CPU-sort `sort_values` /
    /// `indirect_args` writes. Without this, every frame's `queue.write_buffer`
    /// would allocate a fresh ~19 MB staging buffer, leaking memory.
    staging_belt: wgpu::util::StagingBelt,
    blit_pipeline: BlitPipeline,
    skybox_blit_pipeline: SkyboxBlitPipeline,
    skybox_blit_uniform: wgpu::Buffer,
    shell_pipeline: rmesh_render::ShellPipeline,
    energy_shell_pipeline: rmesh_render::ShellPipeline,
    shell_enabled: bool,
    importance_enabled: bool,
    importance_threshold: f32,
    shell_threshold: f32,
    shell_erosion: u32,
    shell_cull: bool,
    shell_bias: f32,
    shell_only: bool,
    shell_entry: bool,
    show_scene: bool,
    shell_hiz: rmesh_render::ShellHiZ,
    shell_hiz_pipelines: rmesh_render::ShellHiZPipelines,
    targets: RenderTargets,
    scene: Option<SceneState>,
    // Primitives
    primitive_geometry: PrimitiveGeometry,
    primitive_pipeline: PrimitivePipeline,
    primitive_targets: PrimitiveTargets,
    char_shadow_map: CharacterShadowMap,
    material_registry: MaterialRegistry,
    show_primitives: bool,
    // Interaction
    interaction: TransformInteraction,
    primitives: Vec<Primitive>,
    next_primitive_id: u32,
    /// Render path selection. Defaults to `Interval`; the UI dropdown can
    /// toggle to `Forward` (the legacy HW-raster path, same as the viewer
    /// shipped before interval shading was wired up).
    render_mode: WebRenderMode,
    flares: FlareSystem,
    last_frame: web_time::Instant,
    gpu_sort_pipelines: Option<rmesh_sort::RadixSortPipelines>,
    use_gpu_sort: bool,
    sort_bits: u32,
    quality_knob: f32,
    flare_model: Option<rmesh_anim::GltfScene>,
    animation: Option<rmesh_anim::GltfScene>,
    animation_offsets: (usize, usize),
    walker_model: Option<rmesh_anim::GltfScene>,
    walker_offsets: (usize, usize),
    skinning_scratch: SkinningScratch,
    player: Option<FirstPersonPlayer>,
    third_person: Option<ThirdPersonController>,
    walker: Option<AiWalker>,
    move_input: MoveInput,
    scene_light_bg: Option<wgpu::BindGroup>,
    vertex_grab: Option<VertexGrab>,
    pbd_pipelines: Option<rmesh_pbd::PbdPipelines>,
    max_storage_buffer_bytes: u64,
    rmesh003_stream: Option<rmesh_data::rmesh003::Rmesh003Stream>,
    hdri_settings: HdriSettings,
    hdri_custom_bytes: Option<Vec<u8>>,
}

/// Render modes share projection, sorting, baked lighting, and compositing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum WebRenderMode {
    /// Compute-interval shading (default): one compute pass to emit interval
    /// geometry, then an instanced indexed draw.
    Interval,
    /// Legacy forward HW-raster: one draw_indirect call per visible tet
    /// (12 vertices each). Slower but visually identical when sorted right.
    Forward,
    Quad,
}

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen]
impl WebViewer {
    /// Create a viewer attached to a `<canvas>` element by its DOM id. Async — must `await` in JS.
    pub async fn create(canvas_id: &str) -> Result<WebViewer, JsValue> {
        let window = web_sys::window().ok_or("no window")?;
        let document = window.document().ok_or("no document")?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| format!("no element with id '{canvas_id}'"))?;
        let canvas: web_sys::HtmlCanvasElement =
            canvas.dyn_into().map_err(|_| "element is not a canvas")?;

        let width = canvas.client_width().max(1) as u32;
        let height = canvas.client_height().max(1) as u32;
        canvas.set_width(width);
        canvas.set_height(height);

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::BROWSER_WEBGPU,
            ..Default::default()
        });

        let surface = instance
            .create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| format!("create_surface: {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|e| format!("request_adapter: {e}"))?;

        log::info!("GPU: {:?}", adapter.get_info().name);

        let adapter_limits = adapter.limits();
        log::info!(
            "Adapter limits: storage_buffers/stage={}, bind_groups={}, storage_buffer_max={}, workgroup_storage={}",
            adapter_limits.max_storage_buffers_per_shader_stage,
            adapter_limits.max_bind_groups,
            adapter_limits.max_storage_buffer_binding_size,
            adapter_limits.max_compute_workgroup_storage_size,
        );

        if adapter_limits.max_storage_buffers_per_shader_stage < 8 {
            return Err(
                "This viewer requires WebGPU with at least 8 storage buffers per shader stage"
                    .into(),
            );
        }
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("rmesh-web device"),
                required_features: adapter.features()
                    & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::SHADER_F16),
                required_limits: wgpu::Limits { max_storage_buffers_per_shader_stage: 8, ..adapter_limits.clone() },
                ..Default::default()
            })
            .await
            .map_err(|e| format!("request_device: {e}"))?;

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .find(|f| !f.is_srgb())
            .copied()
            .unwrap_or(surface_caps.formats[0]);

        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&device, &surface_config);

        let formats = GBufferFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            ..Default::default()
        };

        log::info!("Compiling shader pipelines...");
        let pipelines = ForwardPipelines::new_baked(&device, formats);
        let mut compute_interval_pipelines = ComputeIntervalPipelines::new_baked(&device, formats);
        let char_shadow_map = CharacterShadowMap::new(&device, 1024);
        let char_shadow_bg = char_shadow_map
            .create_receiver_bind_group(&device, &compute_interval_pipelines.char_shadow_bgl);
        compute_interval_pipelines.set_character_shadow_bind_group(Some(char_shadow_bg));
        let blit_pipeline = BlitPipeline::new(&device, surface_format);
        let skybox_blit_pipeline = SkyboxBlitPipeline::new(&device, surface_format);
        let skybox_blit_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("skybox_blit_uniform"),
            size: std::mem::size_of::<SkyboxBlitUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let targets = RenderTargets::new_color_only(&device, width, height, formats);

        let camera = Camera::new(Vec3::new(0.0, 3.0, -2.0));

        // Primitive setup
        let primitive_geometry = PrimitiveGeometry::new(&device);
        let material_registry = MaterialRegistry::new(&device, &queue);
        let primitive_pipeline =
            PrimitivePipeline::new(&device, &material_registry.bind_group_layout, formats);
        let primitive_targets = PrimitiveTargets::new(&device, width, height);

        let shell_hiz_pipelines = rmesh_render::ShellHiZPipelines::new(&device);
        let shell_hiz = rmesh_render::ShellHiZ::new(
            &device,
            &shell_hiz_pipelines,
            &primitive_targets.depth_view,
            width,
            height,
        );

        log::info!("WebViewer initialized ({width}×{height})");

        let device_for_belt = device.clone();
        Ok(WebViewer {
            device: device.clone(),
            queue,
            surface,
            surface_config,
            camera,
            pipelines,
            compute_interval_pipelines,
            staging_belt: wgpu::util::StagingBelt::new(device_for_belt, 32 * 1024 * 1024),
            shell_pipeline: rmesh_render::ShellPipeline::new_baked(
                &device,
                formats,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Depth32Float,
            ),
            energy_shell_pipeline: rmesh_render::ShellPipeline::new_energy(
                &device,
                formats,
                wgpu::TextureFormat::Rgba16Float,
                wgpu::TextureFormat::Depth32Float,
            ),
            shell_enabled: true,
            importance_enabled: true,
            importance_threshold: 0.01,
            shell_threshold: 0.1,
            shell_erosion: 3,
            shell_cull: true,
            shell_bias: 0.0,
            shell_only: false,
            shell_entry: false,
            show_scene: true,
            shell_hiz,
            shell_hiz_pipelines,
            blit_pipeline,
            skybox_blit_pipeline,
            skybox_blit_uniform,
            targets,
            scene: None,
            primitive_geometry,
            primitive_pipeline,
            primitive_targets,
            char_shadow_map,
            material_registry,
            show_primitives: true,
            interaction: TransformInteraction::new(),
            primitives: Vec::new(),
            next_primitive_id: 1,
            render_mode: WebRenderMode::Interval,
            flares: FlareSystem::default(),
            last_frame: web_time::Instant::now(),
            gpu_sort_pipelines: None,
            use_gpu_sort: true,
            sort_bits: 32,
            quality_knob: 1.0,
            flare_model: None,
            animation: None,
            animation_offsets: (0, 0),
            walker_model: None,
            walker_offsets: (0, 0),
            skinning_scratch: SkinningScratch::default(),
            player: None,
            third_person: None,
            walker: None,
            move_input: MoveInput::default(),
            scene_light_bg: None,
            vertex_grab: None,
            pbd_pipelines: None,
            max_storage_buffer_bytes: adapter_limits.max_storage_buffer_binding_size as u64,
            rmesh003_stream: None,
            hdri_settings: HdriSettings::sunset(),
            hdri_custom_bytes: None,
        })
    }

    /// Load a `.rmesh` file from a `Uint8Array`. Call after construction.
    pub fn load_rmesh(&mut self, data: &[u8]) -> Result<(), JsValue> {
        self.rmesh003_stream = None;
        let (scene_data, sh_coeffs, pbr) = rmesh_data::load_rmesh(data)
            .or_else(|_| rmesh_data::load_rmesh_raw(data))
            .map_err(|e| format!("parse error: {e}"))?;

        log::info!(
            "Loaded: {} vertices, {} tets, SH degree {}",
            scene_data.vertex_count,
            scene_data.tet_count,
            sh_coeffs.degree,
        );

        self.upload_scene_inner(scene_data, sh_coeffs, pbr, true);
        Ok(())
    }

    /// GPU `maxStorageBufferBindingSize` in bytes (used to cap mobile streaming tiers).
    pub fn max_storage_buffer_bytes(&self) -> f64 {
        self.max_storage_buffer_bytes as f64
    }

    /// Parse a 32-byte RMESH003 file header and return JSON with manifest offset & length.
    pub fn parse_rmesh003_header_json(&self, header_bytes: &[u8]) -> Result<String, JsValue> {
        let hdr = rmesh_data::rmesh003::parse_header(header_bytes)
            .map_err(|e| format!("RMESH003 header error: {e}"))?;
        Ok(format!(
            "{{\"version\":{},\"flags\":{},\"manifest_off\":{},\"manifest_len\":{},\"manifest_codec\":{}}}",
            hdr.version, hdr.flags, hdr.manifest_off, hdr.manifest_len, hdr.manifest_codec
        ))
    }

    /// Initialize progressive RMESH003 streaming from the 32-byte header and compressed manifest.
    /// Returns JSON describing tiers, chunks (with exact byte ranges), and recommended max tier
    /// for this GPU's storage buffer budget.
    pub fn begin_rmesh003_stream(
        &mut self,
        header_bytes: &[u8],
        manifest_bytes: &[u8],
        mobile_cap: bool,
    ) -> Result<String, JsValue> {
        let hdr = rmesh_data::rmesh003::parse_header(header_bytes)
            .map_err(|e| format!("RMESH003 header error: {e}"))?;
        let stream = rmesh_data::rmesh003::Rmesh003Stream::new(&hdr, manifest_bytes)
            .map_err(|e| format!("RMESH003 manifest error: {e}"))?;
        let rec_tier = stream.max_tier_for_storage_limit(self.max_storage_buffer_bytes, mobile_cap);
        let m = &stream.manifest;
        let mut tiers_json = String::from("[");
        for (i, td) in m.tiers.iter().enumerate() {
            if i > 0 {
                tiers_json.push(',');
            }
            tiers_json.push_str(&format!(
                "{{\"tier_id\":{},\"vert_prefix\":{},\"tet_prefix\":{},\"cut_tets\":{},\"max_active\":{}}}",
                td.tier_id, td.vert_prefix, td.tet_prefix, td.cut_tets, td.max_active
            ));
        }
        tiers_json.push(']');

        let mut chunks_json = String::from("[");
        for (i, ch) in m.chunks.iter().enumerate() {
            if i > 0 {
                chunks_json.push(',');
            }
            chunks_json.push_str(&format!(
                "{{\"id\":{},\"kind\":{},\"tier\":{},\"offset\":{},\"len\":{},\"raw_len\":{},\"v_count\":{},\"t_count\":{},\"meta0\":{},\"meta1\":{}}}",
                ch.chunk_id, ch.kind, ch.tier, ch.offset, ch.compressed_len, ch.raw_len,
                ch.v_count, ch.t_count, ch.meta0, ch.meta1
            ));
        }
        chunks_json.push(']');

        let out = format!(
            "{{\"flags\":{},\"num_tiers\":{},\"recommended_max_tier\":{},\"total_verts\":{},\"total_tets\":{},\"base_tets\":{},\"max_storage_buffer_bytes\":{},\"tiers\":{},\"chunks\":{}}}",
            m.flags,
            m.num_tiers,
            rec_tier,
            m.total_verts,
            m.total_tets,
            m.base_tets,
            self.max_storage_buffer_bytes,
            tiers_json,
            chunks_json
        );
        self.rmesh003_stream = Some(stream);
        Ok(out)
    }

    /// Feed one compressed chunk fetched via HTTP `Range` (or sequential stream) into the decoder.
    pub fn push_rmesh003_chunk(&mut self, chunk_id: u32, compressed_bytes: &[u8]) -> Result<(), JsValue> {
        let stream = self
            .rmesh003_stream
            .as_mut()
            .ok_or_else(|| JsValue::from_str("No active RMESH003 stream"))?;
        stream
            .apply_chunk(chunk_id, compressed_bytes)
            .map_err(|e| JsValue::from_str(&format!("RMESH003 chunk {chunk_id} error: {e}")))
    }

    /// Assemble and upload all chunks received so far to the GPU.
    /// Pass `reset_camera = true` for Tier 0 initial frame and `false` for background refinements
    /// so user orbit/pan/lights stay uninterrupted while detail streams in.
    pub fn commit_rmesh003_scene(&mut self, reset_camera: bool) -> Result<(), JsValue> {
        let (scene_data, sh_coeffs, pbr) = {
            let stream = self
                .rmesh003_stream
                .as_ref()
                .ok_or_else(|| JsValue::from_str("No active RMESH003 stream"))?;
            stream
                .build_scene()
                .map_err(|e| JsValue::from_str(&format!("RMESH003 build error: {e}")))?
        };
        log::info!(
            "Committed RMESH003 progressive tier: {} verts, {} tets (reset_camera={})",
            scene_data.vertex_count,
            scene_data.tet_count,
            reset_camera
        );
        self.upload_scene_inner(scene_data, sh_coeffs, pbr, reset_camera);
        Ok(())
    }

    /// Release CPU-side RMESH003 staging buffers once progressive streaming finishes.
    pub fn end_rmesh003_stream(&mut self) {
        self.rmesh003_stream = None;
    }

    /// Load a `.ply` file from a `Uint8Array`.
    pub fn load_ply(&mut self, data: &[u8]) -> Result<(), JsValue> {
        let (scene_data, sh_coeffs, pbr) =
            rmesh_data::load_ply(data).map_err(|e| format!("PLY parse error: {e}"))?;

        log::info!(
            "Loaded PLY: {} vertices, {} tets, SH degree {}",
            scene_data.vertex_count,
            scene_data.tet_count,
            sh_coeffs.degree,
        );

        self.upload_scene(scene_data, sh_coeffs, pbr);
        Ok(())
    }

    /// Switch render path. Accepts `"interval"` (compute-interval shading,
    /// default) or `"forward"` (legacy HW raster). Unknown values are ignored.
    pub fn set_render_mode(&mut self, mode: &str) {
        self.render_mode = match mode {
            "forward" => WebRenderMode::Forward,
            "quad" => WebRenderMode::Quad,
            "interval" => WebRenderMode::Interval,
            _ => return,
        };
        log::info!("Render mode set to {:?}", self.render_mode);
    }

    /// Returns the current render mode label (matching the setter strings).
    pub fn get_render_mode(&self) -> String {
        match self.render_mode {
            WebRenderMode::Interval => "interval".to_string(),
            WebRenderMode::Forward => "forward".to_string(),
            WebRenderMode::Quad => "quad".to_string(),
        }
    }

    /// Render one frame. JS calls this from `requestAnimationFrame`.
    pub fn render(&mut self) -> Result<(), JsValue> {
        self.poll_vertex_grab()?;
        let shell_enabled = self.show_scene && self.shell_enabled && self.vertex_grab.is_none();
        if self.scene.as_ref().is_some_and(|s|s.light_bake.uses_energy()) {self.render_mode=WebRenderMode::Interval;}
        // Mutable borrow — CPU sort mutates `scene.cpu_sorter`.
        let scene = match self.scene.as_mut() {
            Some(s) => s,
            None => return Ok(()), // nothing loaded yet
        };

        let dt = self.last_frame.elapsed().as_secs_f32().min(0.1);
        self.last_frame = web_time::Instant::now();
        let need_collision = self.flares.show_collision_mesh
            || self.flares.flare_count() > 0
            || self.player.is_some()
            || self.third_person.is_some()
            || self.walker.as_ref().is_some_and(|w| w.enabled);
        if self.vertex_grab.is_none() && need_collision {
            self.flares.ensure_collision_mesh(&scene.arrays);
            if self.player.is_some()
                || self.third_person.is_some()
                || self.walker.as_ref().is_some_and(|w| w.enabled)
            {
                self.flares.ensure_walk_collision_mesh(&scene.arrays);
            }
            self.flares.upload_collision_debug(&self.device, &mut self.primitive_geometry);
        }
        self.flares.tick(dt, &mut self.primitives, &scene.arrays);
        if let Some(tp) = &mut self.third_person {
            tp.tick(
                dt,
                self.move_input,
                self.flares.walk_collision_mesh(),
                self.walker_model.as_mut(),
            );
            self.move_input.jump = false;
            let (eye, yaw, pitch) = tp.camera_view_params(self.flares.walk_collision_mesh());
            self.camera.set_first_person(eye, yaw, pitch);
            if let Some(wmodel) = &self.walker_model {
                update_skinned_model(
                    &self.queue,
                    &self.primitive_geometry,
                    wmodel,
                    self.walker_offsets.0,
                    &mut self.skinning_scratch,
                );
            }
        } else {
            if let Some(player) = &mut self.player {
                player.tick(dt, self.move_input, self.flares.walk_collision_mesh());
                self.move_input.jump = false;
                self.camera
                    .set_first_person(player.eye_position(), player.yaw, player.pitch);
            }
            let player_feet = self
                .player
                .as_ref()
                .map(|p| p.feet_pos)
                .unwrap_or(self.camera.position);
            if let (Some(walker), Some(wmodel)) = (&mut self.walker, &mut self.walker_model) {
                if walker.enabled {
                    walker.tick(dt, player_feet, self.flares.walk_collision_mesh(), wmodel);
                    update_skinned_model(
                        &self.queue,
                        &self.primitive_geometry,
                        wmodel,
                        self.walker_offsets.0,
                        &mut self.skinning_scratch,
                    );
                }
            }
        }
        if let Some(animation) = &mut self.animation {
            animation.scene.update(dt);
            update_skinned_model(
                &self.queue,
                &self.primitive_geometry,
                animation,
                self.animation_offsets.0,
                &mut self.skinning_scratch,
            );
        }
        let w = self.surface_config.width;
        let h = self.surface_config.height;
        let aspect = w as f32 / h as f32;

        let view_mat = self.camera.view_matrix();
        let proj_mat = self.camera.projection_matrix(aspect);
        let vp = proj_mat * view_mat;
        scene.light_bake.set_view_proj(vp.to_cols_array_2d());
        let ctx = InteractContext {
            view_matrix: view_mat,
            proj_matrix: proj_mat,
            viewport_width: w as f32,
            viewport_height: h as f32,
        };
        let preview = self.interaction.preview_transform(&ctx);
        let selected = self.interaction.selected();
        let mut bake_primitives = self.primitives.clone();
        if let Some(tp) = &self.third_person {
            if let Some(fl) = tp.flashlight_primitive() {
                bake_primitives.push(fl);
            }
            if let Some(lan) = tp.lantern_primitive() {
                bake_primitives.push(lan);
            }
        } else {
            if let Some(flashlight) = self.player.as_ref().and_then(|p| p.flashlight_primitive()) {
                bake_primitives.push(flashlight);
            }
            if let Some(lantern) = self.walker.as_ref().and_then(|w| w.lantern_primitive()) {
                bake_primitives.push(lantern);
            }
        }
        let mut render_primitives = self.primitives.clone();
        if let (Some(rmesh_interact::Selection::Primitive(i)), Some(transform)) =
            (selected, preview)
        {
            if let Some(p) = render_primitives.get_mut(i) {
                p.transform = transform;
            }
        }
        if let Some(animation) = &mut self.animation {
            let animated = match (selected, preview) {
                (Some(rmesh_interact::Selection::Node(i)), Some(transform)) => {
                    animation.scene.render_node_preview(i, transform)
                }
                _ => animation.scene.render_primitives(),
            };
            render_primitives.extend(animated);
        }
        let mut walker_primitives = Vec::new();
        if self.third_person.is_some() {
            if let Some(wmodel) = &self.walker_model {
                walker_primitives = wmodel.scene.render_primitives();
                render_primitives.extend(walker_primitives.iter().cloned());
            }
        } else if let (Some(walker), Some(wmodel)) = (&self.walker, &self.walker_model) {
            if walker.enabled {
                walker_primitives = wmodel.scene.render_primitives();
                render_primitives.extend(walker_primitives.iter().cloned());
            }
        }

        let inv_view = view_mat.inverse();
        let cam_right = inv_view.col(0).truncate();
        let cam_up = inv_view.col(1).truncate();
        let cam_back = inv_view.col(2).truncate();
        let c2w = glam::Mat3::from_cols(cam_right, -cam_up, -cam_back);

        let f_val = 1.0 / (self.camera.fov_y / 2.0).tan();
        let fx = f_val * h as f32 / 2.0;
        let fy = f_val * h as f32 / 2.0;
        let intrinsics = [fx, fy, w as f32 / 2.0, h as f32 / 2.0];

        let vp_cols = vp.to_cols_array_2d();
        let pos = self.camera.position.to_array();

        let uniforms = Uniforms {
            vp_col0: vp_cols[0],
            vp_col1: vp_cols[1],
            vp_col2: vp_cols[2],
            vp_col3: vp_cols[3],
            c2w_col0: [c2w.col(0).x, c2w.col(0).y, c2w.col(0).z, 0.0],
            c2w_col1: [c2w.col(1).x, c2w.col(1).y, c2w.col(1).z, 0.0],
            c2w_col2: [c2w.col(2).x, c2w.col(2).y, c2w.col(2).z, 0.0],
            intrinsics,
            cam_pos_pad: [pos[0], pos[1], pos[2], 0.0],
            screen_width: w as f32,
            screen_height: h as f32,
            tet_count: scene.tet_count,
            step: 0,
            tile_size_u: 12,
            ray_mode: 0,
            min_t: scene.material_min_t,
            sh_degree: scene.sh_degree,
            near_plane: self.camera.near_z,
            far_plane: 1000.0,
            shell_cull_bias: self.shell_bias,
            shell_cull_flags: u32::from(
                shell_enabled && self.shell_cull && self.use_gpu_sort && scene.shell.face_count > 0,
            ) | if self.vertex_grab.is_some() { 2 } else { 0 }
                | if self.use_gpu_sort && self.sort_bits == 16 { 4 } else { 0 }
                | if scene.light_bake.uses_energy() { 16 } else { 0 },
        };

        self.queue
            .write_buffer(&scene.buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let lod_tau = rmesh_viewer_core::quality::lod_tau_for_quality(self.quality_knob);
        // ----- CPU frustum cull + back-to-front sort -----
        // CPU fallback: reuse the sorted list while the view is unchanged.
        // Resize, quality-knob, and importance-mask edits invalidate this cache explicitly.
        if self.show_scene && !self.shell_only && !self.use_gpu_sort && scene.last_sort_vp != Some(vp.to_cols_array()) {
            scene.cpu_sorter.preserve_subpixel = scene.light_bake.uses_energy();
            let cpu_mask: Option<&[u32]> = if let Some(ref lod_data) = scene.lod_data {
                let base_mask = if self.importance_enabled {
                    Some(scene.importance_mask.as_slice())
                } else {
                    None
                };
                let (n_active, _) = rmesh_viewer_core::lod::eval_lod_cut_cpu(
                    lod_data,
                    pos,
                    lod_tau,
                    base_mask,
                    &mut scene.lod_active_mask,
                );
                scene.lod_active_count = n_active;
                Some(&scene.lod_active_mask)
            } else if self.importance_enabled {
                Some(&scene.importance_mask)
            } else {
                None
            };
            scene.visible_count = scene.cpu_sorter.cull_and_sort_projected(
                &scene.arrays.vertices,
                &scene.arrays.indices,
                &scene.arrays.circumdata,
                self.camera.position,
                vp,
                cpu_mask,
                [w, h],
            );

            scene.last_sort_vp = Some(vp.to_cols_array());
        }
        let visible_count = scene.visible_count;

        let output = match self.surface.get_current_texture() {
            Ok(t) => t,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.surface_config);
                return Ok(());
            }
            Err(e) => return Err(format!("surface error: {e:?}").into()),
        };

        let view = output
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        // Single-encoder render. wgpu's pipeline barriers serialize:
        //   project_compute (writes sort_values/instance_count) →
        //   StagingBelt copies (overwrite sort_values + instance_count) →
        //   interval gen + render (reads sort_values).
        let mut encoder2 = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("web render"),
            });

        if let Some(grab) = &self.vertex_grab {
            if grab.readback.is_none() {
                let positions = rmesh_viewer_core::vertices::drag_positions(
                    &grab.initial,
                    view_mat,
                    proj_mat,
                    h as f32,
                    grab.delta,
                );
                grab.solver.step(
                    &self.queue,
                    &mut encoder2,
                    self.pbd_pipelines.as_ref().unwrap(),
                    0.016,
                    &positions,
                );
            }
        } else {
            scene.light_bake.record(
                &self.queue,
                &mut encoder2,
                &scene.material,
                &bake_primitives,
                pos,
            );
        }

        let hdri_opt = scene.light_bake.hdri_settings();
        let active_char_pose = if let Some(tp) = &self.third_person {
            Some((tp.position, tp.scale, tp.torso_position()))
        } else {
            self.walker
                .as_ref()
                .filter(|w| w.enabled)
                .map(|w| (w.position, w.scale, w.torso_position()))
        };
        let shadow_probe = active_char_pose.map(|(_, _, torso)| torso);
        let prim_lighting = build_primitive_scene_lighting(
            self.camera.position,
            hdri_opt,
            &bake_primitives,
            self.flares.collision_mesh(),
            shadow_probe,
        );
        self.primitive_pipeline
            .update_scene_lighting(&self.queue, &prim_lighting);

        if self.show_primitives && !walker_primitives.is_empty() {
            if let Some((feet_pos, scale, _)) = active_char_pose {
                if let Some((shadow_vp, shadow_u)) = compute_character_shadow_uniforms(
                    feet_pos,
                    1.78 * scale,
                    hdri_opt,
                    &bake_primitives,
                    self.char_shadow_map.resolution,
                ) {
                    self.char_shadow_map.update_uniforms(&self.queue, &shadow_u);
                    record_character_shadow_pass(
                        &mut encoder2,
                        &self.queue,
                        &self.char_shadow_map,
                        &self.primitive_geometry,
                        &walker_primitives,
                        &shadow_vp,
                    );
                } else {
                    self.char_shadow_map.disable(&self.queue);
                }
            } else {
                self.char_shadow_map.disable(&self.queue);
            }
        } else {
            self.char_shadow_map.disable(&self.queue);
        }

        record_primitive_pass_lit(
            &mut encoder2,
            &self.queue,
            &self.primitive_pipeline,
            &self.primitive_geometry,
            &self.targets.color_view,
            &self.primitive_targets.depth_view,
            if self.show_primitives {
                render_primitives.as_slice()
            } else {
                &[]
            },
            &vp,
            None,
            Some(&self.material_registry),
            self.scene_light_bg.as_ref(),
        );

        if self.flares.show_collision_mesh && self.vertex_grab.is_none() {
            rmesh_compositor::record_collision_debug_pass(&mut encoder2, &self.queue,
                &self.primitive_pipeline, &self.primitive_geometry, &self.targets.color_view,
                &self.primitive_targets.depth_view, &vp, &self.material_registry);
        }

        if shell_enabled {
            scene.shell.face = if self.shell_entry {
                rmesh_render::ShellFace::Entry
            } else {
                rmesh_render::ShellFace::Exit
            };
            scene.shell.write_view(
                &self.queue,
                vp.to_cols_array_2d(),
                self.camera.position.to_array(),
            );
            let shell_pipe = if scene.light_bake.uses_energy() {
                &self.energy_shell_pipeline
            } else {
                &self.shell_pipeline
            };
            rmesh_render::record_shell_color_pass(
                &mut encoder2,
                shell_pipe,
                &scene.shell_bg,
                &scene.shell,
                &self.targets.color_view,
                &self.primitive_targets.depth_view,
            );
        }

        if shell_enabled && self.use_gpu_sort && !self.shell_only {
            rmesh_render::record_shell_hiz(
                &mut encoder2,
                &self.shell_hiz_pipelines,
                &self.shell_hiz,
            );
        }

        if self.show_scene && !self.shell_only {
            if let Some(ref mut lod_cut) = scene.lod_cut {
                let ran = lod_cut.record(&self.queue, &mut encoder2, pos, lod_tau);
                if ran && self.use_gpu_sort {
                    if let Some(ref lod_data) = scene.lod_data {
                        let base_mask = if self.importance_enabled {
                            Some(scene.importance_mask.as_slice())
                        } else {
                            None
                        };
                        let (n_active, _) = rmesh_viewer_core::lod::eval_lod_cut_cpu(
                            lod_data,
                            pos,
                            lod_tau,
                            base_mask,
                            &mut scene.lod_active_mask,
                        );
                        scene.lod_active_count = n_active;
                    }
                }
            }
            record_compute_interval_project(
                &mut encoder2,
                &self.pipelines,
                if self.use_gpu_sort {
                    scene.gpu_sort.as_ref()
                } else {
                    None
                },
                &scene.buffers,
                &scene.compute_bg,
                Some(&scene.hw_compute_bg),
                scene.tet_count,
                &self.queue,
                None,
                false,
            );

            if self.use_gpu_sort {
                let state = scene.gpu_sort.as_ref().expect("GPU sort initialized");
                let in_b = rmesh_sort::record_radix_sort(
                    &mut encoder2,
                    &self.device,
                    self.gpu_sort_pipelines.as_ref().unwrap(),
                    state,
                    &scene.buffers.sort_keys,
                    &scene.buffers.sort_values,
                );
                if in_b {
                    encoder2.copy_buffer_to_buffer(
                        state.values_b(),
                        0,
                        &scene.buffers.sort_values,
                        0,
                        scene.active_cap as u64 * 4,
                    );
                }
            } else {
                // ----- StagingBelt writes: sort_values + instance_count -----
                // The belt reuses pinned chunks across frames so there's no per-frame
                // allocation. Without the belt the equivalent `queue.write_buffer`
                // calls would each allocate a fresh ~19 MB staging buffer and leak.
                if visible_count > 0 {
                    let size = (visible_count * 4) as wgpu::BufferAddress;
                    let mut view = self.staging_belt.write_buffer(
                        &mut encoder2,
                        &scene.buffers.sort_values,
                        0,
                        wgpu::BufferSize::new(size).unwrap(),
                    );
                    view.copy_from_slice(bytemuck::cast_slice(
                        &scene.cpu_sorter.sorted_indices[..visible_count],
                    ));
                }
                {
                    let mut view = self.staging_belt.write_buffer(
                        &mut encoder2,
                        &scene.buffers.indirect_args,
                        4,
                        wgpu::BufferSize::new(4).unwrap(),
                    );
                    view.copy_from_slice(bytemuck::bytes_of(&(visible_count as u32)));
                }
            }
            match self.render_mode {
                WebRenderMode::Interval => {
                    // Compute-interval: indirect_convert → interval_gen → indexed draw.
                    record_compute_interval_after_sort(
                        &mut encoder2,
                        &self.compute_interval_pipelines,
                        &scene.buffers,
                        &self.targets,
                        &scene.gen_bg_a, // selected sorter output
                        &scene.ci_render_bg,
                        &scene.ci_convert_bg,
                        &self.primitive_targets.depth_view,
                        None,
                        false, // mrt_enabled
                        None,  // pipeline statistics
                    );
                }
                WebRenderMode::Forward | WebRenderMode::Quad => {
                    let quad = self.render_mode == WebRenderMode::Quad;
                    // Projection initializes 12 vertices. Quad strips draw four.
                    if quad {
                        self.queue.write_buffer(&scene.buffers.indirect_args, 0, bytemuck::bytes_of(&4u32));
                    }
                    rmesh_render::record_forward_after_sort(
                        &mut encoder2, &self.pipelines, &scene.buffers, &self.targets,
                        if quad { &scene.quad_render_bg } else { &scene.render_bg },
                        Some(&scene.prepass_bg), scene.tet_count,
                        &self.primitive_targets.depth_view, None, quad, false,
                    );
                }
            }
        }

        if let Some(ref sky_bg) = scene.skybox_blit_bg {
            let sky_u = SkyboxBlitUniform {
                c2w_col0: uniforms.c2w_col0,
                c2w_col1: uniforms.c2w_col1,
                c2w_col2: uniforms.c2w_col2,
                intrinsics: uniforms.intrinsics,
                screen: [w as f32, h as f32, 0.0, 0.0],
            };
            self.queue
                .write_buffer(&self.skybox_blit_uniform, 0, bytemuck::bytes_of(&sky_u));
            record_skybox_blit(&mut encoder2, &self.skybox_blit_pipeline, sky_bg, &view);
        } else {
            record_blit(&mut encoder2, &self.blit_pipeline, &scene.blit_bg, &view);
        }

        self.staging_belt.finish();
        self.queue.submit(std::iter::once(encoder2.finish()));
        self.staging_belt.recall();
        output.present();

        Ok(())
    }

    /// Resize the rendering surface (call when canvas size changes).
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }
        self.surface_config.width = width;
        self.surface_config.height = height;
        self.surface.configure(&self.device, &self.surface_config);
        self.targets = RenderTargets::new_color_only(
            &self.device,
            width,
            height,
            GBufferFormats {
                color: wgpu::TextureFormat::Rgba16Float,
                ..Default::default()
            },
        );

        // Recreate primitive depth target
        self.primitive_targets = PrimitiveTargets::new(&self.device, width, height);

        self.shell_hiz = rmesh_render::ShellHiZ::new(
            &self.device,
            &self.shell_hiz_pipelines,
            &self.primitive_targets.depth_view,
            width,
            height,
        );
        if let Some(scene) = &mut self.scene {
            // Projected subpixel culling depends on pixel dimensions even if
            // the aspect ratio (and therefore VP matrix) did not change.
            scene.last_sort_vp = None;
            scene.hw_compute_bg = create_hw_compute_bind_group(
                &self.device,
                &self.pipelines,
                &scene.buffers,
                &scene.material,
                &scene.sh_coeffs_buf,
                &self.shell_hiz.full_view,
            );
        }
        // Recreate blit bind groups since color_view changed
        if let Some(scene) = &mut self.scene {
            scene.blit_bg =
                create_blit_bind_group(&self.device, &self.blit_pipeline, &self.targets.color_view);
            scene.skybox_blit_bg =
                scene.light_bake.hdri_skybox_resources().map(|(cube, samp, env_u)| {
                    create_skybox_blit_bind_group(
                        &self.device,
                        &self.skybox_blit_pipeline,
                        &self.targets.color_view,
                        cube,
                        samp,
                        env_u,
                        &self.skybox_blit_uniform,
                    )
                });
        }
    }

    /// Begin a PBD grab at framebuffer coordinates. Returns the picked ID or -1.
    pub fn begin_vertex_grab(&mut self, x: f32, y: f32, radius: f32) -> i32 {
        if self.vertex_grab.is_some() || !radius.is_finite() || radius <= 0.0 {
            return -1;
        }
        let view = self.camera.view_matrix();
        let w = self.surface_config.width as f32;
        let h = self.surface_config.height as f32;
        let projection = self.camera.projection_matrix(w / h);
        let Some(scene) = &mut self.scene else {
            return -1;
        };
        let density = scene
            .vertex_density
            .get_or_insert_with(|| rmesh_viewer_core::vertices::vertex_max_density(&scene.arrays));
        let Some(pick) = rmesh_viewer_core::vertices::pick_vertex(
            &scene.arrays.vertices,
            Some(density),
            view,
            projection * view,
            [w, h],
            [x, y],
            30.0,
            None,
        ) else {
            return -1;
        };
        let topology = scene.topology.get_or_insert_with(|| {
            rmesh_pbd::MeshTopology::build(
                &scene.arrays.indices,
                scene.arrays.vertex_count,
                scene.arrays.tet_count,
            )
        });
        let prepared =
            rmesh_viewer_core::vertices::prepare_grab(&scene.arrays, topology, &[pick.idx], radius);
        let pipelines = self
            .pbd_pipelines
            .get_or_insert_with(|| rmesh_pbd::PbdPipelines::new(&self.device));
        let solver = rmesh_pbd::PbdSolver::init_grab(
            &self.device,
            pipelines,
            &scene.buffers.vertices,
            &prepared.island,
            &prepared.coloring,
            16,
        );
        self.queue.write_buffer(
            &scene.buffers.tet_visibility,
            0,
            bytemuck::cast_slice(&vec![u32::MAX; scene.importance_mask.len()]),
        );
        self.vertex_grab = Some(VertexGrab {
            solver,
            initial: prepared.handle_initial,
            original: scene.arrays.vertices.clone(),
            delta: [0.0; 2],
            readback: None,
            restore_gpu_sort: self.use_gpu_sort,
        });
        self.set_gpu_sort(true);
        pick.idx as i32
    }

    pub fn move_vertex_grab(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        if let Some(grab) = &mut self.vertex_grab {
            if grab.readback.is_none() {
                grab.delta = [dx, dy];
            }
        }
    }

    pub fn vertex_grab_active(&self) -> bool {
        self.vertex_grab.is_some()
    }

    pub fn end_vertex_grab(&mut self, commit: bool) {
        let Some(grab) = &mut self.vertex_grab else {
            return;
        };
        let Some(scene) = &mut self.scene else {
            return;
        };
        if commit {
            if grab.readback.is_none() {
                // Mouseup can arrive before the next animation frame. Apply
                // the latest pointer displacement before capturing vertices.
                let view = self.camera.view_matrix();
                let projection = self.camera.projection_matrix(
                    self.surface_config.width as f32 / self.surface_config.height as f32,
                );
                let positions = rmesh_viewer_core::vertices::drag_positions(
                    &grab.initial,
                    view,
                    projection,
                    self.surface_config.height as f32,
                    grab.delta,
                );
                let mut encoder = self.device.create_command_encoder(&Default::default());
                grab.solver.step(
                    &self.queue,
                    &mut encoder,
                    self.pbd_pipelines.as_ref().unwrap(),
                    0.016,
                    &positions,
                );
                self.queue.submit([encoder.finish()]);
                grab.readback = Some(rmesh_viewer_core::vertices::VertexReadback::start(
                    &self.device,
                    &self.queue,
                    &scene.buffers.vertices,
                    grab.original.len(),
                ));
            }
        } else {
            let grab = self.vertex_grab.take().unwrap();
            self.queue.write_buffer(
                &scene.buffers.vertices,
                0,
                bytemuck::cast_slice(&grab.original),
            );
            scene.last_sort_vp = None;
            self.set_importance_enabled(self.importance_enabled);
            self.set_gpu_sort(grab.restore_gpu_sort);
        }
    }

    pub fn vertex_position(&self, index: u32) -> Vec<f32> {
        self.scene
            .as_ref()
            .filter(|s| index < s.arrays.vertex_count)
            .map(|s| s.arrays.vertices[index as usize * 3..index as usize * 3 + 3].to_vec())
            .unwrap_or_default()
    }

    pub fn orbit(&mut self, dx: f32, dy: f32) {
        self.camera.orbit(dx, dy);
    }
    /// Set an orbit camera pose, useful for bookmarks and reproducible captures.
    pub fn set_camera(&mut self, x: f32, y: f32, z: f32, tx: f32, ty: f32, tz: f32) {
        let position = Vec3::new(x, y, z);
        let target = Vec3::new(tx, ty, tz);
        if position.is_finite() && target.is_finite() && position.distance(target) > 0.001 {
            self.camera = Camera::new(position - target);
            self.camera.orbit_target = target;
            self.camera.position = position;
        }
    }
    pub fn pan(&mut self, dx: f32, dy: f32) {
        self.camera.pan(dx, dy);
    }
    pub fn zoom(&mut self, delta: f32) {
        self.camera.zoom(delta);
    }

    /// Returns true if a scene is currently loaded.
    pub fn has_scene(&self) -> bool {
        self.scene.is_some()
    }

    /// Returns true if the interaction system is active (suppress camera controls in JS).
    pub fn is_interacting(&self) -> bool {
        self.interaction.is_active()
    }

    /// Process a key down event from JS. Returns a string describing the result.
    pub fn on_key_down(&mut self, key: &str) -> String {
        if key == "Delete" && !self.interaction.is_active() {
            self.delete_selected();
            return "Deleted selection".into();
        }
        if matches!(key, "l" | "L") {
            self.shoot_torch();
            return "Torch thrown".into();
        }
        let ctx = self.interact_ctx();
        if let Some(ikey) = js_key_to_interact(key) {
            self.sync_current_transform();
            let result = self
                .interaction
                .process_event(&InteractEvent::KeyDown(ikey), &ctx);
            if let InteractResult::Confirmed(t) = result {
                self.apply_committed_transform(t);
            }
            if !matches!(result, InteractResult::NotConsumed) {
                return format!("{:?}", result);
            }
        }
        if key.len() == 1 {
            let ch = key.chars().next().unwrap();
            if matches!(ch, '0'..='9' | '.' | '-') {
                self.sync_current_transform();
                let result = self
                    .interaction
                    .process_event(&InteractEvent::CharInput(ch), &ctx);
                if let InteractResult::Confirmed(t) = result {
                    self.apply_committed_transform(t);
                }
                return format!("{:?}", result);
            }
        }
        "NotConsumed".to_string()
    }

    pub fn load_walker_model(&mut self, data: &[u8]) -> Result<(), JsValue> {
        let mut model =
            rmesh_anim::gltf_loader::load_gltf_bytes(data, "Walker").map_err(|e| e.to_string())?;
        model.scene.update(0.0);
        self.walker_model = Some(model);
        self.walker_offsets = (0, 0);
        self.upload_models();
        if let (Some(walker), Some(wmodel)) = (&mut self.walker, &self.walker_model) {
            walker.bind_clips(wmodel);
        }
        Ok(())
    }

    pub fn has_walker_model(&self) -> bool {
        self.walker_model.is_some()
    }

    /// Enter grounded First-Person + AI Walker Play Mode.
    /// Switches lighting to `Fast` (5ms interactive) for responsive live flashlight & flares.
    pub fn enter_play_mode(&mut self) -> bool {
        let Some(scene) = self.scene.as_mut() else {
            return false;
        };
        // Switch to 5ms fast interactive light bake so handheld flashlight & torches feel instant
        scene.light_bake.set_quality(
            &self.device,
            &self.queue,
            &scene.arrays,
            &scene.buffers,
            BakeQuality::Fast,
        );
        self.flares.ensure_collision_mesh(&scene.arrays);
        self.flares.ensure_walk_collision_mesh(&scene.arrays);
        let cam_pos = self.camera.position;
        let cam_fwd = -self.camera.view_matrix().inverse().col(2).truncate();
        let dim_env = !self.hdri_active() || self.hdri_settings.intensity < 0.35;

        if self.walker_model.is_some() {
            // Default to Third-Person walk-around piloting the Soldier directly
            let mut tp = ThirdPersonController::spawn_from_camera(
                cam_pos,
                cam_fwd,
                self.flares.walk_collision_mesh(),
                self.walker_model.as_ref(),
            );
            if let Some(prev_w) = &self.walker {
                tp.set_scale(prev_w.scale);
                tp.carry_lantern = prev_w.carry_lantern;
            }
            if dim_env {
                tp.flashlight_on = true;
            }
            let (eye, yaw, pitch) = tp.camera_view_params(self.flares.walk_collision_mesh());
            self.camera.set_first_person(eye, yaw, pitch);
            self.third_person = Some(tp);
            self.player = None;
        } else {
            let mut player = FirstPersonPlayer::spawn_from_camera(
                cam_pos,
                cam_fwd,
                self.flares.walk_collision_mesh(),
            );
            if dim_env {
                player.flashlight_on = true;
            }
            self.camera
                .set_first_person(player.eye_position(), player.yaw, player.pitch);
            self.player = Some(player);
            self.third_person = None;
        }
        self.move_input = MoveInput::default();
        self.show_primitives = true;
        true
    }

    /// Exit Play Mode back to orbit camera.
    pub fn exit_play_mode(&mut self) {
        self.player = None;
        self.third_person = None;
        self.move_input = MoveInput::default();
        self.camera.exit_first_person();
    }

    pub fn is_play_mode(&self) -> bool {
        self.player.is_some() || self.third_person.is_some()
    }

    /// Toggle live between Third-Person (pilot character with spring-arm camera) and
    /// First-Person (eye-level walk + autonomous AI walker). Returns `"third_person"` or `"first_person"`.
    pub fn toggle_camera_perspective(&mut self) -> String {
        if let Some(tp) = self.third_person.take() {
            let mut player = FirstPersonPlayer::spawn_from_camera(
                tp.current_cam_pos,
                tp.cam_forward(),
                self.flares.walk_collision_mesh(),
            );
            player.flashlight_on = tp.flashlight_on;
            self.camera
                .set_first_person(player.eye_position(), player.yaw, player.pitch);
            if let Some(wmodel) = self.walker_model.as_ref() {
                let mut w = AiWalker::spawn(
                    player.feet_pos,
                    player.forward(),
                    player.eye_height,
                    self.flares.walk_collision_mesh(),
                    Some(wmodel),
                );
                w.position = tp.position;
                w.yaw = tp.facing_yaw;
                w.home_center = tp.position;
                w.set_scale(tp.scale);
                w.carry_lantern = tp.carry_lantern;
                self.walker = Some(w);
            }
            self.player = Some(player);
            "first_person".to_string()
        } else if let Some(player) = self.player.take() {
            let mut tp = ThirdPersonController::spawn_from_camera(
                player.eye_position(),
                player.forward(),
                self.flares.walk_collision_mesh(),
                self.walker_model.as_ref(),
            );
            tp.flashlight_on = player.flashlight_on;
            if let Some(w) = &self.walker {
                tp.position = w.position;
                tp.facing_yaw = w.yaw;
                tp.set_scale(w.scale);
                tp.carry_lantern = w.carry_lantern;
            }
            let (eye, _) = tp.desired_camera_pose(self.flares.walk_collision_mesh());
            tp.current_cam_pos = eye;
            let (eye, yaw, pitch) = tp.camera_view_params(self.flares.walk_collision_mesh());
            self.camera.set_first_person(eye, yaw, pitch);
            self.third_person = Some(tp);
            "third_person".to_string()
        } else {
            "orbit".to_string()
        }
    }

    pub fn camera_perspective(&self) -> String {
        if self.third_person.is_some() {
            "third_person".to_string()
        } else if self.player.is_some() {
            "first_person".to_string()
        } else {
            "orbit".to_string()
        }
    }

    pub fn zoom_third_person(&mut self, delta: f32) {
        if !delta.is_finite() {
            return;
        }
        if let Some(tp) = &mut self.third_person {
            tp.zoom_delta(delta);
        }
    }

    pub fn set_move_input(&mut self, forward: f32, right: f32, sprint: bool, jump: bool) {
        self.move_input.forward = if forward.is_finite() { forward.clamp(-1.0, 1.0) } else { 0.0 };
        self.move_input.right = if right.is_finite() { right.clamp(-1.0, 1.0) } else { 0.0 };
        self.move_input.sprint = sprint;
        if jump {
            self.move_input.jump = true;
        }
    }

    pub fn look_first_person(&mut self, dx: f32, dy: f32) {
        if !dx.is_finite() || !dy.is_finite() {
            return;
        }
        if let Some(tp) = &mut self.third_person {
            tp.look_delta(dx, dy);
            let (eye, yaw, pitch) = tp.camera_view_params(self.flares.walk_collision_mesh());
            self.camera.set_first_person(eye, yaw, pitch);
        } else if let Some(player) = &mut self.player {
            player.look_delta(dx, dy);
            self.camera
                .set_first_person(player.eye_position(), player.yaw, player.pitch);
        }
    }

    pub fn toggle_flashlight(&mut self) -> bool {
        if let Some(tp) = &mut self.third_person {
            tp.flashlight_on = !tp.flashlight_on;
            tp.flashlight_on
        } else if let Some(player) = &mut self.player {
            player.flashlight_on = !player.flashlight_on;
            player.flashlight_on
        } else {
            false
        }
    }

    pub fn flashlight_enabled(&self) -> bool {
        if let Some(tp) = &self.third_person {
            tp.flashlight_on
        } else {
            self.player.as_ref().is_some_and(|p| p.flashlight_on)
        }
    }

    pub fn set_walker_enabled(&mut self, enabled: bool) {
        if enabled {
            if self.walker.is_none() && self.walker_model.is_some() {
                if let Some(scene) = &self.scene {
                    self.flares.ensure_collision_mesh(&scene.arrays);
                    self.flares.ensure_walk_collision_mesh(&scene.arrays);
                }
                let (base_pos, fwd, eye_h) = if let Some(p) = &self.player {
                    (p.feet_pos, p.forward(), p.eye_height)
                } else {
                    let fwd = -self.camera.view_matrix().inverse().col(2).truncate();
                    let probe = FirstPersonPlayer::spawn_from_camera(
                        self.camera.position,
                        fwd,
                        self.flares.walk_collision_mesh(),
                    );
                    (probe.feet_pos, fwd, probe.eye_height)
                };
                self.walker = Some(AiWalker::spawn(
                    base_pos,
                    fwd,
                    eye_h,
                    self.flares.walk_collision_mesh(),
                    self.walker_model.as_ref(),
                ));
            }
            if let Some(w) = &mut self.walker {
                w.enabled = true;
            }
            self.show_primitives = true;
        } else if let Some(w) = &mut self.walker {
            w.enabled = false;
        }
    }

    pub fn walker_enabled(&self) -> bool {
        self.walker.as_ref().is_some_and(|w| w.enabled)
    }

    pub fn set_walker_scale(&mut self, scale: f32) {
        if !scale.is_finite() {
            return;
        }
        if let Some(tp) = &mut self.third_person {
            tp.set_scale(scale);
        }
        if let Some(w) = &mut self.walker {
            w.set_scale(scale);
        }
    }

    pub fn walker_scale(&self) -> f32 {
        if let Some(tp) = &self.third_person {
            tp.scale
        } else {
            self.walker.as_ref().map_or(1.0, |w| w.scale)
        }
    }

    pub fn toggle_walker_lantern(&mut self) -> bool {
        if let Some(tp) = &mut self.third_person {
            tp.carry_lantern = !tp.carry_lantern;
            tp.carry_lantern
        } else if let Some(w) = &mut self.walker {
            w.carry_lantern = !w.carry_lantern;
            w.carry_lantern
        } else {
            false
        }
    }

    pub fn walker_lantern_enabled(&self) -> bool {
        if let Some(tp) = &self.third_person {
            tp.carry_lantern
        } else {
            self.walker.as_ref().is_some_and(|w| w.carry_lantern)
        }
    }

    pub fn walker_state(&self) -> String {
        if let Some(tp) = &self.third_person {
            tp.state_label().to_string()
        } else {
            self.walker
                .as_ref()
                .map_or("Off", |w| w.state_label())
                .to_string()
        }
    }

    /// Respawn the AI walker on solid ground right in front of the current camera.
    pub fn respawn_walker_ahead(&mut self) {
        if self.walker_model.is_none() {
            return;
        }
        if let Some(scene) = &self.scene {
            self.flares.ensure_collision_mesh(&scene.arrays);
            self.flares.ensure_walk_collision_mesh(&scene.arrays);
        }
        let carry = self.walker.as_ref().is_some_and(|w| w.carry_lantern);
        let (base_pos, fwd, eye_h) = if let Some(p) = &self.player {
            (p.feet_pos, p.forward(), p.eye_height)
        } else {
            let fwd = -self.camera.view_matrix().inverse().col(2).truncate();
            let probe = FirstPersonPlayer::spawn_from_camera(
                self.camera.position,
                fwd,
                self.flares.walk_collision_mesh(),
            );
            (probe.feet_pos, fwd, probe.eye_height)
        };
        let mut w = AiWalker::spawn(
            base_pos,
            fwd,
            eye_h,
            self.flares.walk_collision_mesh(),
            self.walker_model.as_ref(),
        );
        w.carry_lantern = carry;
        self.walker = Some(w);
        self.show_primitives = true;
    }

    /// Command the AI walker to jog/walk over toward the player's current position.
    pub fn call_walker(&mut self) {
        let Some(walker) = &mut self.walker else {
            return;
        };
        if !walker.enabled {
            return;
        }
        let (target_base, fwd) = if let Some(p) = &self.player {
            (p.feet_pos, p.forward())
        } else {
            (self.camera.orbit_target, Vec3::X)
        };
        let fwd_xy = Vec3::new(fwd.x, fwd.y, 0.0).normalize_or_zero();
        let dest = target_base + fwd_xy * (1.8 * walker.scale);
        let target = self
            .flares
            .walk_collision_mesh()
            .and_then(|m| m.ground_probe(dest, 1.5 * walker.scale, 3.0 * walker.scale, 0.5))
            .map(|(gz, _)| Vec3::new(dest.x, dest.y, gz))
            .unwrap_or(dest);
        walker.home_center = target;
        walker.walk_to(target, true);
    }

    pub fn load_flare_model(&mut self, data: &[u8]) -> Result<(), JsValue> {
        let model =
            rmesh_anim::gltf_loader::load_gltf_bytes(data, "Torch").map_err(|e| e.to_string())?;
        // Model installation happens before throwing; clear old indexed instances.
        self.flares.clear(&mut self.primitives);
        self.flares.configure_model(&model);
        self.flare_model = Some(model);
        self.upload_models();
        Ok(())
    }

    pub fn load_animation(&mut self, data: &[u8], name: &str) -> Result<(), JsValue> {
        self.animation =
            Some(rmesh_anim::gltf_loader::load_gltf_bytes(data, name).map_err(|e| e.to_string())?);
        self.animation_offsets = (0, 0);
        self.interaction.set_selected(None);
        if let Some(a) = &mut self.animation {
            a.scene.update(0.0);
        }
        self.upload_models();
        self.show_primitives = true;
        Ok(())
    }
    pub fn animation_node_count(&self) -> usize {
        self.animation.as_ref().map_or(0, |a| a.scene.nodes.len())
    }
    pub fn animation_node_name(&self, index: usize) -> String {
        self.animation
            .as_ref()
            .and_then(|a| a.scene.nodes.get(index))
            .map_or(String::new(), |n| n.name.clone())
    }
    pub fn animation_node_parent(&self, index: usize) -> i32 {
        self.animation
            .as_ref()
            .and_then(|a| a.scene.nodes.get(index))
            .and_then(|n| n.parent)
            .map_or(-1, |p| p as i32)
    }
    pub fn set_selected_node(&mut self, index: i32) {
        self.interaction.set_selected(
            if index >= 0 && (index as usize) < self.animation_node_count() {
                Some(rmesh_interact::Selection::Node(index as usize))
            } else {
                None
            },
        );
    }
    pub fn selected_node(&self) -> i32 {
        match self.interaction.selected() {
            Some(rmesh_interact::Selection::Node(i)) => i as i32,
            _ => -1,
        }
    }

    pub fn animation_clip_count(&self) -> usize {
        self.animation.as_ref().map_or(0, |a| a.scene.clips.len())
    }
    pub fn animation_clip_name(&self, index: usize) -> String {
        self.animation
            .as_ref()
            .and_then(|a| a.scene.clips.get(index))
            .map_or(String::new(), |c| c.name.clone())
    }
    pub fn animation_time(&self) -> f32 {
        self.animation
            .as_ref()
            .map_or(0.0, |a| a.scene.playback.time)
    }
    pub fn animation_duration(&self) -> f32 {
        self.animation
            .as_ref()
            .map_or(0.0, |a| a.scene.current_duration())
    }
    pub fn set_animation_playing(&mut self, playing: bool) {
        if let Some(a) = &mut self.animation {
            a.scene.playback.playing = playing;
        }
    }
    pub fn set_animation_clip(&mut self, index: usize) {
        if let Some(a) = &mut self.animation {
            if index < a.scene.clips.len() {
                a.scene.playback.clip_index = Some(index);
                a.scene.playback.time = 0.0;
                a.scene.update(0.0);
            }
        }
    }
    pub fn seek_animation(&mut self, time: f32) {
        if let Some(a) = &mut self.animation {
            a.scene.playback.time = time.clamp(0.0, a.scene.current_duration());
            a.scene.update(0.0);
        }
    }
    pub fn set_animation_speed(&mut self, speed: f32) {
        if speed.is_finite() {
            if let Some(a) = &mut self.animation {
                a.scene.playback.speed = speed;
            }
        }
    }
    pub fn set_animation_looping(&mut self, looping: bool) {
        if let Some(a) = &mut self.animation {
            a.scene.playback.looping = looping;
        }
    }

    pub fn set_collision_parameters(&mut self, threshold: f32, show: bool) {
        if !threshold.is_finite() { return; }
        self.flares.density_threshold = threshold.clamp(0.0, 1.0);
        self.flares.show_collision_mesh = show;
    }
    pub fn collision_triangle_count(&self) -> usize { self.flares.collision_triangle_count() }

    pub fn shoot_torch(&mut self) {
        let Some(scene) = &self.scene else {
            return;
        };
        self.flares.ensure_collision_mesh(&scene.arrays);
        let (origin, forward) = if let Some(tp) = &self.third_person {
            tp.throw_origin_and_dir()
        } else {
            (
                self.camera.position,
                -self.camera.view_matrix().inverse().col(2).truncate(),
            )
        };
        self.flares.shoot(
            origin,
            forward,
            &mut self.primitives,
            &mut self.next_primitive_id,
        );
    }

    pub fn clear_torches(&mut self) {
        self.flares.clear(&mut self.primitives);
        self.interaction.set_selected(None);
    }

    pub fn torch_intensity(&self) -> f32 {
        self.flares.intensity
    }

    pub fn set_torch_intensity(&mut self, intensity: f32) {
        if intensity.is_finite() {
            self.flares.set_intensity(intensity.clamp(0.1, 1.0));
        }
    }
    pub fn set_sort_mode(&mut self, mode: &str) {
        let bits = match mode {
            "gpu16" => 16,
            "gpu" | "gpu32" | "cpu" => 32,
            _ => return,
        };
        if self.vertex_grab.is_some() { return; }
        if bits != self.sort_bits {
            self.sort_bits = bits;
            if let Some(scene) = &mut self.scene { scene.gpu_sort = None; }
        }
        self.set_gpu_sort(mode != "cpu");
    }

    pub fn sort_mode(&self) -> String {
        if !self.use_gpu_sort { "cpu" }
        else if self.sort_bits == 16 { "gpu16" } else { "gpu" }.into()
    }

    pub fn set_quality_preset(&mut self, name: &str) {
        if self.vertex_grab.is_some() { return; }
        let Some(preset) = QualityPreset::from_name(name) else { return; };
        let (sort, shell, importance, threshold) = preset.knobs();
        self.set_sort_mode(match sort {
            SortMode::Cpu => "cpu", SortMode::Gpu16 => "gpu16", SortMode::Gpu32 => "gpu",
        });
        self.set_shell_enabled(shell);
        self.set_importance_enabled(importance);
        self.set_importance_threshold(threshold);
        self.quality_knob = preset.to_quality_knob();
        if let Some(scene) = &mut self.scene {
            scene.last_sort_vp = None;
        }
    }

    pub fn set_quality_knob(&mut self, value: f32) {
        if !value.is_finite() || self.vertex_grab.is_some() {
            return;
        }
        self.quality_knob = value.clamp(0.0, 1.0);
        if self.use_gpu_sort {
            let sort = rmesh_viewer_core::quality::sort_mode_for_quality(self.quality_knob);
            self.set_sort_mode(match sort {
                SortMode::Cpu => "cpu",
                SortMode::Gpu16 => "gpu16",
                SortMode::Gpu32 => "gpu",
            });
        }
        if let Some(scene) = &mut self.scene {
            scene.last_sort_vp = None;
        }
    }

    pub fn quality_knob(&self) -> f32 { self.quality_knob }

    pub fn has_lod(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| s.lod_cut.is_some())
    }

    pub fn lod_base_tets(&self) -> u32 {
        self.scene
            .as_ref()
            .and_then(|s| s.lod_cut.as_ref())
            .map_or(0, |l| l.base_tet_count)
    }

    pub fn lod_active_tets(&self) -> u32 {
        self.scene.as_ref().map_or(0, |s| s.lod_active_count)
    }

    pub fn quality_preset(&self) -> String {
        let sort = if !self.use_gpu_sort { SortMode::Cpu }
            else if self.sort_bits == 16 { SortMode::Gpu16 } else { SortMode::Gpu32 };
        QualityPreset::ALL.into_iter().find(|preset| {
            let (s, shell, importance, threshold) = preset.knobs();
            s == sort && shell == self.shell_enabled && importance == self.importance_enabled
                && (!importance || (threshold - self.importance_threshold).abs() < 1e-6)
        }).map_or("Custom", QualityPreset::label).into()
    }

    pub fn importance_threshold(&self) -> f32 { self.importance_threshold }
    pub fn importance_enabled(&self) -> bool { self.importance_enabled }
    pub fn shell_enabled(&self) -> bool { self.shell_enabled }

    pub fn set_gpu_sort(&mut self, enabled: bool) {
        // During a drag the CPU vertex copy still represents the last commit.
        if !enabled && self.vertex_grab.is_some() {
            return;
        }
        if enabled && self.gpu_sort_pipelines.is_none() {
            self.gpu_sort_pipelines = Some(rmesh_sort::RadixSortPipelines::new(
                &self.device,
                1,
                rmesh_sort::SortBackend::Basic,
            ));
        }
        if let Some(scene) = &mut self.scene {
            if enabled && scene.gpu_sort.is_none() {
                let state = rmesh_sort::RadixSortState::new(
                    &self.device,
                    scene.active_cap.next_power_of_two(),
                    self.sort_bits,
                    1,
                    rmesh_sort::SortBackend::Basic,
                );
                state.upload_configs(&self.queue);
                scene.gpu_sort = Some(state);
            }
            scene.last_sort_vp = None;
        }
        self.use_gpu_sort = enabled;
    }

    pub fn set_importance_enabled(&mut self, enabled: bool) {
        self.importance_enabled = enabled;
        if let Some(scene) = &mut self.scene {
            let mask = if enabled && self.vertex_grab.is_none() {
                scene.importance_mask.clone()
            } else {
                vec![u32::MAX; scene.importance_mask.len()]
            };
            if let Some(ref mut lod_cut) = scene.lod_cut {
                lod_cut.update_base_mask(&self.queue, &mask);
            } else {
                self.queue.write_buffer(
                    &scene.buffers.tet_visibility,
                    0,
                    bytemuck::cast_slice(&mask),
                );
            }
            scene.last_sort_vp = None;
        }
    }

    pub fn set_importance_threshold(&mut self, threshold: f32) {
        if !threshold.is_finite() {
            return;
        }
        self.importance_threshold = threshold.clamp(0.001, 0.3);
        if let Some(scene) = &mut self.scene {
            let base_tets = scene.base_tet_count as usize;
            let (mut mask, kept, _) = rmesh_viewer_core::importance::build_mask(
                &scene.importance_scores,
                &scene.max_od,
                self.importance_threshold,
                base_tets,
            );
            let full_words = (scene.tet_count as usize + 31) / 32;
            if mask.len() < full_words {
                // Keep coarse LOD slots enabled in the base mask; LodCut gates them.
                if base_tets % 32 != 0 {
                    mask[base_tets / 32] |= !((1u32 << (base_tets % 32)) - 1);
                }
                mask.resize(full_words, u32::MAX);
            }
            scene.importance_mask = mask;
            scene.importance_kept = kept as u32;
        }
        self.set_importance_enabled(self.importance_enabled);
    }
    pub fn set_shell_parameters(&mut self, threshold: f32, erosion: u32) {
        if !threshold.is_finite() {
            return;
        }
        self.shell_threshold = threshold.clamp(0.0, 0.99);
        self.shell_erosion = erosion.min(24);
        self.rebuild_shell();
    }
    pub fn set_shell_cull(&mut self, enabled: bool, bias: f32) {
        if !bias.is_finite() {
            return;
        }
        self.shell_cull = enabled;
        self.shell_bias = bias.clamp(0.0, 0.01);
    }
    pub fn set_shell_entry(&mut self, entry: bool) {
        self.shell_entry = entry;
    }
    pub fn set_shell_only(&mut self, only: bool) {
        self.shell_only = only;
    }
    pub fn set_show_scene(&mut self, show: bool) {
        self.show_scene = show;
    }
    pub fn shell_face_count(&self) -> u32 {
        self.scene.as_ref().map_or(0, |s| s.shell.face_count)
    }
    pub fn importance_kept_count(&self) -> u32 {
        self.scene.as_ref().map_or(0, |s| s.importance_kept)
    }

    pub fn set_shell_enabled(&mut self, enabled: bool) {
        self.shell_enabled = enabled;
    }
    pub fn bake_ready(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| s.light_bake.ready())
    }
    pub fn bake_progress(&self) -> f32 {
        self.scene.as_ref().map_or(0.0, |s| s.light_bake.progress())
    }
    pub fn bake_generation(&self) -> u32 {
        self.scene
            .as_ref()
            .map_or(0, |s| s.light_bake.generation as u32)
    }
    pub fn bake_quality(&self) -> String {
        self.scene
            .as_ref()
            .map_or("Exact", |s| s.light_bake.quality().label())
            .to_string()
    }
    pub fn set_bake_quality(&mut self, name: &str) {
        let Some(q) = rmesh_viewer_core::light_bake::BakeQuality::from_name(name) else {
            return;
        };
        if let Some(scene) = self.scene.as_mut() {
            scene.light_bake.set_quality(
                &self.device,
                &self.queue,
                &scene.arrays,
                &scene.buffers,
                q,
            );
        }
    }

    pub fn has_hdri(&self) -> bool {
        self.scene.as_ref().is_some_and(|s| s.light_bake.uses_energy())
    }

    pub fn hdri_active(&self) -> bool {
        self.scene
            .as_ref()
            .and_then(|s| s.light_bake.hdri_settings())
            .is_some_and(|h| h.active_intensity() > 0.0)
    }

    pub fn hdri_preset(&self) -> String {
        self.hdri_settings.preset.name().to_string()
    }

    pub fn set_hdri_preset(&mut self, name: &str) {
        let Some(preset) = HdriPreset::from_name(name) else {
            return;
        };
        self.hdri_settings.preset = preset;
        if preset != HdriPreset::Off && self.hdri_settings.intensity <= 0.0 {
            self.hdri_settings.intensity = 1.0;
        }
        self.hdri_custom_bytes = None;
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_preset(&self.device, &self.queue, preset);
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
    }

    pub fn load_hdri_bytes(&mut self, data: &[u8]) -> Result<(), JsValue> {
        if let Some(scene) = &mut self.scene {
            if scene.light_bake.uses_energy() {
                scene
                    .light_bake
                    .load_hdri_bytes(&self.device, &self.queue, data)
                    .map_err(|e| JsValue::from_str(&e))?;
            } else {
                rmesh_viewer_core::hdri::decode_rgbe_hdr(data)
                    .map_err(|e| JsValue::from_str(&e))?;
            }
        } else {
            rmesh_viewer_core::hdri::decode_rgbe_hdr(data).map_err(|e| JsValue::from_str(&e))?;
        }
        self.hdri_settings.preset = HdriPreset::Custom;
        if self.hdri_settings.intensity <= 0.0 {
            self.hdri_settings.intensity = 1.0;
        }
        self.hdri_custom_bytes = Some(data.to_vec());
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
        Ok(())
    }

    pub fn hdri_intensity(&self) -> f32 {
        self.hdri_settings.intensity
    }

    pub fn set_hdri_intensity(&mut self, intensity: f32) {
        if !intensity.is_finite() {
            return;
        }
        self.hdri_settings.intensity = intensity.clamp(0.0, 5.0);
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
    }

    pub fn hdri_yaw(&self) -> f32 {
        self.hdri_settings.yaw_deg
    }

    pub fn set_hdri_yaw(&mut self, yaw_deg: f32) {
        if !yaw_deg.is_finite() {
            return;
        }
        self.hdri_settings.yaw_deg = yaw_deg.rem_euclid(360.0);
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
    }

    pub fn hdri_ao(&self) -> f32 {
        self.hdri_settings.ao_strength
    }

    pub fn set_hdri_ao(&mut self, ao: f32) {
        if !ao.is_finite() {
            return;
        }
        self.hdri_settings.ao_strength = ao.clamp(0.0, 1.0);
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
    }

    pub fn hdri_show_skybox(&self) -> bool {
        self.hdri_settings.show_skybox
    }

    pub fn set_hdri_show_skybox(&mut self, show: bool) {
        self.hdri_settings.show_skybox = show;
        if let Some(scene) = &mut self.scene {
            scene.light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
    }
    pub fn light_parameters(&self, index: usize) -> Vec<f32> {
        self.primitives
            .get(index)
            .filter(|p| matches!(p.kind, PrimitiveKind::PointLight | PrimitiveKind::SpotLight))
            .map(|p| {
                let c = p.color.unwrap_or([1.0, 1.0, 1.0, 3.0]);
                vec![
                    p.transform.position.x,
                    p.transform.position.y,
                    p.transform.position.z,
                    c[3],
                ]
            })
            .unwrap_or_default()
    }
    pub fn set_light(&mut self, index: usize, x: f32, y: f32, z: f32, intensity: f32) {
        if ![x, y, z, intensity].iter().all(|v| v.is_finite()) {
            return;
        }
        if let Some(p) = self.primitives.get_mut(index) {
            if matches!(p.kind, PrimitiveKind::PointLight | PrimitiveKind::SpotLight) {
                p.transform.position = Vec3::new(x, y, z);
                let mut color = p.color.unwrap_or([1.0, 1.0, 1.0, 3.0]);
                color[3] = intensity.max(0.0);
                p.color = Some(color);
                self.flares.set_primitive_intensity(index, color[3]);
            }
        }
    }

    /// Linear RGB, matching the desktop light color and cached transport.
    pub fn light_color(&self, index: usize) -> Vec<f32> {
        self.primitives
            .get(index)
            .filter(|p| matches!(p.kind, PrimitiveKind::PointLight | PrimitiveKind::SpotLight))
            .map(|p| p.color.unwrap_or([1.0, 1.0, 1.0, 3.0])[..3].to_vec())
            .unwrap_or_default()
    }

    pub fn set_light_color(&mut self, index: usize, r: f32, g: f32, b: f32) {
        if ![r, g, b].iter().all(|v| v.is_finite()) {
            return;
        }
        if let Some(p) = self.primitives.get_mut(index) {
            if matches!(p.kind, PrimitiveKind::PointLight | PrimitiveKind::SpotLight) {
                let intensity = p.color.unwrap_or([1.0, 1.0, 1.0, 3.0])[3];
                p.color = Some([r.max(0.0), g.max(0.0), b.max(0.0), intensity]);
            }
        }
    }

    pub fn light_direction(&self, index: usize) -> Vec<f32> {
        self.primitives
            .get(index)
            .filter(|p| p.kind == PrimitiveKind::SpotLight)
            .map(|p| (p.transform.rotation * Vec3::NEG_Z).to_array().to_vec())
            .unwrap_or_default()
    }

    pub fn set_light_direction(&mut self, index: usize, x: f32, y: f32, z: f32) {
        let direction = Vec3::new(x, y, z);
        if !direction.is_finite() || direction.length_squared() < 1e-12 {
            return;
        }
        if let Some(p) = self.primitives.get_mut(index) {
            if p.kind == PrimitiveKind::SpotLight {
                p.transform.rotation =
                    glam::Quat::from_rotation_arc(Vec3::NEG_Z, direction.normalize());
            }
        }
    }

    /// Process a key up event from JS.
    pub fn on_key_up(&mut self, key: &str) {
        if let Some(ikey) = js_key_to_interact(key) {
            let ctx = self.interact_ctx();
            self.sync_current_transform();
            self.interaction
                .process_event(&InteractEvent::KeyUp(ikey), &ctx);
        }
    }

    /// Feed mouse movement to the interaction system (when active).
    pub fn on_interact_mouse_move(&mut self, dx: f32, dy: f32) {
        let ctx = self.interact_ctx();
        self.sync_current_transform();
        self.interaction
            .process_event(&InteractEvent::MouseMove { dx, dy }, &ctx);
    }

    /// Feed mouse button to interaction. button: 0=left, 1=middle, 2=right.
    pub fn on_interact_mouse_down(&mut self, button: u32) -> String {
        let mb = match button {
            0 => rmesh_interact::MouseButton::Left,
            1 => rmesh_interact::MouseButton::Middle,
            2 => rmesh_interact::MouseButton::Right,
            _ => return "NotConsumed".to_string(),
        };
        let ctx = self.interact_ctx();
        self.sync_current_transform();
        let result = self
            .interaction
            .process_event(&InteractEvent::MouseDown { button: mb }, &ctx);
        if let InteractResult::Confirmed(t) = result {
            self.apply_committed_transform(t);
        }
        format!("{:?}", result)
    }

    /// Add a primitive of the given kind. kind: "cube", "sphere", "plane", "cylinder".
    pub fn add_primitive(&mut self, kind: &str) -> i32 {
        let pk = match kind {
            "cube" => PrimitiveKind::Cube,
            "sphere" => PrimitiveKind::Sphere,
            "plane" => PrimitiveKind::Plane,
            "cylinder" => PrimitiveKind::Cylinder,
            "light" => PrimitiveKind::PointLight,
            "spot" => PrimitiveKind::SpotLight,
            _ => return -1,
        };
        let name = format!("{}.{:03}", pk.label(), self.next_primitive_id);
        self.next_primitive_id += 1;
        self.primitives.push(Primitive::new(pk, name));
        let idx = self.primitives.len() - 1;
        self.interaction
            .set_selected(Some(rmesh_interact::Selection::Primitive(idx)));
        idx as i32
    }

    /// Set the selected primitive index (-1 for none).
    pub fn set_selected(&mut self, idx: i32) {
        let sel = if idx < 0 {
            None
        } else {
            Some(rmesh_interact::Selection::Primitive(idx as usize))
        };
        self.interaction.set_selected(sel);
    }

    /// Get the selected primitive index (-1 for none). Returns -1 for non-primitive selections too.
    pub fn get_selected(&self) -> i32 {
        match self.interaction.selected() {
            Some(rmesh_interact::Selection::Primitive(i)) => i as i32,
            _ => -1,
        }
    }

    /// Delete the selected primitive.
    pub fn delete_selected(&mut self) {
        match self.interaction.selected() {
            Some(rmesh_interact::Selection::Primitive(i)) => {
                self.flares.remove_primitive(&mut self.primitives, i)
            }
            Some(rmesh_interact::Selection::Node(i)) => {
                if let Some(a) = &mut self.animation {
                    a.scene.remove_node_and_descendants(i);
                }
            }
            None => {}
        }
        self.interaction.set_selected(None);
    }

    /// Get display info as "mode|axis|numeric" or empty string if idle.
    pub fn display_info(&self) -> String {
        if let Some(info) = self.interaction.display_info() {
            let axis_str = info.axis.label().unwrap_or_default();
            format!("{}|{}|{}", info.mode.label(), axis_str, info.numeric_text)
        } else {
            String::new()
        }
    }

    /// Get primitive count.
    pub fn primitive_count(&self) -> u32 {
        self.primitives.len() as u32
    }

    /// Get primitive name by index.
    pub fn primitive_name(&self, idx: u32) -> String {
        self.primitives
            .get(idx as usize)
            .map_or(String::new(), |p| p.name.clone())
    }

    /// Toggle the primitive compositor overlay.
    pub fn set_show_primitives(&mut self, show: bool) {
        self.show_primitives = show;
    }

    /// Get the current show_primitives state.
    pub fn get_show_primitives(&self) -> bool {
        self.show_primitives
    }
}

/// Map JS `event.key` string to `InteractKey`.
fn js_key_to_interact(key: &str) -> Option<InteractKey> {
    match key {
        "g" | "G" => Some(InteractKey::G),
        "s" | "S" => Some(InteractKey::S),
        "r" | "R" => Some(InteractKey::R),
        "x" | "X" => Some(InteractKey::X),
        "y" | "Y" => Some(InteractKey::Y),
        "z" | "Z" => Some(InteractKey::Z),
        "Shift" => Some(InteractKey::Shift),
        "Enter" => Some(InteractKey::Enter),
        "Escape" => Some(InteractKey::Escape),
        "Backspace" => Some(InteractKey::Backspace),
        "Delete" => Some(InteractKey::Delete),
        "Tab" => Some(InteractKey::Tab),
        _ => None,
    }
}

// Private helpers (not exported to JS)
impl WebViewer {
    #[cfg(target_arch = "wasm32")]
    fn poll_vertex_grab(&mut self) -> Result<(), JsValue> {
        let result = self
            .vertex_grab
            .as_ref()
            .and_then(|g| g.readback.as_ref())
            .and_then(|r| r.poll());
        let Some(result) = result else {
            return Ok(());
        };
        let vertices = match result {
            Ok(v) if v.iter().all(|x| x.is_finite()) => v,
            _ => {
                self.end_vertex_grab(false);
                return Err(JsValue::from_str(
                    "Vertex deformation readback failed; restored original geometry",
                ));
            }
        };
        let grab = self.vertex_grab.take().unwrap();
        if let Some(scene) = &mut self.scene {
            let data = Arc::make_mut(&mut scene.arrays);
            data.vertices = vertices;
            rmesh_viewer_core::vertices::refresh_bounds(data, &self.queue, &scene.buffers);
            let opacity = rmesh_viewer_core::flare::tet_alphas(
                &data.vertices,
                &data.indices,
                &data.densities,
                data.tet_count as usize,
            );
            let max_od = rmesh_viewer_core::importance::tet_max_od(
                &data.vertices,
                &data.indices,
                &data.densities,
                data.tet_count as usize,
            );
            let scores = rmesh_viewer_core::importance::weight_bound(
                &scene.neighbors,
                &opacity,
                &max_od,
                data.tet_count as usize,
            );
            scene.importance_mask = rmesh_viewer_core::importance::build_mask(
                &scores,
                &max_od,
                self.importance_threshold,
                data.tet_count as usize,
            )
            .0;
            let faces = rmesh_viewer_core::flare::extract_boundary_faces_adj(
                &scene.neighbors,
                &opacity,
                data.tet_count as usize,
                self.shell_threshold,
                self.shell_erosion,
            );
            scene.shell.upload(&self.device, &self.queue, &faces);
            let aux = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("shell_aux_stub"),
                    contents: bytemuck::bytes_of(&0u32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            scene.shell_bg = if let Some(radiance) = scene.light_bake.energy_shell_color_buffer() {
                rmesh_render::create_energy_shell_bind_group(
                    &self.device,
                    &self.energy_shell_pipeline,
                    &scene.shell,
                    &scene.buffers,
                    radiance,
                    &scene.material,
                    &scene.sh_coeffs_buf,
                    &aux,
                )
            } else {
                rmesh_render::create_shell_bind_group(
                    &self.device,
                    &self.shell_pipeline,
                    &scene.shell,
                    &scene.buffers,
                    &scene.material,
                    &scene.sh_coeffs_buf,
                    &aux,
                )
            };
            scene.importance_kept = scene.importance_mask.iter().map(|v| v.count_ones()).sum();
            scene.opacity = opacity;
            scene.max_od = max_od;
            scene.importance_scores = scores;
            scene.last_sort_vp = None;
            scene.light_bake.invalidate();
        }
        self.flares.invalidate_geometry();
        if self.flares.flare_count() > 0 {
            if let Some(scene) = &self.scene {
                self.flares.ensure_collision_mesh(&scene.arrays);
            }
        }
        self.set_importance_enabled(self.importance_enabled);
        self.set_gpu_sort(grab.restore_gpu_sort);
        Ok(())
    }

    fn rebuild_shell(&mut self) {
        if let Some(scene) = &mut self.scene {
            let faces = rmesh_viewer_core::flare::extract_boundary_faces_adj(
                &scene.neighbors,
                &scene.opacity,
                scene.base_tet_count as usize,
                self.shell_threshold,
                self.shell_erosion,
            );
            scene.shell.upload(&self.device, &self.queue, &faces);
            let aux = self
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("shell_aux_stub"),
                    contents: bytemuck::bytes_of(&0u32),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            scene.shell_bg = if let Some(radiance) = scene.light_bake.energy_shell_color_buffer() {
                rmesh_render::create_energy_shell_bind_group(
                    &self.device,
                    &self.energy_shell_pipeline,
                    &scene.shell,
                    &scene.buffers,
                    radiance,
                    &scene.material,
                    &scene.sh_coeffs_buf,
                    &aux,
                )
            } else {
                rmesh_render::create_shell_bind_group(
                    &self.device,
                    &self.shell_pipeline,
                    &scene.shell,
                    &scene.buffers,
                    &scene.material,
                    &scene.sh_coeffs_buf,
                    &aux,
                )
            };
        }
    }

    fn upload_models(&mut self) {
        let mut models = Vec::new();
        let mut anim_slot = None;
        let mut walker_slot = None;
        if let Some(flare) = &self.flare_model {
            models.push(flare);
        }
        if let Some(animation) = &self.animation {
            anim_slot = Some(models.len());
            models.push(animation);
        }
        if let Some(walker) = &self.walker_model {
            walker_slot = Some(models.len());
            models.push(walker);
        }
        let bases = rmesh_viewer_core::assets::upload_models(
            &self.device,
            &self.queue,
            &mut self.primitive_geometry,
            &mut self.material_registry,
            &models,
        );
        if let (Some(animation), Some(slot)) = (&mut self.animation, anim_slot) {
            for node in &mut animation.scene.nodes {
                if let Some(PrimitiveKind::CustomMesh(ref mut i)) = node.mesh_kind {
                    *i -= self.animation_offsets.0;
                }
                if let Some(ref mut i) = node.material_index {
                    *i -= self.animation_offsets.1;
                }
            }
            let (mesh_base, material_base) = bases[slot];
            rmesh_viewer_core::assets::offset_scene(&mut animation.scene, mesh_base, material_base);
            self.animation_offsets = (mesh_base, material_base);
        }
        if let (Some(walker), Some(slot)) = (&mut self.walker_model, walker_slot) {
            for node in &mut walker.scene.nodes {
                if let Some(PrimitiveKind::CustomMesh(ref mut i)) = node.mesh_kind {
                    *i -= self.walker_offsets.0;
                }
                if let Some(ref mut i) = node.material_index {
                    *i -= self.walker_offsets.1;
                }
            }
            let (mesh_base, material_base) = bases[slot];
            rmesh_viewer_core::assets::offset_scene(&mut walker.scene, mesh_base, material_base);
            self.walker_offsets = (mesh_base, material_base);
        }
    }

    fn sync_current_transform(&mut self) {
        let cur = match self.interaction.selected() {
            Some(rmesh_interact::Selection::Primitive(i)) => {
                self.primitives.get(i).map(|p| p.transform)
            }
            Some(rmesh_interact::Selection::Node(i)) => self
                .animation
                .as_ref()
                .and_then(|a| a.scene.nodes.get(i))
                .map(|n| n.world_transform),
            _ => None,
        };
        self.interaction.set_current_transform(cur);
    }

    fn apply_committed_transform(&mut self, t: rmesh_interact::Transform) {
        match self.interaction.selected() {
            Some(rmesh_interact::Selection::Primitive(i)) => {
                if let Some(p) = self.primitives.get_mut(i) {
                    p.transform = t;
                }
            }
            Some(rmesh_interact::Selection::Node(i)) => {
                if let Some(a) = &mut self.animation {
                    a.scene.set_node_world_transform(i, t);
                }
            }
            None => {}
        }
    }

    fn interact_ctx(&mut self) -> InteractContext {
        let w = self.surface_config.width;
        let h = self.surface_config.height;
        let aspect = w as f32 / h as f32;
        InteractContext {
            view_matrix: self.camera.view_matrix(),
            proj_matrix: self.camera.projection_matrix(aspect),
            viewport_width: w as f32,
            viewport_height: h as f32,
        }
    }

    fn upload_scene(
        &mut self,
        scene_data: rmesh_data::SceneData,
        sh_coeffs: rmesh_data::ShCoeffs,
        pbr: Option<rmesh_data::PbrData>,
    ) {
        self.upload_scene_inner(scene_data, sh_coeffs, pbr, true);
    }

    fn upload_scene_inner(
        &mut self,
        scene_data: rmesh_data::SceneData,
        sh_coeffs: rmesh_data::ShCoeffs,
        pbr: Option<rmesh_data::PbrData>,
        reset_camera: bool,
    ) {
        self.vertex_grab = None;
        let tet_count = scene_data.tet_count;

        // Reset camera to scene start pose on initial load only (preserve user pose during progressive streaming)
        if reset_camera {
            self.player = None;
            self.third_person = None;
            self.walker = None;
            self.move_input = MoveInput::default();
            let pos = Vec3::new(
                scene_data.start_pose[0],
                scene_data.start_pose[1],
                scene_data.start_pose[2],
            );
            if pos.length() > 0.001 {
                self.camera = Camera::new(pos);
            }
        }

        let material_min_t = pbr.as_ref().and_then(|p|p.render_min_t).unwrap_or(0.0);
        let active_cap = pbr
            .as_ref()
            .and_then(|p| p.lod.as_ref())
            .map_or(tet_count, |l| l.max_active_tets.min(tet_count).max(1));
        let buffers = SceneBuffers::upload_with_active_cap(
            &self.device,
            &self.queue,
            &scene_data,
            active_cap,
        );
        let lod_data = pbr.as_ref().and_then(|p| p.lod.clone());
        let mut lod_cut = lod_data
            .as_ref()
            .map(|l| rmesh_viewer_core::lod::LodCut::new(&self.device, l, &buffers.tet_visibility, tet_count));
        let lod_active_count = lod_cut.as_ref().map_or(tet_count, |l| l.base_tet_count);
        let lod_active_mask = vec![0u32; (tet_count as usize + 31) / 32];

        let (mut material, sh_coeffs_buf) = rmesh_viewer_core::light_bake::upload_material(
            &self.device,
            &self.queue,
            &scene_data,
            pbr.as_ref(),
            &buffers,
        );
        material.colors = material.base_colors.clone();

        let mut light_bake = LightBake::new(
            &self.device,
            &self.queue,
            &scene_data,
            &sh_coeffs,
            pbr.as_ref(),
            &buffers,
        );
        if light_bake.uses_energy() {
            if self.hdri_settings.preset == HdriPreset::Custom {
                if let Some(ref bytes) = self.hdri_custom_bytes {
                    if let Err(e) = light_bake.load_hdri_bytes(&self.device, &self.queue, bytes) {
                        log::warn!("Failed to reapply custom HDRI: {e}");
                    }
                }
            } else if self.hdri_settings.preset != HdriPreset::Off {
                light_bake.set_hdri_preset(&self.device, &self.queue, self.hdri_settings.preset);
            }
            light_bake.set_hdri_settings(&self.queue, self.hdri_settings);
        }
        light_bake.configure_interval(&self.device, &mut self.compute_interval_pipelines);
        if reset_camera {
            self.flares.clear(&mut self.primitives);
            let hdri_lit = light_bake.uses_energy() && self.hdri_settings.active_intensity() > 0.0;
            self.primitives = if hdri_lit {
                Vec::new()
            } else {
                vec![default_light(&scene_data)]
            };
            self.interaction.set_selected(None);
        }
        self.last_frame = web_time::Instant::now();

        let base_tet_count = lod_cut.as_ref().map_or(tet_count, |l| l.base_tet_count);
        let base_tets = base_tet_count as usize;
        let opacity = rmesh_viewer_core::flare::tet_alphas(
            &scene_data.vertices,
            &scene_data.indices,
            &scene_data.densities,
            base_tets,
        );
        let neighbors = light_bake.adjacency().to_vec();
        let max_od = rmesh_viewer_core::importance::tet_max_od(
            &scene_data.vertices,
            &scene_data.indices,
            &scene_data.densities,
            base_tets,
        );
        let scores = rmesh_viewer_core::importance::weight_bound(
            &neighbors,
            &opacity,
            &max_od,
            base_tets,
        );
        let (mut importance_mask, kept, _) = rmesh_viewer_core::importance::build_mask(
            &scores,
            &max_od,
            self.importance_threshold,
            base_tets,
        );
        let full_words = (tet_count as usize + 31) / 32;
        if importance_mask.len() < full_words {
            if base_tets % 32 != 0 {
                importance_mask[base_tets / 32] |= !((1u32 << (base_tets % 32)) - 1);
            }
            importance_mask.resize(full_words, u32::MAX);
        }
        log::info!("Importance culling keeps {kept}/{base_tet_count} base tets (pool={tet_count})");
        if self.importance_enabled {
            if let Some(ref mut lc) = lod_cut {
                lc.update_base_mask(&self.queue, &importance_mask);
            } else {
                self.queue.write_buffer(
                    &buffers.tet_visibility,
                    0,
                    bytemuck::cast_slice(&importance_mask),
                );
            }
        }
        let faces = rmesh_viewer_core::flare::extract_boundary_faces_adj(
            &neighbors,
            &opacity,
            base_tets,
            self.shell_threshold,
            self.shell_erosion,
        );
        let mut shell = rmesh_render::ShellBuffers::new(&self.device);
        shell.upload(&self.device, &self.queue, &faces);
        let aux_stub = self
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("shell_aux_stub"),
                contents: bytemuck::bytes_of(&0u32),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let shell_bg = if let Some(radiance) = light_bake.energy_shell_color_buffer() {
            rmesh_render::create_energy_shell_bind_group(
                &self.device,
                &self.energy_shell_pipeline,
                &shell,
                &buffers,
                radiance,
                &material,
                &sh_coeffs_buf,
                &aux_stub,
            )
        } else {
            rmesh_render::create_shell_bind_group(
                &self.device,
                &self.shell_pipeline,
                &shell,
                &buffers,
                &material,
                &sh_coeffs_buf,
                &aux_stub,
            )
        };

        // The unused tile-projection fallback gets a far-plane stub; the active
        // HW projection below samples the live shell pyramid.
        let (_shell_hiz_stub, shell_hiz_stub_view) =
            rmesh_render::dummy_shell_hiz(&self.device, &self.queue);
        let compute_bg = create_compute_bind_group(
            &self.device,
            &self.pipelines,
            &buffers,
            &material,
            &sh_coeffs_buf,
            &shell_hiz_stub_view,
        );
        let hw_compute_bg = create_hw_compute_bind_group(
            &self.device,
            &self.pipelines,
            &buffers,
            &material,
            &sh_coeffs_buf,
            &self.shell_hiz.full_view,
        );
        // Both sort paths leave final indices in buffers.sort_values.
        let gen_bg_a = create_compute_interval_gen_bind_group(
            &self.device,
            &self.compute_interval_pipelines,
            &buffers,
            &material,
        );
        let ci_render_bg = create_compute_interval_render_bind_group(
            &self.device,
            &self.compute_interval_pipelines,
            &buffers,
        );
        let ci_convert_bg = create_compute_interval_indirect_convert_bind_group(
            &self.device,
            &self.compute_interval_pipelines,
            &buffers,
        );
        // Both sort backends leave their final indices in buffers.sort_values.
        let render_bg =
            create_render_bind_group(&self.device, &self.pipelines, &buffers, &material);
        let quad_render_bg = rmesh_render::create_quad_render_bind_group(
            &self.device, &self.pipelines, &buffers);
        let prepass_bg = rmesh_render::create_prepass_bind_group(
            &self.device, &self.pipelines, &buffers, &material, &buffers.sort_values);
        let blit_bg =
            create_blit_bind_group(&self.device, &self.blit_pipeline, &self.targets.color_view);
        let skybox_blit_bg = light_bake.hdri_skybox_resources().map(|(cube, samp, env_u)| {
            create_skybox_blit_bind_group(
                &self.device,
                &self.skybox_blit_pipeline,
                &self.targets.color_view,
                cube,
                samp,
                env_u,
                &self.skybox_blit_uniform,
            )
        });
        self.scene_light_bg = light_bake.hdri_pbr_resources().map(|(cube, irr, samp)| {
            self.primitive_pipeline
                .create_scene_light_bind_group(&self.device, cube, irr, samp)
        });

        let arrays = Arc::new(scene_data);
        let cpu_sorter = CpuSorter::new(tet_count as usize);

        self.scene = Some(SceneState {
            buffers,
            material,
            compute_bg,
            hw_compute_bg,
            gen_bg_a,
            render_bg,
            quad_render_bg,
            prepass_bg,
            ci_render_bg,
            ci_convert_bg,
            blit_bg,
            skybox_blit_bg,
            sh_coeffs_buf,
            sh_degree: 0,
            tet_count,
            cpu_sorter,
            importance_mask,
            importance_kept: kept as u32,
            importance_scores: scores,
            max_od,
            opacity,
            neighbors,
            topology: None,
            vertex_density: None,
            arrays,
            light_bake,
            material_min_t,
            shell,
            shell_bg,
            last_sort_vp: None,
            visible_count: 0,
            gpu_sort: None,
            active_cap,
            base_tet_count,
            lod_cut,
            lod_data,
            lod_active_mask,
            lod_active_count,
        });
        #[cfg(target_arch = "wasm32")]
        if self.use_gpu_sort {
            self.set_gpu_sort(true);
        }
    }
}
