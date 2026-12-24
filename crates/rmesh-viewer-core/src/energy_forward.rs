//! Cell-corner viewer approximation with consistent diffuse/specular materials.
//! Lighting publication refreshes diffuse reflection probes; camera motion shades corners.
use glam::Vec3;
use rmesh_data::{PbrData, SceneBuffers, SceneData};
use wgpu::util::DeviceExt;
const PROBE_SIZE: u32 = 64;
const PROBE_LEVELS: u32 = 7;
const PROBE_COUNT: u32 = 5;
const PROBE_HIT_CAP: u32 = 96;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Frame {
    eye: [f32; 4],
    probe: [f32; 4],
    counts: [u32; 4],
    components: [f32; 4],
    probes: [[f32; 4]; 5],
    influence: [f32; 4],
    trace_counts: [u32; 4],
}
struct Pass {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    dispatch: [u32; 3],
}
impl Pass {
    #[cfg(test)]
    fn record(&self, encoder: &mut wgpu::CommandEncoder) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("vertex probe lighting"),
            ..Default::default()
        });
        self.dispatch_into(&mut pass);
    }
    fn dispatch_into<'a>(&'a self, pass: &mut wgpu::ComputePass<'a>) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        pass.dispatch_workgroups(self.dispatch[0], self.dispatch[1], self.dispatch[2]);
    }
}
fn buffer(
    device: &wgpu::Device,
    label: &str,
    bytes: &[u8],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytes,
        usage,
    })
}
fn storage(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: size.max(16),
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}
fn make_pass(
    device: &wgpu::Device,
    source: &str,
    entry: &str,
    resources: &[(u32, wgpu::BindingResource<'_>)],
    dispatch: [u32; 3],
) -> Pass {
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(entry),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: None,
        module: &shader,
        entry_point: Some(entry),
        compilation_options: wgpu::PipelineCompilationOptions {
            zero_initialize_workgroup_memory: false,
            ..Default::default()
        },
        cache: None,
    });
    let entries: Vec<_> = resources
        .iter()
        .map(|(binding, resource)| wgpu::BindGroupEntry {
            binding: *binding,
            resource: resource.clone(),
        })
        .collect();
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(entry),
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    Pass {
        pipeline,
        group,
        dispatch,
    }
}

fn point_in_tet(vertices: &[f32], indices: &[u32], t: usize, p: Vec3) -> bool {
    let ids = &indices[t * 4..t * 4 + 4];
    let q = |i| Vec3::from_slice(&vertices[3 * ids[i] as usize..3 * ids[i] as usize + 3]);
    let a = q(0);
    let p1 = q(1);
    let p2 = q(2);
    let p3 = q(3);
    let lo = a.min(p1).min(p2).min(p3);
    let hi = a.max(p1).max(p2).max(p3);
    if p.x < lo.x - 1e-5 || p.x > hi.x + 1e-5
        || p.y < lo.y - 1e-5 || p.y > hi.y + 1e-5
        || p.z < lo.z - 1e-5 || p.z > hi.z + 1e-5
    {
        return false;
    }
    let b = p1 - a;
    let c = p2 - a;
    let d = p3 - a;
    let det = b.dot(c.cross(d));
    if det.abs() < 1e-25 {
        return false;
    }
    let v = p - a;
    let w = Vec3::new(v.dot(c.cross(d)), v.dot(d.cross(b)), v.dot(b.cross(c))) / det;
    w.min_element() >= -1e-5 && w.element_sum() <= 1.00001
}
fn point_in_cell(scene: &SceneData, t: usize, p: Vec3) -> bool {
    point_in_tet(&scene.vertices, &scene.indices, t, p)
}
/// One exported camera plus four local offsets. Avoid dense cells and use dense
/// scene bounds rather than the potentially enormous empty background tets.
fn probe_positions(scene: &SceneData, base_tets: usize, lo: Vec3, hi: Vec3) -> ([Vec3; 5], f32) {
    let camera = Vec3::from_slice(&scene.start_pose[..3]);
    let alpha = crate::flare::tet_alphas(
        &scene.vertices,
        &scene.indices[..base_tets * 4],
        &scene.densities[..base_tets],
        base_tets,
    );
    let mut dense_lo = Vec3::splat(f32::INFINITY);
    let mut dense_hi = Vec3::splat(f32::NEG_INFINITY);
    let mut nearest_surface = f32::INFINITY;
    for (t, ids) in scene.indices[..base_tets * 4].chunks_exact(4).enumerate() {
        if alpha[t] > 0.1 {
            for &i in ids {
                let p = Vec3::from_slice(&scene.vertices[3 * i as usize..3 * i as usize + 3]);
                nearest_surface = nearest_surface.min(p.distance(camera));
                dense_lo = dense_lo.min(p);
                dense_hi = dense_hi.max(p);
            }
        }
    }
    if !dense_lo.is_finite() {
        dense_lo = lo;
        dense_hi = hi;
    }
    let extent = (dense_hi - dense_lo).length().max(1e-3);
    let center = (dense_lo + dense_hi) * 0.5;
    let forward = (center - camera).try_normalize().unwrap_or(Vec3::Z);
    let axis = if forward.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let right = forward.cross(axis).normalize();
    let up = right.cross(forward).normalize();
    // Background cells can have enormous bounds. Keep offsets local to the
    // capture camera using its nearest dense vertex as the spacing scale.
    let spread = (nearest_surface * 0.5).min(extent * 0.15).max(1e-4);
    let targets = [
        camera,
        camera + right * spread,
        camera - right * spread,
        camera + up * spread,
        camera - up * spread,
    ];
    let exterior = hi + Vec3::splat((hi - lo).length().max(1.0) * 0.05);
    let safe = |p: Vec3| {
        p.is_finite()
            && !(0..base_tets).any(|t| alpha[t] > 0.01 && point_in_cell(scene, t, p))
    };
    let positions = targets.map(|target| {
        // Prefer short moves back toward the camera before falling back outside.
        for step in 0..=16 {
            let p = target.lerp(camera, step as f32 / 16.0);
            if safe(p) {
                return p;
            }
        }
        for step in 1..=16 {
            let p = target.lerp(exterior, step as f32 / 16.0);
            if safe(p) {
                return p;
            }
        }
        exterior
    });
    let radius = (extent * 0.75).max(camera.distance(center) * 1.5).max(1e-3);
    (positions, radius)
}

pub struct EnergyForward {
    frame: wgpu::Buffer,
    frame_data: Frame,
    pub(crate) cell_seen: wgpu::Buffer,
    prep_lights: Pass,
    diffuse: Pass,
    capture_cache: Pass,
    capture: Pass,
    visibility: Pass,
    sky_visibility: Pass,
    sky_ao_smooth_ab: Pass,
    sky_ao_smooth_ba: Pass,
    visibility_ready: bool,
    pub(crate) probes_stale: bool,
    filters: Vec<Pass>,
    prep_view: Pass,
    shade: Pass,
    last: Option<([f32; 3], u64, u64)>,
    // Keep available for GPU regression readback.
    #[allow(dead_code)] // Used by GPU regression readback.
    pub(crate) radiance: wgpu::Buffer,
    pub(crate) diffuse_buf: wgpu::Buffer,
    pub(crate) probe_raw: wgpu::Texture,
    pub(crate) hdri: crate::hdri::HdriEnvironment,
    face_tex: Option<(wgpu::BindGroupLayout, wgpu::BindGroup)>,
    filtered_lut: bool,
    #[cfg(test)]
    weights: wgpu::Buffer,
}
impl EnergyForward {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        pbr: &PbrData,
        buffers: &SceneBuffers,
        transport: &wgpu::Buffer,
        snapshot: &wgpu::Buffer,
        neighbors: &wgpu::Buffer,
        shadow_geometry: &wgpu::Buffer,
        vertex_meta: &wgpu::Buffer,
        trace_indices_buf: &wgpu::Buffer,
        trace_indices_cpu: &[u32],
        _adjacency: &[i32],
    ) -> Self {
        let pack2 = |a: f32, b: f32| -> u32 {
            let qa = (a.clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
            let qb = (b.clamp(0.0, 1.0) * 65535.0 + 0.5) as u32;
            qa | (qb << 16)
        };
        #[cfg(not(target_arch = "wasm32"))]
        let mut cell_materials: Vec<[u32; 4]> = {
            use rayon::prelude::*;
            (0..scene.tet_count as usize)
                .into_par_iter()
                .map(|i| {
                    let a = &pbr.albedo[3 * i..3 * i + 3];
                    let m = &pbr.energy_material[5 * i..5 * i + 5];
                    [
                        pack2(a[0], a[1]),
                        pack2(a[2], m[0]),
                        pack2(m[1], m[2]),
                        pack2(m[3], m[4]),
                    ]
                })
                .collect()
        };
        #[cfg(target_arch = "wasm32")]
        let mut cell_materials: Vec<[u32; 4]> = (0..scene.tet_count as usize)
            .map(|i| {
                let a = &pbr.albedo[3 * i..3 * i + 3];
                let m = &pbr.energy_material[5 * i..5 * i + 5];
                [
                    pack2(a[0], a[1]),
                    pack2(a[2], m[0]),
                    pack2(m[1], m[2]),
                    pack2(m[3], m[4]),
                ]
            })
            .collect();
        // When face textures are present, append a compact per-tet descriptor tail to
        // cell_materials: 1 u32 per tet packed into vec4u (4 tets per vec4u):
        //   0u if untextured, else (ft_mask << 24) | ft_slot (compact index in [0..T)).
        // This keeps shade_corners within WebGPU's 8-storage-buffer cap AND compacts
        // split diffuse/specular corner radiance from 2*M*32B down to T*64B (~190 MB saved).
        let mut textured_tet_count = 0u64;
        if let Some(ft) = &pbr.face_textures {
            let tet_count = scene.tet_count as usize;
            let words = tet_count.div_ceil(4);
            let mut ft_meta = vec![[0u32; 4]; words];
            let mut slot = 0u32;
            let gnorms = if pbr.geom_normals.is_empty() {
                &pbr.vertex_normals
            } else {
                &pbr.geom_normals
            };
            let vnorm = |vi: u32| -> Vec3 {
                let b = vi as usize * 3;
                if b + 2 < gnorms.len() {
                    Vec3::new(gnorms[b], gnorms[b + 1], gnorms[b + 2]).normalize_or_zero()
                } else {
                    Vec3::Z
                }
            };
            for (t, fids) in ft.face_ids.chunks_exact(4).enumerate() {
                let mut nibble = (u32::from(fids[0] >= 0))
                    | (u32::from(fids[1] >= 0) << 1)
                    | (u32::from(fids[2] >= 0) << 2)
                    | (u32::from(fids[3] >= 0) << 3);
                // Any tet that already carries an entry-face texture on 1..3 faces is a hero
                // surface tet and already has a split-radiance slot; promote all 4 faces so
                // oblique/curved views never drop untextured side faces onto blurry Gouraud.
                if nibble != 0 {
                    nibble = 0xf;
                } else if scene.densities[t] > 0.1 {
                    let mat = &pbr.energy_material[5 * t..5 * t + 5];
                    let is_glossy = mat[0] < 0.70 || mat[1].max(mat[2]).max(mat[3]) > 0.06;
                    if is_glossy {
                        nibble = 0xf;
                    } else {
                        let ids = &scene.indices[4 * t..4 * t + 4];
                        let n0 = vnorm(ids[0]);
                        let n1 = vnorm(ids[1]);
                        let n2 = vnorm(ids[2]);
                        let n3 = vnorm(ids[3]);
                        let min_dot = n0.dot(n1)
                            .min(n0.dot(n2))
                            .min(n0.dot(n3))
                            .min(n1.dot(n2))
                            .min(n1.dot(n3))
                            .min(n2.dot(n3));
                        if min_dot < 0.985 {
                            nibble = 0xf;
                        }
                    }
                }
                if nibble != 0 {
                    assert!(slot < (1u32 << 24), "textured tet count exceeds 24-bit slot limit");
                    ft_meta[t >> 2][t & 3] = (nibble << 24) | slot;
                    slot += 1;
                }
            }
            textured_tet_count = slot as u64;
            cell_materials.extend_from_slice(&ft_meta);
        }
        let cell_materials = buffer(
            device,
            "cell diffuse materials",
            bytemuck::cast_slice(&cell_materials),
            wgpu::BufferUsages::STORAGE,
        );
        let diffuse = storage(
            device,
            "baked cell diffuse/material",
            scene.tet_count as u64 * 8,
        );
        let has_face_textures = pbr.face_textures.is_some();
        let radiance = storage(
            device,
            "material-consistent cell-corner radiance",
            scene.tet_count as u64 * 32 + textured_tet_count * 64,
        );
        let lut = crate::energy::upload_bytes(device, queue, bytemuck::cast_slice(&pbr.energy_lut));
        let filtered_lut = device.features().contains(wgpu::Features::FLOAT32_FILTERABLE);
        let energy_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let hdri = crate::hdri::HdriEnvironment::new(device, queue);
        let vertex_phong = storage(
            device,
            "per-vertex normal+sky_vis+vis0..3 for forward phong",
            scene.vertex_count as u64 * 16,
        );
        let vertex_sky_ao = storage(
            device,
            "per-vertex bent normal + sky visibility",
            scene.vertex_count as u64 * 8,
        );
        let face_tex = pbr.face_textures.as_ref().map(|ft| {
            let fallback_offset = ft.albedo_rgb8.len() as u32;
            let has_ft_material = !ft.material_f0_retro8.is_empty();
            let has_ft_normal = !ft.normal_dn8.is_empty();
            let mut albedo_all = Vec::with_capacity(ft.albedo_rgb8.len() + scene.tet_count as usize);
            albedo_all.extend_from_slice(&ft.albedo_rgb8);
            for (t, rgb) in pbr.albedo.chunks_exact(3).enumerate() {
                let r = (rgb[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                let g = (rgb[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                let b = (rgb[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                let rough = pbr.energy_material[5 * t];
                let ru = (((rough - 0.04) / 0.96).clamp(0.0, 1.0) * 255.0 + 0.5) as u32;
                albedo_all.push(r | (g << 8) | (b << 16) | (ru << 24));
            }
            // Pre-pack chart_id (bits 0..25) together with canonical ascending-vertex-ID
            // face corner permutation (c0 << 26 | c1 << 28 | c2 << 30) so neither vertex
            // nor fragment shaders touch scene vertices/indices or sort face corners.
            let pack_tet_faces = |t: usize| -> [u32; 4] {
                let fids = &ft.face_ids[4 * t..4 * t + 4];
                let vi = &scene.indices[4 * t..4 * t + 4];
                let mut out = [u32::MAX; 4];
                for opp in 0..4usize {
                    let fid = fids[opp];
                    if fid >= 0 {
                        let chart_id = fid as u32;
                        debug_assert!(chart_id < (1u32 << 26), "chart_id exceeds 26-bit packed limit");
                        let mut c = match opp {
                            0 => [1u32, 2, 3],
                            1 => [0, 2, 3],
                            2 => [0, 1, 3],
                            _ => [0, 1, 2],
                        };
                        if vi[c[1] as usize] < vi[c[0] as usize] { c.swap(0, 1); }
                        if vi[c[2] as usize] < vi[c[0] as usize] { c.swap(0, 2); }
                        if vi[c[2] as usize] < vi[c[1] as usize] { c.swap(1, 2); }
                        out[opp] = chart_id | (c[0] << 26) | (c[1] << 28) | (c[2] << 30);
                    }
                }
                out
            };
            #[cfg(not(target_arch = "wasm32"))]
            let face_packed: Vec<[u32; 4]> = {
                use rayon::prelude::*;
                (0..scene.tet_count as usize).into_par_iter().map(pack_tet_faces).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let face_packed: Vec<[u32; 4]> = (0..scene.tet_count as usize).map(pack_tet_faces).collect();

            let face_packed_buf = buffer(
                device,
                "ft_face_packed",
                bytemuck::cast_slice(&face_packed),
                wgpu::BufferUsages::STORAGE,
            );
            let charts_buf = buffer(
                device,
                "ft_charts",
                bytemuck::cast_slice(&ft.charts),
                wgpu::BufferUsages::STORAGE,
            );
            let albedo_buf = buffer(
                device,
                "ft_albedo",
                bytemuck::cast_slice(&albedo_all),
                wgpu::BufferUsages::STORAGE,
            );
            let dummy_u32 = [0u32];
            let mat_slice: &[u32] = if has_ft_material { &ft.material_f0_retro8 } else { &dummy_u32 };
            let norm_slice: &[u32] = if has_ft_normal { &ft.normal_dn8 } else { &dummy_u32 };
            let ft_material_buf = buffer(
                device,
                "ft_material",
                bytemuck::cast_slice(mat_slice),
                wgpu::BufferUsages::STORAGE,
            );
            let ft_normal_buf = buffer(
                device,
                "ft_normal",
                bytemuck::cast_slice(norm_slice),
                wgpu::BufferUsages::STORAGE,
            );
            let info_buf = buffer(
                device,
                "ft_info",
                bytemuck::cast_slice(&[
                    fallback_offset,
                    u32::from(has_ft_material),
                    u32::from(has_ft_normal),
                    u32::from(ft.retro_cubic),
                ]),
                wgpu::BufferUsages::UNIFORM,
            );
            let ro_storage = |binding, visibility| wgpu::BindGroupLayoutEntry {
                binding,
                visibility,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            // Vertex stage uses 3 (group 0) + 5 (group 1) = 8 storage buffers <= 8.
            // Fragment stage uses 1 (group 0) + 4 (group 1: ft_albedo, cell_materials, ft_material, ft_normal) = 5 <= 8.
            let mut layout_entries = vec![
                ro_storage(0, wgpu::ShaderStages::VERTEX),
                ro_storage(1, wgpu::ShaderStages::VERTEX),
                ro_storage(2, wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                ro_storage(4, wgpu::ShaderStages::VERTEX),
                ro_storage(5, wgpu::ShaderStages::VERTEX),
                ro_storage(6, wgpu::ShaderStages::FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: filtered_lut },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ];
            if filtered_lut {
                layout_entries.push(wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                });
            }
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            });
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
            layout_entries.push(ro_storage(13, wgpu::ShaderStages::FRAGMENT));
            layout_entries.push(ro_storage(14, wgpu::ShaderStages::FRAGMENT));
            layout_entries.push(wgpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::Cube,
                    multisampled: false,
                },
                count: None,
            });
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("energy_face_textures_bgl"),
                entries: &layout_entries,
            });
            let mut bg_entries = vec![
                wgpu::BindGroupEntry { binding: 0, resource: face_packed_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: charts_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: albedo_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: info_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: buffers.indices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: vertex_phong.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: cell_materials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: snapshot.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&lut) },
            ];
            if filtered_lut {
                bg_entries.push(wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::Sampler(&energy_sampler),
                });
            }
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::TextureView(&hdri.env_cube_view),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::Sampler(&hdri.env_sampler),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 12,
                resource: hdri.uniform_buf.as_entire_binding(),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 13,
                resource: ft_material_buf.as_entire_binding(),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 14,
                resource: ft_normal_buf.as_entire_binding(),
            });
            bg_entries.push(wgpu::BindGroupEntry {
                binding: 15,
                resource: wgpu::BindingResource::TextureView(&hdri.irradiance_cube_view),
            });
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("energy_face_textures_bg"),
                layout: &layout,
                entries: &bg_entries,
            });
            log::info!(
                "Uploaded entry-face atlas: {} charts, {} sites (mat={}, norm={}, {:.1} MB)",
                ft.charts.len() / 2,
                ft.albedo_rgb8.len(),
                has_ft_material,
                has_ft_normal,
                (albedo_all.len() * 4
                    + face_packed.len() * 16
                    + ft.charts.len() * 4
                    + mat_slice.len() * 4
                    + norm_slice.len() * 4) as f64
                    / 1e6,
            );
            (layout, bg)
        });
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for p in scene.vertices.chunks_exact(3) {
            let p = Vec3::from_slice(p);
            lo = lo.min(p);
            hi = hi.max(p);
        }
        let base_tets = pbr
            .lod
            .as_ref()
            .map_or(scene.tet_count as usize, |l| l.base_tet_count as usize);
        let (probes, radius) = probe_positions(scene, base_tets, lo, hi);
        let probe = probes[0];
        let diameter = (hi - lo).length().max(1e-3);
        log::info!(
            "Vertex reflection probes at {probes:?}, radius {radius}, {PROBE_SIZE}px, {PROBE_LEVELS} GGX levels"
        );
        // Internal contribution captures; default preserves all lighting.
        let components = match std::env::var("RMESH_PROBE_COMPONENTS").as_deref() {
            Ok("no-specular") => [1., 0., 0., 0.],
            Ok("no-probe") => [1., 1., 0., 0.],
            Ok("probe-only") => [0., 0., 1., 0.],
            Ok("all") | Err(_) => [1., 1., 1., 0.],
            Ok(other) => panic!("unknown RMESH_PROBE_COMPONENTS: {other}"),
        };
        // Half-intensity distance in scene units; zero is the matched no-falloff control.
        let falloff_distance = std::env::var("RMESH_PROBE_FALLOFF_DISTANCE")
            .ok().map(|v| v.parse::<f32>().expect("invalid probe falloff distance"))
            .unwrap_or(1.0);
        assert!(falloff_distance.is_finite() && falloff_distance >= 0.0);
        let trace_tet_count = trace_indices_cpu.len() / 4;
        let probe_cells = probes.map(|p| {
            (0..trace_tet_count)
                .find(|&t| point_in_tet(&scene.vertices, trace_indices_cpu, t, p))
                .map_or(u32::MAX, |t| t as u32)
        });
        let frame_data = Frame {
            components,
            probes: std::array::from_fn(|k| {
                let p = probes[k];
                [p.x, p.y, p.z, f32::from_bits(probe_cells[k])]
            }),
            influence: [radius, falloff_distance, PROBE_SIZE as f32, if has_face_textures { 1.0 } else { 0.0 }],
            eye: [
                0.,
                0.,
                0.,
                diameter * 4.0 + (probe - (lo + hi) * 0.5).length(),
            ],
            probe: [probe.x, probe.y, probe.z, (diameter * 1e-7).max(1e-7)],
            counts: [
                scene.vertex_count,
                scene.tet_count,
                PROBE_LEVELS,
                probe_cells[0],
            ],
            trace_counts: [base_tets as u32, 0, 0, 0],
        };
        let frame = buffer(
            device,
            "vertex probe frame",
            bytemuck::bytes_of(&frame_data),
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        );
        let texture = |label, levels| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: PROBE_SIZE,
                    height: PROBE_SIZE,
                    depth_or_array_layers: 6 * PROBE_COUNT,
                },
                mip_level_count: levels,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            })
        };
        let raw = texture("diffuse scene reflection probe", 1);
        let filtered = texture("GGX prefiltered reflection probe", PROBE_LEVELS);
        let cube = |texture: &wgpu::Texture| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::CubeArray),
                ..Default::default()
            })
        };
        let raw_cube = cube(&raw);
        let filtered_cube = cube(&filtered);
        let layer = |texture: &wgpu::Texture, mip| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2Array),
                base_mip_level: mip,
                mip_level_count: Some(1),
                ..Default::default()
            })
        };
        let raw_output = layer(&raw, 0);
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let source = format!(
            "{}\n{}\n{}",
            crate::energy::shader_source(filtered_lut),
            if filtered_lut { "@group(0) @binding(14) var energy_sampler:sampler;" } else { "" },
            include_str!("wgsl/energy_vertex.wgsl")
        );
        let groups = scene.vertex_count.div_ceil(64);
        let vert_dispatch = [groups.min(65535), groups.div_ceil(65535), 1];
        let dispatch = [groups.min(65535), groups.div_ceil(65535), PROBE_COUNT];
        let tet_groups = scene.tet_count.div_ceil(64);
        let tet_dispatch = [tet_groups.min(65535), tet_groups.div_ceil(65535), 1];

        let vertex_light = storage(
            device,
            "per-vertex light cache",
            scene.vertex_count as u64 * 16,
        );
        let vertex_view = storage(
            device,
            "per-vertex view/light cache",
            scene.vertex_count as u64 * 32,
        );
        let vertex_probe = storage(
            device,
            "per-vertex blended probe mips (RGB9E5)",
            scene.vertex_count as u64 * 32,
        );
        let probe_hits = storage(
            device,
            "cached probe ray segments",
            (PROBE_SIZE as u64)
                * (PROBE_SIZE as u64)
                * 6
                * (PROBE_COUNT as u64)
                * (PROBE_HIT_CAP as u64)
                * 8,
        );
        let cell_seen = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe cell seen bitset"),
            size: (scene.tet_count.div_ceil(32) as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let prep_lights = make_pass(
            device,
            &source,
            "prepare_vertex_lights",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, buffers.vertex_normals.as_entire_binding()),
                (4, transport.as_entire_binding()),
                (5, snapshot.as_entire_binding()),
                (16, vertex_light.as_entire_binding()),
                (22, vertex_phong.as_entire_binding()),
                (27, vertex_sky_ao.as_entire_binding()),
            ],
            vert_dispatch,
        );
        let mut diffuse_res: Vec<(u32, wgpu::BindingResource<'_>)> = vec![
            (0, frame.as_entire_binding()),
            (1, buffers.vertices.as_entire_binding()),
            (2, buffers.vertex_normals.as_entire_binding()),
            (4, transport.as_entire_binding()),
            (5, snapshot.as_entire_binding()),
            (6, diffuse.as_entire_binding()),
            (8, wgpu::BindingResource::TextureView(&lut)),
            (11, cell_materials.as_entire_binding()),
            (12, buffers.indices.as_entire_binding()),
            (21, vertex_light.as_entire_binding()),
            (23, hdri.uniform_buf.as_entire_binding()),
            (25, wgpu::BindingResource::TextureView(&hdri.irradiance_cube_view)),
            (26, wgpu::BindingResource::Sampler(&hdri.env_sampler)),
            (27, vertex_sky_ao.as_entire_binding()),
        ];
        if filtered_lut {
            diffuse_res.push((14, wgpu::BindingResource::Sampler(&energy_sampler)));
        }
        let diffuse_pass = make_pass(device, &source, "bake_diffuse", &diffuse_res, tet_dispatch);
        let weights = storage(
            device,
            "cached probe blend weights",
            scene.vertex_count as u64 * PROBE_COUNT as u64 * 4,
        );
        let prep_view = make_pass(
            device,
            &source,
            "prepare_vertex_view",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, buffers.vertex_normals.as_entire_binding()),
                (4, transport.as_entire_binding()),
                (5, snapshot.as_entire_binding()),
                (9, wgpu::BindingResource::TextureView(&filtered_cube)),
                (10, wgpu::BindingResource::Sampler(&sampler)),
                (13, weights.as_entire_binding()),
                (17, vertex_view.as_entire_binding()),
                (19, vertex_probe.as_entire_binding()),
                (21, vertex_light.as_entire_binding()),
                (23, hdri.uniform_buf.as_entire_binding()),
                (24, wgpu::BindingResource::TextureView(&hdri.env_cube_view)),
                (25, wgpu::BindingResource::TextureView(&hdri.irradiance_cube_view)),
                (26, wgpu::BindingResource::Sampler(&hdri.env_sampler)),
                (27, vertex_sky_ao.as_entire_binding()),
            ],
            vert_dispatch,
        );
        let mut shade_res: Vec<(u32, wgpu::BindingResource<'_>)> = vec![
            (0, frame.as_entire_binding()),
            (1, buffers.vertices.as_entire_binding()),
            (2, buffers.vertex_normals.as_entire_binding()),
            (4, transport.as_entire_binding()),
            (5, snapshot.as_entire_binding()),
            (7, radiance.as_entire_binding()),
            (8, wgpu::BindingResource::TextureView(&lut)),
            (11, cell_materials.as_entire_binding()),
            (12, buffers.indices.as_entire_binding()),
            (18, vertex_view.as_entire_binding()),
            (20, vertex_probe.as_entire_binding()),
        ];
        if filtered_lut {
            shade_res.push((14, wgpu::BindingResource::Sampler(&energy_sampler)));
        }
        let shade = make_pass(device, &source, "shade_corners", &shade_res, tet_dispatch);
        let visibility = include_str!("wgsl/shadow_visibility.wgsl").replace(
            "fn normal(i:u32)->vec3f { return vec3f(normals[3*i],normals[3*i+1],normals[3*i+2]); }",
            "",
        );
        let source = format!(
            "{}\n{}\n{}",
            include_str!("wgsl/probe_cube.wgsl"),
            visibility,
            include_str!("wgsl/probe_capture.wgsl")
        );
        let capture_dispatch = [
            PROBE_SIZE.div_ceil(8),
            PROBE_SIZE.div_ceil(8),
            6 * PROBE_COUNT,
        ];
        let capture_cache = make_pass(
            device,
            &source,
            "capture_cache",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, trace_indices_buf.as_entire_binding()),
                (3, buffers.densities.as_entire_binding()),
                (4, neighbors.as_entire_binding()),
                (6, shadow_geometry.as_entire_binding()),
                (10, probe_hits.as_entire_binding()),
                (12, cell_seen.as_entire_binding()),
            ],
            capture_dispatch,
        );
        let capture = make_pass(
            device,
            &source,
            "capture",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, trace_indices_buf.as_entire_binding()),
                (3, buffers.densities.as_entire_binding()),
                (4, neighbors.as_entire_binding()),
                (5, diffuse.as_entire_binding()),
                (6, shadow_geometry.as_entire_binding()),
                (7, wgpu::BindingResource::TextureView(&raw_output)),
                (11, probe_hits.as_entire_binding()),
            ],
            capture_dispatch,
        );
        let visibility_pass = make_pass(
            device,
            &source,
            "cache_visibility",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, trace_indices_buf.as_entire_binding()),
                (3, buffers.densities.as_entire_binding()),
                (4, neighbors.as_entire_binding()),
                (6, shadow_geometry.as_entire_binding()),
                (8, weights.as_entire_binding()),
                (9, vertex_meta.as_entire_binding()),
            ],
            dispatch,
        );
        let sky_visibility = make_pass(
            device,
            &source,
            "bake_sky_visibility",
            &[
                (0, frame.as_entire_binding()),
                (1, buffers.vertices.as_entire_binding()),
                (2, trace_indices_buf.as_entire_binding()),
                (3, buffers.densities.as_entire_binding()),
                (4, neighbors.as_entire_binding()),
                (6, shadow_geometry.as_entire_binding()),
                (9, vertex_meta.as_entire_binding()),
                (13, buffers.vertex_normals.as_entire_binding()),
                (14, vertex_sky_ao.as_entire_binding()),
            ],
            vert_dispatch,
        );
        // Build compact 1-ring dense-tet vertex adjacency CSR for one-time bilateral Sky AO smoothing.
        let v_count = scene.vertex_count as usize;
        let mut v_adj: Vec<Vec<u32>> = vec![Vec::new(); v_count];
        for t in 0..base_tets {
            if scene.densities[t] <= 0.1 {
                continue;
            }
            let ids = &scene.indices[4 * t..4 * t + 4];
            for a in 0..4 {
                let va = ids[a] as usize;
                if va >= v_count {
                    continue;
                }
                let list = &mut v_adj[va];
                for b in 0..4 {
                    if a != b {
                        let vb = ids[b];
                        if (vb as usize) < v_count {
                            list.push(vb);
                        }
                    }
                }
            }
        }
        let mut adj_offsets: Vec<u32> = Vec::with_capacity(v_count + 1);
        let mut adj_neighbors: Vec<u32> = Vec::with_capacity(v_count * 12);
        adj_offsets.push(0);
        for list in &mut v_adj {
            list.sort_unstable();
            list.dedup();
            if list.len() > 24 {
                list.truncate(24);
            }
            adj_neighbors.extend_from_slice(list);
            adj_offsets.push(adj_neighbors.len() as u32);
        }
        if adj_neighbors.is_empty() {
            adj_neighbors.push(0);
        }
        let adj_offsets_buf = buffer(
            device,
            "sky_ao_adj_offsets",
            bytemuck::cast_slice(&adj_offsets),
            wgpu::BufferUsages::STORAGE,
        );
        let adj_neighbors_buf = buffer(
            device,
            "sky_ao_adj_neighbors",
            bytemuck::cast_slice(&adj_neighbors),
            wgpu::BufferUsages::STORAGE,
        );
        let vertex_sky_ao_tmp = storage(
            device,
            "per-vertex sky AO ping-pong buffer",
            (scene.vertex_count as u64 * 8).max(16),
        );
        let smooth_params = buffer(
            device,
            "sky_ao_smooth_params",
            bytemuck::cast_slice(&[scene.vertex_count, 0u32, 0u32, 0u32]),
            wgpu::BufferUsages::UNIFORM,
        );
        let smooth_src = include_str!("wgsl/smooth_sky_ao.wgsl");
        let sky_ao_smooth_ab = make_pass(
            device,
            smooth_src,
            "smooth_sky_ao",
            &[
                (0, smooth_params.as_entire_binding()),
                (1, buffers.vertex_normals.as_entire_binding()),
                (2, adj_offsets_buf.as_entire_binding()),
                (3, adj_neighbors_buf.as_entire_binding()),
                (4, vertex_sky_ao.as_entire_binding()),
                (5, vertex_sky_ao_tmp.as_entire_binding()),
            ],
            vert_dispatch,
        );
        let sky_ao_smooth_ba = make_pass(
            device,
            smooth_src,
            "smooth_sky_ao",
            &[
                (0, smooth_params.as_entire_binding()),
                (1, buffers.vertex_normals.as_entire_binding()),
                (2, adj_offsets_buf.as_entire_binding()),
                (3, adj_neighbors_buf.as_entire_binding()),
                (4, vertex_sky_ao_tmp.as_entire_binding()),
                (5, vertex_sky_ao.as_entire_binding()),
            ],
            vert_dispatch,
        );
        let source = format!(
            "{}\n{}",
            include_str!("wgsl/probe_cube.wgsl"),
            include_str!("wgsl/probe_filter.wgsl")
        );
        let filters = (0..PROBE_LEVELS)
            .map(|level| {
                let size = PROBE_SIZE >> level;
                let settings = buffer(
                    device,
                    "probe filter settings",
                    bytemuck::cast_slice(&[size, level, PROBE_LEVELS, 64u32]),
                    wgpu::BufferUsages::UNIFORM,
                );
                let output = layer(&filtered, level);
                make_pass(
                    device,
                    &source,
                    "prefilter",
                    &[
                        (0, settings.as_entire_binding()),
                        (1, wgpu::BindingResource::TextureView(&raw_cube)),
                        (2, wgpu::BindingResource::Sampler(&sampler)),
                        (3, wgpu::BindingResource::TextureView(&output)),
                    ],
                    [size.div_ceil(8), size.div_ceil(8), 6 * PROBE_COUNT],
                )
            })
            .collect();
        Self {
            frame,
            frame_data,
            cell_seen,
            prep_lights,
            diffuse: diffuse_pass,
            capture_cache,
            capture,
            visibility: visibility_pass,
            sky_visibility,
            sky_ao_smooth_ab,
            sky_ao_smooth_ba,
            visibility_ready: false,
            probes_stale: false,
            filters,
            prep_view,
            shade,
            last: None,
            radiance,
            diffuse_buf: diffuse,
            probe_raw: raw,
            hdri,
            face_tex,
            filtered_lut,
            #[cfg(test)]
            weights,
        }
    }
    pub fn probe_positions(&self) -> [[f32; 3]; 5] {
        self.frame_data.probes.map(|p| [p[0], p[1], p[2]])
    }
    pub fn configure(
        &self,
        device: &wgpu::Device,
        pipelines: &mut rmesh_render::ComputeIntervalPipelines,
    ) {
        if let Some((layout, bg)) = &self.face_tex {
            let ft_src = format!(
                "@group(1) @binding(8) var energy_lut: texture_2d<f32>;\n{}\n{}\n{}",
                if self.filtered_lut { "@group(1) @binding(9) var energy_sampler: sampler;" } else { "" },
                crate::energy::shader_source(self.filtered_lut),
                include_str!("wgsl/energy_interval_ft.wgsl"),
            );
            pipelines.set_energy_interval_ft(
                device,
                &self.radiance,
                &ft_src,
                layout,
                bg.clone(),
            );
        } else {
            pipelines.set_energy_interval(
                device,
                &self.radiance,
                include_str!("wgsl/energy_interval.wgsl"),
            );
        }
    }
    #[allow(dead_code)]
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eye: [f32; 3],
        generation: u64,
    ) {
        self.record_opts(queue, encoder, eye, generation, false);
    }
    pub fn record_opts(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eye: [f32; 3],
        generation: u64,
        defer_probe_refresh: bool,
    ) {
        let hdri_rev = self.hdri.revision;
        let unchanged = self.last == Some((eye, generation, hdri_rev));
        if unchanged && !(self.probes_stale && !defer_probe_refresh) {
            return;
        }
        self.frame_data.eye[..3].copy_from_slice(&eye);
        queue.write_buffer(&self.frame, 0, bytemuck::bytes_of(&self.frame_data));
        let need_vis = !self.visibility_ready;
        let need_gen = need_vis || self.last.is_none_or(|(_, g, h)| g != generation || h != hdri_rev);
        let refresh_probes = need_vis
            || (need_gen && !defer_probe_refresh)
            || (self.probes_stale && !defer_probe_refresh);
        if need_vis {
            encoder.clear_buffer(&self.cell_seen, 0, None);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("vertex probe lighting"),
                ..Default::default()
            });
            if need_vis {
                self.visibility.dispatch_into(&mut pass);
                self.sky_visibility.dispatch_into(&mut pass);
                for _ in 0..2 {
                    self.sky_ao_smooth_ab.dispatch_into(&mut pass);
                    self.sky_ao_smooth_ba.dispatch_into(&mut pass);
                }
                self.capture_cache.dispatch_into(&mut pass);
                self.visibility_ready = true;
            }
            if need_gen {
                self.prep_lights.dispatch_into(&mut pass);
            }
            if refresh_probes {
                self.diffuse.dispatch_into(&mut pass);
                self.capture.dispatch_into(&mut pass);
                for filter in &self.filters {
                    filter.dispatch_into(&mut pass);
                }
                self.probes_stale = false;
            } else if need_gen && defer_probe_refresh {
                self.probes_stale = true;
            }
            self.prep_view.dispatch_into(&mut pass);
            self.shade.dispatch_into(&mut pass);
        }
        self.last = Some((eye, generation, hdri_rev));
    }
    pub fn invalidate(&mut self) {
        self.last = None;
        self.visibility_ready = false;
        self.probes_stale = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmesh_util::test_util::build_test_scene;
    #[test]
    fn probe_weights_preserve_occlusion_and_fade_outside_support() {
        use rmesh_util::test_util::{create_test_device_default, read_buffer};
        let (device, queue) = create_test_device_default().expect("GPU required");
        // One opaque tetrahedron, a target behind it, a clear target beside it,
        // and an out-of-range target. Extra target vertices need no incident cell.
        let scene = build_test_scene(
            vec![
                -0.5, -1., -1., 0.5, -1., -1., 0., 1., -1., 0., 0., 1., 2., 0., 0., -2., 2., 0.,
                20., 0., 0.,
            ],
            vec![0, 1, 2, 3],
            vec![100.],
            vec![0.; 3],
        );
        let buffers = SceneBuffers::upload(&device, &queue, &scene);
        let adjacency = rmesh_raytrace::compute_tet_neighbors(&scene.indices, 1);
        let bvh =
            rmesh_raytrace::build_boundary_bvh_sah(&scene.vertices, &scene.indices, &adjacency, 1);
        let mut packed = vec![bvh.nodes.len() as u32, 0, 0, 0];
        packed.extend_from_slice(bytemuck::cast_slice(&bvh.nodes));
        packed.extend_from_slice(&bvh.boundary_faces);
        while packed.len() % 4 != 0 {
            packed.push(0);
        }
        let neighbors = buffer(
            &device,
            "neighbors",
            bytemuck::cast_slice(&adjacency),
            wgpu::BufferUsages::STORAGE,
        );
        let geometry = buffer(
            &device,
            "geometry",
            bytemuck::cast_slice(&packed),
            wgpu::BufferUsages::STORAGE,
        );
        let transport = storage(&device, "transport", scene.vertex_count as u64 * 64);
        let snapshot = buffer(
            &device,
            "snapshot",
            &[0u8; 1024],
            wgpu::BufferUsages::UNIFORM,
        );
        let pbr = PbrData {
            roughness: vec![0.3],
            albedo: vec![0.5; 3],
            energy_material: vec![0.3, 0.04, 0.04, 0.04, 0.],
            energy_lut: crate::energy::LUT
                .chunks_exact(4)
                .map(bytemuck::pod_read_unaligned)
                .collect(),
            geom_normals: vec![],
            render_min_t: None,
            empty_indices: vec![],
            face_textures: None,
            lod: None,
            env_feature: vec![],
            vertex_normals: vec![],
            tone_curve: vec![],
            metallic: vec![],
            f0_dielectric: vec![],
        };
        let meta: Vec<[u32; 4]> = (0..scene.vertex_count)
            .map(|i| [if i < 4 { 0 } else { u32::MAX }, 0, i, i])
            .collect();
        let vertex_meta = buffer(
            &device,
            "vertex_meta",
            bytemuck::cast_slice(&meta),
            wgpu::BufferUsages::STORAGE,
        );
        let mut forward = EnergyForward::new(
            &device, &queue, &scene, &pbr, &buffers, &transport, &snapshot, &neighbors, &geometry,
            &vertex_meta, &buffers.indices, &scene.indices, &adjacency,
        );
        forward.frame_data.probes = [[-2., 0., 0., f32::from_bits(u32::MAX)]; 5];
        forward.frame_data.influence[0] = 10.;
        forward.frame_data.influence[1] = 1.;
        queue.write_buffer(&forward.frame, 0, bytemuck::bytes_of(&forward.frame_data));
        let mut encoder = device.create_command_encoder(&Default::default());
        forward.visibility.record(&mut encoder);
        queue.submit([encoder.finish()]);
        let weights = read_buffer::<f32>(
            &device,
            &queue,
            &forward.weights,
            scene.vertex_count as usize * 5,
        );
        let sum = |v: usize| weights[v * 5..v * 5 + 5].iter().sum::<f32>();
        assert!(
            sum(4) < 1e-4,
            "opaque blocker must suppress every probe: {}",
            sum(4)
        );
        assert!(
            (sum(5) - 0.2).abs() < 1e-5,
            "overlapping probes must retain distance attenuation: {}",
            sum(5)
        );
        assert_eq!(sum(6), 0., "outside influence must be dark");
        assert!(weights
            .iter()
            .all(|w| w.is_finite() && *w >= 0. && *w <= 1.));
        forward.frame_data.influence[1] = 0.;
        queue.write_buffer(&forward.frame, 0, bytemuck::bytes_of(&forward.frame_data));
        let mut encoder = device.create_command_encoder(&Default::default());
        forward.visibility.record(&mut encoder);
        queue.submit([encoder.finish()]);
        let control = read_buffer::<f32>(&device, &queue, &forward.weights, scene.vertex_count as usize * 5);
        assert!((control[25..30].iter().sum::<f32>()-1.).abs()<1e-5,
            "no-falloff control must preserve normalized blend");
        // Light/camera updates reuse visibility; explicit invalidation recomputes it.
        forward.record(
            &queue,
            &mut device.create_command_encoder(&Default::default()),
            [0.; 3],
            1,
        );
        assert!(forward.visibility_ready);
        forward.invalidate();
        assert!(!forward.visibility_ready);
    }
    #[test]
    fn probe_spacing_ignores_distant_background_bounds() {
        let mut scene = build_test_scene(
            vec![
                0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1., 1000., 0., 0., 2000., 0., 0.,
                1000., 1000., 0., 1000., 0., 1000.,
            ],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![10., 10.],
            vec![0.; 6],
        );
        let camera = Vec3::new(-1., 0., 0.);
        scene.start_pose[..3].copy_from_slice(&camera.to_array());
        let (positions, _) =
            probe_positions(&scene, scene.tet_count as usize, Vec3::ZERO, Vec3::splat(2000.));
        assert_eq!(positions[0], camera);
        for (i, p) in positions.iter().enumerate() {
            assert!(
                p.distance(camera) <= 0.5001,
                "probe must stay near camera: {p:?}"
            );
            assert!(!point_in_cell(&scene, 0, *p));
            for q in &positions[..i] {
                assert!(p.distance(*q) > 1e-4);
            }
        }
    }
    #[test]
    fn probe_avoids_dense_interior() {
        let mut scene = build_test_scene(
            vec![0., 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.],
            vec![0, 1, 2, 3],
            vec![10.],
            vec![0.; 3],
        );
        scene.start_pose[..3].copy_from_slice(&[0.1, 0.1, 0.1]);
        let p = probe_positions(&scene, scene.tet_count as usize, Vec3::ZERO, Vec3::ONE).0[0];
        assert!(!point_in_cell(&scene, 0, p));
        scene.start_pose[..3].copy_from_slice(&[-1., 0., 0.]);
        assert_eq!(
            probe_positions(&scene, scene.tet_count as usize, Vec3::ZERO, Vec3::ONE).0[0],
            Vec3::new(-1., 0., 0.)
        );
    }
}
