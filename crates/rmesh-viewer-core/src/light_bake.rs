//! Incremental transport baking. Energy materials shade shared vertices per view;
//! legacy assets retain the diffuse cell-color bake.
use rmesh_data::{MaterialBuffers, PbrData, SceneBuffers, SceneData, ShCoeffs};
use rmesh_interact::{Primitive, PrimitiveKind};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Light {
    pub position: [f32; 4],
    pub color: [f32; 4],
    pub direction: [f32; 4],
}
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    offset: u32,
    count: u32,
    lights: u32,
    tet_count: u32,
    control: [u32; 4],
    lamps: [Light; 16],
}

/// Upload the common color-only material state: dark radiance, zero gradients,
/// learned normals for baking, and the projection shader's baked-mode sentinel.
pub fn upload_material(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    scene: &SceneData,
    pbr: Option<&PbrData>,
    buffers: &SceneBuffers,
) -> (MaterialBuffers, wgpu::Buffer) {
    let zeros = vec![0.0f32; scene.tet_count as usize * 3];
    let material = MaterialBuffers::upload(device, &zeros, &zeros, scene.tet_count);
    let sentinel = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("baked_radiance_mode"),
        contents: bytemuck::bytes_of(&0u32),
        usage: wgpu::BufferUsages::STORAGE,
    });
    if let Some(pbr) = pbr {
        let normals = if pbr.energy_material.is_empty() {
            &pbr.vertex_normals
        } else {
            &pbr.geom_normals
        };
        if !normals.is_empty() {
            queue.write_buffer(&buffers.vertex_normals, 0, bytemuck::cast_slice(normals));
        }
    }
    (material, sentinel)
}

pub struct DiffuseBake {
    pipeline: wgpu::ComputePipeline,
    combine: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    combine_bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    pending: wgpu::Buffer,
    _irradiance: wgpu::Buffer,
    published_transport: wgpu::Buffer,
    published_snapshot: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    shadow_geometry: wgpu::Buffer,
    vertex_meta: wgpu::Buffer,
    bake_indices_buf: Option<wgpu::Buffer>,
    bake_indices_cpu: Vec<u32>,
    adjacency: Vec<i32>,
    energy: bool,
    cached: Vec<Light>,
    offset: u32,
    count: u32,
    tet_count: u32,
    initialized: bool,
    pub generation: u64,
    started: web_time::Instant,
    shadow_epsilon: f32,
}

pub fn default_light(scene: &SceneData) -> Primitive {
    let mut p = Primitive::new(PrimitiveKind::PointLight, "Scene light");
    // Match the viewer's -Z up convention: a light above the subject and
    // toward the starting camera makes its visible side readable.
    let camera = glam::Vec3::from_slice(&scene.start_pose[..3]);
    let distance = camera.length().max(1.0);
    p.transform.position = glam::Vec3::new(camera.x * 0.45, camera.y * 0.45, -distance * 0.3);
    p.transform.scale = glam::Vec3::splat(0.06);
    p.color = Some([1.0, 0.88, 0.72, (distance * distance * 0.5).max(1.0)]);
    if let Ok(v) = std::env::var("RMESH_LIGHT_POSITION") {
        let c: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
        if c.len() == 3 {
            p.transform.position = glam::Vec3::from_slice(&c);
        }
    }
    if let Ok(v) = std::env::var("RMESH_LIGHT_INTENSITY") {
        if let Ok(i) = v.parse::<f32>() {
            p.color.as_mut().unwrap()[3] = i.max(0.0);
        }
    }
    p
}

impl DiffuseBake {
    pub fn new(
        device: &wgpu::Device,
        scene: &SceneData,
        sh: &ShCoeffs,
        pbr: Option<&PbrData>,
        buffers: &SceneBuffers,
    ) -> Self {
        let now = web_time::Instant::now();
        let energy = pbr.is_some_and(|p| !p.energy_material.is_empty());
        let empty_indices = pbr.map_or(&[][..], |p| p.empty_indices.as_slice());
        let base_tets = pbr
            .and_then(|p| p.lod.as_ref())
            .map_or(scene.tet_count as usize, |l| l.base_tet_count as usize);
        let active_tets = base_tets;
        let has_empty = !empty_indices.is_empty();
        let has_lod = base_tets < scene.tet_count as usize;
        let need_bake_indices = has_empty || has_lod;
        let bake_indices_cpu: Vec<u32> = if need_bake_indices {
            let mut v = Vec::with_capacity(base_tets * 4 + empty_indices.len());
            v.extend_from_slice(&scene.indices[..base_tets * 4]);
            v.extend_from_slice(empty_indices);
            v
        } else {
            Vec::new()
        };
        let trace_indices: &[u32] = if need_bake_indices {
            &bake_indices_cpu
        } else {
            &scene.indices
        };
        let trace_tets = trace_indices.len() / 4;
        let trace_adjacency = rmesh_raytrace::compute_tet_neighbors(trace_indices, trace_tets);
        let adjacency: Vec<i32> = if has_empty {
            let active_i32 = active_tets as i32;
            trace_adjacency[..active_tets * 4]
                .iter()
                .map(|&nb| if nb < active_i32 { nb } else { -1 })
                .collect()
        } else {
            trace_adjacency.clone()
        };
        let nc = ((sh.degree + 1) * (sh.degree + 1)) as usize;
        let material: Vec<[f32; 4]> = (0..scene.tet_count as usize)
            .map(|i| {
                let rgb = std::array::from_fn::<_, 3, _>(|c| {
                    if let Some(p) = pbr.filter(|p| p.albedo.len() == scene.tet_count as usize * 3)
                    {
                        p.albedo[i * 3 + c]
                    } else {
                        // Legacy SH stores lit appearance, not intrinsic albedo.
                        // Its DC color is an explicit approximation for relighting.
                        let x = sh.coeffs[i * nc * 3 + c * nc] * 0.2820948;
                        let value = if x > 2.0 {
                            x
                        } else {
                            (10.0 * x).exp().ln_1p() * 0.1
                        };
                        value.clamp(0.0, 1.0)
                    }
                });
                [
                    rgb[0],
                    rgb[1],
                    rgb[2],
                    pbr.and_then(|p| p.roughness.get(i))
                        .copied()
                        .unwrap_or(1.0)
                        .clamp(0.22, 1.0),
                ]
            })
            .collect();
        let mut anchor = vec![u32::MAX; scene.vertex_count as usize];
        let mut anchor_density = vec![f32::INFINITY; scene.vertex_count as usize];
        let mut roughness = vec![[0.0f32; 2]; scene.vertex_count as usize];
        for (t, ids) in scene.indices[..base_tets * 4].chunks_exact(4).enumerate() {
            let d = scene.densities[t];
            for &v in ids {
                let idx = v as usize;
                if d < anchor_density[idx] {
                    anchor[idx] = t as u32;
                    anchor_density[idx] = d;
                }
                roughness[idx][0] += material[t][3];
                roughness[idx][1] += 1.0;
            }
        }
        // Empty tets have density 0 and complete the Delaunay hull. Using them
        // as anchors starts surface shadow rays directly inside empty space.
        for (e, ids) in empty_indices.chunks_exact(4).enumerate() {
            let t = (active_tets + e) as u32;
            for &v in ids {
                let idx = v as usize;
                if 0.0 < anchor_density[idx] {
                    anchor[idx] = t;
                    anchor_density[idx] = 0.0;
                }
            }
        }
        // Morton order groups nearby shadow rays in each GPU workgroup. Keep
        // original vertex IDs so geometry, interpolation and output stay intact.
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in scene.vertices.chunks_exact(3) {
            for c in 0..3 {
                lo[c] = lo[c].min(v[c]);
                hi[c] = hi[c].max(v[c]);
            }
        }
        let spatial_key = |i: usize| {
            let mut key = 0u32;
            for c in 0..3 {
                let q = (((scene.vertices[3 * i + c] - lo[c]) / (hi[c] - lo[c]).max(1e-20))
                    .clamp(0.0, 1.0)
                    * 1023.0) as u32;
                for bit in 0..10 {
                    key |= ((q >> bit) & 1) << (bit * 3 + c);
                }
            }
            key
        };
        let mut meta: Vec<[u32; 4]> = anchor
            .iter()
            .zip(&roughness)
            .enumerate()
            .map(|(i, (&a, r))| {
                [
                    a,
                    (r[0] / r[1].max(1.0)).to_bits(),
                    i as u32,
                    spatial_key(i),
                ]
            })
            .collect();
        meta.sort_unstable_by_key(|m| (m[3], m[2]));
        let upload = |label, bytes: &[u8]| {
            device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytes,
                usage: wgpu::BufferUsages::STORAGE,
            })
        };
        // Re-entry from empty space only needs exposed faces, not every
        // internal face in the tetrahedralization.
        let bvh = rmesh_raytrace::build_boundary_bvh_sah(&scene.vertices, trace_indices, &trace_adjacency, trace_tets);
        log::info!(
            "Light bake BVH: {} boundary faces, {} nodes (trace_tets={})",
            bvh.boundary_faces.len(),
            bvh.nodes.len(),
            trace_tets
        );
        let mut packed = vec![bvh.nodes.len() as u32, 0, 0, 0];
        packed.extend_from_slice(bytemuck::cast_slice(&bvh.nodes));
        packed.extend_from_slice(&bvh.boundary_faces);
        while packed.len() % 4 != 0 {
            packed.push(0);
        }
        let shadow_geometry = upload("bake_shadow_geometry", bytemuck::cast_slice(&packed));
        let shadow_epsilon = ((glam::Vec3::from_array(hi)-glam::Vec3::from_array(lo)).length()*1e-7).max(1e-7);
        let vertex_meta = upload("bake_vertex_meta", bytemuck::cast_slice(&meta));
        let neighbors = upload("bake_neighbors", bytemuck::cast_slice(&trace_adjacency));
        let bake_indices_buf = need_bake_indices.then(|| upload("bake_indices", bytemuck::cast_slice(trace_indices)));
        let albedo = upload("bake_albedo", if energy { bytemuck::bytes_of(&[0f32;4]) } else { bytemuck::cast_slice(&material) });
        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let pending = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_radiance"),
            size: if energy {16} else {scene.tet_count as u64 * 12},
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let irradiance = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("baked_irradiance"),
            size: scene.vertex_count as u64 * if energy {64} else {16},
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let published_transport = device.create_buffer(&wgpu::BufferDescriptor {
            label:Some("completed light transport"),size:if energy {irradiance.size()} else {16},
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
        });
        let published_snapshot = device.create_buffer(&wgpu::BufferDescriptor {
            label:Some("completed light snapshot"),size:std::mem::size_of::<Params>() as u64,
            usage:wgpu::BufferUsages::UNIFORM|wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("light_bake"),
            source: wgpu::ShaderSource::Wgsl(
                format!(
                    "{}\n{}\n{}",
                    include_str!("wgsl/bake_visibility.wgsl"),
                    include_str!("wgsl/shadow_visibility.wgsl"),
                    include_str!("wgsl/light_bake.wgsl")
                )
                .into(),
            ),
        });
        let make_pipeline = |entry: &str, bindings: &[u32]| {
            let entries = bindings
                .iter()
                .map(|&i| wgpu::BindGroupLayoutEntry {
                    binding: i,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: if i == 0 {
                            wgpu::BufferBindingType::Uniform
                        } else {
                            wgpu::BufferBindingType::Storage {
                                read_only: i != 6 && i != 7,
                            }
                        },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                })
                .collect::<Vec<_>>();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries,
            });
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &[&layout],
                immediate_size: 0,
            });
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            });
            let trace_indices_ref = bake_indices_buf.as_ref().unwrap_or(&buffers.indices);
            let resources = [
                &params,
                &buffers.vertices,
                if entry == "bake" { trace_indices_ref } else { &buffers.indices },
                &buffers.densities,
                &neighbors,
                &albedo,
                &irradiance,
                &pending,
                &buffers.vertex_normals,
                &vertex_meta,
                &shadow_geometry,
            ];
            let entries = bindings
                .iter()
                .map(|&i| wgpu::BindGroupEntry {
                    binding: i,
                    resource: resources[i as usize].as_entire_binding(),
                })
                .collect::<Vec<_>>();
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &layout,
                entries: &entries,
            });
            (pipeline, bg)
        };
        let (pipeline, bg) = make_pipeline("bake", &[0, 1, 2, 3, 4, 6, 8, 9, 10]);
        let (combine, combine_bg) = make_pipeline("combine", &[0, 2, 5, 6, 7]);
        log::info!(
            "Light bake geometry prepared in {:.2}s",
            now.elapsed().as_secs_f32()
        );
        Self {
            pipeline,
            combine,
            bg,
            combine_bg,
            params,
            pending,
            _irradiance: irradiance,
            published_transport, published_snapshot, neighbors, shadow_geometry, vertex_meta, bake_indices_buf, bake_indices_cpu, adjacency, energy,
            cached: Vec::new(),
            offset: 0,
            count: scene.vertex_count,
            tet_count: active_tets as u32,
            initialized: false,
            generation: 0,
            started: web_time::Instant::now(),
            shadow_epsilon,
        }
    }
    pub fn invalidate(&mut self) {
        self.initialized = false;
    }
    pub fn ready(&self) -> bool {
        self.initialized && self.offset == self.count
    }
    pub fn progress(&self) -> f32 {
        self.offset as f32 / self.count.max(1) as f32
    }
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers,
        primitives: &[Primitive],
    ) {
        self.record_batch(queue, encoder, material, primitives, 16384);
    }

    fn record_batch(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers,
        primitives: &[Primitive],
        batch_limit: u32,
    ) {
        let lights: Vec<Light> = primitives
            .iter()
            .filter(|p| matches!(p.kind, PrimitiveKind::PointLight | PrimitiveKind::SpotLight))
            .filter(|p| p.color.unwrap_or([1.0, 1.0, 1.0, 3.0])[3] > 0.0)
            .take(16)
            .map(|p| {
                let dir = p.transform.rotation * glam::Vec3::NEG_Z;
                Light {
                    position: [
                        p.transform.position.x,
                        p.transform.position.y,
                        p.transform.position.z,
                        if p.kind == PrimitiveKind::SpotLight {
                            1.0
                        } else {
                            0.0
                        },
                    ],
                    color: p.color.unwrap_or([1.0, 1.0, 1.0, 3.0]),
                    direction: [dir.x, dir.y, dir.z, 0.85],
                }
            })
            .collect();
        // A single light's transport is independent of its RGB/intensity.
        // Keep an in-flight snapshot fixed, including its color/intensity.
        let reuse_transport = self.ready()
            && (self.energy || lights.len() == 1)
            && lights.len() == self.cached.len()
            && lights.iter().zip(&self.cached).all(|(a,b)|a.position==b.position && a.direction==b.direction);
        let recolor = reuse_transport && lights != self.cached;
        if recolor {
            self.cached = lights.clone();
        }
        // Moving/fading lights must not starve an incremental bake. Finish
        // this snapshot, then sample the newest lights on the following frame.
        if !self.initialized || (self.ready() && lights != self.cached) {
            self.cached = lights;
            self.offset = 0;
            self.initialized = true;
            self.started = web_time::Instant::now();
            log::info!("Rebaking {} lights", self.cached.len());
        }
        if self.offset == self.count && !recolor {
            return;
        }
        if self.cached.is_empty() {
            encoder.clear_buffer(&material.base_colors, 0, None);
            encoder.clear_buffer(&self.published_snapshot, 0, None);
            self.offset = self.count;
            self.generation += 1;
            return;
        }
        let mut p = Params {
            offset: self.offset,
            count: self.count,
            lights: self.cached.len() as u32,
            tet_count: self.tet_count,
            control: [self.shadow_epsilon.to_bits(), 4096, u32::from(self.energy), 0],
            lamps: [Light::default(); 16],
        };
        p.lamps[..self.cached.len()].copy_from_slice(&self.cached);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));
        let batch = (self.count - self.offset).min(batch_limit);
        if batch > 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("bake lighting batch"),
                ..Default::default()
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &self.bg, &[]);
            pass.dispatch_workgroups(batch.div_ceil(64), 1, 1);
        }
        self.offset += batch;
        if self.offset == self.count {
            if self.energy {
                if !recolor { encoder.copy_buffer_to_buffer(&self._irradiance,0,&self.published_transport,0,self._irradiance.size()); }
                encoder.copy_buffer_to_buffer(&self.params,0,&self.published_snapshot,0,self.params.size());
                self.generation += 1;
                return;
            }
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("combine baked lighting"),
                    ..Default::default()
                });
                pass.set_pipeline(&self.combine);
                pass.set_bind_group(0, &self.combine_bg, &[]);
                let groups = self.tet_count.div_ceil(64);
                pass.dispatch_workgroups(groups.min(65535), groups.div_ceil(65535), 1);
            }
            encoder.copy_buffer_to_buffer(
                &self.pending,
                0,
                &material.base_colors,
                0,
                self.tet_count as u64 * 12,
            );
            self.generation += 1;
            log::info!(
                "Light bake {} complete in {:.2}s",
                self.generation,
                self.started.elapsed().as_secs_f32()
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rmesh_util::test_util::{build_test_scene, create_test_device_default, read_buffer};
    #[test]
    fn vertex_probe_camera_updates_do_not_accumulate_radiance() {
        let (device,queue)=create_test_device_default().expect("GPU required");
        let scene=build_test_scene(vec![-1.,-1.,0., 1.,-1.,0., 0.,1.,0., 0.,0.,1.],vec![0,1,2,3],vec![0.],vec![0.;3]);
        let pbr=PbrData {roughness:vec![0.3],albedo:vec![0.5;3],energy_material:vec![0.3,0.4,0.4,0.4,0.0],
            energy_lut:crate::energy::LUT.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect(),
            geom_normals:vec![0.,0.,-1.].repeat(4),render_min_t:None,empty_indices:vec![],face_textures:None,lod:None,env_feature:vec![],vertex_normals:vec![],tone_curve:vec![],metallic:vec![],f0_dielectric:vec![]};
        let buffers=SceneBuffers::upload(&device,&queue,&scene);
        let (material,_)=upload_material(&device,&queue,&scene,Some(&pbr),&buffers);
        let mut bake=LightBake::new(&device,&queue,&scene,&ShCoeffs{degree:0,coeffs:vec![0.;3]},Some(&pbr),&buffers);
        let mut light=default_light(&scene);light.transform.position=glam::Vec3::new(0.,0.,3.);
        let run=|bake:&mut LightBake,eye,lights:&[Primitive]|{
            let mut encoder=device.create_command_encoder(&Default::default());
            bake.record(&queue,&mut encoder,&material,lights,eye);queue.submit([encoder.finish()]);
            {
                let f=bake.forward.as_ref().unwrap();
                let direct=read_buffer::<[u16;4]>(&device,&queue,&f.radiance,4);
                direct.iter().map(|a|std::array::from_fn::<_,4,_>(|c|half::f16::from_bits(a[c]).to_f32())).collect::<Vec<_>>()
            }
        };
        let first=run(&mut bake,[0.,0.,3.],&[light.clone()]);let generation=bake.generation;
        assert!(first.iter().flatten().all(|x|x.is_finite()));assert!(first.iter().any(|x|x[0]>0.));
        assert_eq!(first,run(&mut bake,[0.,0.,3.],&[light.clone()]));
        let moved=run(&mut bake,[3.,0.,3.],&[light.clone()]);
        assert_ne!(first,moved);assert_eq!(bake.generation,generation,"camera move must not rebake transport");
        assert_eq!(first,run(&mut bake,[0.,0.,3.],&[light.clone()]));
        light.color.as_mut().unwrap()[3]*=2.;
        let brighter=run(&mut bake,[0.,0.,3.],&[light]);
        for (a,b) in first.iter().zip(&brighter) {for c in 0..3 {assert!((2.*a[c]-b[c]).abs()<1e-4);}}
        assert!(run(&mut bake,[0.,0.,3.],&[]).iter().flatten().all(|x|*x==0.));
    }
    #[test]
    fn cell_corner_energy_ignores_neighbor_material_and_rejects_backfaces() {
        let (device,queue)=create_test_device_default().expect("GPU required");
        // Different-size cells share the origin. Changing the larger neighbor
        // must not change the smaller cell's complete diffuse/specular closure.
        let scene=build_test_scene(vec![0.,0.,0., 1.,0.,0., 0.,1.,0., 0.,0.,1., 0.,0.,-2.],
            vec![0,1,2,3,0,2,1,4],vec![0.,0.],vec![0.;6]);
        let render=|neighbor_f0:f32,normal_z:f32| {
            let pbr=PbrData {roughness:vec![0.5;2],albedo:vec![1.;6],
                energy_material:vec![0.5,0.04,0.04,0.04,0., 0.5,neighbor_f0,neighbor_f0,neighbor_f0,0.],
                energy_lut:crate::energy::LUT.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect(),
                geom_normals:vec![0.,0.,normal_z].repeat(5),render_min_t:None,empty_indices:vec![],face_textures:None,lod:None,env_feature:vec![],vertex_normals:vec![],tone_curve:vec![],metallic:vec![],f0_dielectric:vec![]};
            let buffers=SceneBuffers::upload(&device,&queue,&scene);
            let (material,_)=upload_material(&device,&queue,&scene,Some(&pbr),&buffers);
            let mut bake=LightBake::new(&device,&queue,&scene,&ShCoeffs{degree:0,coeffs:vec![0.;6]},Some(&pbr),&buffers);
            let mut light=default_light(&scene);light.transform.position=glam::Vec3::new(0.,0.,2.);light.color=Some([1.,1.,1.,4.]);
            let mut encoder=device.create_command_encoder(&Default::default());
            bake.record(&queue,&mut encoder,&material,&[light],[0.,0.,2.]);queue.submit([encoder.finish()]);
            read_buffer::<[u16;4]>(&device,&queue,&bake.forward.as_ref().unwrap().radiance,8)
                .into_iter().map(|p|p.map(|v|half::f16::from_bits(v).to_f32())).collect::<Vec<_>>()
        };
        let low=render(0.04,-1.);let high=render(0.9,-1.);
        assert_eq!(low[0],high[0],"neighbor material must not change this corner");
        assert_ne!(low[4],high[4],"neighbor itself must still respond to its material");
        // GGXEnergy.brdf at n=l=v=(0,0,1), r=.5,F0=.04,albedo=1;
        // pi*N.L and unit lamp power included. Allow half-float storage error.
        for c in 0..3 {assert!((high[0][c]-1.13954723).abs()<0.001);}
        assert!(render(0.9,1.)[0][..3].iter().all(|&v|v==0.),"backfaces must have no leftover baked diffuse");
    }
    #[test]
    fn energy_transport_is_material_free_and_reuses_multiple_lights() {
        let (device,queue)=create_test_device_default().expect("GPU required");
        let scene=build_test_scene(vec![0.,0.,0., 1.,0.,0., 0.,1.,0., 0.,0.,1.],vec![0,1,2,3],vec![0.],vec![0.;3]);
        let pbr=PbrData {roughness:vec![0.04],albedo:vec![0.5;3],energy_material:vec![0.04,0.1,0.3,0.7,0.8],
            energy_lut:crate::energy::LUT.chunks_exact(4).map(bytemuck::pod_read_unaligned).collect(),
            geom_normals:vec![0.,0.,1.].repeat(4),render_min_t:None,empty_indices:vec![],face_textures:None,lod:None,env_feature:vec![],vertex_normals:vec![],tone_curve:vec![],metallic:vec![],f0_dielectric:vec![]};
        let buffers=SceneBuffers::upload(&device,&queue,&scene);
        let (material,_)=upload_material(&device,&queue,&scene,Some(&pbr),&buffers);
        let mut bake=LightBake::new(&device,&queue,&scene,&ShCoeffs{degree:0,coeffs:vec![0.;3]},Some(&pbr),&buffers);
        let mut pipelines=rmesh_render::ComputeIntervalPipelines::new(&device,Default::default());
        bake.configure_interval(&device,&mut pipelines);
        assert!(pipelines.color_only_override.is_some());
        let mut a=default_light(&scene);a.transform.position=glam::Vec3::splat(3.);
        let mut b=a.clone();b.transform.position.x=-3.;
        let run=|bake:&mut LightBake,lights:&[Primitive]|{
            let mut encoder=device.create_command_encoder(&Default::default());
            bake.record(&queue,&mut encoder,&material,lights,[2.;3]);queue.submit([encoder.finish()]);
            read_buffer::<f32>(&device,&queue,&bake.inner.published_transport,64)
        };
        let first=run(&mut bake,&[a.clone(),b.clone()]);
        for vertex in first.chunks_exact(16){assert_eq!(&vertex[..2],&[1.,1.]);}
        a.color.as_mut().unwrap()[3]*=2.;b.color.as_mut().unwrap()[0]=0.2;
        // A density change would alter freshly traced transport. Recoloring
        // alone must retain the existing cache even for multiple lights.
        queue.write_buffer(&buffers.densities,0,bytemuck::cast_slice(&[20f32]));
        assert_eq!(run(&mut bake,&[a.clone(),b.clone()]),first);
        assert_eq!(bake.generation,2);
        let snapshot=read_buffer::<Params>(&device,&queue,&bake.inner.published_snapshot,1)[0];
        assert_eq!(snapshot.lamps[0].color,a.color.unwrap());
        assert_eq!(snapshot.lamps[1].color,b.color.unwrap());
        a.transform.position.x+=1.;
        for batch in 0..2 {
            let mut encoder=device.create_command_encoder(&Default::default());
            bake.inner.record_batch(&queue,&mut encoder,&material,&[a.clone(),b.clone()],2);
            queue.submit([encoder.finish()]);
            let transport=read_buffer::<f32>(&device,&queue,&bake.inner.published_transport,64);
            let published=read_buffer::<Params>(&device,&queue,&bake.inner.published_snapshot,1)[0];
            if batch==0 {
                assert_eq!(transport,first,"partial bake must not replace completed lighting");
                assert_eq!(published.lamps[0].position,snapshot.lamps[0].position);
            } else {
                assert_ne!(transport,first);
                assert_eq!(published.lamps[0].position[0],a.transform.position.x);
            }
        }
    }
    #[test]
    fn shadow_ray_on_shared_face_enters_absorbing_neighbor() {
        let Some((device, queue)) = create_test_device_default() else {
            eprintln!("No GPU: skipping shared-face shadow test");
            return;
        };
        let scene = build_test_scene(
            vec![-1., 0., 0., 0., -2., -2., 0., 2., -2., 0., 0., 2., 3., 0., 0.],
            vec![0, 1, 2, 3, 4, 1, 2, 3], vec![0., 2.], vec![0.; 6],
        );
        let sh = ShCoeffs { degree: 0, coeffs: vec![2.; 6] };
        let buffers = SceneBuffers::upload(&device, &queue, &scene);
        let bake = DiffuseBake::new(&device, &scene, &sh, None, &buffers);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shared_face_shadow_regression"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}\n{}\n{}",
                include_str!("wgsl/bake_visibility.wgsl"),
                include_str!("wgsl/shadow_visibility.wgsl"),
                include_str!("wgsl/light_bake.wgsl"),
                r#"@compute @workgroup_size(1) fn boundary_test() {
                    irradiance[0] = vec4f(visibility(vec3f(0.0), vec3f(1.0,0.0,0.0), 1.0, 0));
                    irradiance[1] = vec4f(visibility(vec3f(-0.0001,0.0,0.0), vec3f(1.0,0.0,0.0), 1.0001, 0));
                    irradiance[2] = vec4f(visibility(vec3f(0.0000001,0.0,0.0), vec3f(1.0,0.0,0.0), 1.0, 0));
                }"#).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[&bake.pipeline.get_bind_group_layout(0)], immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &shader, entry_point: Some("boundary_test"),
            compilation_options: Default::default(), cache: None,
        });
        queue.write_buffer(&bake.params, 0, bytemuck::bytes_of(&Params {
            offset: 0, count: 5, lights: 0, tet_count: 2,
            control: [bake.shadow_epsilon.to_bits(), 4096, 0, 0], lamps: [Light::default(); 16],
        }));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline); pass.set_bind_group(0, &bake.bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let result = read_buffer::<f32>(&device, &queue, &bake._irradiance, 12);
        let expected = (-2.0f32).exp();
        assert!((result[8] - expected).abs() < 1e-5, "rounded crossing leaked: {result:?}");
        assert!((result[4] - expected).abs() < 1e-5, "inset control: {result:?}");
        assert!((result[0] - expected).abs() < 1e-5,
            "shared-face origin must traverse the absorbing neighbor: {result:?}");
    }
    #[test]
    fn shadow_reentry_does_not_skip_thin_absorbing_component() {
        let Some((device, queue)) = create_test_device_default() else {
            eprintln!("No GPU: skipping shared-face shadow test");
            return;
        };
        let scene = build_test_scene(
            vec![0., -2., -2., 0., 2., -2., 0., 0., 2., 0.00001, 0., 0.],
            vec![0, 1, 2, 3], vec![100000.], vec![0.; 3],
        );
        let sh = ShCoeffs { degree: 0, coeffs: vec![2.; 6] };
        let buffers = SceneBuffers::upload(&device, &queue, &scene);
        let bake = DiffuseBake::new(&device, &scene, &sh, None, &buffers);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("shared_face_shadow_regression"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}\n{}\n{}",
                include_str!("wgsl/bake_visibility.wgsl"),
                include_str!("wgsl/shadow_visibility.wgsl"),
                include_str!("wgsl/light_bake.wgsl"),
                r#"@compute @workgroup_size(1) fn boundary_test() {
                    irradiance[0] = vec4f(visibility(vec3f(-1.0,0.0,0.0), vec3f(1.0,0.0,0.0), 2.0, -1));
                }"#).into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[&bake.pipeline.get_bind_group_layout(0)], immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &shader, entry_point: Some("boundary_test"),
            compilation_options: Default::default(), cache: None,
        });
        queue.write_buffer(&bake.params, 0, bytemuck::bytes_of(&Params {
            offset: 0, count: 4, lights: 0, tet_count: 1,
            control: [0.0001f32.to_bits(), 4096, 0, 0], lamps: [Light::default(); 16],
        }));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&pipeline); pass.set_bind_group(0, &bake.bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let result = read_buffer::<f32>(&device, &queue, &bake._irradiance, 4);
        // The old epsilon-offset classification jumped through this entire cell.
        // Allow f32 segment-length cancellation at distance one from the origin.
        assert!((result[0] - (-1.0f32).exp()).abs() < 0.005,
            "thin component must absorb the ray: {result:?}");
    }
    #[test]
    fn automatic_bake_is_dark_without_lights_and_rebakes_shadows() {
        let Some((device, queue)) = create_test_device_default() else {
            eprintln!("No GPU: skipping light bake test");
            return;
        };
        // Two tetrahedra sharing x=0. Every ray from the left cell to the
        // lamp inside the right cell traverses that controllable absorbing cell.
        let scene = build_test_scene(
            vec![
                -1.0, 0.0, 0.0, 0.0, -2.0, -2.0, 0.0, 2.0, -2.0, 0.0, 0.0, 2.0, 3.0, 0.0, 0.0,
            ],
            vec![0, 1, 2, 3, 4, 1, 2, 3],
            vec![0.0, 0.0],
            vec![0.0; 6],
        );
        let sh = ShCoeffs {
            degree: 0,
            coeffs: vec![2.0; 6],
        };
        let buffers = SceneBuffers::upload(&device, &queue, &scene);
        let material = MaterialBuffers::upload(&device, &[0.0; 6], &[0.0; 6], 2);
        let mut bake = DiffuseBake::new(&device, &scene, &sh, None, &buffers);
        let run = |bake: &mut DiffuseBake, lights: &[Primitive]| {
            let mut enc = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut enc, &material, lights);
            queue.submit([enc.finish()]);
            read_buffer::<f32>(&device, &queue, &material.base_colors, 6)
        };
        assert_eq!(run(&mut bake, &[]), vec![0.0; 6]);
        let mut light = default_light(&scene);
        light.transform.position = glam::Vec3::new(2.0, 0.0, 0.0);
        light.color = Some([1.0, 1.0, 1.0, 3.0]);
        let lit = run(&mut bake, &[light.clone()]);
        assert!(lit[0] > 0.05, "unobstructed cell should be lit: {lit:?}");
        let generation = bake.generation;
        let same = run(&mut bake, &[light.clone()]);
        assert_eq!(
            generation, bake.generation,
            "unchanged lights must not rebake"
        );
        assert_eq!(lit, same);
        light.color.as_mut().unwrap()[3] *= 2.0;
        let brighter = run(&mut bake, &[light.clone()]);
        assert_eq!(bake.generation, generation + 1);
        assert!((brighter[0] - 2.0 * lit[0]).abs() < 1e-5);
        // Recoloring must reuse transport even when a channel was previously zero.
        light.color = Some([0.0, 0.5, 1.0, 6.0]);
        let colored = run(&mut bake, &[light.clone()]);
        assert_eq!(colored[0], 0.0);
        assert!((colored[1] - brighter[1] * 0.5).abs() < 1e-5);
        light.color = Some([1.0, 1.0, 1.0, 6.0]);
        assert_eq!(run(&mut bake, &[light.clone()]), brighter);
        queue.write_buffer(&buffers.densities, 0, bytemuck::cast_slice(&[0.0f32, 40.0]));
        // Changing density without invalidation distinguishes a cached recolor
        // from retracing. Explicit invalidation below must then update shadows.
        light.color.as_mut().unwrap()[3] = 3.0;
        let cached = run(&mut bake, &[light.clone()]);
        assert!((cached[0] - lit[0]).abs() < 1e-5);
        light.color.as_mut().unwrap()[3] = 6.0;
        bake.invalidate();
        let shadow = run(&mut bake, &[light.clone()]);
        assert!(
            shadow[0] < brighter[0] * 0.01,
            "occluding volume should shadow receiver: {shadow:?} vs {brighter:?}"
        );
        light.transform.position = glam::Vec3::new(-2.0, 0.0, 0.0);
        let moved = run(&mut bake, &[light.clone()]);
        assert!(
            moved[0] > shadow[0] + 0.05,
            "moving light to receiver side should restore light"
        );
        assert_eq!(run(&mut bake, &[]), vec![0.0; 6]);

        // A moving torch must finish the original snapshot over three batches,
        // leaving the previous result visible until the entire bake is ready.
        let generation = bake.generation;
        for frame in 0..3 {
            let mut encoder = device.create_command_encoder(&Default::default());
            bake.record_batch(&queue, &mut encoder, &material, &[light.clone()], 2);
            queue.submit([encoder.finish()]);
            let output = read_buffer::<f32>(&device, &queue, &material.base_colors, 6);
            if frame < 2 {
                assert_eq!(output, vec![0.0; 6]);
                assert_eq!(bake.generation, generation);
            } else {
                assert_eq!(
                    output, moved,
                    "all batches must use the original light snapshot"
                );
                assert_eq!(bake.generation, generation + 1);
            }
            light.transform.position.x -= 1.0;
            light.color.as_mut().unwrap()[3] *= 0.8;
        }
        // The next bake catches the latest position, including its final fade.
        let latest = run(&mut bake, &[light.clone()]);
        assert_ne!(latest, moved);
        bake.invalidate();
        assert_eq!(run(&mut bake, &[light]), latest);
        assert_eq!(run(&mut bake, &[]), vec![0.0; 6]);
    }
}

/// Shared vertex/probe lighting path for versioned energy assets,
/// legacy diffuse approximation only for assets without energy metadata.
pub struct LightBake {
    inner: DiffuseBake,
    forward: Option<crate::energy_forward::EnergyForward>,
    pub generation: u64,
}
impl LightBake {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, scene: &SceneData,
        sh: &ShCoeffs, pbr: Option<&PbrData>, buffers: &SceneBuffers) -> Self {
        let inner=DiffuseBake::new(device,scene,sh,pbr,buffers);
        let forward=pbr.filter(|p|!p.energy_material.is_empty()).map(|p|
            crate::energy_forward::EnergyForward::new(
                device,queue,scene,p,buffers,
                &inner.published_transport,&inner.published_snapshot,
                &inner.neighbors,&inner.shadow_geometry,&inner.vertex_meta,
                inner.bake_indices_buf.as_ref().unwrap_or(&buffers.indices),
                if inner.bake_indices_cpu.is_empty() { &scene.indices } else { &inner.bake_indices_cpu },
                &inner.adjacency,
            ));
        Self {inner,forward,generation:0}
    }
    pub fn adjacency(&self) -> &[i32] { &self.inner.adjacency }
    pub fn energy_radiance_buffer(&self) -> Option<&wgpu::Buffer> { self.forward.as_ref().map(|f| &f.radiance) }
    /// View-independent per-cell baked diffuse buffer (packed f16x3 `vec2u` per tet)
    /// for shading the energy density shell without view-angle backface blackouts.
    pub fn energy_shell_color_buffer(&self) -> Option<&wgpu::Buffer> { self.forward.as_ref().map(|f| &f.diffuse_buf) }
    pub fn debug_transport_buffer(&self) -> &wgpu::Buffer { &self.inner.published_transport }
    pub fn configure_interval(&self, device: &wgpu::Device,
        pipelines: &mut rmesh_render::ComputeIntervalPipelines) {
        if let Some(forward)=&self.forward {forward.configure(device,pipelines);return;}
        pipelines.clear_energy_interval(device);
    }
    /// Raw diffuse reflection cubemap array: six faces per probe (+X,-X,+Y,-Y,+Z,-Z).
    pub fn reflection_probe_positions(&self) -> Option<[[f32;3];5]> { self.forward.as_ref().map(|f| f.probe_positions()) }
    pub fn reflection_probe(&self) -> Option<&wgpu::Texture> { self.forward.as_ref().map(|f| &f.probe_raw) }
    pub fn uses_energy(&self)->bool {self.forward.is_some()}
    pub fn hdri_settings(&self) -> Option<crate::hdri::HdriSettings> {
        self.forward.as_ref().map(|f| f.hdri.settings)
    }
    pub fn set_hdri_preset(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        preset: crate::hdri::HdriPreset,
    ) {
        if let Some(forward) = &mut self.forward {
            forward.hdri.set_preset(device, queue, preset);
        }
    }
    pub fn load_hdri_bytes(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        bytes: &[u8],
    ) -> Result<(u32, u32), String> {
        let Some(forward) = &mut self.forward else {
            return Err("HDRI requires an energy-material asset".into());
        };
        forward.hdri.load_hdr_bytes(device, queue, bytes)
    }
    pub fn set_hdri_settings(&mut self, queue: &wgpu::Queue, settings: crate::hdri::HdriSettings) {
        if let Some(forward) = &mut self.forward {
            forward.hdri.update_settings(queue, settings);
        }
    }
    pub fn hdri_skybox_resources(
        &self,
    ) -> Option<(&wgpu::TextureView, &wgpu::Sampler, &wgpu::Buffer)> {
        self.forward
            .as_ref()
            .map(|f| (&f.hdri.env_cube_view, &f.hdri.env_sampler, &f.hdri.uniform_buf))
    }
    pub fn invalidate(&mut self) { self.inner.invalidate(); if let Some(forward)=&mut self.forward {forward.invalidate();} }
    pub fn ready(&self) -> bool { self.inner.ready() }
    pub fn progress(&self) -> f32 { self.inner.progress() }
    pub fn record(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers, primitives: &[Primitive], eye: [f32; 3]) {
        self.inner.record(queue, encoder, material, primitives);
        if let Some(forward)=&mut self.forward {
            if self.inner.generation > 0 {forward.record(queue,encoder,eye,self.inner.generation);}
        }
        self.generation = self.inner.generation;
    }
}
