use rmesh_viewer_core::energy;
use wgpu::util::DeviceExt;
#[test]
fn direct_energy_matches_pytorch() {
    validate_energy(false);
}
#[test]
fn filtered_energy_matches_pytorch() {
    validate_energy(true);
}
fn validate_energy(filtered: bool) {
    let Some((device, queue)) = eight_buffer_device() else {
        panic!("GPU required for energy parity")
    };
    if filtered
        && !device
            .features()
            .contains(wgpu::Features::FLOAT32_FILTERABLE)
    {
        eprintln!("Float32 filtering unavailable; manual fallback tested separately");
        return;
    }
    let bytes = include_bytes!("fixtures/energy_vectors.bin");
    let input: Vec<[f32; 4]> = bytes
        .chunks_exact(16)
        .map(bytemuck::pod_read_unaligned)
        .collect();
    let count = input.len() / 6;
    let packed: Vec<[f32; 4]> = input
        .chunks_exact(6)
        .flat_map(|v| v[..5].iter().copied())
        .collect();
    let data = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(&packed),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: count as u64 * 16,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let lut = energy::upload(&device, &queue);
    let shader=device.create_shader_module(wgpu::ShaderModuleDescriptor {label:Some("energy parity"),source:wgpu::ShaderSource::Wgsl(format!("{}\n{}",format!("{}\n{}",energy::shader_source(filtered),if filtered {"@group(0) @binding(3) var energy_sampler:sampler;"} else {""}),r#"
@group(0) @binding(0) var<storage,read> inputs:array<vec4f>;
@group(0) @binding(1) var<storage,read_write> output:array<vec4f>;
@group(0) @binding(2) var energy_lut:texture_2d<f32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id:vec3u) {
 let i=id.x;if(i>=arrayLength(&output)){return;}let b=i*5u;let n=inputs[b];let l=inputs[b+1];
 output[i]=vec4f(energy_source(n.xyz,l.xyz,inputs[b+2].xyz,n.w,inputs[b+3].xyz,inputs[b+4].xyz,l.w),0.);
}"#).into())});
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });
    let mut entries = vec![
        wgpu::BindGroupEntry {
            binding: 0,
            resource: data.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 1,
            resource: output.as_entire_binding(),
        },
        wgpu::BindGroupEntry {
            binding: 2,
            resource: wgpu::BindingResource::TextureView(&lut),
        },
    ];
    if filtered {
        entries.push(wgpu::BindGroupEntry {
            binding: 3,
            resource: wgpu::BindingResource::Sampler(&sampler),
        });
    }
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &entries,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    {
        let mut pass = enc.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bg, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    queue.submit([enc.finish()]);
    let actual = rmesh_util::test_util::read_buffer::<[f32; 4]>(&device, &queue, &output, count);
    let mut max = 0f32;
    let mut worst = 0;
    for (i, (got, want)) in actual
        .iter()
        .zip(input.chunks_exact(6).map(|v| v[5]))
        .enumerate()
    {
        for c in 0..3 {
            assert!(got[c].is_finite());
            let delta = (got[c] - want[c]).abs();
            if delta > max {
                max = delta;
                worst = i;
            }
        }
    }
    eprintln!("PyTorch energy filtered={filtered} cases={count}, max absolute source error={max}, worst={worst}");
    assert!(max <= 0.01, "energy source differs from PyTorch: {max}");
}

fn eight_buffer_device() -> Option<(wgpu::Device, wgpu::Queue)> {
    pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 8,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .ok()
    })
}

#[test]
fn disconnected_occluder_blocks_diffuse_baker() {
    use rmesh_data::{MaterialBuffers, PbrData, SceneBuffers, ShCoeffs};
    use rmesh_util::test_util::{build_test_scene, read_buffer};
    use rmesh_viewer_core::light_bake::{default_light, LightBake};
    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 16,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .ok()
    })
    .expect("GPU required");
    {
        // Receiver and dense blocker share no vertices or faces. The ray must
        // leave the receiver, cross a vacuum gap, then enter the blocker.
        let scene = build_test_scene(
            vec![
                -0.1, -0.1, 0., 0.1, -0.1, 0., 0., 0.1, 0., 0., 0., 0.1, -2., -2., 1., 2., -2., 1.,
                0., 2., 1., 0., 0., 3.,
            ],
            vec![0, 1, 2, 3, 4, 5, 6, 7],
            vec![0., 0.],
            vec![0.; 6],
        );
        let pbr = PbrData {
            energy_material: vec![],
            energy_lut: energy::LUT
                .chunks_exact(4)
                .map(bytemuck::pod_read_unaligned)
                .collect(),
            geom_normals: vec![0., 0., -1.].repeat(8),
            render_min_t: None,
            empty_indices: vec![],
            face_textures: None,
            lod: None,
            roughness: vec![0.4; 2],
            env_feature: vec![],
            vertex_normals: vec![0., 0., -1.].repeat(8),
            tone_curve: vec![],
            metallic: vec![],
            f0_dielectric: vec![],
            albedo: vec![0.5; 6],
        };
        let buffers = SceneBuffers::upload(&device, &queue, &scene);
        queue.write_buffer(
            &buffers.vertex_normals,
            0,
            bytemuck::cast_slice(&pbr.vertex_normals),
        );
        let material = MaterialBuffers::upload(&device, &[0.; 6], &[0.; 6], 2);
        let mut bake = LightBake::new(
            &device,
            &queue,
            &scene,
            &ShCoeffs {
                degree: 0,
                coeffs: vec![2.; 6],
            },
            Some(&pbr),
            &buffers,
        );
        let mut lamp = default_light(&scene);
        lamp.transform.position = glam::Vec3::new(0., 0., 4.);
        let run = |bake: &mut LightBake, lamp: &rmesh_interact::Primitive| {
            let mut enc = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut enc, &material, &[lamp.clone()], [0.; 3]);
            queue.submit([enc.finish()]);
            read_buffer::<f32>(&device, &queue, &material.base_colors, 6)[0]
        };
        let lit = run(&mut bake, &lamp);
        queue.write_buffer(&buffers.densities, 0, bytemuck::cast_slice(&[0f32, 20.]));
        bake.invalidate();
        let blocked = run(&mut bake, &lamp);
        eprintln!("unblocked={lit}, blocked={blocked}");
        assert!(lit > 0.0);
        assert!(blocked < lit * 0.01, "Disconnected blocker ignored");
        lamp.transform.position.z = 0.5;
        let before_blocker = run(&mut bake, &lamp);
        assert!(
            before_blocker > lit,
            "Geometry beyond the light must not shadow it"
        );
    }
}

#[test]
fn entry_face_texture_shades_subtriangle_albedo_and_fallback() {
    use glam::{Mat3, Vec3, Vec4};
    use rmesh_data::{FaceTextureData, PbrData, ShCoeffs};
    use rmesh_util::test_util::build_test_scene;
    use rmesh_viewer_core::light_bake::{default_light, LightBake};

    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 16,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .ok()
    })
    .expect("GPU required");
    // Tet 0: front face in XZ plane facing -Y (camera's Z-up convention), stored in permuted
    // local order [2, 0, 1, 3] to verify canonical ascending global-vertex-ID ordering.
    // Tet 1: untextured tet to the side verifying fallback albedo fast path.
    let verts = vec![
        -1.2, 0.0, -0.8, // v0 -> canonical 0 (RED)
         0.2, 0.0, -0.8, // v1 -> canonical 1 (GREEN)
        -0.5, 0.0,  0.9, // v2 -> canonical 2 (BLUE)
        -0.5, 1.5,  0.0, // v3 -> back apex (+Y, opposite = local slot 3)
         0.5, 0.0, -0.6, // v4 -> untextured tet
         1.5, 0.0, -0.6, // v5
         1.0, 0.0,  0.7, // v6
         1.0, 1.5,  0.0, // v7
    ];
    let scene = build_test_scene(
        verts,
        vec![2, 0, 1, 3, 4, 5, 6, 7],
        vec![20.0, 20.0],
        vec![0.0; 6],
    );
    let pbr = PbrData {
        roughness: vec![0.9, 0.9],
        albedo: vec![0.0, 0.0, 0.0, 0.9, 0.9, 0.0], // Tet 0 black fallback; Tet 1 yellow fallback
        energy_material: vec![
            0.9, 0.0, 0.0, 0.0, 0.0, // pure diffuse so RGB ratios match texture albedo
            0.9, 0.0, 0.0, 0.0, 0.0,
        ],
        energy_lut: energy::LUT
            .chunks_exact(4)
            .map(bytemuck::pod_read_unaligned)
            .collect(),
        geom_normals: vec![0.0, 1.0, 0.0].repeat(8), // inward density gradient -> outward normal -Y
        render_min_t: Some(0.0),
        empty_indices: vec![],
        face_textures: Some(FaceTextureData {
            face_ids: vec![-1, -1, -1, 0, -1, -1, -1, -1],
            charts: vec![0, 2], // res=2 -> 3 sites: v0=R, v1=G, v2=B
            albedo_rgb8: vec![0x0000ff, 0x00ff00, 0xff0000],
            material_f0_retro8: vec![],
            normal_dn8: vec![],
            retro_cubic: false,
        }),
        lod: None,
        env_feature: vec![],
        vertex_normals: vec![0.0, 1.0, 0.0].repeat(8),
        tone_curve: vec![],
        metallic: vec![],
        f0_dielectric: vec![],
    };

    let (w, h) = (128u32, 128u32);
    let eye = Vec3::new(0.0, -3.5, 0.0);
    let mut camera = rmesh_util::camera::Camera::new(eye);
    let view = camera.view_matrix();
    let vp = camera.projection_matrix(w as f32 / h as f32) * view;
    let inv = view.inverse();
    let c2w = Mat3::from_cols(
        inv.x_axis.truncate(),
        -inv.y_axis.truncate(),
        -inv.z_axis.truncate(),
    );
    let f = (h as f32 * 0.5) / (camera.fov_y * 0.5).tan();
    let intrinsics = [f, f, w as f32 * 0.5, h as f32 * 0.5];

    let formats = rmesh_render::GBufferFormats {
        color: wgpu::TextureFormat::Rgba16Float,
        ..Default::default()
    };
    let (buffers, material, pipelines, targets, compute_bg, _render_bg) =
        rmesh_render::setup_forward_with_formats(
            &device,
            &queue,
            &scene,
            &vec![0.0f32; 6],
            &scene.color_grads,
            w,
            h,
            formats,
        );
    rmesh_viewer_core::light_bake::upload_material(&device, &queue, &scene, Some(&pbr), &buffers);

    let mut ci_pipelines = rmesh_render::ComputeIntervalPipelines::new(&device, formats);
    let sh = ShCoeffs { degree: 0, coeffs: vec![0.0; 6] };
    let mut bake = LightBake::new(&device, &queue, &scene, &sh, Some(&pbr), &buffers);
    bake.configure_interval(&device, &mut ci_pipelines);

    let mut lamp = default_light(&scene);
    lamp.transform.position = Vec3::new(0.0, -2.5, 0.0);
    lamp.color = Some([1.0, 1.0, 1.0, 10.0]);
    loop {
        let mut enc = device.create_command_encoder(&Default::default());
        bake.record(&queue, &mut enc, &material, &[lamp.clone()], eye.to_array());
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if bake.ready() {
            break;
        }
    }

    let n_pow2 = scene.tet_count.next_power_of_two();
    let sort_pipelines =
        rmesh_sort::RadixSortPipelines::new(&device, 1, rmesh_sort::SortBackend::Basic);
    let sort_state =
        rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, rmesh_sort::SortBackend::Basic);
    sort_state.upload_configs(&queue);

    let gen_bg_a = rmesh_render::create_compute_interval_gen_bind_group(
        &device,
        &ci_pipelines,
        &buffers,
        &material,
    );
    let gen_bg_b = rmesh_render::create_compute_interval_gen_bind_group_with_sort_values(
        &device,
        &ci_pipelines,
        &buffers,
        &material,
        sort_state.values_b(),
    );
    let ci_render_bg =
        rmesh_render::create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
    let ci_convert_bg = rmesh_render::create_compute_interval_indirect_convert_bind_group(
        &device,
        &ci_pipelines,
        &buffers,
    );

    let uniforms = rmesh_render::make_uniforms(
        vp,
        c2w,
        intrinsics,
        eye,
        w as f32,
        h as f32,
        scene.tet_count,
        0,
        16,
        0.0,
        0,
        camera.near_z,
        camera.far_z,
    );
    queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ft_test_depth"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());

    let mut enc = device.create_command_encoder(&Default::default());
    {
        let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ft_test_clear"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &targets.color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    rmesh_render::record_sorted_compute_interval_forward_pass(
        &mut enc,
        &device,
        &pipelines,
        &ci_pipelines,
        &sort_pipelines,
        &sort_state,
        &buffers,
        &targets,
        &compute_bg,
        &gen_bg_a,
        &gen_bg_b,
        &ci_render_bg,
        &ci_convert_bg,
        scene.tet_count,
        &queue,
        &depth_view,
        None,
        None,
        false,
        false,
        None,
    );
    queue.submit([enc.finish()]);
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();

    // Readback Rgba16Float color target
    let bpp = 8u32;
    let padded = (w * bpp).div_ceil(256) * 256;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ft_test_rb"),
        size: padded as u64 * h as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        targets.color_texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        targets.color_texture.size(),
    );
    queue.submit([enc.finish()]);
    let (tx, rx) = std::sync::mpsc::channel();
    rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = rb.slice(..).get_mapped_range();
    let mut img = vec![[0f32; 4]; (w * h) as usize];
    for y in 0..h as usize {
        let row = &mapped[y * padded as usize..y * padded as usize + w as usize * 8];
        for (x, px) in row.chunks_exact(8).enumerate() {
            img[y * w as usize + x] = [
                half::f16::from_le_bytes([px[0], px[1]]).to_f32(),
                half::f16::from_le_bytes([px[2], px[3]]).to_f32(),
                half::f16::from_le_bytes([px[4], px[5]]).to_f32(),
                half::f16::from_le_bytes([px[6], px[7]]).to_f32(),
            ];
        }
    }
    drop(mapped);
    rb.unmap();
    assert!(img.iter().flatten().all(|v| v.is_finite()), "non-finite pixel");

    let sample_world = |p: Vec3| -> [f32; 4] {
        let clip = vp * Vec4::new(p.x, p.y, p.z, 1.0);
        let ndc = clip.truncate() / clip.w;
        let px = ((ndc.x * 0.5 + 0.5) * w as f32).clamp(0.0, (w - 1) as f32) as usize;
        let py = ((0.5 - ndc.y * 0.5) * h as f32).clamp(0.0, (h - 1) as f32) as usize;
        img[py * w as usize + px]
    };
    let v0 = Vec3::new(-1.2, 0.0, -0.8);
    let v1 = Vec3::new(0.2, 0.0, -0.8);
    let v2 = Vec3::new(-0.5, 0.0, 0.9);
    let p_r = sample_world(v0 * 0.8 + v1 * 0.1 + v2 * 0.1);
    let p_g = sample_world(v0 * 0.1 + v1 * 0.8 + v2 * 0.1);
    let p_b = sample_world(v0 * 0.1 + v1 * 0.1 + v2 * 0.8);
    let p_fallback = sample_world(Vec3::new(1.0, 0.0, -0.1));
    eprintln!("FT GPU test: near_v0={p_r:?} near_v1={p_g:?} near_v2={p_b:?} fallback={p_fallback:?}");
    assert!(p_r[0] > 0.01 && p_r[0] > 4.0 * p_r[1] && p_r[0] > 4.0 * p_r[2], "v0 corner not red: {p_r:?}");
    assert!(p_g[1] > 0.01 && p_g[1] > 4.0 * p_g[0] && p_g[1] > 4.0 * p_g[2], "v1 corner not green: {p_g:?}");
    assert!(p_b[2] > 0.01 && p_b[2] > 4.0 * p_b[0] && p_b[2] > 4.0 * p_b[1], "v2 corner not blue: {p_b:?}");
    assert!(
        p_fallback[0] > 0.01 && p_fallback[1] > 0.01 && p_fallback[2] < 0.1 * p_fallback[0],
        "untextured fallback tet not yellow: {p_fallback:?}"
    );
}

#[test]
fn energy_shell_diffuse_survives_backface_view_and_exact_depth_sort_blocks_dark_tet_pop() {
    use glam::{Mat3, Vec3};
    use rmesh_data::{PbrData, ShCoeffs};
    use rmesh_util::test_util::{build_test_scene, read_buffer};
    use rmesh_viewer_core::light_bake::{default_light, LightBake};

    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features()
                    & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::SUBGROUP),
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 16,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .ok()
    })
    .expect("GPU required");

    // Front lit tet (tet 0, normal -Y facing light & camera) directly in front of a
    // back-facing tet (tet 1, normal +Y facing light when lit from +Y, away from camera)
    // whose screen AABB center is shifted into a different 16x16 screen tile while
    // sharing nearly the same power distance. Exact 32-bit sort must never draw the
    // back-facing (black) tet in front of the lit tet, and the view-independent
    // shell color buffer must stay non-zero even when dot(n, v) <= 0.
    let verts = vec![
        // Tet 0 (front, lit, y in [0.0, 0.5], AABB slightly left)
        -0.8, 0.0, -0.7,
         0.6, 0.0, -0.7,
        -0.1, 0.0,  0.7,
        -0.1, 0.5,  0.0,
        // Tet 1 (behind tet 0, y in [0.6, 1.1], AABB shifted right into another tile)
        -0.6, 0.6, -0.7,
         0.8, 0.6, -0.7,
         0.1, 0.6,  0.7,
         0.1, 1.1,  0.0,
    ];
    let scene = build_test_scene(
        verts,
        vec![0, 1, 2, 3, 4, 5, 6, 7],
        vec![20.0, 20.0],
        vec![0.0; 6],
    );
    // Inward density gradients (negated in energy_vertex.wgsl):
    // Tet 0 outward normal = (0, -1, 0) (faces camera at y=-3 and light at y=-2).
    // Tet 1 outward normal = (0, +1, 0) (faces AWAY from camera, toward a +Y light).
    let mut geom_normals = vec![0.0, 1.0, 0.0].repeat(4);
    geom_normals.extend(vec![0.0, -1.0, 0.0].repeat(4));
    let pbr = PbrData {
        roughness: vec![0.6, 0.6],
        albedo: vec![0.8, 0.8, 0.8, 0.8, 0.8, 0.8],
        energy_material: vec![0.6, 0.04, 0.04, 0.04, 0.0, 0.6, 0.04, 0.04, 0.04, 0.0],
        energy_lut: energy::LUT
            .chunks_exact(4)
            .map(bytemuck::pod_read_unaligned)
            .collect(),
        geom_normals: geom_normals.clone(),
        render_min_t: Some(0.0),
        empty_indices: vec![],
        face_textures: None,
        lod: None,
        env_feature: vec![],
        vertex_normals: geom_normals,
        tone_curve: vec![],
        metallic: vec![],
        f0_dielectric: vec![],
    };

    let (w, h) = (64u32, 64u32);
    let formats = rmesh_render::GBufferFormats {
        color: wgpu::TextureFormat::Rgba16Float,
        ..Default::default()
    };
    let (buffers, material, pipelines, targets, compute_bg, _render_bg) =
        rmesh_render::setup_forward_with_formats(
            &device,
            &queue,
            &scene,
            &vec![0.0f32; 6],
            &scene.color_grads,
            w,
            h,
            formats,
        );
    rmesh_viewer_core::light_bake::upload_material(&device, &queue, &scene, Some(&pbr), &buffers);
    let mut ci_pipelines = rmesh_render::ComputeIntervalPipelines::new(&device, formats);
    let sh = ShCoeffs { degree: 0, coeffs: vec![0.0; 6] };
    let mut bake = LightBake::new(&device, &queue, &scene, &sh, Some(&pbr), &buffers);
    bake.configure_interval(&device, &mut ci_pipelines);

    // One light in front (-Y) illuminating tet 0, one behind (+Y) illuminating tet 1's back normal.
    let mut lamp_front = default_light(&scene);
    lamp_front.transform.position = Vec3::new(0.0, -2.5, 0.0);
    lamp_front.color = Some([1.0, 1.0, 1.0, 10.0]);
    let mut lamp_back = default_light(&scene);
    lamp_back.transform.position = Vec3::new(0.0, 2.5, 0.0);
    lamp_back.color = Some([1.0, 1.0, 1.0, 10.0]);
    let lights = [lamp_front, lamp_back];

    let eye0 = Vec3::new(0.0, -3.5, 0.0);
    loop {
        let mut enc = device.create_command_encoder(&Default::default());
        bake.record(&queue, &mut enc, &material, &lights, eye0.to_array());
        queue.submit([enc.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if bake.ready() {
            break;
        }
    }

    // 1. View-independent energy shell diffuse buffer must remain non-zero for tet 1
    //    even though tet 1 faces away from the camera (dot(n, v) <= 0).
    let shell_buf = bake.energy_shell_color_buffer().expect("energy shell buffer");
    let shell_words: Vec<[u16; 4]> = read_buffer(&device, &queue, shell_buf, 2);
    let tet1_shell_r = half::f16::from_bits(shell_words[1][0]).to_f32();
    assert!(
        tet1_shell_r > 0.01,
        "back-facing tet must retain view-independent diffuse in shell color buffer, got {tet1_shell_r}"
    );

    // 2. Render across consecutive moving camera positions using HW project + DRS sort
    //    and verify the overlap center stays lit (tet 1 never pops in front of tet 0).
    let sh_stub = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("sh_stub"),
        size: 4,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let (_hiz_tex, hiz_view) = rmesh_render::dummy_shell_hiz(&device, &queue);
    let hw_bg = rmesh_render::create_hw_compute_bind_group(
        &device,
        &pipelines,
        &buffers,
        &material,
        &sh_stub,
        &hiz_view,
    );
    let n_pow2 = scene.tet_count.next_power_of_two();
    let backend = if device.features().contains(wgpu::Features::SUBGROUP) {
        rmesh_sort::SortBackend::Drs
    } else {
        rmesh_sort::SortBackend::Basic
    };
    let sort_pipelines = rmesh_sort::RadixSortPipelines::new(&device, 1, backend);
    let sort_state = rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, backend);
    sort_state.upload_configs(&queue);
    let gen_bg_a = rmesh_render::create_compute_interval_gen_bind_group(
        &device,
        &ci_pipelines,
        &buffers,
        &material,
    );
    let gen_bg_b = rmesh_render::create_compute_interval_gen_bind_group_with_sort_values(
        &device,
        &ci_pipelines,
        &buffers,
        &material,
        sort_state.values_b(),
    );
    let ci_render_bg =
        rmesh_render::create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
    let ci_convert_bg = rmesh_render::create_compute_interval_indirect_convert_bind_group(
        &device,
        &ci_pipelines,
        &buffers,
    );
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("move_test_depth"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&Default::default());
    let padded = (w * 8).div_ceil(256) * 256;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("move_test_rb"),
        size: padded as u64 * h as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    for step in 0..6 {
        let eye = Vec3::new(-0.2 + step as f32 * 0.08, -3.5 + step as f32 * 0.05, 0.0);
        let mut cam = rmesh_util::camera::Camera::new(eye);
        let view = cam.view_matrix();
        let vp = cam.projection_matrix(w as f32 / h as f32) * view;
        let inv = view.inverse();
        let c2w = Mat3::from_cols(
            inv.x_axis.truncate(),
            -inv.y_axis.truncate(),
            -inv.z_axis.truncate(),
        );
        let f = (h as f32 * 0.5) / (cam.fov_y * 0.5).tan();
        let mut uniforms = rmesh_render::make_uniforms(
            vp,
            c2w,
            [f, f, w as f32 * 0.5, h as f32 * 0.5],
            eye,
            w as f32,
            h as f32,
            scene.tet_count,
            0,
            16,
            0.0,
            0,
            cam.near_z,
            cam.far_z,
        );
        uniforms.shell_cull_flags = 16; // energy mode
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let mut enc = device.create_command_encoder(&Default::default());
        bake.record(&queue, &mut enc, &material, &lights, eye.to_array());
        {
            let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("move_test_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        rmesh_render::record_sorted_compute_interval_forward_pass(
            &mut enc,
            &device,
            &pipelines,
            &ci_pipelines,
            &sort_pipelines,
            &sort_state,
            &buffers,
            &targets,
            &compute_bg,
            &gen_bg_a,
            &gen_bg_b,
            &ci_render_bg,
            &ci_convert_bg,
            scene.tet_count,
            &queue,
            &depth_view,
            Some(&hw_bg),
            None,
            false,
            false,
            None,
        );
        enc.copy_texture_to_buffer(
            targets.color_texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &rb,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded),
                    rows_per_image: Some(h),
                },
            },
            targets.color_texture.size(),
        );
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = rb.slice(..).get_mapped_range();
        let cy = (h / 2) as usize;
        let cx = (w / 2) as usize;
        let off = cy * padded as usize + cx * 8;
        let r = half::f16::from_le_bytes([mapped[off], mapped[off + 1]]).to_f32();
        let a = half::f16::from_le_bytes([mapped[off + 6], mapped[off + 7]]).to_f32();
        drop(mapped);
        rb.unmap();
        assert!(
            r > 0.05 && a > 0.9,
            "moving step {step}: back-facing black tet popped in front of lit tet (r={r}, a={a})"
        );
    }
}

#[test]
fn face_material_and_normal_textures_affect_gpu_specular() {
    use glam::{Mat3, Vec3};
    use rmesh_data::{FaceTextureData, PbrData, ShCoeffs};
    use rmesh_util::test_util::build_test_scene;
    use rmesh_viewer_core::light_bake::{default_light, LightBake};

    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.ok()?;
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features() & wgpu::Features::FLOAT32_FILTERABLE,
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 16,
                    ..Default::default()
                },
                ..Default::default()
            })
            .await
            .ok()
    })
    .expect("GPU required");

    let render_center = |ft_mat: Vec<u32>, ft_norm: Vec<u32>, rough_u8: u32| -> [f32; 3] {
        let verts = vec![
            -1.0, 0.0, -1.0,
             1.0, 0.0, -1.0,
             0.0, 0.0,  1.2,
             0.0, 1.0,  0.0,
        ];
        let scene = build_test_scene(verts, vec![0, 1, 2, 3], vec![40.0], vec![0.0; 3]);
        let alb_word = (25u32) | (25u32 << 8) | (25u32 << 16) | (rough_u8 << 24);
        let pbr = PbrData {
            roughness: vec![0.95],
            albedo: vec![0.1, 0.1, 0.1],
            energy_material: vec![0.95, 0.04, 0.04, 0.04, 0.0],
            energy_lut: energy::LUT
                .chunks_exact(4)
                .map(bytemuck::pod_read_unaligned)
                .collect(),
            geom_normals: vec![0.0, 1.0, 0.0].repeat(4), // inward +Y -> outward -Y facing camera
            render_min_t: Some(0.0),
            empty_indices: vec![],
            face_textures: Some(FaceTextureData {
                face_ids: vec![-1, -1, -1, 0],
                charts: vec![0, 2],
                albedo_rgb8: vec![alb_word; 3],
                material_f0_retro8: ft_mat,
                normal_dn8: ft_norm,
                retro_cubic: false,
            }),
            lod: None,
            env_feature: vec![],
            vertex_normals: vec![0.0, 1.0, 0.0].repeat(4),
            tone_curve: vec![],
            metallic: vec![],
            f0_dielectric: vec![],
        };
        let (w, h) = (64u32, 64u32);
        let eye = Vec3::new(0.0, -3.0, 0.0);
        let mut camera = rmesh_util::camera::Camera::new(eye);
        let view = camera.view_matrix();
        let vp = camera.projection_matrix(w as f32 / h as f32) * view;
        let inv = view.inverse();
        let c2w = Mat3::from_cols(inv.x_axis.truncate(), -inv.y_axis.truncate(), -inv.z_axis.truncate());
        let f = (h as f32 * 0.5) / (camera.fov_y * 0.5).tan();
        let intrinsics = [f, f, w as f32 * 0.5, h as f32 * 0.5];
        let formats = rmesh_render::GBufferFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            ..Default::default()
        };
        let (buffers, material, pipelines, targets, compute_bg, _render_bg) =
            rmesh_render::setup_forward_with_formats(
                &device, &queue, &scene, &vec![0.0f32; 3], &scene.color_grads, w, h, formats,
            );
        rmesh_viewer_core::light_bake::upload_material(&device, &queue, &scene, Some(&pbr), &buffers);
        let mut ci_pipelines = rmesh_render::ComputeIntervalPipelines::new(&device, formats);
        let sh = ShCoeffs { degree: 0, coeffs: vec![0.0; 3] };
        let mut bake = LightBake::new(&device, &queue, &scene, &sh, Some(&pbr), &buffers);
        bake.configure_interval(&device, &mut ci_pipelines);
        let mut lamp = default_light(&scene);
        lamp.transform.position = Vec3::new(0.0, -3.0, 0.0);
        lamp.color = Some([1.0, 1.0, 1.0, 15.0]);
        loop {
            let mut enc = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut enc, &material, &[lamp.clone()], eye.to_array());
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if bake.ready() { break; }
        }
        let n_pow2 = scene.tet_count.next_power_of_two();
        let sort_pipelines = rmesh_sort::RadixSortPipelines::new(&device, 1, rmesh_sort::SortBackend::Basic);
        let sort_state = rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, rmesh_sort::SortBackend::Basic);
        sort_state.upload_configs(&queue);
        let gen_bg_a = rmesh_render::create_compute_interval_gen_bind_group(&device, &ci_pipelines, &buffers, &material);
        let gen_bg_b = rmesh_render::create_compute_interval_gen_bind_group_with_sort_values(&device, &ci_pipelines, &buffers, &material, sort_state.values_b());
        let ci_render_bg = rmesh_render::create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
        let ci_convert_bg = rmesh_render::create_compute_interval_indirect_convert_bind_group(&device, &ci_pipelines, &buffers);
        let uniforms = rmesh_render::make_uniforms(vp, c2w, intrinsics, eye, w as f32, h as f32, scene.tet_count, 0, 16, 0.0, 0, camera.near_z, camera.far_z);
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ft_ext_depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());
        let padded = (w * 8 + 255) & !255;
        let rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ft_ext_rb"),
            size: (padded * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = device.create_command_encoder(&Default::default());
        {
            let _clear = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("ft_ext_clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &targets.color_view,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &depth_view,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        rmesh_render::record_sorted_compute_interval_forward_pass(
            &mut enc, &device, &pipelines, &ci_pipelines, &sort_pipelines, &sort_state,
            &buffers, &targets, &compute_bg, &gen_bg_a, &gen_bg_b, &ci_render_bg, &ci_convert_bg,
            scene.tet_count, &queue, &depth_view, None, None, false, false, None,
        );
        enc.copy_texture_to_buffer(
            targets.color_texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &rb,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
            },
            targets.color_texture.size(),
        );
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        rb.slice(..).map_async(wgpu::MapMode::Read, move |r| { let _ = tx.send(r); });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let mapped = rb.slice(..).get_mapped_range();
        let off = (h / 2) as usize * padded as usize + (w / 2) as usize * 8;
        let px = [
            half::f16::from_le_bytes([mapped[off], mapped[off + 1]]).to_f32(),
            half::f16::from_le_bytes([mapped[off + 2], mapped[off + 3]]).to_f32(),
            half::f16::from_le_bytes([mapped[off + 4], mapped[off + 5]]).to_f32(),
        ];
        drop(mapped);
        rb.unmap();
        px
    };

    // 1. Matte per-tet fallback (rough=0.95, F0=0.04)
    let px_base = render_center(vec![], vec![], 0);
    // 2. Smooth gold mirror via ft_material (rough_u8=8 -> r~0.07, F0=(1.0, 0.78, 0.25), retro=0)
    let gold_f0 = 255u32 | (200u32 << 8) | (64u32 << 16);
    let px_gold = render_center(vec![gold_f0; 3], vec![], 8);
    // 3. Same gold mirror with tilted outward normal residual dn=(+0.45, 0, 0) -> moves highlight off-axis
    let tilted_dn = (185u32) | (128u32 << 8) | (128u32 << 16);
    let px_tilted = render_center(vec![gold_f0; 3], vec![tilted_dn; 3], 8);

    // Smooth gold mirror should have a much brighter, warm-tinted colocated GGX specular peak than matte fallback.
    assert!(
        px_gold[0] > px_base[0] * 3.0 && px_gold[0] > px_gold[2] * 2.0,
        "ft_material did not produce warm mirror specular: base={px_base:?}, gold={px_gold:?}"
    );
    // Tilting the normal away from camera-light axis should strongly attenuate the sharp GGX specular peak.
    assert!(
        px_tilted[0] < px_gold[0] * 0.4,
        "ft_normal tilt did not shift/attenuate sharp specular: gold={px_gold:?}, tilted={px_tilted:?}"
    );
}

#[test]
fn lod_cut_gpu_matches_cpu_bit_for_bit() {
    let Some((device, queue)) = eight_buffer_device() else {
        return;
    };
    use rmesh_data::LodData;
    use rmesh_viewer_core::lod::{eval_lod_cut_cpu, LodCut};
    use rmesh_viewer_core::quality::lod_tau_for_quality;

    // 70 collapse nodes (spanning >2 32-bit words) and 150 pool tets (spanning >4 32-bit words)
    let num_nodes = 70u32;
    let pool_tets = 150u32;
    let base_tets = 96u32;
    let nodes: Vec<[f32; 5]> = (0..num_nodes)
        .map(|k| {
            let x = (k as f32 - 35.0) * 0.2;
            let y = ((k * 7) % 13) as f32 * 0.1 - 0.6;
            let z = ((k * 11) % 17) as f32 * 0.1 - 0.8;
            let rad = 0.05 + (k % 5) as f32 * 0.02;
            let err = 0.002 + (k as f32) * 0.003;
            [x, y, z, rad, err]
        })
        .collect();
    let tet_bd: Vec<[i32; 2]> = (0..pool_tets)
        .map(|t| {
            if t < base_tets {
                let d = if t < num_nodes { t as i32 } else { -1 };
                [-1, d]
            } else {
                let b = ((t - base_tets) % num_nodes) as i32;
                let d = if b + 10 < num_nodes as i32 { b + 10 } else { -1 };
                [b, d]
            }
        })
        .collect();
    let lod = LodData {
        base_tet_count: base_tets,
        max_active_tets: base_tets,
        num_nodes,
        num_levels: 3,
        nodes,
        tet_bd,
    };
    let tet_words = pool_tets.div_ceil(32) as usize;
    let vis_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("test_tet_vis"),
        size: (tet_words * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_vis = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rb_vis"),
        size: (tet_words * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let rb_stats = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("rb_stats"),
        size: 16,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let mut lod_cut = LodCut::new(&device, &lod, &vis_buf, pool_tets);
    // Test with a non-trivial base mask too (every 7th tet pre-culled)
    let mut base_mask = vec![0u32; tet_words];
    for t in 0..pool_tets as usize {
        if t % 7 != 0 {
            base_mask[t >> 5] |= 1u32 << (t & 31);
        }
    }
    lod_cut.update_base_mask(&queue, &base_mask);

    for (eye, q) in [
        ([0.0f32, 0.0, 4.0], 1.0f32),
        ([0.0f32, 0.0, 4.0], 0.65f32),
        ([3.0f32, -2.0, 1.5], 0.35f32),
        ([-4.0f32, 1.0, -2.0], 0.0f32),
    ] {
        let tau = lod_tau_for_quality(q);
        let mut cpu_mask = vec![0u32; tet_words];
        let (cpu_act, cpu_col) = eval_lod_cut_cpu(&lod, eye, tau, Some(&base_mask), &mut cpu_mask);

        let mut enc = device.create_command_encoder(&Default::default());
        assert!(lod_cut.record(&queue, &mut enc, eye, tau));
        enc.copy_buffer_to_buffer(&vis_buf, 0, &rb_vis, 0, (tet_words * 4) as u64);
        enc.copy_buffer_to_buffer(&lod_cut.stats_buf, 0, &rb_stats, 0, 16);
        queue.submit(Some(enc.finish()));

        let s1 = rb_vis.slice(..);
        let s2 = rb_stats.slice(..);
        s1.map_async(wgpu::MapMode::Read, |_| {});
        s2.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let gpu_mask: Vec<u32> = bytemuck::cast_slice(&s1.get_mapped_range()).to_vec();
        let gpu_stats: Vec<u32> = bytemuck::cast_slice(&s2.get_mapped_range()).to_vec();
        rb_vis.unmap();
        rb_stats.unmap();

        assert_eq!(gpu_mask, cpu_mask, "GPU vs CPU tet_visibility mismatch at q={q}");
        assert_eq!(gpu_stats[0], cpu_act, "GPU vs CPU active tet count mismatch at q={q}");
        assert_eq!(gpu_stats[1], cpu_col, "GPU vs CPU collapsed node count mismatch at q={q}");
    }
}
