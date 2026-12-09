//! Opt-in matched full-frame diagnostic, not a manuscript accuracy experiment.
use glam::{Mat3, Mat4, Vec3};
use rmesh_data::SceneData;
#[test]
#[ignore = "requires RMESH_TEST_ASSET, RMESH_TEST_OUTPUT, GPU and several GB of memory"]
fn render_probe_asset() {
    let path = std::env::var("RMESH_TEST_ASSET").unwrap();
    let prefix = std::env::var("RMESH_TEST_OUTPUT").unwrap();
    let bytes = std::fs::read(path).unwrap();
    let (scene, sh, pbr) = rmesh_data::load_rmesh(&bytes).unwrap();
    drop(bytes);
    let pbr = pbr.expect("energy asset");
    assert!(!pbr.energy_material.is_empty());
    let eye = if let Ok(v) = std::env::var("RMESH_TEST_CAMERA") {
        let c: Vec<f32> = v.split(',').map(|x| x.trim().parse().expect("cam coord")).collect();
        assert_eq!(c.len(), 3, "RMESH_TEST_CAMERA expects x,y,z");
        Vec3::from_slice(&c)
    } else {
        Vec3::from_slice(&scene.start_pose[..3])
    };
    let (w, h) = if let Ok(v) = std::env::var("RMESH_TEST_SIZE") {
        let p: Vec<u32> = v.split('x').map(|x| x.trim().parse().expect("size")).collect();
        assert_eq!(p.len(), 2, "RMESH_TEST_SIZE expects WxH");
        (p[0], p[1])
    } else {
        (512u32, 320u32)
    };
    let mut camera = rmesh_util::camera::Camera::new(eye);
    camera.near_z = test_near();
    let view = camera.view_matrix();
    let vp = camera.projection_matrix(w as f32 / h as f32) * view;
    let inv = view.inverse();
    let c2w = Mat3::from_cols(
        inv.x_axis.truncate(),
        -inv.y_axis.truncate(),
        -inv.z_axis.truncate(),
    );
    let f = (h as f32 * 0.5) / (camera.fov_y / 2.).tan();
    if std::env::var_os("RMESH_TEST_MATERIALS").is_some() {
        inspect_materials(&scene, &pbr, eye, c2w, f);
        return;
    }
    let image = pollster::block_on(gpu_compute_interval_render_scene_async(
        &scene,
        &sh,
        &pbr,
        &prefix,
        eye,
        vp,
        c2w,
        [f, f, w as f32 * 0.5, h as f32 * 0.5],
        w,
        h,
        true,
    ))
    .expect("GPU render");
    assert!(image.iter().flatten().all(|x| x.is_finite()));
    assert!(image.iter().any(|p| p[0] > 0.001), "black frame");
    std::fs::write(format!("{prefix}.rgba"), bytemuck::cast_slice(&image)).unwrap();
}
async fn gpu_compute_interval_render_scene_async(
    scene: &SceneData,
    sh: &rmesh_data::ShCoeffs,
    pbr: &rmesh_data::PbrData,
    prefix: &str,
    cam_pos: Vec3,
    vp: Mat4,
    c2w: Mat3,
    intrinsics: [f32; 4],
    w: u32,
    h: u32,
    use_hw_compute: bool,
) -> Option<Vec<[f32; 4]>> {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
        ..Default::default()
    });
    let adapter = if let Ok(index) = std::env::var("RMESH_TEST_GPU") {
        instance
            .enumerate_adapters(wgpu::Backends::VULKAN)
            .await
            .into_iter()
            .nth(index.parse().expect("GPU index"))
            .expect("requested GPU")
    } else {
        instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .expect("GPU adapter/device creation")
    };
    eprintln!("Adapter: {:?}", adapter.get_info());

    let (device, queue) = adapter
        .request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::SUBGROUP | wgpu::Features::SHADER_FLOAT32_ATOMIC,
            required_limits: wgpu::Limits {
                max_storage_buffers_per_shader_stage: 20,
                max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                max_buffer_size: adapter.limits().max_buffer_size,
                ..wgpu::Limits::default()
            },
            ..Default::default()
        })
        .await
        .expect("GPU adapter/device creation");

    let zero_base_colors = vec![0.5f32; scene.tet_count as usize * 3];
    let (buffers, material, pipelines, targets, compute_bg, _render_bg) =
        rmesh_render::setup_forward_with_formats(
            &device,
            &queue,
            scene,
            &zero_base_colors,
            &scene.color_grads,
            w,
            h,
            rmesh_render::GBufferFormats {
                color: wgpu::TextureFormat::Rgba16Float,
                ..Default::default()
            },
        );

    // Compute-interval pipelines (no mesh shader needed)
    let mut ci_pipelines = rmesh_render::ComputeIntervalPipelines::new(
        &device,
        rmesh_render::GBufferFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            ..Default::default()
        },
    );

    rmesh_viewer_core::light_bake::upload_material(&device, &queue, scene, Some(pbr), &buffers);
    let mut bake = rmesh_viewer_core::light_bake::LightBake::new(
        &device,
        &queue,
        scene,
        sh,
        Some(pbr),
        &buffers,
    );
    bake.configure_interval(&device, &mut ci_pipelines);
    let mut light = rmesh_viewer_core::light_bake::default_light(scene);
    if std::env::var_os("RMESH_TEST_FLASH").is_some() {
        light.transform.position = cam_pos;
    }
    let bake_start = std::time::Instant::now();
    loop {
        let mut encoder = device.create_command_encoder(&Default::default());
        bake.record(
            &queue,
            &mut encoder,
            &material,
            &[light.clone()],
            cam_pos.to_array(),
        );
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        if bake.ready() {
            break;
        }
    }
    eprintln!("Initial bake: {:.3}s", bake_start.elapsed().as_secs_f64());
    // Sort infrastructure
    let n_pow2 = scene.tet_count.next_power_of_two();
    let sort_pipelines =
        rmesh_sort::RadixSortPipelines::new(&device, 1, rmesh_sort::SortBackend::Basic);
    let sort_state =
        rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, rmesh_sort::SortBackend::Basic);
    sort_state.upload_configs(&queue);

    // Bind groups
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

    // For the HW-compute path the project pass uses uniform-buffer uniforms
    // and a different bind group layout (project_compute_hw.wgsl). Built only
    // when needed so we keep the legacy path's setup unchanged.
    let hw_compute_bg = if use_hw_compute {
        let dummy_sh = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hw_dummy_sh_coeffs"),
            size: 4, // arrayLength==1 → shader takes the base_colors branch
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (_shell_hiz_stub, shell_hiz_stub_view) = rmesh_render::dummy_shell_hiz(&device, &queue);
        Some(rmesh_render::create_hw_compute_bind_group(
            &device,
            &pipelines,
            &buffers,
            &material,
            &dummy_sh,
            &shell_hiz_stub_view,
        ))
    } else {
        None
    };

    // Write uniforms
    let mut uniforms = rmesh_render::make_uniforms(
        vp,
        c2w,
        intrinsics,
        cam_pos,
        w as f32,
        h as f32,
        scene.tet_count,
        0,
        16,
        0.0,
        0,
        test_near(),
        1000.0,
    );
    uniforms.min_t = pbr.render_min_t.unwrap_or(0.0);
    queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

    // Depth texture
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("test_ci_depth"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut timings = String::from("frame,camera_update,ms\n");
    for frame in 0..std::env::var("RMESH_TEST_FRAMES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(24)
    {
        let start = std::time::Instant::now();
        // Alternate a tiny camera displacement to include the per-view shade pass.
        let moving = frame >= 12;
        let eye = cam_pos + Vec3::new(if moving && frame % 2 == 0 { 0.001 } else { 0.0 }, 0., 0.);
        // Record and submit
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("test_ci"),
        });

        bake.record(
            &queue,
            &mut encoder,
            &material,
            &[light.clone()],
            eye.to_array(),
        );
        // Clear color and depth
        {
            let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("test_ci_clear"),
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
            &mut encoder,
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
            hw_compute_bg.as_ref(),
            None,
            false,
            false,
            None,
        );

        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        timings.push_str(&format!(
            "{frame},{moving},{}\n",
            start.elapsed().as_secs_f64() * 1000.
        ));
    }
    std::fs::write(format!("{prefix}.csv"), timings).unwrap();
    if let Some(positions) = bake.reflection_probe_positions() {
        std::fs::write(format!("{prefix}.probes.txt"), format!("{positions:?}\n")).unwrap();
    }
    if let Some(probe) = bake.reflection_probe() {
        let size = probe.size();
        let row = (size.width * 8 + 255) & !255;
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("probe readback"),
            size: (row * size.height * size.depth_or_array_layers) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: probe,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(size.height),
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let slice = buffer.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            tx.send(r).unwrap();
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        std::fs::write(format!("{prefix}.probe.rgba16"), &*slice.get_mapped_range()).unwrap();
        buffer.unmap();
    }

    let mut encoder = device.create_command_encoder(&Default::default());
    // Copy color texture to readback buffer
    let color_format = targets.formats.color;
    let bytes_per_pixel = rmesh_util::shared::bytes_per_texel(color_format);
    let bytes_per_row = w * bytes_per_pixel;
    let aligned_bytes_per_row = (bytes_per_row + 255) & !255;

    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (aligned_bytes_per_row * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &targets.color_texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(aligned_bytes_per_row),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );

    queue.submit(std::iter::once(encoder.finish()));

    // Map and read back
    let slice = readback.slice(..);
    let (sender, receiver) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        sender.send(result).unwrap();
    });
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    receiver.recv().unwrap().ok()?;

    let data = slice.get_mapped_range();
    let mut image = vec![[0.0f32; 4]; (w * h) as usize];

    for row in 0..h {
        let row_start = (row * aligned_bytes_per_row) as usize;
        for col in 0..w {
            let pixel_start = row_start + (col * bytes_per_pixel) as usize;
            image[(row * w + col) as usize] =
                rmesh_util::shared::decode_texel(color_format, &data[pixel_start..]);
        }
    }

    drop(data);
    readback.unmap();

    Some(image)
}

fn test_near() -> f32 {
    std::env::var("RMESH_TEST_NEAR")
        .ok()
        .map(|v| v.parse().expect("near plane"))
        .unwrap_or(1.6)
}

// CPU-only diagnostic: identify opacity-dominant cells along selected image rays.
fn inspect_materials(scene: &SceneData, pbr: &rmesh_data::PbrData, eye: Vec3, c2w: Mat3, f: f32) {
    let vertex = |i: u32| Vec3::from_slice(&scene.vertices[3 * i as usize..3 * i as usize + 3]);
    for (px, py) in [
        (100., 40.),
        (256., 30.),
        (440., 40.),
        (320., 100.),
        (256., 200.),
    ] {
        let d = (c2w * Vec3::new((px - 256.) / f, (py - 160.) / f, 1.)).normalize();
        let mut hits = Vec::new();
        for (t, ids) in scene.indices.chunks_exact(4).enumerate() {
            let vs = [
                vertex(ids[0]),
                vertex(ids[1]),
                vertex(ids[2]),
                vertex(ids[3]),
            ];
            let mut near = pbr.render_min_t.unwrap_or(0.);
            let mut far = f32::INFINITY;
            for face in [[0, 2, 1, 3], [1, 2, 3, 0], [0, 3, 2, 1], [3, 0, 1, 2]] {
                let a = vs[face[0]];
                let mut n = (vs[face[1]] - a).cross(vs[face[2]] - a);
                if n.dot(vs[face[3]] - a) > 0. {
                    n = -n;
                }
                let den = n.dot(d);
                let offset = n.dot(a - eye);
                if den.abs() < 1e-20 {
                    if offset < 0. {
                        far = -1.;
                        break;
                    }
                } else if den > 0. {
                    far = far.min(offset / den);
                } else {
                    near = near.max(offset / den);
                }
            }
            if far > near && far.is_finite() {
                hits.push((near, far, t));
            }
        }
        hits.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut trans = 1.;
        let mut contributions = Vec::new();
        for (near, far, t) in hits {
            let alpha = 1. - (-scene.densities[t] * (far - near)).exp();
            contributions.push((trans * alpha, t, near, far));
            trans *= 1. - alpha;
        }
        contributions.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("PIXEL {px},{py} residual_trans={trans}");
        for (weight, t, near, far) in contributions.into_iter().take(3) {
            println!("  cell={t} opacity_weight={weight:.5} range={near:.3}..{far:.3} density={} material[roughness,F0rgb,retro]={:?}",scene.densities[t],&pbr.energy_material[5*t..5*t+5]);
            for &i in &scene.indices[t * 4..t * 4 + 4] {
                let owner = t;
                let n = -Vec3::from_slice(&pbr.geom_normals[3 * i as usize..3 * i as usize + 3])
                    .normalize_or_zero();
                println!(
                    "    vertex={i} cell_material={owner} normal_dot_view={:.3} material={:?}",
                    n.dot(-d),
                    &pbr.energy_material[5 * owner..5 * owner + 5]
                );
            }
        }
    }
}

/// Opt-in matched-camera HDRI / flash batch renderer for comparing `rmesh_rs` directly
/// against `sdir` on exact COLMAP cameras (reads `RMESH_TEST_ASSET`, `RMESH_TEST_CAMS`,
/// `RMESH_TEST_OUTDIR`, plus `RMESH_HDRI*` and optional `RMESH_TEST_FLASH=1`).
#[test]
#[ignore = "requires RMESH_TEST_ASSET, RMESH_TEST_CAMS, RMESH_TEST_OUTDIR and GPU"]
fn render_hdri_matched_views() {
    use glam::Vec4;
    let asset = std::env::var("RMESH_TEST_ASSET").expect("RMESH_TEST_ASSET");
    let cams_file = std::env::var("RMESH_TEST_CAMS").expect("RMESH_TEST_CAMS");
    let out_dir = std::path::PathBuf::from(std::env::var("RMESH_TEST_OUTDIR").expect("RMESH_TEST_OUTDIR"));
    std::fs::create_dir_all(&out_dir).unwrap();

    struct CamSpec {
        name: String,
        w: u32,
        h: u32,
        pos: Vec3,
        c2w: Mat3,
        intrinsics: [f32; 4],
        near: f32,
        far: f32,
    }
    let mut cams = Vec::new();
    for line in std::fs::read_to_string(&cams_file).unwrap().lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(t.len(), 21, "expected 21 fields per camera line, got {}", t.len());
        let f = |i: usize| -> f32 { t[i].parse().expect("float") };
        let c2w = Mat3::from_cols(
            Vec3::new(f(6), f(7), f(8)),
            Vec3::new(f(9), f(10), f(11)),
            Vec3::new(f(12), f(13), f(14)),
        );
        cams.push(CamSpec {
            name: t[0].to_string(),
            w: t[1].parse().unwrap(),
            h: t[2].parse().unwrap(),
            pos: Vec3::new(f(3), f(4), f(5)),
            c2w,
            intrinsics: [f(15), f(16), f(17), f(18)],
            near: f(19),
            far: f(20),
        });
    }
    assert!(!cams.is_empty(), "empty camera manifest");
    let w = cams[0].w;
    let h = cams[0].h;
    assert!(cams.iter().all(|c| c.w == w && c.h == h), "all cameras must share WxH");

    let bytes = std::fs::read(&asset).unwrap();
    let (scene, sh, pbr) = rmesh_data::load_rmesh(&bytes).unwrap();
    drop(bytes);
    let pbr = pbr.expect("energy asset required");
    assert!(!pbr.energy_material.is_empty());

    let use_flash = std::env::var("RMESH_TEST_FLASH").ok().as_deref() == Some("1");
    let flash_power: f32 = std::env::var("RMESH_TEST_FLASH_POWER")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10.0);

    pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL,
            ..Default::default()
        });
        let adapter = if let Ok(index) = std::env::var("RMESH_TEST_GPU") {
            instance
                .enumerate_adapters(wgpu::Backends::VULKAN)
                .await
                .into_iter()
                .nth(index.parse().expect("GPU index"))
                .expect("requested GPU")
        } else {
            instance
                .request_adapter(&wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                })
                .await
                .expect("GPU adapter")
        };
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: wgpu::Features::SUBGROUP | wgpu::Features::SHADER_FLOAT32_ATOMIC,
                required_limits: wgpu::Limits {
                    max_storage_buffers_per_shader_stage: 20,
                    max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
                    max_buffer_size: adapter.limits().max_buffer_size,
                    ..wgpu::Limits::default()
                },
                ..Default::default()
            })
            .await
            .expect("GPU device");

        let max_active = pbr
            .lod
            .as_ref()
            .map_or(scene.tet_count, |l| l.max_active_tets);
        let gbuf_fmt = rmesh_render::GBufferFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            ..Default::default()
        };
        let buffers = rmesh_data::SceneBuffers::upload_with_active_cap(
            &device,
            &queue,
            &scene,
            max_active,
        );
        let pipelines = rmesh_render::ForwardPipelines::new(&device, gbuf_fmt);
        let targets = rmesh_render::RenderTargets::new_color_only(&device, w, h, gbuf_fmt);
        let (_dummy_hiz_tex_for_cbg, dummy_hiz_view_for_cbg) =
            rmesh_render::dummy_shell_hiz(&device, &queue);
        let (material, sh_buf_for_cbg) = rmesh_viewer_core::light_bake::upload_material(
            &device,
            &queue,
            &scene,
            Some(&pbr),
            &buffers,
        );
        let compute_bg = rmesh_render::create_compute_bind_group(
            &device,
            &pipelines,
            &buffers,
            &material,
            &sh_buf_for_cbg,
            &dummy_hiz_view_for_cbg,
        );
        let mut lod_cut = pbr.lod.as_ref().map(|l| {
            rmesh_viewer_core::lod::LodCut::new(&device, l, &buffers.tet_visibility, scene.tet_count)
        });
        let lod_stats_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("test_lod_stats_rb"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut ci_pipelines =
            rmesh_render::ComputeIntervalPipelines::new(&device, gbuf_fmt);
        let mut bake = rmesh_viewer_core::light_bake::LightBake::new(
            &device,
            &queue,
            &scene,
            &sh,
            Some(&pbr),
            &buffers,
        );
        bake.configure_interval(&device, &mut ci_pipelines);

        let n_pow2 = max_active.next_power_of_two();
        let sort_pipelines =
            rmesh_sort::RadixSortPipelines::new(&device, 1, rmesh_sort::SortBackend::Drs);
        let sort_state =
            rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, rmesh_sort::SortBackend::Drs);
        sort_state.upload_configs(&queue);
        let sort_state_16 =
            rmesh_sort::RadixSortState::new(&device, n_pow2, 16, 1, rmesh_sort::SortBackend::Drs);
        sort_state_16.upload_configs(&queue);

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
        let gen_bg_a_16 = rmesh_render::create_compute_interval_gen_bind_group(
            &device,
            &ci_pipelines,
            &buffers,
            &material,
        );
        let gen_bg_b_16 = rmesh_render::create_compute_interval_gen_bind_group_with_sort_values(
            &device,
            &ci_pipelines,
            &buffers,
            &material,
            sort_state_16.values_b(),
        );
        let ci_render_bg =
            rmesh_render::create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
        let ci_convert_bg = rmesh_render::create_compute_interval_indirect_convert_bind_group(
            &device,
            &ci_pipelines,
            &buffers,
        );
        let dummy_sh = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("hw_dummy_sh"),
            size: 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let (_hiz_tex, hiz_view) = rmesh_render::dummy_shell_hiz(&device, &queue);
        let hw_compute_bg = rmesh_render::create_hw_compute_bind_group(
            &device,
            &pipelines,
            &buffers,
            &material,
            &dummy_sh,
            &hiz_view,
        );
        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("matched_depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let t_init = std::time::Instant::now();
        if !use_flash {
            for _ in 0..512 {
                let mut enc = device.create_command_encoder(&Default::default());
                bake.record(&queue, &mut enc, &material, &[], cams[0].pos.to_array());
                queue.submit([enc.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                if bake.ready() {
                    break;
                }
            }
            eprintln!("HDRI+SkyAO init bake: {:.3}s", t_init.elapsed().as_secs_f64());
        }

        let quality_levels: Vec<f32> = if let Ok(s) = std::env::var("RMESH_QUALITY_SWEEP") {
            s.split(',')
                .filter_map(|x| x.trim().parse::<f32>().ok())
                .map(|q| q.clamp(0.0, 1.0))
                .collect()
        } else {
            vec![rmesh_viewer_core::quality::quality_knob_from_env().unwrap_or(1.0)]
        };
        let multi_q = quality_levels.len() > 1;
        let bench_iters: usize = std::env::var("RMESH_BENCH_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3)
            .max(1);

        let mut csv = String::from("name,quality,tau,active_tets,ms\n");
        for &q_val in &quality_levels {
            let tau = rmesh_viewer_core::quality::lod_tau_for_quality(q_val);
            let use_16bit = false;
            let q_subdir = if multi_q {
                let d = out_dir.join(format!("q_{:03}", (q_val * 100.0).round() as u32));
                std::fs::create_dir_all(&d).unwrap();
                d
            } else {
                out_dir.clone()
            };
            for cam in &cams {
                // Exact COLMAP pinhole projection matching rmesh_render's clip convention:
                //   ndc_x = (2*fx/W)*(x/z) + (2*cx/W - 1)
                //   ndc_y = -(2*fy/H)*(y/z) + (1 - 2*cy/H)
                //   ndc_z = far/(far-near) * (z - near) / z,  clip_w = z
                let r_w2c = cam.c2w.transpose();
                let t_w2c = -(r_w2c * cam.pos);
                let w2c = Mat4::from_cols(
                    Vec4::new(r_w2c.col(0).x, r_w2c.col(0).y, r_w2c.col(0).z, 0.0),
                    Vec4::new(r_w2c.col(1).x, r_w2c.col(1).y, r_w2c.col(1).z, 0.0),
                    Vec4::new(r_w2c.col(2).x, r_w2c.col(2).y, r_w2c.col(2).z, 0.0),
                    Vec4::new(t_w2c.x, t_w2c.y, t_w2c.z, 1.0),
                );
                let [fx, fy, cx, cy] = cam.intrinsics;
                let wf = w as f32;
                let hf = h as f32;
                let near = cam.near;
                let far = cam.far;
                let a = far / (far - near);
                let b = -far * near / (far - near);
                let proj = Mat4::from_cols(
                    Vec4::new(2.0 * fx / wf, 0.0, 0.0, 0.0),
                    Vec4::new(0.0, -2.0 * fy / hf, 0.0, 0.0),
                    Vec4::new(2.0 * cx / wf - 1.0, 1.0 - 2.0 * cy / hf, a, 1.0),
                    Vec4::new(0.0, 0.0, b, 0.0),
                );
                let vp = proj * w2c;

                let mut uniforms = rmesh_render::make_uniforms(
                    vp,
                    cam.c2w,
                    cam.intrinsics,
                    cam.pos,
                    wf,
                    hf,
                    scene.tet_count,
                    0,
                    16,
                    0.0,
                    0,
                    near,
                    far,
                );
                uniforms.min_t = pbr.render_min_t.unwrap_or(0.0);
                queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

                let prims: Vec<rmesh_interact::Primitive> = if use_flash {
                    let mut l = rmesh_viewer_core::light_bake::default_light(&scene);
                    l.transform.position = cam.pos;
                    l.color = Some([1.0, 1.0, 1.0, flash_power]);
                    vec![l]
                } else {
                    Vec::new()
                };
                if use_flash {
                    for _ in 0..512 {
                        let mut enc = device.create_command_encoder(&Default::default());
                        bake.record(&queue, &mut enc, &material, &prims, cam.pos.to_array());
                        queue.submit([enc.finish()]);
                        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                        if bake.ready() {
                            break;
                        }
                    }
                }

                // Warm up camera shading + LOD cut once, then measure steady-state frame time
                let mut active_tets = pbr.lod.as_ref().map_or(scene.tet_count, |l| l.base_tet_count);
                {
                    let mut enc = device.create_command_encoder(&Default::default());
                    bake.record(&queue, &mut enc, &material, &prims, cam.pos.to_array());
                    if let Some(ref mut lc) = lod_cut {
                        lc.mark_dirty();
                        lc.record(&queue, &mut enc, cam.pos.to_array(), tau);
                        enc.copy_buffer_to_buffer(&lc.stats_buf, 0, &lod_stats_rb, 0, 16);
                    }
                    queue.submit([enc.finish()]);
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    if lod_cut.is_some() {
                        let s = lod_stats_rb.slice(..);
                        let (tx, rx) = std::sync::mpsc::channel();
                        s.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).unwrap(); });
                        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                        rx.recv().unwrap().unwrap();
                        let view = s.get_mapped_range();
                        let words: &[u32] = bytemuck::cast_slice(&view);
                        active_tets = words[0];
                        drop(view);
                        lod_stats_rb.unmap();
                    }
                }

                let (cur_sort, cur_ga, cur_gb) = if use_16bit {
                    (&sort_state_16, &gen_bg_a_16, &gen_bg_b_16)
                } else {
                    (&sort_state, &gen_bg_a, &gen_bg_b)
                };

                let mut best_ms = f64::INFINITY;
                for _ in 0..bench_iters {
                    let t0 = std::time::Instant::now();
                    let mut encoder = device.create_command_encoder(&Default::default());
                    {
                        let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                            label: Some("matched_clear"),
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
                        &mut encoder,
                        &device,
                        &pipelines,
                        &ci_pipelines,
                        &sort_pipelines,
                        cur_sort,
                        &buffers,
                        &targets,
                        &compute_bg,
                        cur_ga,
                        cur_gb,
                        &ci_render_bg,
                        &ci_convert_bg,
                        scene.tet_count,
                        &queue,
                        &depth_view,
                        Some(&hw_compute_bg),
                        None,
                        use_16bit,
                        false,
                        None,
                    );
                    queue.submit([encoder.finish()]);
                    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                    best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
                }
                let ms = best_ms;
                csv.push_str(&format!("{},{q_val:.3},{tau:.6},{active_tets},{ms:.2}\n", cam.name));
                eprintln!(
                    "  rendered {} q={q_val:.2} (active={active_tets}, {w}x{h}) in {ms:.2} ms ({:.1} FPS)",
                    cam.name,
                    1000.0 / ms.max(1e-6)
                );

                let row_bytes = (w * 8 + 255) & !255;
                let readback = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("matched_readback"),
                    size: (row_bytes * h) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut enc = device.create_command_encoder(&Default::default());
                enc.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &targets.color_texture,
                        mip_level: 0,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &readback,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(row_bytes),
                            rows_per_image: Some(h),
                        },
                    },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                queue.submit([enc.finish()]);
                let slice = readback.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |r| { tx.send(r).unwrap(); });
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let raw = slice.get_mapped_range();
                let mut img = vec![[0.0f32; 4]; (w * h) as usize];
                for row in 0..h as usize {
                    let src = &raw[row * row_bytes as usize..row * row_bytes as usize + w as usize * 8];
                    let halves: &[u16] = bytemuck::cast_slice(src);
                    for col in 0..w as usize {
                        img[row * w as usize + col] = [
                            half::f16::from_bits(halves[col * 4]).to_f32(),
                            half::f16::from_bits(halves[col * 4 + 1]).to_f32(),
                            half::f16::from_bits(halves[col * 4 + 2]).to_f32(),
                            half::f16::from_bits(halves[col * 4 + 3]).to_f32(),
                        ];
                    }
                }
                drop(raw);
                readback.unmap();
                let out_path = q_subdir.join(format!("{}.rgba", cam.name));
                std::fs::write(&out_path, bytemuck::cast_slice(&img)).unwrap();
            }
        }
        std::fs::write(out_dir.join("timings.csv"), csv).unwrap();
    });
}
