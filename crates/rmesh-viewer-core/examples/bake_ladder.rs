//! Headless light-baking + interval-rendering benchmark for quality/speed ladder evaluation.
//!
//! Usage:
//!   cargo run --release -p rmesh-viewer-core --example bake_ladder -- <scene.rmesh> <out_dir> [tag]
//!
//! Renders 3 matched views under a point light and 1 view under a spotlight, exports linear
//! float32 HWC .npy images + stats.json into `<out_dir>/<tag>/`, and times both isolated
//! light-bake latency and steady-state 1280x720 interval rendering FPS.

use glam::{Mat3, Vec3};
use rmesh_interact::{Primitive, PrimitiveKind};
use rmesh_render::{
    create_compute_bind_group, create_compute_interval_gen_bind_group,
    create_compute_interval_gen_bind_group_with_sort_values,
    create_compute_interval_indirect_convert_bind_group,
    create_compute_interval_render_bind_group, create_hw_compute_bind_group,
    record_sorted_compute_interval_forward_pass, ComputeIntervalPipelines, ForwardPipelines,
    GBufferFormats, RenderTargets, ShellHiZ, ShellHiZPipelines, Uniforms,
};
use rmesh_util::camera::Camera;
use rmesh_viewer_core::light_bake::{default_light, upload_material, LightBake};
use std::path::Path;

const W: u32 = 1280;
const H: u32 = 720;

fn write_npy_f32_hwc(path: &Path, h: u32, w: u32, data: &[f32]) {
    assert_eq!(data.len(), (h * w * 3) as usize);
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({h}, {w}, 3), }}"
    );
    let preamble = 10usize;
    let pad = (16 - ((preamble + dict.len() + 1) % 16)) % 16;
    let header_len = dict.len() + pad + 1;
    let mut out = Vec::with_capacity(preamble + header_len + data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header_len as u16).to_le_bytes());
    out.extend_from_slice(dict.as_bytes());
    out.resize(preamble + header_len - 1, b' ');
    out.push(b'\n');
    out.extend_from_slice(bytemuck::cast_slice(data));
    std::fs::write(path, out).expect("write npy");
}

fn readback_rgba16f_to_rgb32(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    w: u32,
    h: u32,
) -> Vec<f32> {
    let bytes_per_pixel = 8u32; // Rgba16Float
    let unpadded_bpr = w * bytes_per_pixel;
    let align = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let padded_bpr = unpadded_bpr.div_ceil(align) * align;
    let buf_size = (padded_bpr * h) as u64;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("color_readback"),
        size: buf_size,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        tx.send(res).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let data = slice.get_mapped_range();
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h as usize {
        let row = &data[y * padded_bpr as usize..y * padded_bpr as usize + unpadded_bpr as usize];
        for px in row.chunks_exact(8) {
            let r = half::f16::from_bits(u16::from_le_bytes([px[0], px[1]])).to_f32();
            let g = half::f16::from_bits(u16::from_le_bytes([px[2], px[3]])).to_f32();
            let b = half::f16::from_bits(u16::from_le_bytes([px[4], px[5]])).to_f32();
            rgb.push(if r.is_finite() { r } else { 0.0 });
            rgb.push(if g.is_finite() { g } else { 0.0 });
            rgb.push(if b.is_finite() { b } else { 0.0 });
        }
    }
    drop(data);
    staging.unmap();
    rgb
}

fn make_view_uniforms(
    cam: &mut Camera,
    tet_count: u32,
    min_t: f32,
    uses_energy: bool,
) -> (Uniforms, [f32; 3]) {
    let aspect = W as f32 / H as f32;
    let view_mat = cam.view_matrix();
    let proj_mat = cam.projection_matrix(aspect);
    let vp = proj_mat * view_mat;
    let inv_view = view_mat.inverse();
    let c2w = Mat3::from_cols(
        inv_view.col(0).truncate(),
        -inv_view.col(1).truncate(),
        -inv_view.col(2).truncate(),
    );
    let f_val = 1.0 / (cam.fov_y / 2.0).tan();
    let fy = f_val * H as f32 / 2.0;
    let intrinsics = [fy, fy, W as f32 / 2.0, H as f32 / 2.0];
    let vp_cols = vp.to_cols_array_2d();
    let pos = cam.position.to_array();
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
        screen_width: W as f32,
        screen_height: H as f32,
        tet_count,
        step: 0,
        tile_size_u: 12,
        ray_mode: 0,
        min_t,
        sh_degree: 0,
        near_plane: cam.near_z,
        far_plane: cam.far_z,
        shell_cull_bias: 0.0,
        shell_cull_flags: if uses_energy { 16 } else { 0 },
    };
    (uniforms, pos)
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = vals.len();
    if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("Usage: bake_ladder <scene.rmesh> <out_dir> [tag]");
        std::process::exit(1);
    }
    let scene_path = &args[1];
    let out_root = Path::new(&args[2]);
    let tag = args.get(3).map(String::as_str).unwrap_or("baseline");
    let out_dir = out_root.join(tag);
    std::fs::create_dir_all(&out_dir).expect("create out_dir");

    let bytes = std::fs::read(scene_path).expect("read scene");
    let (scene, sh, pbr) = rmesh_data::load_rmesh(&bytes).expect("load rmesh");
    let energy = pbr.as_ref().is_some_and(|p| !p.energy_material.is_empty());
    let empty_tets = pbr.as_ref().map_or(0, |p| p.empty_indices.len() / 4);
    let has_ft = pbr.as_ref().is_some_and(|p| p.face_textures.is_some());
    let has_lod = pbr.as_ref().is_some_and(|p| p.lod.is_some());
    eprintln!(
        "scene={scene_path} verts={} tets={} empty_tets={empty_tets} energy={energy} face_tex={has_ft} lod={has_lod}",
        scene.vertex_count, scene.tet_count
    );

    let (device, queue, adapter_name, subgroups) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = if let Ok(idx_str) = std::env::var("RMESH_GPU_INDEX") {
            let idx: usize = idx_str.parse().expect("RMESH_GPU_INDEX");
            let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN).await;
            adapters.into_iter().nth(idx).expect("GPU index out of range")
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
        let info = adapter.get_info();
        let avail = adapter.features();
        let mut req = wgpu::Features::empty();
        let subgroups = avail.contains(wgpu::Features::SUBGROUP);
        if subgroups {
            req |= wgpu::Features::SUBGROUP;
        }
        if avail.contains(wgpu::Features::FLOAT32_FILTERABLE) {
            req |= wgpu::Features::FLOAT32_FILTERABLE;
        }
        if avail.contains(wgpu::Features::SHADER_F16) {
            req |= wgpu::Features::SHADER_F16;
        }
        let limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: req,
                required_limits: limits,
                ..Default::default()
            })
            .await
            .expect("request_device");
        (device, queue, format!("{} ({:?})", info.name, info.backend), subgroups)
    });
    eprintln!("adapter={adapter_name} subgroups={subgroups}");

    let buffers = rmesh_data::SceneBuffers::upload(&device, &queue, &scene);
    let (material, sh_coeffs_buf) =
        upload_material(&device, &queue, &scene, pbr.as_ref(), &buffers);

    let t_prep = std::time::Instant::now();
    let mut light_bake = LightBake::new(&device, &queue, &scene, &sh, pbr.as_ref(), &buffers);
    let prepare_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

    // Disable HDRI so direct point/spot light baking differences are measured cleanly in isolation.
    if let Some(mut hs) = light_bake.hdri_settings() {
        hs.intensity = 0.0;
        light_bake.set_hdri_settings(&queue, hs);
    }

    let formats = GBufferFormats {
        color: wgpu::TextureFormat::Rgba16Float,
        ..Default::default()
    };
    let fwd_pipelines = ForwardPipelines::new(&device, formats);
    let mut ci_pipelines = ComputeIntervalPipelines::new(&device, formats);
    light_bake.configure_interval(&device, &mut ci_pipelines);

    let targets = RenderTargets::new_color_only(&device, W, H, formats);
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ladder_depth"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());
    let shell_hiz_pipelines = ShellHiZPipelines::new(&device);
    let shell_hiz = ShellHiZ::new(&device, &shell_hiz_pipelines, &depth_view, W, H);

    let sort_backend = if subgroups {
        rmesh_sort::SortBackend::Drs
    } else {
        rmesh_sort::SortBackend::Basic
    };
    let n_pow2 = scene.tet_count.next_power_of_two();
    let sort_pipelines = rmesh_sort::RadixSortPipelines::new(&device, 1, sort_backend);
    let sort_state = rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, sort_backend);
    sort_state.upload_configs(&queue);

    let compute_bg = create_compute_bind_group(
        &device,
        &fwd_pipelines,
        &buffers,
        &material,
        &sh_coeffs_buf,
        &shell_hiz.full_view,
    );
    let hw_compute_bg = create_hw_compute_bind_group(
        &device,
        &fwd_pipelines,
        &buffers,
        &material,
        &sh_coeffs_buf,
        &shell_hiz.full_view,
    );
    let gen_bg_a =
        create_compute_interval_gen_bind_group(&device, &ci_pipelines, &buffers, &material);
    let gen_bg_b = create_compute_interval_gen_bind_group_with_sort_values(
        &device,
        &ci_pipelines,
        &buffers,
        &material,
        sort_state.values_b(),
    );
    let ci_render_bg =
        create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
    let ci_convert_bg =
        create_compute_interval_indirect_convert_bind_group(&device, &ci_pipelines, &buffers);

    let min_t = pbr.as_ref().and_then(|p| p.render_min_t).unwrap_or(0.0);
    let start_pos = Vec3::from_slice(&scene.start_pose[..3]);

    // 3 matched cameras: default orbit, +45 deg yaw, -55 deg yaw + slight pitch
    let mut cam0 = Camera::new(start_pos);
    let mut cam1 = Camera::new(start_pos);
    cam1.orbit_yaw += 45.0_f32.to_radians();
    let mut cam2 = Camera::new(start_pos);
    cam2.orbit_yaw -= 55.0_f32.to_radians();
    cam2.orbit_pitch = (cam2.orbit_pitch - 12.0_f32.to_radians()).clamp(-1.4, 1.4);

    let point_light = default_light(&scene);
    let mut spot_light = Primitive::new(PrimitiveKind::SpotLight, "Spot");
    spot_light.transform.position = point_light.transform.position;
    let to_origin = (Vec3::ZERO - spot_light.transform.position).normalize_or_zero();
    spot_light.transform.rotation = glam::Quat::from_rotation_arc(Vec3::NEG_Z, to_origin);
    spot_light.color = point_light.color;
    // Boost spot slightly so center is clearly lit
    if let Some(c) = spot_light.color.as_mut() {
        c[3] *= 1.3;
    }

    let run_full_bake = |bake: &mut LightBake, lights: &[Primitive], eye: [f32; 3]| -> (f64, f64, f64, u32, f64) {
        let mut trace_ms = 0.0f64;
        let mut batches = 0u32;
        let mut max_batch_ms = 0.0f64;
        loop {
            let tb = std::time::Instant::now();
            let mut encoder = device.create_command_encoder(&Default::default());
            bake.record_trace_only(&queue, &mut encoder, &material, lights);
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            let dt = tb.elapsed().as_secs_f64() * 1000.0;
            trace_ms += dt;
            max_batch_ms = max_batch_ms.max(dt);
            batches += 1;
            if bake.ready() {
                break;
            }
        }
        let tf = std::time::Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        bake.record_forward_only(&queue, &mut encoder, eye);
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        let fwd_ms = tf.elapsed().as_secs_f64() * 1000.0;
        (trace_ms + fwd_ms, trace_ms, fwd_ms, batches, max_batch_ms)
    };

    let render_view = |bake: &mut LightBake, cam: &mut Camera, lights: &[Primitive]| -> Vec<f32> {
        let (uniforms, eye) = make_view_uniforms(cam, scene.tet_count, min_t, energy);
        let vp_cols = [uniforms.vp_col0, uniforms.vp_col1, uniforms.vp_col2, uniforms.vp_col3];
        bake.set_view_proj(vp_cols);
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));
        // If view-cull is active, switching to a new camera may trigger a fast active-set pass.
        loop {
            let mut encoder = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut encoder, &material, lights, eye);
            if bake.ready() {
                {
                    let _rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("clear"),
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
                record_sorted_compute_interval_forward_pass(
                    &mut encoder,
                    &device,
                    &fwd_pipelines,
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
                    Some(&hw_compute_bg),
                    None,
                    false,
                    false,
                    None,
                );
                queue.submit([encoder.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                break;
            }
            queue.submit([encoder.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }
        readback_rgba16f_to_rgb32(&device, &queue, &targets.color_texture, W, H)
    };

    // 1. First bake (includes one-time probe/sky visibility on energy assets)
    let (u0_init, eye0) = make_view_uniforms(&mut cam0, scene.tet_count, min_t, energy);
    light_bake.set_view_proj([u0_init.vp_col0, u0_init.vp_col1, u0_init.vp_col2, u0_init.vp_col3]);
    let (initial_bake_ms, _, _, init_batches, _) = run_full_bake(&mut light_bake, &[point_light.clone()], eye0);
    eprintln!("initial_bake_ms={initial_bake_ms:.2} batches={init_batches}");

    // 2. Render 3 views under the reference point light
    let img0 = render_view(&mut light_bake, &mut cam0, &[point_light.clone()]);
    write_npy_f32_hwc(&out_dir.join("point_view0.npy"), H, W, &img0);
    let img1 = render_view(&mut light_bake, &mut cam1, &[point_light.clone()]);
    write_npy_f32_hwc(&out_dir.join("point_view1.npy"), H, W, &img1);
    let img2 = render_view(&mut light_bake, &mut cam2, &[point_light.clone()]);
    write_npy_f32_hwc(&out_dir.join("point_view2.npy"), H, W, &img2);

    // 3. Measure steady-state render FPS at 1280x720 (view0, no bake work)
    let (u0, eye0) = make_view_uniforms(&mut cam0, scene.tet_count, min_t, energy);
    light_bake.set_view_proj([u0.vp_col0, u0.vp_col1, u0.vp_col2, u0.vp_col3]);
    queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&u0));
    for _ in 0..5 {
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let _rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("warmup_clear"),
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
        record_sorted_compute_interval_forward_pass(
            &mut encoder,
            &device,
            &fwd_pipelines,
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
            Some(&hw_compute_bg),
            None,
            false,
            false,
            None,
        );
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    }
    let mut render_times = Vec::with_capacity(20);
    for _ in 0..20 {
        let tf = std::time::Instant::now();
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let _rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bench_clear"),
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
        record_sorted_compute_interval_forward_pass(
            &mut encoder,
            &device,
            &fwd_pipelines,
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
            Some(&hw_compute_bg),
            None,
            false,
            false,
            None,
        );
        queue.submit([encoder.finish()]);
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        render_times.push(tf.elapsed().as_secs_f64() * 1000.0);
    }
    let render_med_ms = median(&mut render_times);
    let steady_fps = 1000.0 / render_med_ms;

    // 4. Time point-light rebakes (alternating position so transport always recomputes without touching probe/sky vis)
    let mut pt_a = point_light.clone();
    let mut pt_b = point_light.clone();
    pt_a.transform.position.x += 0.1;
    pt_b.transform.position.x -= 0.1;
    // Warmup 1
    let _ = run_full_bake(&mut light_bake, &[pt_a.clone()], eye0);
    let mut pt_times = Vec::new();
    let mut pt_trace_times = Vec::new();
    let mut pt_fwd_times = Vec::new();
    let mut pt_batches = 0u32;
    let mut pt_max_batch = 0.0f64;
    for r in 0..5 {
        let l = if r % 2 == 0 { &pt_b } else { &pt_a };
        let (ms, tms, fms, b, mb) = run_full_bake(&mut light_bake, &[l.clone()], eye0);
        pt_times.push(ms);
        pt_trace_times.push(tms);
        pt_fwd_times.push(fms);
        pt_batches = b;
        pt_max_batch = pt_max_batch.max(mb);
    }
    let point_bake_med_ms = median(&mut pt_times);
    let point_trace_med_ms = median(&mut pt_trace_times);
    let point_fwd_med_ms = median(&mut pt_fwd_times);

    // 5. Render & time spotlight
    let _ = run_full_bake(&mut light_bake, &[spot_light.clone()], eye0);
    let img_spot = render_view(&mut light_bake, &mut cam0, &[spot_light.clone()]);
    write_npy_f32_hwc(&out_dir.join("spot_view0.npy"), H, W, &img_spot);

    let mut sp_a = spot_light.clone();
    let mut sp_b = spot_light.clone();
    sp_a.transform.position.x += 0.1;
    sp_b.transform.position.x -= 0.1;
    let mut sp_times = Vec::new();
    let mut sp_trace_times = Vec::new();
    let mut sp_batches = 0u32;
    for r in 0..5 {
        let l = if r % 2 == 0 { &sp_a } else { &sp_b };
        let (ms, tms, _, b, _) = run_full_bake(&mut light_bake, &[l.clone()], eye0);
        sp_times.push(ms);
        sp_trace_times.push(tms);
        sp_batches = b;
    }
    let spot_bake_med_ms = median(&mut sp_times);
    let spot_trace_med_ms = median(&mut sp_trace_times);
    let interactive_fps = 1000.0 / (point_bake_med_ms + render_med_ms);

    let json = format!(
        "{{\n\
  \"tag\": \"{tag}\",\n\
  \"scene\": \"{scene_path}\",\n\
  \"adapter\": \"{adapter_name}\",\n\
  \"width\": {W},\n\
  \"height\": {H},\n\
  \"vertices\": {verts},\n\
  \"tets\": {tets},\n\
  \"empty_tets\": {empty_tets},\n\
  \"energy\": {energy},\n\
  \"prepare_ms\": {prepare_ms:.3},\n\
  \"initial_bake_ms\": {initial_bake_ms:.3},\n\
  \"point_bake_ms\": {point_bake_med_ms:.3},\n\
  \"point_trace_ms\": {point_trace_med_ms:.3},\n\
  \"point_forward_ms\": {point_fwd_med_ms:.3},\n\
  \"point_batches\": {pt_batches},\n\
  \"point_max_batch_ms\": {pt_max_batch:.3},\n\
  \"spot_bake_ms\": {spot_bake_med_ms:.3},\n\
  \"spot_trace_ms\": {spot_trace_med_ms:.3},\n\
  \"spot_batches\": {sp_batches},\n\
  \"render_ms\": {render_med_ms:.3},\n\
  \"steady_fps\": {steady_fps:.2},\n\
  \"interactive_relight_fps\": {interactive_fps:.2}\n\
}}\n",
        verts = scene.vertex_count,
        tets = scene.tet_count,
    );
    std::fs::write(out_dir.join("stats.json"), &json).expect("write stats.json");
    println!("{json}");
}
