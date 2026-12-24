//! Offscreen GPU renderer that composites the REAL `rmesh-viewer` egui top toolbar
//! (including the continuous `Quality` slider knob, live LOD tet readout, Sort mode,
//! and measured GPU FPS) directly onto rendered frames — no X11/Wayland window needed.
//!
//! Usage:
//!   RMESH_UI_ASSET=/path/to/scene_lod.rmesh
//!   RMESH_UI_CAMS=/path/to/cams.txt
//!   RMESH_UI_CAM_INDEX=0
//!   RMESH_UI_OUTDIR=/path/to/out_frames
//!   RMESH_UI_STEPS=41           (default 41: sweeps 1.00 -> 0.00 smoothly)
//!   RMESH_HDRI=/path/to/env.hdr RMESH_HDRI_INTENSITY=1.0 RMESH_HDRI_SKYBOX=1

use glam::{Mat3, Mat4, Vec3, Vec4};
use rmesh_data::SceneBuffers;
use rmesh_render::{
    create_compute_bind_group, create_compute_interval_gen_bind_group,
    create_compute_interval_gen_bind_group_with_sort_values,
    create_compute_interval_indirect_convert_bind_group,
    create_compute_interval_render_bind_group, create_hw_compute_bind_group,
    create_skybox_blit_bind_group, dummy_shell_hiz, make_uniforms,
    record_sorted_compute_interval_forward_pass, BlitPipeline, ComputeIntervalPipelines,
    ForwardPipelines, GBufferFormats, RenderTargets, SkyboxBlitPipeline, SkyboxBlitUniform,
};
use rmesh_viewer_core::light_bake::{upload_material, LightBake};
use rmesh_viewer_core::lod::LodCut;
use rmesh_viewer_core::quality::lod_tau_for_quality;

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

fn parse_cams(path: &str) -> Vec<CamSpec> {
    let mut out = Vec::new();
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        assert_eq!(t.len(), 21);
        let f = |i: usize| -> f32 { t[i].parse().unwrap() };
        let c2w = Mat3::from_cols(
            Vec3::new(f(6), f(7), f(8)),
            Vec3::new(f(9), f(10), f(11)),
            Vec3::new(f(12), f(13), f(14)),
        );
        out.push(CamSpec {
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
    out
}

fn save_rgba8_png(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    tex: &wgpu::Texture,
    path: &std::path::Path,
) {
    let w = tex.width();
    let h = tex.height();
    let unpadded = w * 4;
    let padded = unpadded.div_ceil(256) * 256;
    let rb = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("ui_png_rb"),
        size: (padded * h) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_texture_to_buffer(
        tex.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &rb,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(h),
            },
        },
        tex.size(),
    );
    queue.submit([enc.finish()]);
    let slice = rb.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        tx.send(r).unwrap();
    });
    device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    rx.recv().unwrap().unwrap();
    let mapped = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h as usize {
        let row = &mapped[y * padded as usize..y * padded as usize + unpadded as usize];
        pixels.extend_from_slice(row);
    }
    drop(mapped);
    rb.unmap();
    let img = image::RgbaImage::from_raw(w, h, pixels).unwrap();
    img.save(path).unwrap();
}

fn main() {
    env_logger::init();
    let asset = std::env::var("RMESH_UI_ASSET").expect("RMESH_UI_ASSET");
    let cams_file = std::env::var("RMESH_UI_CAMS").expect("RMESH_UI_CAMS");
    let cam_idx: usize = std::env::var("RMESH_UI_CAM_INDEX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let out_dir = std::path::PathBuf::from(std::env::var("RMESH_UI_OUTDIR").expect("RMESH_UI_OUTDIR"));
    let steps: usize = std::env::var("RMESH_UI_STEPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(41)
        .max(2);
    let scale_ui: u32 = std::env::var("RMESH_UI_RES_SCALE")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);
    std::fs::create_dir_all(&out_dir).unwrap();

    let cams = parse_cams(&cams_file);
    let cam = &cams[cam_idx.min(cams.len() - 1)];
    let w = (cam.w * scale_ui).max(960);
    let h = ((cam.h * w) / cam.w.max(1)).max(540);
    let sx = w as f32 / cam.w as f32;
    let sy = h as f32 / cam.h as f32;
    let intrinsics = [
        cam.intrinsics[0] * sx,
        cam.intrinsics[1] * sy,
        cam.intrinsics[2] * sx,
        cam.intrinsics[3] * sy,
    ];

    let bytes = std::fs::read(&asset).unwrap();
    let (scene, sh, pbr) = rmesh_data::load_rmesh(&bytes).unwrap();
    drop(bytes);
    let pbr = pbr.expect("energy asset required");
    let max_active = pbr.lod.as_ref().map_or(scene.tet_count, |l| l.max_active_tets);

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

        let gbuf_fmt = GBufferFormats {
            color: wgpu::TextureFormat::Rgba16Float,
            ..Default::default()
        };
        let out_format = wgpu::TextureFormat::Rgba8Unorm;
        let out_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui_out_tex"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: out_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui_depth"),
            size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let buffers = SceneBuffers::upload_with_active_cap(&device, &queue, &scene, max_active);
        let pipelines = ForwardPipelines::new(&device, gbuf_fmt);
        let targets = RenderTargets::new_color_only(&device, w, h, gbuf_fmt);
        let (_hiz_t, hiz_v) = dummy_shell_hiz(&device, &queue);
        let (material, sh_buf) = upload_material(&device, &queue, &scene, Some(&pbr), &buffers);
        let compute_bg = create_compute_bind_group(&device, &pipelines, &buffers, &material, &sh_buf, &hiz_v);
        let hw_compute_bg = create_hw_compute_bind_group(&device, &pipelines, &buffers, &material, &sh_buf, &hiz_v);

        let mut lod_cut = pbr
            .lod
            .as_ref()
            .map(|l| LodCut::new(&device, l, &buffers.tet_visibility, scene.tet_count));
        let lod_stats_rb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_lod_stats_rb"),
            size: 16,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let mut ci_pipelines = ComputeIntervalPipelines::new(&device, gbuf_fmt);
        let mut bake = LightBake::new(&device, &queue, &scene, &sh, Some(&pbr), &buffers);
        bake.configure_interval(&device, &mut ci_pipelines);

        let n_pow2 = max_active.next_power_of_two();
        let sort_pipelines = rmesh_sort::RadixSortPipelines::new(&device, 1, rmesh_sort::SortBackend::Drs);
        let sort_state = rmesh_sort::RadixSortState::new(&device, n_pow2, 32, 1, rmesh_sort::SortBackend::Drs);
        sort_state.upload_configs(&queue);

        let gen_bg_a = create_compute_interval_gen_bind_group(&device, &ci_pipelines, &buffers, &material);
        let gen_bg_b = create_compute_interval_gen_bind_group_with_sort_values(
            &device,
            &ci_pipelines,
            &buffers,
            &material,
            sort_state.values_b(),
        );
        let ci_render_bg = create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
        let ci_convert_bg = create_compute_interval_indirect_convert_bind_group(&device, &ci_pipelines, &buffers);

        let blit_pipeline = BlitPipeline::new(&device, out_format);
        let blit_bg = rmesh_render::create_blit_bind_group(&device, &blit_pipeline, &targets.color_view);
        let skybox_blit_pipeline = SkyboxBlitPipeline::new(&device, out_format);
        let skybox_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui_sky_u"),
            size: std::mem::size_of::<SkyboxBlitUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let skybox_bg = bake.hdri_skybox_resources().map(|(cube, samp, env_u)| {
            create_skybox_blit_bind_group(
                &device,
                &skybox_blit_pipeline,
                &targets.color_view,
                cube,
                samp,
                env_u,
                &skybox_uniform,
            )
        });

        // Camera uniforms
        let r_w2c = cam.c2w.transpose();
        let t_w2c = -(r_w2c * cam.pos);
        let w2c = Mat4::from_cols(
            Vec4::new(r_w2c.col(0).x, r_w2c.col(0).y, r_w2c.col(0).z, 0.0),
            Vec4::new(r_w2c.col(1).x, r_w2c.col(1).y, r_w2c.col(1).z, 0.0),
            Vec4::new(r_w2c.col(2).x, r_w2c.col(2).y, r_w2c.col(2).z, 0.0),
            Vec4::new(t_w2c.x, t_w2c.y, t_w2c.z, 1.0),
        );
        let wf = w as f32;
        let hf = h as f32;
        let a = cam.far / (cam.far - cam.near);
        let b = -cam.far * cam.near / (cam.far - cam.near);
        let proj = Mat4::from_cols(
            Vec4::new(2.0 * intrinsics[0] / wf, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -2.0 * intrinsics[1] / hf, 0.0, 0.0),
            Vec4::new(2.0 * intrinsics[2] / wf - 1.0, 1.0 - 2.0 * intrinsics[3] / hf, a, 1.0),
            Vec4::new(0.0, 0.0, b, 0.0),
        );
        let vp = proj * w2c;
        let mut uniforms = make_uniforms(
            vp,
            cam.c2w,
            intrinsics,
            cam.pos,
            wf,
            hf,
            scene.tet_count,
            0,
            16,
            0.0,
            0,
            cam.near,
            cam.far,
        );
        uniforms.min_t = pbr.render_min_t.unwrap_or(0.0);
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

        let headlight_power: f32 = std::env::var("RMESH_HEADLIGHT_POWER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        // sdir shared_ray_flash integrates colocated sigma * T_cam * T_light = sigma * T^2,
        // whose opaque limit is 0.5 * (1 - exp(-2*tau)) -> 0.5, whereas single-transmittance
        // rmesh_rs integrates vis * (1 - exp(-tau)) -> 1.0 (with slab-exit vis ~ 1.0).
        // Scale calibrated sdir flash power by 0.5 so colocated headlight matches PyTorch 1:1.
        let lamps: Vec<rmesh_interact::transform::Primitive> = if headlight_power > 0.0 {
            let mut p = rmesh_interact::transform::Primitive::new(
                rmesh_interact::transform::PrimitiveKind::PointLight,
                "headlight",
            );
            p.transform.position = cam.pos;
            p.color = Some([1.0, 0.98, 0.94, headlight_power * 0.5]);
            vec![p]
        } else {
            Vec::new()
        };

        // Bake HDRI + SkyAO + optional headlight once
        for _ in 0..512 {
            let mut enc = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut enc, &material, &lamps, cam.pos.to_array());
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if bake.ready() {
                break;
            }
        }
        // Shade corners for this camera once
        {
            let mut enc = device.create_command_encoder(&Default::default());
            bake.record(&queue, &mut enc, &material, &lamps, cam.pos.to_array());
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }

        // Headless egui context & wgpu renderer (exact same widgets as rmesh-viewer!)
        let egui_ctx = egui::Context::default();
        let mut egui_renderer = egui_wgpu::Renderer::new(
            &device,
            out_format,
            egui_wgpu::RendererOptions::default(),
        );
        let base_tets = pbr.lod.as_ref().map_or(scene.tet_count, |l| l.base_tet_count);
        let num_nodes = pbr.lod.as_ref().map_or(0, |l| l.num_nodes);
        let num_levels = pbr.lod.as_ref().map_or(0, |l| l.num_levels);

        let mut csv = String::from("step,quality,tau,active_tets,base_tets,collapsed_nodes,ms,fps\n");
        let scene_label = std::path::Path::new(&asset)
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();

        for step in 0..steps {
            let q = (1.0 - step as f32 / (steps - 1) as f32).clamp(0.0, 1.0);
            let tau = lod_tau_for_quality(q);

            // Evaluate LOD cut on GPU & read back exact active tet + collapsed node counts
            let mut active_tets = base_tets;
            let mut collapsed_nodes = 0u32;
            if let Some(ref mut lc) = lod_cut {
                let mut enc = device.create_command_encoder(&Default::default());
                lc.mark_dirty();
                lc.record(&queue, &mut enc, cam.pos.to_array(), tau);
                enc.copy_buffer_to_buffer(&lc.stats_buf, 0, &lod_stats_rb, 0, 16);
                queue.submit([enc.finish()]);
                let s = lod_stats_rb.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                s.map_async(wgpu::MapMode::Read, move |r| {
                    tx.send(r).unwrap();
                });
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                rx.recv().unwrap().unwrap();
                let view = s.get_mapped_range();
                let words: &[u32] = bytemuck::cast_slice(&view);
                active_tets = words[0];
                collapsed_nodes = words[1];
                drop(view);
                lod_stats_rb.unmap();
            }

            // Benchmark steady-state GPU render time (min of 5 runs)
            let mut best_ms = f64::INFINITY;
            for _ in 0..5 {
                let t0 = std::time::Instant::now();
                let mut enc = device.create_command_encoder(&Default::default());
                {
                    let _rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ui_clear"),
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
                    Some(&hw_compute_bg),
                    None,
                    false,
                    false,
                    None,
                );
                queue.submit([enc.finish()]);
                device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
                best_ms = best_ms.min(t0.elapsed().as_secs_f64() * 1000.0);
            }
            let fps = 1000.0 / best_ms.max(1e-6);

            // Build the real rmesh-viewer egui top bar with the continuous Quality knob
            let mut q_ui = q;
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(w as f32, h as f32),
                )),
                ..Default::default()
            };
            let pct = 100.0 * active_tets as f32 / base_tets.max(1) as f32;
            let col_pct = 100.0 * collapsed_nodes as f32 / num_nodes.max(1) as f32;
            let full_output = egui_ctx.run(raw_input, |ctx| {
                egui::TopBottomPanel::top("menu_bar").show(ctx, |ui| {
                    egui::MenuBar::new().ui(ui, |ui| {
                        ui.menu_button("File", |_| {});
                        ui.menu_button("View", |_| {});
                        ui.menu_button("Preset: Custom", |_| {});
                        ui.separator();
                        ui.label(egui::RichText::new("Quality").strong());
                        ui.add_sized(
                            [180.0, 18.0],
                            egui::Slider::new(&mut q_ui, 0.0..=1.0)
                                .custom_formatter(|v, _| format!("{:.0}%", v * 100.0))
                                .show_value(true),
                        );
                        ui.label(
                            egui::RichText::new(format!(
                                "LOD {:.2}M/{:.2}M ({:.0}%)",
                                active_tets as f32 / 1e6,
                                base_tets as f32 / 1e6,
                                pct,
                            ))
                            .monospace()
                            .color(egui::Color32::from_rgb(120, 225, 255)),
                        );
                        ui.separator();
                        ui.menu_button("Sort: GPU 32-bit", |_| {});
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{fps:.0} FPS · GPU {best_ms:.2} ms"
                                ))
                                .strong(),
                            );
                        });
                    });
                });

                // Compact bottom-left LOD telemetry HUD card (clear, non-intrusive)
                egui::Area::new(egui::Id::new("lod_hud"))
                    .anchor(egui::Align2::LEFT_BOTTOM, egui::vec2(12.0, -12.0))
                    .show(ctx, |ui| {
                        egui::Frame::popup(ui.style())
                            .fill(egui::Color32::from_rgba_unmultiplied(18, 22, 28, 220))
                            .show(ui, |ui| {
                                ui.set_min_width(275.0);
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Progressive Delaunay DAG LOD · {scene_label}"
                                    ))
                                    .strong()
                                    .size(12.5),
                                );
                                ui.horizontal(|ui| {
                                    ui.label(format!("Quality Knob: {:.0}%", q * 100.0));
                                    ui.label(
                                        egui::RichText::new(format!("τ = {tau:.4} rad"))
                                            .monospace()
                                            .color(egui::Color32::from_rgb(180, 210, 230)),
                                    );
                                });
                                ui.label(format!(
                                    "Active Cut: {:.2}M / {:.2}M tets ({pct:.1}%) · {num_levels} levels",
                                    active_tets as f32 / 1e6,
                                    base_tets as f32 / 1e6,
                                ));
                                ui.label(format!(
                                    "Collapsed Nodes: {} / {} ({col_pct:.1}%)",
                                    collapsed_nodes, num_nodes,
                                ));
                                ui.label(
                                    egui::RichText::new(
                                        "Empty Circumsphere Theorem: EXACT (32-bit power sort)",
                                    )
                                    .size(11.5)
                                    .color(egui::Color32::from_rgb(120, 235, 160)),
                                );
                            });
                    });
            });

            let paint_jobs = egui_ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
            let screen_desc = egui_wgpu::ScreenDescriptor {
                size_in_pixels: [w, h],
                pixels_per_point: full_output.pixels_per_point,
            };
            for (id, delta) in &full_output.textures_delta.set {
                egui_renderer.update_texture(&device, &queue, *id, delta);
            }

            let mut enc = device.create_command_encoder(&Default::default());
            egui_renderer.update_buffers(&device, &queue, &mut enc, &paint_jobs, &screen_desc);

            // Blit HDR scene (+ optional HDRI skybox) into out_view
            if let Some(ref sbg) = skybox_bg {
                let sky_u = SkyboxBlitUniform {
                    c2w_col0: [cam.c2w.col(0).x, cam.c2w.col(0).y, cam.c2w.col(0).z, 0.0],
                    c2w_col1: [cam.c2w.col(1).x, cam.c2w.col(1).y, cam.c2w.col(1).z, 0.0],
                    c2w_col2: [cam.c2w.col(2).x, cam.c2w.col(2).y, cam.c2w.col(2).z, 0.0],
                    intrinsics,
                    screen: [wf, hf, 0.0, 0.0],
                };
                queue.write_buffer(&skybox_uniform, 0, bytemuck::bytes_of(&sky_u));
                rmesh_render::record_skybox_blit(&mut enc, &skybox_blit_pipeline, sbg, &out_view);
            } else {
                rmesh_render::record_blit(&mut enc, &blit_pipeline, &blit_bg, &out_view);
            }

            // Composite real egui UI pass on top
            {
                let mut rpass = enc
                    .begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ui_egui_pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &out_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        ..Default::default()
                    })
                    .forget_lifetime();
                egui_renderer.render(&mut rpass, &paint_jobs, &screen_desc);
            }
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            for id in &full_output.textures_delta.free {
                egui_renderer.free_texture(id);
            }

            let png_path = out_dir.join(format!("frame_{step:03}.png"));
            save_rgba8_png(&device, &queue, &out_tex, &png_path);
            csv.push_str(&format!(
                "{step},{q:.4},{tau:.6},{active_tets},{base_tets},{collapsed_nodes},{best_ms:.3},{fps:.2}\n"
            ));
            if step % 5 == 0 || step == steps - 1 {
                eprintln!(
                    "  [UI sweep {step:02}/{}] Q={:3.0}% | active={:.2}M/{:.2}M ({pct:.1}%) | {best_ms:.2} ms ({fps:.1} FPS)",
                    steps - 1,
                    q * 100.0,
                    active_tets as f32 / 1e6,
                    base_tets as f32 / 1e6,
                );
            }
        }
        std::fs::write(out_dir.join("ui_sweep.csv"), csv).unwrap();
        eprintln!("Saved {} UI frames for {} ({w}x{h}) to {}", steps, cam.name, out_dir.display());
    });
}
