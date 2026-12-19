//! Headless GPU demo screenshot renderer for the First-Person + AI Walker showcase.
//! Usage: cargo run --release -p rmesh-viewer-core --example demo_shots -- <scene.rmesh> <out_dir>

use std::path::Path;

use glam::Vec3;
use rmesh_compositor::{
    record_character_shadow_pass, record_primitive_pass_lit, CharacterShadowMap, MaterialRegistry,
    PrimitiveGeometry, PrimitivePipeline, PrimitiveTargets,
};
use rmesh_render::{
    create_compute_bind_group, create_compute_interval_gen_bind_group,
    create_compute_interval_indirect_convert_bind_group, create_compute_interval_render_bind_group,
    create_hw_compute_bind_group, create_skybox_blit_bind_group, dummy_shell_hiz,
    record_compute_interval_after_sort, record_compute_interval_project, record_skybox_blit,
    ComputeIntervalPipelines, ForwardPipelines, RenderTargets, SkyboxBlitPipeline,
    SkyboxBlitUniform,
};
use rmesh_sort::{RadixSortPipelines, RadixSortState, SortBackend};
use rmesh_util::camera::Camera;
use rmesh_util::shared::{GBufferFormats, Uniforms};
use rmesh_viewer_core::{
    assets::{offset_scene, update_skinned_model, upload_models, SkinningScratch},
    flare::FlareSystem,
    game::{
        build_primitive_scene_lighting, compute_character_shadow_uniforms, AiWalker,
        FirstPersonPlayer, MoveInput, ThirdPersonController,
    },
    hdri::{HdriPreset, HdriSettings},
    light_bake::{upload_material, BakeQuality, LightBake},
};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scene_path = args.get(1).expect("scene.rmesh path").clone();
    let out_dir = args.get(2).expect("output dir").clone();
    let mut scale_override: Option<f32> = None;
    let mut third_person_mode = false;
    let mut i = 3;
    while i < args.len() {
        if args[i] == "--scale" {
            scale_override = args.get(i + 1).and_then(|s| s.parse().ok());
            i += 2;
        } else if args[i] == "--third-person" {
            third_person_mode = true;
            i += 1;
        } else {
            i += 1;
        }
    }
    std::fs::create_dir_all(&out_dir).unwrap();

    let (w, h) = (1280u32, 720u32);

    eprintln!("Loading scene {scene_path}...");
    let bytes = std::fs::read(&scene_path).unwrap();
    let (scene_data, sh_coeffs, pbr) = rmesh_data::load_rmesh(&bytes).unwrap();
    eprintln!(
        "Loaded {} verts, {} tets, energy={}",
        scene_data.vertex_count,
        scene_data.tet_count,
        pbr.as_ref().is_some_and(|p| !p.energy_material.is_empty())
    );

    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let soldier_bytes = std::fs::read(root.join("assets/soldier/soldier.glb")).unwrap();
    let mut walker_model =
        rmesh_anim::gltf_loader::load_gltf_bytes(&soldier_bytes, "Soldier").unwrap();
    walker_model.scene.update(0.0);

    let flare_path = root.join("crates/rmesh-viewer-web/web/assets/flare.gltf");
    let flare_bytes = std::fs::read(&flare_path).unwrap();
    let flare_model = rmesh_anim::gltf_loader::load_gltf_bytes(&flare_bytes, "Torch").unwrap();

    let (device, queue) = pollster::block_on(async {
        let instance = wgpu::Instance::new(&Default::default());
        let adapter = instance.request_adapter(&Default::default()).await.unwrap();
        eprintln!("GPU: {:?}", adapter.get_info().name);
        adapter
            .request_device(&wgpu::DeviceDescriptor {
                required_features: adapter.features()
                    & (wgpu::Features::FLOAT32_FILTERABLE | wgpu::Features::SHADER_F16),
                required_limits: adapter.limits(),
                ..Default::default()
            })
            .await
            .unwrap()
    });

    let formats = GBufferFormats {
        color: wgpu::TextureFormat::Rgba16Float,
        ..Default::default()
    };
    let out_format = wgpu::TextureFormat::Rgba8Unorm;

    let pipelines = ForwardPipelines::new_baked(&device, formats);
    let mut ci_pipelines = ComputeIntervalPipelines::new_baked(&device, formats);
    let skybox_pipeline = SkyboxBlitPipeline::new(&device, out_format);
    let skybox_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("skybox_u"),
        size: std::mem::size_of::<SkyboxBlitUniform>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let targets = RenderTargets::new_color_only(&device, w, h, formats);
    let prim_targets = PrimitiveTargets::new(&device, w, h);

    let out_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("out_rgba8"),
        size: wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: out_format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let out_view = out_tex.create_view(&Default::default());

    let mut prim_geom = PrimitiveGeometry::new(&device);
    let mut mat_reg = MaterialRegistry::new(&device, &queue);
    let prim_pipeline = PrimitivePipeline::new(&device, &mat_reg.bind_group_layout, formats);
    let char_shadow_map = CharacterShadowMap::new(&device, 1024);
    let char_shadow_bg =
        char_shadow_map.create_receiver_bind_group(&device, &ci_pipelines.char_shadow_bgl);
    ci_pipelines.set_character_shadow_bind_group(Some(char_shadow_bg));

    let bases = upload_models(
        &device,
        &queue,
        &mut prim_geom,
        &mut mat_reg,
        &[&flare_model, &walker_model],
    );
    let (walker_mesh_base, walker_mat_base) = bases[1];
    offset_scene(&mut walker_model.scene, walker_mesh_base, walker_mat_base);

    let mut flares = FlareSystem::default();
    flares.configure_model(&flare_model);
    flares.flare_mesh_base = bases[0].0;
    flares.ensure_collision_mesh(&scene_data);
    let walk_collision = rmesh_viewer_core::flare::CollisionMesh::build_alpha(&scene_data, 0.35, 0);
    eprintln!(
        "Flare collision (density>=0.05): {} tris | Walk collision (alpha>=0.35): {} tris",
        flares.collision_triangle_count(),
        walk_collision.triangle_count(),
    );

    let buffers = rmesh_data::SceneBuffers::upload(&device, &queue, &scene_data);
    let (mut material, sh_coeffs_buf) =
        upload_material(&device, &queue, &scene_data, pbr.as_ref(), &buffers);
    material.colors = material.base_colors.clone();

    let mut light_bake = LightBake::new(
        &device,
        &queue,
        &scene_data,
        &sh_coeffs,
        pbr.as_ref(),
        &buffers,
    );
    light_bake.set_quality(&device, &queue, &scene_data, &buffers, BakeQuality::Fast);
    let mut hdri_settings = HdriSettings::sunset();
    if light_bake.uses_energy() {
        light_bake.set_hdri_preset(&device, &queue, hdri_settings.preset);
        light_bake.set_hdri_settings(&queue, hdri_settings);
    }
    light_bake.configure_interval(&device, &mut ci_pipelines);

    let (_hiz_stub_tex, hiz_stub_view) = dummy_shell_hiz(&device, &queue);
    let compute_bg = create_compute_bind_group(
        &device,
        &pipelines,
        &buffers,
        &material,
        &sh_coeffs_buf,
        &hiz_stub_view,
    );
    let hw_compute_bg = create_hw_compute_bind_group(
        &device,
        &pipelines,
        &buffers,
        &material,
        &sh_coeffs_buf,
        &hiz_stub_view,
    );
    let gen_bg = create_compute_interval_gen_bind_group(&device, &ci_pipelines, &buffers, &material);
    let ci_render_bg = create_compute_interval_render_bind_group(&device, &ci_pipelines, &buffers);
    let ci_convert_bg =
        create_compute_interval_indirect_convert_bind_group(&device, &ci_pipelines, &buffers);

    let sky_bg = light_bake
        .hdri_skybox_resources()
        .map(|(cube, samp, env_u)| {
            create_skybox_blit_bind_group(
                &device,
                &skybox_pipeline,
                &targets.color_view,
                cube,
                samp,
                env_u,
                &skybox_uniform,
            )
        })
        .expect("energy scene must provide HDRI skybox");
    let scene_light_bg = light_bake
        .hdri_pbr_resources()
        .map(|(cube, irr, samp)| {
            prim_pipeline.create_scene_light_bind_group(&device, cube, irr, samp)
        })
        .expect("energy scene must provide HDRI PBR");

    let sort_pipelines = RadixSortPipelines::new(&device, 1, SortBackend::Basic);
    let sort_state = RadixSortState::new(
        &device,
        scene_data.tet_count.next_power_of_two(),
        32,
        1,
        SortBackend::Basic,
    );
    sort_state.upload_configs(&queue);

    // Spawn player & AI walker from scene start pose, probing hero ground near scene center.
    let start_pos = Vec3::new(
        scene_data.start_pose[0],
        scene_data.start_pose[1],
        scene_data.start_pose[2],
    );
    let mut camera = Camera::new(start_pos);
    let start_fwd = -camera.view_matrix().inverse().col(2).truncate();
    eprintln!(
        "start_pose={:?}, start_fwd={:?}, dist_to_origin={:.2}",
        start_pos,
        start_fwd,
        start_pos.length()
    );
    if let Some(cm) = flares.collision_mesh() {
        for (label, p) in [
            ("start_pos", start_pos),
            ("halfway", start_pos * 0.5),
            ("near_hero_R", Vec3::new(0.8, -0.8, start_pos.z)),
        ] {
            eprintln!(
                "  ground_probe({label}): density05={:?} vs alpha35={:?}",
                cm.ground_probe(p, 1.5, 8.0, 0.5).map(|(z, _)| z),
                walk_collision.ground_probe(p, 1.5, 8.0, 0.5).map(|(z, _)| z),
            );
        }
    }

    // Step slightly forward from start_pose toward hero center so we stand on the clean
    // reconstructed lawn/path with zero coarse border foreground at the bottom of the frame.
    let hero_dir = Vec3::new(-start_pos.x, -start_pos.y, 0.0).normalize_or_zero();
    let hero_right = Vec3::new(-hero_dir.y, hero_dir.x, 0.0);
    let stepped_pos = Vec3::new(
        start_pos.x + hero_dir.x * 0.45,
        start_pos.y + hero_dir.y * 0.45,
        start_pos.z,
    );
    let mut player =
        FirstPersonPlayer::spawn_from_camera(stepped_pos, start_fwd, Some(&walk_collision));
    if let Some(s) = scale_override {
        player.eye_height = 1.55 * s;
    }
    eprintln!(
        "Player spawned: feet={:?}, eye={:?}, eye_h={:.2}, yaw={:.2}",
        player.feet_pos,
        player.eye_position(),
        player.eye_height,
        player.yaw
    );

    let mut walker = AiWalker::spawn(
        player.feet_pos,
        player.forward(),
        player.eye_height,
        Some(&walk_collision),
        Some(&walker_model),
    );
    if let Some(s) = scale_override {
        walker.set_scale(s);
    }
    // Place walker in the clean hero region right in front of the hero subject (~2.4-2.8m ahead)
    let hero_dist = (stepped_pos.truncate().length() * 0.68)
        .clamp(2.3 * walker.scale, 3.6 * walker.scale);
    let stride_center = Vec3::new(
        player.feet_pos.x + hero_dir.x * hero_dist,
        player.feet_pos.y + hero_dir.y * hero_dist,
        player.feet_pos.z,
    );
    let stride_start = stride_center - hero_right * (0.95 * walker.scale);
    if let Some((gz, n)) = walk_collision.ground_probe(stride_start, 1.5, 4.0, 0.5) {
        walker.position = Vec3::new(stride_start.x, stride_start.y, gz);
        walker.ground_normal = n;
    }
    eprintln!(
        "Walker placed in hero zone: pos={:?}, scale={:.2}, ground_n={:?}",
        walker.position, walker.scale, walker.ground_normal
    );

    let stride_goal = walker.position + hero_right * (2.8 * walker.scale);
    walker.walk_to(stride_goal, false);

    let mut scratch = SkinningScratch::default();
    let mut user_primitives = Vec::new();
    let mut next_id = 1u32;

    let mut render_frame = |filename: &str,
                            eye: Vec3,
                            yaw: f32,
                            pitch: f32,
                            char_feet: Vec3,
                            char_scale: f32,
                            char_torso: Vec3,
                            extra_lights: &[rmesh_interact::Primitive],
                            walker_model: &rmesh_anim::GltfScene,
                            user_primitives: &[rmesh_interact::Primitive],
                            collision: Option<&rmesh_viewer_core::flare::CollisionMesh>,
                            hdri_settings: HdriSettings,
                            light_bake: &mut LightBake| {
        let mut cam = Camera::new(start_pos);
        cam.set_first_person(eye, yaw, pitch);
        let view_mat = cam.view_matrix();
        let proj_mat = cam.projection_matrix(w as f32 / h as f32);
        let vp = proj_mat * view_mat;

        let inv_view = view_mat.inverse();
        let c2w = glam::Mat3::from_cols(
            inv_view.col(0).truncate(),
            -inv_view.col(1).truncate(),
            -inv_view.col(2).truncate(),
        );
        let f_val = 1.0 / (cam.fov_y / 2.0).tan();
        let fx = f_val * h as f32 / 2.0;
        let intrinsics = [fx, fx, w as f32 / 2.0, h as f32 / 2.0];
        let pos = cam.position.to_array();
        let vp_cols = vp.to_cols_array_2d();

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
            tet_count: scene_data.tet_count,
            step: 0,
            tile_size_u: 12,
            ray_mode: 0,
            min_t: pbr.as_ref().and_then(|p| p.render_min_t).unwrap_or(0.0),
            sh_degree: 0,
            near_plane: cam.near_z,
            far_plane: 1000.0,
            shell_cull_bias: 0.0,
            shell_cull_flags: 16,
        };
        queue.write_buffer(&buffers.uniforms, 0, bytemuck::bytes_of(&uniforms));

        light_bake.set_hdri_settings(&queue, hdri_settings);
        light_bake.set_view_proj(vp_cols);

        let mut bake_prims = user_primitives.to_vec();
        bake_prims.extend_from_slice(extra_lights);

        // Run light bake to completion (fast 5ms mode finishes in a couple dispatches)
        light_bake.invalidate();
        for _ in 0..80 {
            let mut enc = device.create_command_encoder(&Default::default());
            light_bake.record(&queue, &mut enc, &material, &bake_prims, pos);
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
            if light_bake.ready() {
                break;
            }
        }
        // One extra settle call so probes + view shading catch up
        {
            let mut enc = device.create_command_encoder(&Default::default());
            light_bake.record(&queue, &mut enc, &material, &bake_prims, pos);
            queue.submit([enc.finish()]);
            device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        }

        update_skinned_model(&queue, &prim_geom, walker_model, walker_mesh_base, &mut scratch);
        let lowest_boot_z = scratch.last_max_z;
        let ground_here = collision.and_then(|m| m.ground_probe(char_feet, 0.5, 2.0, 0.5)).map(|(z, _)| z);
        eprintln!(
            "  [{filename}] char.pos.z={:.4}, lowest_boot_z={:.4}, ground_here={:?} (gap={:.4})",
            char_feet.z,
            lowest_boot_z,
            ground_here,
            ground_here.map_or(0.0, |gz| gz - lowest_boot_z),
        );

        let walker_prims = walker_model.scene.render_primitives();
        let mut render_prims = user_primitives.to_vec();
        render_prims.extend(walker_prims.iter().cloned());

        let prim_light = build_primitive_scene_lighting(
            cam.position,
            Some(hdri_settings),
            &bake_prims,
            collision,
            Some(char_torso),
        );
        prim_pipeline.update_scene_lighting(&queue, &prim_light);

        let shadow_info = compute_character_shadow_uniforms(
            char_feet,
            1.78 * char_scale,
            Some(hdri_settings),
            &bake_prims,
            char_shadow_map.resolution,
        );
        if let Some((_, ref su)) = shadow_info {
            char_shadow_map.update_uniforms(&queue, su);
        } else {
            char_shadow_map.disable(&queue);
        }

        let mut enc = device.create_command_encoder(&Default::default());
        if let Some((shadow_vp, _)) = shadow_info {
            record_character_shadow_pass(
                &mut enc,
                &queue,
                &char_shadow_map,
                &prim_geom,
                &walker_prims,
                &shadow_vp,
            );
        }
        record_primitive_pass_lit(
            &mut enc,
            &queue,
            &prim_pipeline,
            &prim_geom,
            &targets.color_view,
            &prim_targets.depth_view,
            &render_prims,
            &vp,
            None,
            Some(&mat_reg),
            Some(&scene_light_bg),
        );
        record_compute_interval_project(
            &mut enc,
            &pipelines,
            Some(&sort_state),
            &buffers,
            &compute_bg,
            Some(&hw_compute_bg),
            scene_data.tet_count,
            &queue,
            None,
            false,
        );
        let in_b = rmesh_sort::record_radix_sort(
            &mut enc,
            &device,
            &sort_pipelines,
            &sort_state,
            &buffers.sort_keys,
            &buffers.sort_values,
        );
        if in_b {
            enc.copy_buffer_to_buffer(
                sort_state.values_b(),
                0,
                &buffers.sort_values,
                0,
                scene_data.tet_count as u64 * 4,
            );
        }
        record_compute_interval_after_sort(
            &mut enc,
            &ci_pipelines,
            &buffers,
            &targets,
            &gen_bg,
            &ci_render_bg,
            &ci_convert_bg,
            &prim_targets.depth_view,
            None,
            false,
            None,
        );

        let sky_u = SkyboxBlitUniform {
            c2w_col0: uniforms.c2w_col0,
            c2w_col1: uniforms.c2w_col1,
            c2w_col2: uniforms.c2w_col2,
            intrinsics,
            screen: [w as f32, h as f32, 0.0, 0.0],
        };
        queue.write_buffer(&skybox_uniform, 0, bytemuck::bytes_of(&sky_u));
        record_skybox_blit(&mut enc, &skybox_pipeline, &sky_bg, &out_view);

        // Read back RGBA8 texture
        let row_bytes = (w * 4 + 255) & !255;
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("shot_readback"),
            size: row_bytes as u64 * h as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        enc.copy_texture_to_buffer(
            out_tex.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row_bytes),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        queue.submit([enc.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        readback.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device.poll(wgpu::PollType::wait_indefinitely()).unwrap();
        rx.recv().unwrap().unwrap();
        let data = readback.slice(..).get_mapped_range();
        let mut ppm = Vec::with_capacity((w * h * 3 + 32) as usize);
        use std::io::Write;
        write!(ppm, "P6\n{w} {h}\n255\n").unwrap();
        for y in 0..h as usize {
            let row = &data[y * row_bytes as usize..y * row_bytes as usize + (w * 4) as usize];
            for px in row.chunks_exact(4) {
                ppm.extend_from_slice(&px[..3]);
            }
        }
        drop(data);
        readback.unmap();
        let out_path = Path::new(&out_dir).join(filename);
        std::fs::write(&out_path, &ppm).unwrap();
        eprintln!("Saved {}", out_path.display());
    };

    if third_person_mode {
        // --- Third-Person Over-the-Shoulder Walk-Around Showcase ---
        let mut tp = ThirdPersonController::spawn_from_camera(
            stepped_pos,
            start_fwd,
            Some(&walk_collision),
            Some(&walker_model),
        );
        if let Some(s) = scale_override {
            tp.set_scale(s);
        }
        // Start slightly left-back in the clean hero lawn/trail looking toward the hero subject
        let tp_start = Vec3::new(
            player.feet_pos.x + hero_dir.x * (1.25 * tp.scale) - hero_right.x * (0.45 * tp.scale),
            player.feet_pos.y + hero_dir.y * (1.25 * tp.scale) - hero_right.y * (0.45 * tp.scale),
            player.feet_pos.z,
        );
        if let Some((gz, n)) = walk_collision.ground_probe(tp_start, 1.5, 4.0, 0.5) {
            tp.position = Vec3::new(tp_start.x, tp_start.y, gz);
            tp.ground_normal = n;
        }
        tp.cam_distance = 2.85;
        tp.shoulder_offset = 0.26;
        tp.cam_pitch = -0.20;
        let (init_eye, _) = tp.desired_camera_pose(Some(&walk_collision));
        tp.current_cam_pos = init_eye;

        let capture_tp = |name: &str,
                          tp: &ThirdPersonController,
                          walker_model: &rmesh_anim::GltfScene,
                          user_primitives: &[rmesh_interact::Primitive],
                          hdri: HdriSettings,
                          light_bake: &mut LightBake,
                          render_frame: &mut dyn FnMut(
                              &str,
                              Vec3,
                              f32,
                              f32,
                              Vec3,
                              f32,
                              Vec3,
                              &[rmesh_interact::Primitive],
                              &rmesh_anim::GltfScene,
                              &[rmesh_interact::Primitive],
                              Option<&rmesh_viewer_core::flare::CollisionMesh>,
                              HdriSettings,
                              &mut LightBake,
                          )| {
            let (eye, yaw, pitch) = tp.camera_view_params(Some(&walk_collision));
            let mut lights = Vec::new();
            if let Some(fl) = tp.flashlight_primitive() {
                lights.push(fl);
            }
            if let Some(lan) = tp.lantern_primitive() {
                lights.push(lan);
            }
            render_frame(
                name,
                eye,
                yaw,
                pitch,
                tp.position,
                tp.scale,
                tp.torso_position(),
                &lights,
                walker_model,
                user_primitives,
                Some(&walk_collision),
                hdri,
                light_bake,
            );
        };

        // TP Shot 1: Over-the-shoulder walk forward-right toward hero bicycle/bench (Golden Sunset)
        let walk_in = MoveInput {
            forward: 0.9,
            right: 0.35,
            sprint: false,
            jump: false,
        };
        for _ in 0..38 {
            tp.tick(1.0 / 60.0, walk_in, Some(&walk_collision), Some(&mut walker_model));
        }
        capture_tp(
            "tp1_walk_sunset.ppm",
            &tp,
            &walker_model,
            &user_primitives,
            hdri_settings,
            &mut light_bake,
            &mut render_frame,
        );

        // TP Shot 2: Sprinting mid-run across the sunlit scene + rotated HDRI Sun (-140 deg)
        hdri_settings.yaw_deg = -140.0;
        tp.cam_yaw -= 0.22; // gentle cinematic orbit as player sprints diagonally
        let run_in = MoveInput {
            forward: 0.8,
            right: -0.6,
            sprint: true,
            jump: false,
        };
        for _ in 0..34 {
            tp.tick(1.0 / 60.0, run_in, Some(&walk_collision), Some(&mut walker_model));
        }
        capture_tp(
            "tp2_sprint_sunset.ppm",
            &tp,
            &walker_model,
            &user_primitives,
            hdri_settings,
            &mut light_bake,
            &mut render_frame,
        );

        // TP Shot 3: Night Exploration — Over-the-shoulder Tactical Headlamp + Thrown Physics Flare!
        hdri_settings.yaw_deg = 0.0;
        hdri_settings.intensity = 0.06;
        tp.cam_yaw += 0.22;
        tp.flashlight_on = true;
        tp.flashlight_intensity = 3.2;
        tp.carry_lantern = true;
        tp.lantern_intensity = 0.70;
        let (f_orig, f_dir) = tp.throw_origin_and_dir();
        flares.intensity = 0.85;
        flares.shoot(f_orig, (f_dir + Vec3::new(0.0, 0.0, 0.25)).normalize(), &mut user_primitives, &mut next_id);
        let slow_walk = MoveInput {
            forward: 0.7,
            right: 0.0,
            sprint: false,
            jump: false,
        };
        for _ in 0..28 {
            flares.tick(0.1, &mut user_primitives, &scene_data);
            tp.tick(1.0 / 60.0, slow_walk, Some(&walk_collision), Some(&mut walker_model));
        }
        capture_tp(
            "tp3_night_headlamp_flare.ppm",
            &tp,
            &walker_model,
            &user_primitives,
            hdri_settings,
            &mut light_bake,
            &mut render_frame,
        );
        return;
    }

    let mut render_and_save = |filename: &str,
                               player: &FirstPersonPlayer,
                               walker: &AiWalker,
                               walker_model: &rmesh_anim::GltfScene,
                               user_primitives: &[rmesh_interact::Primitive],
                               collision: Option<&rmesh_viewer_core::flare::CollisionMesh>,
                               hdri_settings: HdriSettings,
                               light_bake: &mut LightBake| {
        let mut lights = Vec::new();
        if let Some(fl) = player.flashlight_primitive() {
            lights.push(fl);
        }
        if let Some(lan) = walker.lantern_primitive() {
            lights.push(lan);
        }
        render_frame(
            filename,
            player.eye_position(),
            player.yaw,
            player.pitch,
            walker.position,
            walker.scale,
            walker.torso_position(),
            &lights,
            walker_model,
            user_primitives,
            collision,
            hdri_settings,
            light_bake,
        );
    };

    // Shot 1: Golden Sunset HDRI, Soldier mid-stride walking across scene
    for _ in 0..30 {
        walker.tick(1.0 / 60.0, player.feet_pos, Some(&walk_collision), &mut walker_model);
    }
    let to_w = walker.torso_position() - player.eye_position();
    player.yaw = to_w.y.atan2(to_w.x);
    player.pitch = (-to_w.z / to_w.truncate().length().max(0.1)).atan().clamp(-0.4, 0.4);
    render_and_save(
        "shot1_sunset_walk.ppm",
        &player,
        &walker,
        &walker_model,
        &user_primitives,
        Some(&walk_collision),
        hdri_settings,
        &mut light_bake,
    );

    // Shot 2: 0.7s later — Soldier further along path + HDRI Sun rotated -140 deg!
    // Sweeps the long sunset shadow from right-foreground to straight left across the sunlit lawn.
    hdri_settings.yaw_deg = -140.0;
    for _ in 0..42 {
        walker.tick(1.0 / 60.0, player.feet_pos, Some(&walk_collision), &mut walker_model);
    }
    let to_w = walker.torso_position() - player.eye_position();
    player.yaw = to_w.y.atan2(to_w.x);
    player.pitch = (-to_w.z / to_w.truncate().length().max(0.1)).atan().clamp(-0.4, 0.4);
    render_and_save(
        "shot2_sunset_stride.ppm",
        &player,
        &walker,
        &walker_model,
        &user_primitives,
        Some(&walk_collision),
        hdri_settings,
        &mut light_bake,
    );

    // Shot 3: Dusk/Night + Player Handheld Flashlight + Thrown Physics Flare!
    hdri_settings.yaw_deg = 0.0;
    hdri_settings.intensity = 0.08; // moody moonlit dusk
    player.flashlight_on = true;
    player.flashlight_intensity = 2.8;
    // Throw a flare toward the ground near the walker
    let aim_flare = (walker.position + Vec3::new(0.0, 0.0, -0.15) - player.eye_position()).normalize();
    flares.intensity = 0.75;
    flares.shoot(player.eye_position(), aim_flare, &mut user_primitives, &mut next_id);
    for _ in 0..30 {
        flares.tick(0.1, &mut user_primitives, &scene_data);
        walker.tick(1.0 / 60.0, player.feet_pos, Some(&walk_collision), &mut walker_model);
    }
    let to_w = walker.torso_position() - player.eye_position();
    player.yaw = to_w.y.atan2(to_w.x);
    player.pitch = (-to_w.z / to_w.truncate().length().max(0.1)).atan().clamp(-0.4, 0.4);
    render_and_save(
        "shot3_night_flashlight_flare.ppm",
        &player,
        &walker,
        &walker_model,
        &user_primitives,
        Some(&walk_collision),
        hdri_settings,
        &mut light_bake,
    );

    // Shot 4: Dark Night + Soldier Carrying Warm Lantern walking back across scene
    flares.clear(&mut user_primitives);
    player.flashlight_on = false;
    hdri_settings.preset = HdriPreset::Sunset;
    hdri_settings.intensity = 0.03; // faint twilight silhouette fill
    walker.carry_lantern = true;
    walker.lantern_intensity = 0.95;
    walker.walk_to(stride_start, false);
    for _ in 0..35 {
        walker.tick(1.0 / 60.0, player.feet_pos, Some(&walk_collision), &mut walker_model);
    }
    let to_w = walker.torso_position() - player.eye_position();
    player.yaw = to_w.y.atan2(to_w.x);
    player.pitch = (-to_w.z / to_w.truncate().length().max(0.1)).atan().clamp(-0.4, 0.4);
    render_and_save(
        "shot4_night_walker_lantern.ppm",
        &player,
        &walker,
        &walker_model,
        &user_primitives,
        Some(&walk_collision),
        hdri_settings,
        &mut light_bake,
    );
}
