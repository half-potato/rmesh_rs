//! GPU + CPU stateless Progressive Delaunay DAG LOD cut evaluator.
//!
//! Writes the exact active Delaunay cut bitmask directly into `SceneBuffers.tet_visibility`
//! before `project_compute_hw`, adding ZERO extra storage buffers to projection or rendering
//! while provably preserving the Empty Circumsphere Theorem on every frame.

use rmesh_data::LodData;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LodParams {
    eye_tau: [f32; 4],
    counts: [u32; 4],
}

pub struct LodCut {
    params_buf: wgpu::Buffer,
    base_mask_buf: wgpu::Buffer,
    pub stats_buf: wgpu::Buffer,
    nodes_pipeline: wgpu::ComputePipeline,
    tets_pipeline: wgpu::ComputePipeline,
    bind_group: wgpu::BindGroup,
    node_dispatch: [u32; 3],
    tet_dispatch: [u32; 3],
    pub base_tet_count: u32,
    pub pool_tet_count: u32,
    pub num_nodes: u32,
    pub num_levels: u32,
    node_words: u32,
    tet_words: u32,
    last_key: Option<([u32; 3], u32)>,
    dirty: bool,
}

impl LodCut {
    pub fn new(
        device: &wgpu::Device,
        lod: &LodData,
        tet_visibility: &wgpu::Buffer,
        pool_tet_count: u32,
    ) -> Self {
        let num_nodes = lod.num_nodes;
        let node_words = num_nodes.div_ceil(32).max(1);
        let tet_words = pool_tet_count.div_ceil(32).max(1);

        let params = LodParams {
            eye_tau: [0.0, 0.0, 0.0, 0.0],
            counts: [num_nodes, pool_tet_count, node_words, tet_words],
        };
        let params_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod_params"),
            contents: bytemuck::bytes_of(&params),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let nodes_bytes: &[u8] = if lod.nodes.is_empty() {
            bytemuck::bytes_of(&[0.0f32; 5])
        } else {
            bytemuck::cast_slice(&lod.nodes)
        };
        let nodes_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod_nodes"),
            contents: nodes_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let collapsed_bits_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lod_collapsed_bits"),
            size: (node_words as u64 * 4).max(16),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let bd_bytes: &[u8] = if lod.tet_bd.is_empty() {
            bytemuck::bytes_of(&[-1i32, -1i32])
        } else {
            bytemuck::cast_slice(&lod.tet_bd)
        };
        let tet_bd_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod_tet_bd"),
            contents: bd_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        let base_mask_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod_base_mask"),
            contents: bytemuck::cast_slice(&vec![0xFFFF_FFFFu32; tet_words as usize]),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });

        let stats_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("lod_stats"),
            contents: bytemuck::cast_slice(&[lod.base_tet_count, 0u32, 0u32, 0u32]),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lod_cut.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/lod_cut.wgsl").into()),
        });

        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lod_cut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pl_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lod_cut_layout"),
            bind_group_layouts: &[&bgl],
            immediate_size: 0,
        });

        let nodes_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eval_lod_nodes"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("eval_lod_nodes"),
            compilation_options: Default::default(),
            cache: None,
        });
        let tets_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("eval_lod_tet_mask"),
            layout: Some(&pl_layout),
            module: &shader,
            entry_point: Some("eval_lod_tet_mask"),
            compilation_options: Default::default(),
            cache: None,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lod_cut_bg"),
            layout: &bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: params_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: nodes_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: collapsed_bits_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: tet_bd_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: base_mask_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: tet_visibility.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: stats_buf.as_entire_binding(),
                },
            ],
        });

        let n_groups = node_words.div_ceil(64).max(1);
        let t_groups = tet_words.div_ceil(64).max(1);

        log::info!(
            "Uploaded Progressive Delaunay LOD: {} base -> {} pool tets, {} nodes ({} levels)",
            lod.base_tet_count,
            pool_tet_count,
            num_nodes,
            lod.num_levels
        );

        Self {
            params_buf,
            base_mask_buf,
            stats_buf,
            nodes_pipeline,
            tets_pipeline,
            bind_group,
            node_dispatch: [n_groups.min(65535), n_groups.div_ceil(65535), 1],
            tet_dispatch: [t_groups.min(65535), t_groups.div_ceil(65535), 1],
            base_tet_count: lod.base_tet_count,
            pool_tet_count,
            num_nodes,
            num_levels: lod.num_levels,
            node_words,
            tet_words,
            last_key: None,
            dirty: true,
        }
    }

    /// Update the pre-LOD visibility mask (PVS / importance mask) and mark dirty.
    pub fn update_base_mask(&mut self, queue: &wgpu::Queue, mask_words: &[u32]) {
        let len = mask_words.len().min(self.tet_words as usize);
        if len > 0 {
            queue.write_buffer(
                &self.base_mask_buf,
                0,
                bytemuck::cast_slice(&mask_words[..len]),
            );
        }
        self.dirty = true;
    }

    /// Force re-evaluation on the next `record` call.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    /// Record the 2-pass GPU LOD cut into `SceneBuffers.tet_visibility`.
    /// Returns `true` if a dispatch was recorded (i.e., eye, tau, or base mask changed).
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        eye: [f32; 3],
        tau: f32,
    ) -> bool {
        let key = (
            [eye[0].to_bits(), eye[1].to_bits(), eye[2].to_bits()],
            tau.to_bits(),
        );
        if !self.dirty && self.last_key == Some(key) {
            return false;
        }
        let params = LodParams {
            eye_tau: [eye[0], eye[1], eye[2], tau],
            counts: [
                self.num_nodes,
                self.pool_tet_count,
                self.node_words,
                self.tet_words,
            ],
        };
        queue.write_buffer(&self.params_buf, 0, bytemuck::bytes_of(&params));
        encoder.clear_buffer(&self.stats_buf, 0, None);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lod_cut_nodes"),
                ..Default::default()
            });
            pass.set_pipeline(&self.nodes_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                self.node_dispatch[0],
                self.node_dispatch[1],
                self.node_dispatch[2],
            );
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("lod_cut_tets"),
                ..Default::default()
            });
            pass.set_pipeline(&self.tets_pipeline);
            pass.set_bind_group(0, &self.bind_group, &[]);
            pass.dispatch_workgroups(
                self.tet_dispatch[0],
                self.tet_dispatch[1],
                self.tet_dispatch[2],
            );
        }

        self.last_key = Some(key);
        self.dirty = false;
        true
    }
}

/// Exact CPU mirror of `lod_cut.wgsl` for `SortMode::Cpu` and GPU parity tests.
/// Returns `(active_tets, collapsed_nodes)` and writes bitpacked `out_mask`.
pub fn eval_lod_cut_cpu(
    lod: &LodData,
    eye: [f32; 3],
    tau: f32,
    base_mask: Option<&[u32]>,
    out_mask: &mut [u32],
) -> (u32, u32) {
    let n_nodes = lod.nodes.len();
    let mut collapsed = vec![false; n_nodes];
    let mut collapsed_cnt = 0u32;
    if tau > 0.0 {
        for (k, node) in lod.nodes.iter().enumerate() {
            let dx = node[0] - eye[0];
            let dy = node[1] - eye[1];
            let dz = node[2] - eye[2];
            let dist = ((dx * dx + dy * dy + dz * dz).sqrt() - node[3]).max(1e-4);
            if (node[4] / dist) < tau {
                collapsed[k] = true;
                collapsed_cnt += 1;
            }
        }
    }

    for w in out_mask.iter_mut() {
        *w = 0;
    }
    let mut active_cnt = 0u32;
    for (t, &[b, d]) in lod.tet_bd.iter().enumerate() {
        let word = t >> 5;
        let bit = 1u32 << (t & 31);
        if let Some(bm) = base_mask {
            if (bm.get(word).copied().unwrap_or(0) & bit) == 0 {
                continue;
            }
        }
        let b_ok = b < 0 || collapsed[b as usize];
        let d_ok = d < 0 || !collapsed[d as usize];
        if b_ok && d_ok {
            out_mask[word] |= bit;
            active_cnt += 1;
        }
    }
    (active_cnt, collapsed_cnt)
}
