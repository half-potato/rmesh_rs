//! Incremental transport baking. Energy materials shade shared vertices per view;
//! legacy assets retain the diffuse cell-color bake.
use rmesh_data::{MaterialBuffers, PbrData, SceneBuffers, SceneData, ShCoeffs};
use rmesh_interact::{Primitive, PrimitiveKind};
use wgpu::util::DeviceExt;

/// User-facing light-baking quality presets for desktop and web menus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BakeQuality {
    /// Real-time lossless relighting (`L4a_exact_noprobes` + probe settle-catchup).
    Exact,
    /// Ultra-fast interactive relighting (`L4f_fargrid_n16_noprobes` + settle-catchup):
    /// 16 exact near-field tet steps handed off to a 128³ 3D far-field density volume.
    Fast,
}

impl BakeQuality {
    pub const ALL: [BakeQuality; 2] = [BakeQuality::Exact, BakeQuality::Fast];

    pub fn label(self) -> &'static str {
        match self {
            BakeQuality::Exact => "Exact",
            BakeQuality::Fast => "Fast",
        }
    }

    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "exact" | "realtime" | "ultra" => Some(BakeQuality::Exact),
            "fast" | "turbo" => Some(BakeQuality::Fast),
            _ => None,
        }
    }

    pub fn to_config(self) -> BakeConfig {
        match self {
            BakeQuality::Exact => BakeConfig::realtime(),
            BakeQuality::Fast => BakeConfig::fast(),
        }
    }
}

/// Configurable light-baking optimization settings for quality/speed presets.
#[derive(Clone, Copy, Debug)]
pub struct BakeConfig {
    /// Max vertices per frame batch (`0` = unlimited / single dispatch). Default: `16384`.
    pub batch_limit: u32,
    /// Enable 3-vertex register carry-over across shared tet faces.
    pub fast_walk: bool,
    /// Optical-depth early termination cutoff (baseline `12.0`).
    pub tau_cutoff: f32,
    /// Maximum tet traversal steps per ray (baseline `4096`).
    pub max_steps: u32,
    /// Enable spotlight cone early-out in energy mode.
    pub cull_cone: bool,
    /// Backface N·L cull threshold in energy mode (`< -1.5` disables).
    pub nl_margin: f32,
    /// Static dead/buried vertex culling via `importance::weight_bound` (`0.0` disables).
    pub importance_thresh: f32,
    /// View-first active vertex set compaction using camera frustum + probe `cell_seen`.
    pub view_cull: bool,
    /// NDC frustum expansion margin for view-first active vertex marking.
    pub view_margin: f32,
    /// Include reflection-probe `cell_seen` cells in view-first active set.
    pub view_include_probes: bool,
    /// 2-pass adaptive Morton-block penumbra refinement stride (`<= 1` disables).
    pub adaptive_stride: u32,
    /// Adaptive neighbor disagreement threshold (default `0.02`).
    pub adaptive_eps: f32,
    /// Enable eroded opaque-shell front-face any-hit early termination.
    pub shell_early_kill: bool,
    /// Shell density alpha threshold (default `0.25`).
    pub shell_alpha: f32,
    /// Shell inward erosion layers (default `3`).
    pub shell_erosion: u32,
    /// 3D density volume resolution for far-field handoff (`0` disables; e.g. `128`).
    pub far_grid_dim: u32,
    /// Exact tet-walk steps before handing off to the 3D far-field density grid.
    pub near_steps: u32,
    /// Return `exp(-tau)` instead of `0.0` when `max_steps` is reached.
    pub soft_step_limit: bool,
    /// Skip reflection-probe diffuse+capture+prefilter refresh on light moves (for ultra-fast drag).
    pub skip_probe_refresh: bool,
}

impl Default for BakeConfig {
    fn default() -> Self {
        Self::realtime()
    }
}

impl BakeConfig {
    /// Real-time lossless relighting default (`L4a_exact_noprobes` + settle-catchup):
    /// single-frame dispatch, 3-vertex register carry-over walk, spotlight cone & N·L culling,
    /// `tau=8.0` cutoff, and reflection-probe refresh deferred while lights are actively moving
    /// (automatically caught up on the first frame the light settles).
    pub fn realtime() -> Self {
        Self {
            batch_limit: 0,
            fast_walk: true,
            tau_cutoff: 8.0,
            max_steps: 4096,
            cull_cone: true,
            nl_margin: -0.25,
            importance_thresh: 0.0,
            view_cull: false,
            view_margin: 1.05,
            view_include_probes: true,
            adaptive_stride: 1,
            adaptive_eps: 0.02,
            shell_early_kill: false,
            shell_alpha: 0.25,
            shell_erosion: 3,
            far_grid_dim: 0,
            near_steps: 16,
            soft_step_limit: false,
            skip_probe_refresh: true,
        }
    }

    /// Ultra-fast interactive preset (`L4f_fargrid_n16_noprobes` + settle-catchup):
    /// 16 exact near-field tet steps + 128³ 3D density volume far-field handoff, `tau=6.0`,
    /// single-frame dispatch, and deferred reflection-probe refresh while moving.
    pub fn fast() -> Self {
        Self {
            tau_cutoff: 6.0,
            far_grid_dim: 128,
            near_steps: 16,
            ..Self::realtime()
        }
    }

    /// Legacy unoptimized baseline (40-batch 16k slicing, scalar walk, `tau=12`, no culling).
    pub fn baseline() -> Self {
        Self {
            batch_limit: 16384,
            fast_walk: false,
            tau_cutoff: 12.0,
            max_steps: 4096,
            cull_cone: false,
            nl_margin: -2.0,
            importance_thresh: 0.0,
            view_cull: false,
            view_margin: 1.05,
            view_include_probes: true,
            adaptive_stride: 1,
            adaptive_eps: 0.02,
            shell_early_kill: false,
            shell_alpha: 0.25,
            shell_erosion: 3,
            far_grid_dim: 0,
            near_steps: 16,
            soft_step_limit: false,
            skip_probe_refresh: false,
        }
    }

    pub fn from_env() -> Self {
        let env_bool = |k| {
            std::env::var(k)
                .ok()
                .map(|v| matches!(v.as_str(), "1" | "true" | "yes" | "on"))
        };
        let mut c = if env_bool("RMESH_BAKE_BASELINE") == Some(true) {
            Self::baseline()
        } else if let Some(q) = std::env::var("RMESH_BAKE_QUALITY")
            .ok()
            .and_then(|v| BakeQuality::from_name(&v))
        {
            q.to_config()
        } else {
            Self::realtime()
        };
        let env_u32 = |k| std::env::var(k).ok().and_then(|v| v.parse::<u32>().ok());
        let env_f32 = |k| std::env::var(k).ok().and_then(|v| v.parse::<f32>().ok());
        if let Some(v) = env_u32("RMESH_BAKE_BATCH") { c.batch_limit = v; }
        if let Some(v) = env_bool("RMESH_BAKE_FAST_WALK") { c.fast_walk = v; }
        if let Some(v) = env_f32("RMESH_BAKE_TAU") { c.tau_cutoff = v; }
        if let Some(v) = env_u32("RMESH_BAKE_MAX_STEPS") { c.max_steps = v; }
        if let Some(v) = env_bool("RMESH_BAKE_CONE") { c.cull_cone = v; }
        if let Some(v) = env_f32("RMESH_BAKE_NL_MARGIN") { c.nl_margin = v; }
        if let Some(v) = env_f32("RMESH_BAKE_IMPORTANCE") { c.importance_thresh = v; }
        if let Some(v) = env_bool("RMESH_BAKE_VIEW_CULL") { c.view_cull = v; }
        if let Some(v) = env_f32("RMESH_BAKE_VIEW_MARGIN") { c.view_margin = v; }
        if let Some(v) = env_bool("RMESH_BAKE_VIEW_PROBES") { c.view_include_probes = v; }
        if let Some(v) = env_u32("RMESH_BAKE_ADAPTIVE_STRIDE") { c.adaptive_stride = v; }
        if let Some(v) = env_f32("RMESH_BAKE_ADAPTIVE_EPS") { c.adaptive_eps = v; }
        if let Some(v) = env_bool("RMESH_BAKE_SHELL_KILL") { c.shell_early_kill = v; }
        if let Some(v) = env_f32("RMESH_BAKE_SHELL_ALPHA") { c.shell_alpha = v; }
        if let Some(v) = env_u32("RMESH_BAKE_SHELL_EROSION") { c.shell_erosion = v; }
        if let Some(v) = env_u32("RMESH_BAKE_FAR_GRID") { c.far_grid_dim = v; }
        if let Some(v) = env_u32("RMESH_BAKE_NEAR_STEPS") { c.near_steps = v; }
        if let Some(v) = env_bool("RMESH_BAKE_SOFT_LIMIT") { c.soft_step_limit = v; }
        if let Some(v) = env_bool("RMESH_BAKE_SKIP_PROBES") { c.skip_probe_refresh = v; }
        c
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Light {
    pub position: [f32; 4],
    pub color: [f32; 4],
    pub direction: [f32; 4],
}

/// Prefix matching `BakeSnapshot` in `energy_vertex.wgsl` and `energy_interval_ft.wgsl` (800 B).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BakeSnapshot {
    offset: u32,
    count: u32,
    lights: u32,
    tet_count: u32,
    control: [u32; 4],
    lamps: [Light; 16],
}
const SNAPSHOT_SIZE: u64 = std::mem::size_of::<BakeSnapshot>() as u64;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    offset: u32,
    count: u32,
    lights: u32,
    tet_count: u32,
    control: [u32; 4],
    lamps: [Light; 16],
    opt0: [u32; 4],
    opt1: [u32; 4],
    grid_min_cell: [f32; 4],
    grid_max_inv: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ViewParams {
    vp: [[f32; 4]; 4],
    counts: [u32; 4],
    margin: [f32; 4],
}

struct ViewCullState {
    params_buf: wgpu::Buffer,
    vert_bits: wgpu::Buffer,
    active_meta: wgpu::Buffer,
    active_counter: wgpu::Buffer,
    indirect_args: wgpu::Buffer,
    _dummy_cell_seen: wgpu::Buffer,
    mark_pipe: wgpu::ComputePipeline,
    compact_pipe: wgpu::ComputePipeline,
    finalize_pipe: wgpu::ComputePipeline,
    bg: wgpu::BindGroup,
    bg_layout: wgpu::BindGroupLayout,
    bake_bg_active: wgpu::BindGroup,
    has_cell_seen: bool,
    last_vp: Option<[[f32; 4]; 4]>,
    vp_dirty: bool,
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
    bake_bgl: wgpu::BindGroupLayout,
    bg: wgpu::BindGroup,
    combine_bg: wgpu::BindGroup,
    params: wgpu::Buffer,
    params_pass2: wgpu::Buffer,
    pending: wgpu::Buffer,
    _irradiance: wgpu::Buffer,
    published_transport: wgpu::Buffer,
    published_snapshot: wgpu::Buffer,
    neighbors: wgpu::Buffer,
    shadow_geometry: wgpu::Buffer,
    vertex_meta: wgpu::Buffer,
    _bake_vertex_meta: Option<wgpu::Buffer>,
    bake_indices_buf: Option<wgpu::Buffer>,
    bake_indices_cpu: Vec<u32>,
    adjacency: Vec<i32>,
    _density_grid_tex: wgpu::Texture,
    density_sampler: wgpu::Sampler,
    density_grid_ready_dim: u32,
    grid_min_cell: [f32; 4],
    grid_max_inv: [f32; 4],
    has_ft_normals: bool,
    view_cull: Option<ViewCullState>,
    cfg: BakeConfig,
    quality: BakeQuality,
    energy: bool,
    cached: Vec<Light>,
    dirty_mask: u32,
    last_did_trace: bool,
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

/// Build a 3-level R16Float 3D density volume for far-field volumetric raymarching:
/// mip 0 = volume-conserving mean density (dim^3), mip 1/2 = max-density pyramid for
/// fast empty-space skipping.
fn build_density_grid_3d(
    device: &wgpu::Device,
    queue: Option<&wgpu::Queue>,
    scene: &SceneData,
    base_tets: usize,
    alphas: &[f32],
    dim: u32,
) -> (wgpu::Texture, [f32; 4], [f32; 4]) {
    let dummy = || {
        let tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("bake_density_grid_dummy"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 4,
            },
            mip_level_count: 3,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D3,
            format: wgpu::TextureFormat::R16Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        (tex, [0.0; 4], [0.0; 4])
    };
    let Some(queue) = queue else { return dummy(); };
    if dim < 8 {
        return dummy();
    }
    let d = dim as usize;
    // Use 2nd..98th percentile of dense vertices so distant background hull tets don't blow up voxel size.
    let mut xs: Vec<f32> = Vec::new();
    let mut ys: Vec<f32> = Vec::new();
    let mut zs: Vec<f32> = Vec::new();
    let mut seen_v = vec![false; scene.vertex_count as usize];
    for (t, ids) in scene.indices[..base_tets * 4].chunks_exact(4).enumerate() {
        if alphas[t] > 0.05 {
            for &vi in ids {
                let u = vi as usize;
                if !seen_v[u] {
                    seen_v[u] = true;
                    xs.push(scene.vertices[3 * u]);
                    ys.push(scene.vertices[3 * u + 1]);
                    zs.push(scene.vertices[3 * u + 2]);
                }
            }
        }
    }
    if xs.is_empty() {
        return dummy();
    }
    xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    ys.sort_by(|a, b| a.partial_cmp(b).unwrap());
    zs.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p_lo = xs.len() / 50;
    let p_hi = (xs.len() - 1).saturating_sub(p_lo);
    let mut lo = glam::Vec3::new(xs[p_lo], ys[p_lo], zs[p_lo]);
    let mut hi = glam::Vec3::new(xs[p_hi], ys[p_hi], zs[p_hi]);
    let ext = (hi - lo).max(glam::Vec3::splat(1e-3));
    let pad = ext * (2.0 / d as f32);
    lo -= pad;
    hi += pad;
    let extent = hi - lo;
    let inv_ext = glam::Vec3::ONE / extent;
    let voxel_size = extent.x.max(extent.y).max(extent.z) / d as f32;
    let cell_vol = (extent.x / d as f32) * (extent.y / d as f32) * (extent.z / d as f32);

    // Parallel atomic-free reduction via thread-local or simple chunked accumulation.
    let n_vox = d * d * d;
    let mut mass = vec![0.0f32; n_vox];
    let df = d as f32;
    let point_in_tet = |a: glam::Vec3, b: glam::Vec3, c: glam::Vec3, dv: glam::Vec3, p: glam::Vec3| -> bool {
        let e1 = b - a;
        let e2 = c - a;
        let e3 = dv - a;
        let det = e1.dot(e2.cross(e3));
        if det.abs() < 1e-25 {
            return false;
        }
        let v = p - a;
        let inv = 1.0 / det;
        let w0 = v.dot(e2.cross(e3)) * inv;
        let w1 = v.dot(e3.cross(e1)) * inv;
        let w2 = v.dot(e1.cross(e2)) * inv;
        w0 >= -1e-4 && w1 >= -1e-4 && w2 >= -1e-4 && (w0 + w1 + w2) <= 1.0001
    };

    for t in 0..base_tets {
        let rho = scene.densities[t];
        if rho <= 1e-6 {
            continue;
        }
        let ids = &scene.indices[t * 4..t * 4 + 4];
        let v = |k: usize| {
            let b = ids[k] as usize * 3;
            glam::Vec3::new(scene.vertices[b], scene.vertices[b + 1], scene.vertices[b + 2])
        };
        let (v0, v1, v2, v3) = (v(0), v(1), v(2), v(3));
        let t_lo = v0.min(v1).min(v2).min(v3);
        let t_hi = v0.max(v1).max(v2).max(v3);
        if t_hi.x < lo.x || t_lo.x > hi.x || t_hi.y < lo.y || t_lo.y > hi.y || t_hi.z < lo.z || t_lo.z > hi.z {
            continue;
        }
        let c0 = ((t_lo - lo) * inv_ext * df).floor();
        let c1 = ((t_hi - lo) * inv_ext * df).floor();
        let x0 = (c0.x as isize).clamp(0, d as isize - 1) as usize;
        let y0 = (c0.y as isize).clamp(0, d as isize - 1) as usize;
        let z0 = (c0.z as isize).clamp(0, d as isize - 1) as usize;
        let x1 = (c1.x as isize).clamp(0, d as isize - 1) as usize;
        let y1 = (c1.y as isize).clamp(0, d as isize - 1) as usize;
        let z1 = (c1.z as isize).clamp(0, d as isize - 1) as usize;
        let vol = (v1 - v0).dot((v2 - v0).cross(v3 - v0)).abs() / 6.0;
        let count = (x1 - x0 + 1) * (y1 - y0 + 1) * (z1 - z0 + 1);
        if count == 1 {
            mass[(z0 * d + y0) * d + x0] += vol * rho;
        } else if count <= 512 {
            let mut hits = 0usize;
            for z in z0..=z1 {
                let pz = lo.z + (z as f32 + 0.5) * extent.z / df;
                for y in y0..=y1 {
                    let py = lo.y + (y as f32 + 0.5) * extent.y / df;
                    for x in x0..=x1 {
                        let px = lo.x + (x as f32 + 0.5) * extent.x / df;
                        if point_in_tet(v0, v1, v2, v3, glam::Vec3::new(px, py, pz)) {
                            mass[(z * d + y) * d + x] += cell_vol * rho;
                            hits += 1;
                        }
                    }
                }
            }
            if hits == 0 {
                // Small sliver straddling voxel boundaries: deposit volume-conserving mass at centroid.
                let cent = (v0 + v1 + v2 + v3) * 0.25;
                let cc = ((cent - lo) * inv_ext * df).floor();
                let cx = (cc.x as isize).clamp(0, d as isize - 1) as usize;
                let cy = (cc.y as isize).clamp(0, d as isize - 1) as usize;
                let cz = (cc.z as isize).clamp(0, d as isize - 1) as usize;
                mass[(cz * d + cy) * d + cx] += vol * rho;
            }
        }
    }

    let inv_cell_vol = 1.0 / cell_vol.max(1e-20);
    let mip0: Vec<f32> = mass.iter().map(|&m| (m * inv_cell_vol).min(65000.0)).collect();
    let max_pool = |src: &[f32], sd: usize| -> Vec<f32> {
        let nd = sd / 2;
        let mut dst = vec![0.0f32; nd * nd * nd];
        for z in 0..nd {
            for y in 0..nd {
                for x in 0..nd {
                    let mut mx = 0.0f32;
                    for dz in 0..2 {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                mx = mx.max(src[((2 * z + dz) * sd + (2 * y + dy)) * sd + (2 * x + dx)]);
                            }
                        }
                    }
                    dst[(z * nd + y) * nd + x] = mx;
                }
            }
        }
        dst
    };
    let mip1 = max_pool(&mip0, d);
    let mip2 = max_pool(&mip1, d / 2);

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("bake_density_grid_3d"),
        size: wgpu::Extent3d {
            width: dim,
            height: dim,
            depth_or_array_layers: dim,
        },
        mip_level_count: 3,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::R16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, (data, ld)) in [(&mip0, dim), (&mip1, dim / 2), (&mip2, dim / 4)]
        .into_iter()
        .enumerate()
    {
        let f16_data: Vec<u16> = data.iter().map(|&v| half::f16::from_f32(v).to_bits()).collect();
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::cast_slice(&f16_data),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(ld * 2),
                rows_per_image: Some(ld),
            },
            wgpu::Extent3d {
                width: ld,
                height: ld,
                depth_or_array_layers: ld,
            },
        );
    }
    (
        tex,
        [lo.x, lo.y, lo.z, voxel_size],
        [inv_ext.x, inv_ext.y, inv_ext.z, dim as f32],
    )
}

impl DiffuseBake {
    pub fn new(
        device: &wgpu::Device,
        scene: &SceneData,
        sh: &ShCoeffs,
        pbr: Option<&PbrData>,
        buffers: &SceneBuffers,
    ) -> Self {
        Self::new_with_config(device, None, scene, sh, pbr, buffers, BakeConfig::default())
    }

    pub fn new_with_config(
        device: &wgpu::Device,
        queue: Option<&wgpu::Queue>,
        scene: &SceneData,
        sh: &ShCoeffs,
        pbr: Option<&PbrData>,
        buffers: &SceneBuffers,
        mut cfg: BakeConfig,
    ) -> Self {
        let now = web_time::Instant::now();
        let energy = pbr.is_some_and(|p| !p.energy_material.is_empty());
        // Protect normal-mapped faces across the geometric terminator from N·L culling
        // unless the caller explicitly pinned RMESH_BAKE_NL_MARGIN.
        let has_ft_normals = pbr.is_some_and(|p| {
            p.face_textures
                .as_ref()
                .is_some_and(|ft| !ft.normal_dn8.is_empty())
        });
        if has_ft_normals
            && cfg.nl_margin >= 0.0
            && std::env::var_os("RMESH_BAKE_NL_MARGIN").is_none()
        {
            cfg.nl_margin = -0.25;
        }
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

        // Compute per-tet alphas once if needed by importance culling, shell early-kill, or far grid.
        let need_alphas = cfg.importance_thresh > 0.0 || cfg.shell_early_kill || cfg.far_grid_dim > 0;
        let alphas = if need_alphas {
            crate::flare::tet_alphas(
                &scene.vertices,
                &scene.indices[..base_tets * 4],
                &scene.densities[..base_tets],
                base_tets,
            )
        } else {
            Vec::new()
        };

        // Optional static importance compaction: omit vertices whose incident tets are ALL
        // culled by importance::weight_bound (deep opaque interior or zero-density only).
        let bake_meta_vec: Option<Vec<[u32; 4]>> = if cfg.importance_thresh > 0.0 {
            let max_od = crate::importance::tet_max_od(
                &scene.vertices,
                &scene.indices[..base_tets * 4],
                &scene.densities[..base_tets],
                base_tets,
            );
            let w_bound = crate::importance::weight_bound(&adjacency, &alphas, &max_od, base_tets);
            let mut vert_alive = vec![false; scene.vertex_count as usize];
            for (t, ids) in scene.indices[..base_tets * 4].chunks_exact(4).enumerate() {
                if w_bound[t] >= cfg.importance_thresh {
                    for &v in ids {
                        vert_alive[v as usize] = true;
                    }
                }
            }
            let filtered: Vec<[u32; 4]> = meta
                .iter()
                .copied()
                .filter(|m| vert_alive[m[2] as usize])
                .collect();
            log::info!(
                "Importance vertex cull (thresh={}): kept {}/{} ({:.1}%)",
                cfg.importance_thresh,
                filtered.len(),
                meta.len(),
                100.0 * filtered.len() as f32 / meta.len().max(1) as f32
            );
            Some(filtered)
        } else {
            None
        };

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
        // Optional eroded opaque-shell BVH appended right after the boundary BVH (0 extra bindings).
        if cfg.shell_early_kill {
            let shell_faces = crate::flare::extract_boundary_faces_adj(
                &adjacency,
                &alphas,
                base_tets,
                cfg.shell_alpha,
                cfg.shell_erosion,
            );
            if !shell_faces.is_empty() {
                let shell_bvh = rmesh_raytrace::build_face_list_bvh_sah(
                    &scene.vertices,
                    trace_indices,
                    &shell_faces,
                );
                let shell_vec4_offset = (packed.len() / 4) as u32;
                packed[1] = shell_vec4_offset;
                packed[2] = shell_bvh.nodes.len() as u32;
                packed.extend_from_slice(bytemuck::cast_slice(&shell_bvh.nodes));
                packed.extend_from_slice(&shell_bvh.boundary_faces);
                while packed.len() % 4 != 0 {
                    packed.push(0);
                }
                log::info!(
                    "Light bake eroded shell BVH: {} faces, {} nodes (alpha={}, erosion={})",
                    shell_bvh.boundary_faces.len(),
                    shell_bvh.nodes.len(),
                    cfg.shell_alpha,
                    cfg.shell_erosion
                );
            }
        }
        let shadow_geometry = upload("bake_shadow_geometry", bytemuck::cast_slice(&packed));
        let shadow_epsilon = ((glam::Vec3::from_array(hi)-glam::Vec3::from_array(lo)).length()*1e-7).max(1e-7);
        let vertex_meta = upload("bake_vertex_meta", bytemuck::cast_slice(&meta));
        let bake_count = bake_meta_vec.as_ref().map_or(scene.vertex_count, |v| v.len() as u32);
        let bake_vertex_meta = bake_meta_vec.as_ref().map(|v| {
            let slice: &[[u32; 4]] = if v.is_empty() { &[[u32::MAX, 0, 0, 0]] } else { v.as_slice() };
            upload("bake_vertex_meta_filtered", bytemuck::cast_slice(slice))
        });
        let neighbors = upload("bake_neighbors", bytemuck::cast_slice(&trace_adjacency));
        let bake_indices_buf = need_bake_indices.then(|| upload("bake_indices", bytemuck::cast_slice(trace_indices)));
        let albedo = upload("bake_albedo", if energy { bytemuck::bytes_of(&[0f32;4]) } else { bytemuck::cast_slice(&material) });

        let (density_grid_tex, grid_min_cell, grid_max_inv) =
            build_density_grid_3d(device, queue, scene, base_tets, &alphas, cfg.far_grid_dim);
        let density_grid_view = density_grid_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let density_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bake_density_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let params = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_params"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let params_pass2 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("bake_params_pass2"),
            size: std::mem::size_of::<Params>() as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let published_transport = device.create_buffer(&wgpu::BufferDescriptor {
            label:Some("completed light transport"),size:if energy {irradiance.size()} else {16},
            usage:wgpu::BufferUsages::STORAGE|wgpu::BufferUsages::COPY_DST|wgpu::BufferUsages::COPY_SRC,mapped_at_creation:false,
        });
        let published_snapshot = device.create_buffer(&wgpu::BufferDescriptor {
            label:Some("completed light snapshot"),size:SNAPSHOT_SIZE,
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
        let trace_indices_ref = bake_indices_buf.as_ref().unwrap_or(&buffers.indices);
        let bake_meta_ref = bake_vertex_meta.as_ref().unwrap_or(&vertex_meta);

        let make_bake_bgl = || {
            let mut entries: Vec<wgpu::BindGroupLayoutEntry> = [0u32, 1, 2, 3, 4, 6, 8, 9, 10]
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
                .collect();
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            });
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            });
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bake"),
                entries: &entries,
            })
        };
        let bake_bgl = make_bake_bgl();
        let bake_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bake"),
            bind_group_layouts: &[&bake_bgl],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("bake"),
            layout: Some(&bake_pl),
            module: &shader,
            entry_point: Some("bake"),
            compilation_options: Default::default(),
            cache: None,
        });
        let make_bake_bg = |meta_buf: &wgpu::Buffer| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bake"),
                layout: &bake_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buffers.vertices.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: trace_indices_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: buffers.densities.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: neighbors.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: irradiance.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: buffers.vertex_normals.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 9, resource: meta_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: shadow_geometry.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&density_grid_view) },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&density_sampler) },
                ],
            })
        };
        let bg = make_bake_bg(bake_meta_ref);

        let (combine, combine_bg) = {
            let bindings = [0u32, 2, 5, 6, 7];
            let entries: Vec<_> = bindings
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
                .collect();
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("combine"),
                entries: &entries,
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("combine"),
                bind_group_layouts: &[&layout],
                immediate_size: 0,
            });
            let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("combine"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("combine"),
                compilation_options: Default::default(),
                cache: None,
            });
            let cbg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("combine"),
                layout: &layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buffers.indices.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: albedo.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: irradiance.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: pending.as_entire_binding() },
                ],
            });
            (pipe, cbg)
        };

        // Optional Layer 2A: GPU view-first active vertex set compaction.
        let view_cull = if cfg.view_cull {
            let vc_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("bake_active_verts"),
                source: wgpu::ShaderSource::Wgsl(include_str!("wgsl/bake_active_verts.wgsl").into()),
            });
            let params_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_view_params"),
                size: std::mem::size_of::<ViewParams>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let vert_bits = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_active_vert_bits"),
                size: (scene.vertex_count.div_ceil(32) as u64 * 4).max(16),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let active_meta = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_active_meta"),
                size: ((bake_count as u64 + 1) * 16).max(32),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let active_counter = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_active_counter"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let indirect_args = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_active_indirect"),
                size: 32,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT,
                mapped_at_creation: false,
            });
            let dummy_cell_seen = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("bake_dummy_cell_seen"),
                size: 16,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let ro = |b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let rw = |b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            };
            let bg_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("bake_view_cull_bgl"),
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
                    ro(1), ro(2), ro(3), rw(4), rw(5), rw(6), ro(7), rw(8),
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("bake_view_cull_pl"),
                bind_group_layouts: &[&bg_layout],
                immediate_size: 0,
            });
            let mk = |entry| {
                device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some(entry),
                    layout: Some(&pl),
                    module: &vc_shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    cache: None,
                })
            };
            let mark_pipe = mk("mark_visible_verts");
            let compact_pipe = mk("compact_active_verts");
            let finalize_pipe = mk("finalize_active_dispatch");
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bake_view_cull_bg"),
                layout: &bg_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: buffers.vertices.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buffers.indices.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: bake_meta_ref.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: vert_bits.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: active_meta.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: active_counter.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 7, resource: dummy_cell_seen.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: indirect_args.as_entire_binding() },
                ],
            });
            let bake_bg_active = make_bake_bg(&active_meta);
            Some(ViewCullState {
                params_buf,
                vert_bits,
                active_meta,
                active_counter,
                indirect_args,
                _dummy_cell_seen: dummy_cell_seen,
                mark_pipe,
                compact_pipe,
                finalize_pipe,
                bg,
                bg_layout,
                bake_bg_active,
                has_cell_seen: false,
                last_vp: None,
                vp_dirty: false,
            })
        } else {
            None
        };

        log::info!(
            "Light bake geometry prepared in {:.2}s (bake_verts={}/{})",
            now.elapsed().as_secs_f32(),
            bake_count,
            scene.vertex_count
        );
        let density_grid_ready_dim = if queue.is_some() && cfg.far_grid_dim >= 8 {
            cfg.far_grid_dim
        } else {
            0
        };
        let quality = if cfg.far_grid_dim > 0 {
            BakeQuality::Fast
        } else {
            BakeQuality::Exact
        };
        Self {
            pipeline,
            combine,
            bake_bgl,
            bg,
            combine_bg,
            params,
            params_pass2,
            pending,
            _irradiance: irradiance,
            published_transport,
            published_snapshot,
            neighbors,
            shadow_geometry,
            vertex_meta,
            _bake_vertex_meta: bake_vertex_meta,
            bake_indices_buf,
            bake_indices_cpu,
            adjacency,
            _density_grid_tex: density_grid_tex,
            density_sampler,
            density_grid_ready_dim,
            grid_min_cell,
            grid_max_inv,
            has_ft_normals,
            view_cull,
            cfg,
            quality,
            energy,
            cached: Vec::new(),
            dirty_mask: 0xffff,
            last_did_trace: false,
            offset: 0,
            count: bake_count,
            tet_count: active_tets as u32,
            initialized: false,
            generation: 0,
            started: web_time::Instant::now(),
            shadow_epsilon,
        }
    }

    pub(crate) fn attach_cell_seen(
        &mut self,
        device: &wgpu::Device,
        buffers: &SceneBuffers,
        cell_seen: &wgpu::Buffer,
    ) {
        let Some(vc) = self.view_cull.as_mut() else { return; };
        let bake_meta_ref = self._bake_vertex_meta.as_ref().unwrap_or(&self.vertex_meta);
        vc.bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bake_view_cull_bg_probes"),
            layout: &vc.bg_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: vc.params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: buffers.vertices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: buffers.indices.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: bake_meta_ref.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: vc.vert_bits.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: vc.active_meta.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 6, resource: vc.active_counter.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: cell_seen.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 8, resource: vc.indirect_args.as_entire_binding() },
            ],
        });
        vc.has_cell_seen = true;
    }

    pub fn set_view_proj(&mut self, vp: [[f32; 4]; 4]) {
        if let Some(vc) = self.view_cull.as_mut() {
            if vc.last_vp != Some(vp) {
                vc.last_vp = Some(vp);
                vc.vp_dirty = true;
            }
        }
    }

    pub fn quality(&self) -> BakeQuality {
        self.quality
    }

    pub fn set_quality(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        buffers: &SceneBuffers,
        quality: BakeQuality,
    ) {
        if self.quality == quality {
            return;
        }
        let mut cfg = quality.to_config();
        if self.has_ft_normals && cfg.nl_margin >= 0.0 {
            cfg.nl_margin = -0.25;
        }
        if cfg.far_grid_dim >= 8 && self.density_grid_ready_dim != cfg.far_grid_dim {
            let base_tets = self.tet_count as usize;
            let alphas = crate::flare::tet_alphas(
                &scene.vertices,
                &scene.indices[..base_tets * 4],
                &scene.densities[..base_tets],
                base_tets,
            );
            let (tex, min_cell, max_inv) = build_density_grid_3d(
                device,
                Some(queue),
                scene,
                base_tets,
                &alphas,
                cfg.far_grid_dim,
            );
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let trace_indices_ref = self.bake_indices_buf.as_ref().unwrap_or(&buffers.indices);
            let bake_meta_ref = self._bake_vertex_meta.as_ref().unwrap_or(&self.vertex_meta);
            let rebind = |meta_buf: &wgpu::Buffer| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("bake"),
                    layout: &self.bake_bgl,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: self.params.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 1, resource: buffers.vertices.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 2, resource: trace_indices_ref.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 3, resource: buffers.densities.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 4, resource: self.neighbors.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 6, resource: self._irradiance.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 8, resource: buffers.vertex_normals.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 9, resource: meta_buf.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 10, resource: self.shadow_geometry.as_entire_binding() },
                        wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&view) },
                        wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::Sampler(&self.density_sampler) },
                    ],
                })
            };
            self.bg = rebind(bake_meta_ref);
            if let Some(vc) = self.view_cull.as_mut() {
                vc.bake_bg_active = rebind(&vc.active_meta);
            }
            self._density_grid_tex = tex;
            self.grid_min_cell = min_cell;
            self.grid_max_inv = max_inv;
            self.density_grid_ready_dim = cfg.far_grid_dim;
        }
        self.cfg = cfg;
        self.quality = quality;
        self.invalidate();
        log::info!("Switched light bake quality to {}", quality.label());
    }

    pub fn invalidate(&mut self) {
        self.initialized = false;
        self.dirty_mask = 0xffff;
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
        let limit = if self.cfg.batch_limit == 0 {
            self.count.max(1)
        } else {
            self.cfg.batch_limit
        };
        self.record_batch(queue, encoder, material, primitives, limit);
    }

    fn record_batch(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers,
        primitives: &[Primitive],
        batch_limit: u32,
    ) {
        self.last_did_trace = false;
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
        let vp_changed = self.view_cull.as_ref().is_some_and(|vc| vc.vp_dirty && vc.last_vp.is_some());
        // A single light's transport is independent of its RGB/intensity.
        // Keep an in-flight snapshot fixed, including its color/intensity.
        let reuse_transport = self.ready()
            && !vp_changed
            && (self.energy || lights.len() == 1)
            && lights.len() == self.cached.len()
            && lights.iter().zip(&self.cached).all(|(a,b)|a.position==b.position && a.direction==b.direction);
        let recolor = reuse_transport && lights != self.cached;
        if recolor {
            self.cached = lights.clone();
        }
        // Moving/fading lights must not starve an incremental bake. Finish
        // this snapshot, then sample the newest lights on the following frame.
        if !self.initialized || (self.ready() && (lights != self.cached || vp_changed)) {
            let mut dmask = 0xffffu32;
            if self.initialized && self.energy && !vp_changed && lights.len() == self.cached.len() {
                let mut m = 0u32;
                for (li, (a, b)) in lights.iter().zip(&self.cached).enumerate() {
                    if a.position != b.position || a.direction != b.direction {
                        m |= 1u32 << li;
                    }
                }
                if m != 0 {
                    dmask = m;
                }
            }
            self.dirty_mask = dmask;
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

        let use_view_cull = self
            .view_cull
            .as_ref()
            .is_some_and(|vc| vc.last_vp.is_some());
        let use_adaptive = self.energy && self.cfg.adaptive_stride > 1;
        let flags = u32::from(self.cfg.fast_walk)
            | (u32::from(self.cfg.cull_cone) << 1)
            | (u32::from(self.cfg.shell_early_kill) << 2)
            | (u32::from(self.cfg.far_grid_dim > 0) << 3)
            | (u32::from(use_view_cull) << 4)
            | (u32::from(self.cfg.soft_step_limit) << 5);

        let mut p = Params {
            offset: if use_view_cull { 0 } else { self.offset },
            count: self.count,
            lights: self.cached.len() as u32,
            tet_count: self.tet_count,
            control: [
                self.shadow_epsilon.to_bits(),
                self.cfg.max_steps,
                u32::from(self.energy),
                self.cfg.tau_cutoff.to_bits(),
            ],
            lamps: [Light::default(); 16],
            opt0: [
                flags,
                self.cfg.nl_margin.to_bits(),
                self.dirty_mask,
                self.cfg.adaptive_stride.max(1),
            ],
            opt1: [
                if use_adaptive { 1 } else { 0 },
                self.cfg.adaptive_eps.to_bits(),
                self.cfg.near_steps,
                0,
            ],
            grid_min_cell: self.grid_min_cell,
            grid_max_inv: self.grid_max_inv,
        };
        p.lamps[..self.cached.len()].copy_from_slice(&self.cached);
        queue.write_buffer(&self.params, 0, bytemuck::bytes_of(&p));

        if !recolor && use_view_cull {
            self.last_did_trace = true;
            // View-first active-set compaction + single-frame dispatch over visible (+ probe) vertices.
            let vc = self.view_cull.as_mut().unwrap();
            let vp = vc.last_vp.unwrap();
            vc.vp_dirty = false;
            let include_probes = u32::from(self.cfg.view_include_probes && vc.has_cell_seen);
            let vp_u = ViewParams {
                vp,
                counts: [
                    self.tet_count,
                    self.count,
                    self.cfg.adaptive_stride.max(1),
                    include_probes,
                ],
                margin: [self.cfg.view_margin, 0.0, 0.0, 0.0],
            };
            queue.write_buffer(&vc.params_buf, 0, bytemuck::bytes_of(&vp_u));
            encoder.clear_buffer(&vc.vert_bits, 0, None);
            encoder.clear_buffer(&vc.active_counter, 0, None);
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bake view-cull active verts"),
                    ..Default::default()
                });
                pass.set_bind_group(0, &vc.bg, &[]);
                pass.set_pipeline(&vc.mark_pipe);
                let tg = self.tet_count.div_ceil(64);
                pass.dispatch_workgroups(tg.min(65535), tg.div_ceil(65535), 1);
                pass.set_pipeline(&vc.compact_pipe);
                let mg = self.count.div_ceil(64);
                pass.dispatch_workgroups(mg.min(65535), mg.div_ceil(65535), 1);
                pass.set_pipeline(&vc.finalize_pipe);
                pass.dispatch_workgroups(1, 1, 1);
            }
            if use_adaptive {
                let mut p2 = p;
                p2.opt1[0] = 2;
                queue.write_buffer(&self.params_pass2, 0, bytemuck::bytes_of(&p2));
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bake adaptive coarse (active)"),
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &vc.bake_bg_active, &[]);
                    pass.dispatch_workgroups_indirect(&vc.indirect_args, 16);
                }
                encoder.copy_buffer_to_buffer(
                    &self.params_pass2,
                    0,
                    &self.params,
                    0,
                    std::mem::size_of::<Params>() as u64,
                );
                {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bake adaptive refine (active)"),
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &vc.bake_bg_active, &[]);
                    pass.dispatch_workgroups_indirect(&vc.indirect_args, 0);
                }
            } else {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("bake lighting (active)"),
                    ..Default::default()
                });
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &vc.bake_bg_active, &[]);
                pass.dispatch_workgroups_indirect(&vc.indirect_args, 0);
            }
            self.offset = self.count;
        } else if !recolor {
            let batch = (self.count - self.offset).min(batch_limit);
            if batch > 0 {
                self.last_did_trace = true;
                if use_adaptive {
                    let stride = self.cfg.adaptive_stride.max(1);
                    let mut p2 = p;
                    p2.opt1[0] = 2;
                    queue.write_buffer(&self.params_pass2, 0, bytemuck::bytes_of(&p2));
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bake adaptive coarse"),
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.pipeline);
                        pass.set_bind_group(0, &self.bg, &[]);
                        let n_coarse = batch.div_ceil(stride);
                        let cg = n_coarse.div_ceil(64);
                        pass.dispatch_workgroups(cg.min(65535), cg.div_ceil(65535), 1);
                    }
                    encoder.copy_buffer_to_buffer(
                        &self.params_pass2,
                        0,
                        &self.params,
                        0,
                        std::mem::size_of::<Params>() as u64,
                    );
                    {
                        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("bake adaptive refine"),
                            ..Default::default()
                        });
                        pass.set_pipeline(&self.pipeline);
                        pass.set_bind_group(0, &self.bg, &[]);
                        let rg = batch.div_ceil(64);
                        pass.dispatch_workgroups(rg.min(65535), rg.div_ceil(65535), 1);
                    }
                } else {
                    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("bake lighting batch"),
                        ..Default::default()
                    });
                    pass.set_pipeline(&self.pipeline);
                    pass.set_bind_group(0, &self.bg, &[]);
                    let g = batch.div_ceil(64);
                    pass.dispatch_workgroups(g.min(65535), g.div_ceil(65535), 1);
                }
            }
            self.offset += batch;
        }
        if self.offset == self.count {
            if self.energy {
                if !recolor { encoder.copy_buffer_to_buffer(&self._irradiance,0,&self.published_transport,0,self._irradiance.size()); }
                encoder.copy_buffer_to_buffer(&self.params,0,&self.published_snapshot,0,SNAPSHOT_SIZE);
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
        let brighter=run(&mut bake,[0.,0.,3.],&[light.clone()]);
        for (a,b) in first.iter().zip(&brighter) {for c in 0..3 {assert!((2.*a[c]-b[c]).abs()<1e-4);}}
        assert!(run(&mut bake,[0.,0.,3.],&[]).iter().flatten().all(|x|*x==0.));
        // Moving a light under default realtime config defers probe refresh while dragging,
        // then automatically catches probes up on the first stationary frame.
        light.transform.position = glam::Vec3::new(0., 0., 3.);
        let _ = run(&mut bake, [0., 0., 3.], &[light.clone()]);
        light.transform.position.x += 1.0;
        let _ = run(&mut bake, [0., 0., 3.], &[light.clone()]);
        assert!(bake.forward.as_ref().unwrap().probes_stale);
        let _ = run(&mut bake, [0., 0., 3.], &[light]);
        assert!(!bake.forward.as_ref().unwrap().probes_stale);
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
            geom_normals:vec![0.,0.,-1.].repeat(4),render_min_t:None,empty_indices:vec![],face_textures:None,lod:None,env_feature:vec![],vertex_normals:vec![],tone_curve:vec![],metallic:vec![],f0_dielectric:vec![]};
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
        let snapshot=read_buffer::<BakeSnapshot>(&device,&queue,&bake.inner.published_snapshot,1)[0];
        assert_eq!(snapshot.lamps[0].color,a.color.unwrap());
        assert_eq!(snapshot.lamps[1].color,b.color.unwrap());
        a.transform.position.x+=1.;
        for batch in 0..2 {
            let mut encoder=device.create_command_encoder(&Default::default());
            bake.inner.record_batch(&queue,&mut encoder,&material,&[a.clone(),b.clone()],2);
            queue.submit([encoder.finish()]);
            let transport=read_buffer::<f32>(&device,&queue,&bake.inner.published_transport,64);
            let published=read_buffer::<BakeSnapshot>(&device,&queue,&bake.inner.published_snapshot,1)[0];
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
            opt0: [0; 4], opt1: [0; 4], grid_min_cell: [0.0; 4], grid_max_inv: [0.0; 4],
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
        // Also verify fast_walk (3-vertex register carry-over) matches on shared-face & BVH entry.
        let fast_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fast_walk_regression"),
            source: wgpu::ShaderSource::Wgsl(format!("{}\n{}\n{}\n{}",
                include_str!("wgsl/bake_visibility.wgsl"),
                include_str!("wgsl/shadow_visibility.wgsl"),
                include_str!("wgsl/light_bake.wgsl"),
                r#"@compute @workgroup_size(1) fn fast_test() {
                    irradiance[0] = vec4f(visibility_opt(vec3f(0.0), vec3f(1.0,0.0,0.0), 1.0, 0));
                    irradiance[1] = vec4f(visibility_opt(vec3f(-0.0001,0.0,0.0), vec3f(1.0,0.0,0.0), 1.0001, 0));
                    irradiance[2] = vec4f(visibility_opt(vec3f(-2.0,0.0,0.0), vec3f(1.0,0.0,0.0), 3.0, -1));
                }"#).into()),
        });
        let fast_pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None, layout: Some(&layout), module: &fast_shader, entry_point: Some("fast_test"),
            compilation_options: Default::default(), cache: None,
        });
        queue.write_buffer(&bake.params, 0, bytemuck::bytes_of(&Params {
            offset: 0, count: 5, lights: 0, tet_count: 2,
            control: [bake.shadow_epsilon.to_bits(), 4096, 0, 8.0f32.to_bits()],
            lamps: [Light::default(); 16],
            opt0: [1, (-2.0f32).to_bits(), 0xffff, 1],
            opt1: [0; 4], grid_min_cell: [0.0; 4], grid_max_inv: [0.0; 4],
        }));
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&Default::default());
            pass.set_pipeline(&fast_pipe); pass.set_bind_group(0, &bake.bg, &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        queue.submit([encoder.finish()]);
        let fast_res = read_buffer::<f32>(&device, &queue, &bake._irradiance, 12);
        assert!((fast_res[0] - expected).abs() < 1e-5, "fast_walk shared face: {fast_res:?}");
        assert!((fast_res[4] - expected).abs() < 1e-5, "fast_walk inset: {fast_res:?}");
        assert!((fast_res[8] - expected).abs() < 1e-5, "fast_walk BVH entry: {fast_res:?}");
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
            opt0: [0; 4], opt1: [0; 4], grid_min_cell: [0.0; 4], grid_max_inv: [0.0; 4],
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
        Self::new_with_config(device, queue, scene, sh, pbr, buffers, BakeConfig::from_env())
    }
    pub fn new_with_config(device: &wgpu::Device, queue: &wgpu::Queue, scene: &SceneData,
        sh: &ShCoeffs, pbr: Option<&PbrData>, buffers: &SceneBuffers, cfg: BakeConfig) -> Self {
        let mut inner=DiffuseBake::new_with_config(device,Some(queue),scene,sh,pbr,buffers,cfg);
        let forward=pbr.filter(|p|!p.energy_material.is_empty()).map(|p|
            crate::energy_forward::EnergyForward::new(
                device,queue,scene,p,buffers,
                &inner.published_transport,&inner.published_snapshot,
                &inner.neighbors,&inner.shadow_geometry,&inner.vertex_meta,
                inner.bake_indices_buf.as_ref().unwrap_or(&buffers.indices),
                if inner.bake_indices_cpu.is_empty() { &scene.indices } else { &inner.bake_indices_cpu },
                &inner.adjacency,
            ));
        if let Some(ref f) = forward {
            inner.attach_cell_seen(device, buffers, &f.cell_seen);
        }
        Self {inner,forward,generation:0}
    }
    pub fn set_view_proj(&mut self, vp: [[f32; 4]; 4]) {
        self.inner.set_view_proj(vp);
    }
    pub fn config(&self) -> BakeConfig { self.inner.cfg }
    pub fn quality(&self) -> BakeQuality { self.inner.quality() }
    pub fn set_quality(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        scene: &SceneData,
        buffers: &SceneBuffers,
        quality: BakeQuality,
    ) {
        self.inner.set_quality(device, queue, scene, buffers, quality);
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
    pub fn hdri_pbr_resources(
        &self,
    ) -> Option<(&wgpu::TextureView, &wgpu::TextureView, &wgpu::Sampler)> {
        self.forward
            .as_ref()
            .map(|f| (&f.hdri.env_cube_view, &f.hdri.irradiance_cube_view, &f.hdri.env_sampler))
    }
    pub fn invalidate(&mut self) { self.inner.invalidate(); if let Some(forward)=&mut self.forward {forward.invalidate();} }
    pub fn ready(&self) -> bool { self.inner.ready() }
    pub fn progress(&self) -> f32 { self.inner.progress() }
    pub fn record(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers, primitives: &[Primitive], eye: [f32; 3]) {
        let prev_gen = self.inner.generation;
        self.inner.record(queue, encoder, material, primitives);
        if let Some(forward)=&mut self.forward {
            if self.inner.generation > 0 {
                let gen_changed = self.inner.generation != prev_gen;
                // Defer reflection-probe refresh only on frames where a light moved (transport retraced),
                // and automatically catch probes up on the first frame the light settles.
                let defer_probes = self.inner.cfg.skip_probe_refresh
                    && gen_changed
                    && self.inner.last_did_trace
                    && !self.inner.cached.is_empty();
                forward.record_opts(queue, encoder, eye, self.inner.generation, defer_probes);
            }
        }
        self.generation = self.inner.generation;
    }
    /// Run ONLY the transport raytracer (`DiffuseBake`), without `EnergyForward` shading,
    /// for isolated timing breakdown in benchmarks.
    pub fn record_trace_only(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder,
        material: &MaterialBuffers, primitives: &[Primitive]) {
        self.inner.record(queue, encoder, material, primitives);
        self.generation = self.inner.generation;
    }
    /// Run ONLY `EnergyForward` shading (after `record_trace_only`), for isolated timing breakdown.
    pub fn record_forward_only(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, eye: [f32; 3]) {
        if let Some(forward) = &mut self.forward {
            if self.inner.generation > 0 {
                let defer_probes = self.inner.cfg.skip_probe_refresh
                    && self.inner.last_did_trace
                    && !self.inner.cached.is_empty();
                forward.record_opts(queue, encoder, eye, self.inner.generation, defer_probes);
            }
        }
    }
}
