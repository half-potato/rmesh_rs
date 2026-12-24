//! Data loading for .rmesh files and PLY files.
//!
//! .rmesh format (from webrm convert.py):
//!   Header: [vertex_count, tet_count, sh_degree, k_components] as u32
//!   Start pose: [x, y, z, qx, qy, qz, qw, _pad] as f32 (8 floats)
//!   Vertices: [N × 3] f32
//!   Indices: [M × 4] u32
//!   Densities: [M] u8 (log-encoded: density = exp((val-100)/20))
//!   Alignment padding to 4 bytes
//!   SH Mean: [(deg+1)^2 × 3] f16
//!   SH Basis: [k × (deg+1)^2 × 3] f16
//!   SH Weights: [M × k] f16
//!   Alignment padding to 4 bytes
//!   Gradients: [M × 3] f16
//!
//! For training, we decompress PCA back to direct SH coefficients per tet.

mod energy_format;
pub mod gpu_buffers;
pub mod rmesh003;
pub use gpu_buffers::{MaterialBuffers, SceneBuffers, UNIFORMS_BUFFER_SIZE};

use anyhow::{Context, Result};
use flate2::read::GzDecoder;
use half::f16;
#[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
use rayon::prelude::*;
use std::io::Read;

/// Parallel `chunks_mut` + `enumerate` + `for_each` when the `parallel` feature is
/// enabled, sequential fallback otherwise.
macro_rules! par_chunks_for_each {
    ($data:expr, $chunk_size:expr, $closure:expr) => {{
        #[cfg(all(feature = "parallel", not(target_arch = "wasm32")))]
        {
            $data
                .par_chunks_mut($chunk_size)
                .enumerate()
                .for_each($closure);
        }
        #[cfg(any(not(feature = "parallel"), target_arch = "wasm32"))]
        {
            $data.chunks_mut($chunk_size).enumerate().for_each($closure);
        }
    }};
}

/// Loaded scene data, ready for GPU upload.
#[derive(Clone)]
pub struct SceneData {
    /// Vertex positions [N × 3] f32
    pub vertices: Vec<f32>,
    /// Tet vertex indices [M × 4] u32
    pub indices: Vec<u32>,
    /// Per-tet density [M] f32
    pub densities: Vec<f32>,
    /// Per-tet color gradient [M × 3] f32
    pub color_grads: Vec<f32>,
    /// Circumsphere data [M × 4] f32 (center_x, center_y, center_z, radius²)
    pub circumdata: Vec<f32>,
    /// Initial camera pose [x, y, z, qx, qy, qz, qw]
    pub start_pose: [f32; 7],
    /// Number of vertices
    pub vertex_count: u32,
    /// Number of tetrahedra
    pub tet_count: u32,
    /// Optional per-region occlusion visibility (PVS) from tagged sections.
    pub visibility: Option<VisibilityData>,
}

/// Per-region tet visibility (occlusion PVS), loaded from tagged extension
/// sections. Used by the viewer to skip tets not visible from the current
/// camera's region. See `bake_visibility.py` / `convert.py --visibility`.
#[derive(Clone)]
pub struct VisibilityData {
    /// Number of regions K.
    pub num_regions: u32,
    /// Number of tets M (matches SceneData.tet_count).
    pub tet_count: u32,
    /// Row-major [K × M] u8 mask; 1 = tet visible from that region.
    pub masks: Vec<u8>,
    /// Region centroids [K × 3] f32, baked world frame (matches Camera.position).
    pub region_centroids: Vec<f32>,
    /// Region radii [K] f32 (coverage radius per region).
    pub region_radii: Vec<f32>,
}

/// SH color coefficients loaded from an .rmesh file (separate from scene geometry).
#[derive(Clone)]
pub struct ShCoeffs {
    /// Direct SH coefficients [M × (deg+1)^2 × 3] f32 (decompressed from PCA)
    pub coeffs: Vec<f32>,
    /// SH degree (0–3)
    pub degree: u32,
}

impl ShCoeffs {
    /// Number of SH coefficients per channel: (deg+1)^2
    pub fn num_coeffs(&self) -> u32 {
        (self.degree + 1) * (self.degree + 1)
    }

    /// Stride per tet: num_coeffs * 3 channels
    pub fn stride(&self) -> u32 {
        self.num_coeffs() * 3
    }

    /// Create zeroed-out coefficients (degree 0, all zeros).
    pub fn zero(tet_count: u32) -> Self {
        ShCoeffs {
            coeffs: vec![0.0; tet_count as usize * 3],
            degree: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// PBR tagged extension types
// ---------------------------------------------------------------------------

/// Magic bytes for tagged extension sections: "RMTX" as u32 LE.
const TAGGED_MAGIC: u32 = 0x524D5458;

/// Scan forward from `from` for the start of the tagged extension block.
///
/// The block's position used to be inferred by summing the sizes of the legacy
/// blocks that precede it (SH, color_grads). A PBR export may omit either of
/// those, and then the computed offset lands in the middle of the tagged data —
/// the magic check fails and the PBR + visibility sections are dropped
/// *silently*, so the model loads as non-PBR with no diagnostic. Locating the
/// block by scanning instead makes the parse independent of which legacy blocks
/// a given file happens to carry.
///
/// Candidates are validated (plausible section count, well-formed first header)
/// so a chance 4-byte match inside legacy float data can't be mistaken for the
/// real block.
fn find_tagged_magic(data: &[u8], from: usize) -> Option<usize> {
    let mut p = (from + 3) & !3;
    while p + 8 <= data.len() {
        if u32::from_le_bytes(data[p..p + 4].try_into().ok()?) == TAGGED_MAGIC
            && validate_tagged_header(data, p)
        {
            return Some(p);
        }
        p += 4;
    }
    None
}

/// Cheap plausibility check for a candidate tagged block at `p`.
fn validate_tagged_header(data: &[u8], p: usize) -> bool {
    let Ok(bytes) = data[p + 4..p + 8].try_into() else {
        return false;
    };
    let num_sections = u32::from_le_bytes(bytes);
    if num_sections == 0 || num_sections > 64 {
        return false;
    }
    // First section header: 16-byte tag, dtype, shape_rank.
    let h = p + 8;
    if h + 24 > data.len() {
        return false;
    }
    let tag = &data[h..h + 16];
    if !tag
        .iter()
        .all(|&b| b == 0 || (b.is_ascii_graphic() && b != b'"'))
        || tag[0] == 0
    {
        return false;
    }
    let dtype = u32::from_le_bytes(data[h + 16..h + 20].try_into().unwrap());
    let shape_rank = u32::from_le_bytes(data[h + 20..h + 24].try_into().unwrap());
    dtype < 16 && shape_rank <= 8
}

/// Sparse entry-face linear UNORM8 albedo (+ optional material & normal) textures for fixed tetrahedral scenes.
#[derive(Clone, Debug)]
pub struct FaceTextureData {
    /// Per-active-tet face chart IDs [M × 4] i32 (-1 = unallocated face).
    pub face_ids: Vec<i32>,
    /// Packed chart headers [F × 2] i32: (site_offset, resolution).
    pub charts: Vec<i32>,
    /// Packed UNORM8 texels [S] u32: r | (g << 8) | (b << 16) | (rough_u8 << 24).
    /// Byte 3 holds quantized roughness `(r - 0.04) / 0.96` when `material_f0_retro8` is non-empty, else 0.
    pub albedo_rgb8: Vec<u32>,
    /// Optional packed UNORM8×4 [S] u32: f0_r | (f0_g << 8) | (f0_b << 16) | (retro << 24).
    /// Empty for legacy 6-channel albedo-only exports.
    pub material_f0_retro8: Vec<u32>,
    /// Optional packed outward normal residual [S] u32: dnx | (dny << 8) | (dnz << 16),
    /// where each byte decodes as `(u - 128) / 127.0` (exact zero at 128).
    /// Empty when normal maps are absent.
    pub normal_dn8: Vec<u32>,
    /// True when byte 3 of `material_f0_retro8` stores perceptual cubic-encoded retroreflection
    /// (`round(cbrt(retro) * 255)`, decoded in shader as `u^3`) instead of legacy linear UNORM8.
    pub retro_cubic: bool,
}

/// Spatially-adaptive Progressive Delaunay DAG LOD hierarchy.
/// Every runtime cut evaluated via the stateless monotonic node rule is provably a valid
/// 3D Delaunay triangulation `Delaunay(V_cut)` preserving the Empty Circumsphere Theorem.
#[derive(Clone, Debug)]
pub struct LodData {
    /// Number of base `D_0` active tets at pool indices `0..base_tet_count`.
    pub base_tet_count: u32,
    /// Upper bound on active tets in any cut (for sizing dynamic sort/interval buffers).
    pub max_active_tets: u32,
    /// Number of collapse nodes `K`.
    pub num_nodes: u32,
    /// Number of stacked independent-set DAG levels.
    pub num_levels: u32,
    /// Per-node `[cx, cy, cz, radius, eff_err]` (`K` entries).
    pub nodes: Vec<[f32; 5]>,
    /// Per-pool-tet `[birth_node, death_node]` (`M_pool` entries, `-1` if none).
    pub tet_bd: Vec<[i32; 2]>,
}

/// PBR material data loaded from tagged .rmesh extension sections.
#[derive(Clone, Debug)]
pub struct PbrData {
    /// Explicit sdir mode 4 rows [roughness, F0.r, F0.g, F0.b, retro].
    /// Empty for legacy materials; env_feature is never interpreted as F0.
    pub energy_material: Vec<f32>,
    pub energy_lut: Vec<f32>,
    pub geom_normals: Vec<f32>,
    pub render_min_t: Option<f32>,
    /// Optional zero-density tetrahedra [E × 4] completing the Delaunay hull for
    /// cavity-free adjacency traversal during light baking and probe capture.
    pub empty_indices: Vec<u32>,
    /// Optional sparse entry-face albedo texture atlas.
    pub face_textures: Option<FaceTextureData>,
    /// Optional Progressive Delaunay DAG LOD hierarchy.
    pub lod: Option<LodData>,
    /// Per-tet roughness [M] f32 (pre-activated sigmoid).
    pub roughness: Vec<f32>,
    /// Per-tet specular features [M × 4] f32 (pre-activated tanh).
    pub env_feature: Vec<f32>,
    /// Per-tet diffuse albedo [M × 3] f32 (pre-activated sigmoid).
    pub albedo: Vec<f32>,
    /// Learned vertex normals [V × 3] f32.
    pub vertex_normals: Vec<f32>,
    /// Monotonic spline tone curve [y_knots..., slope, intercept, intercept_bias] f32.
    /// n_knots = len - 3. X knots are implicit linspace(0, 1, n_knots).
    pub tone_curve: Vec<f32>,
    /// Per-tet metallic factor [M] f32 in [0,1] (parametric BRDF).
    pub metallic: Vec<f32>,
    /// Per-tet F0 for dielectrics [M] f32 (parametric BRDF, typically ~0.04).
    pub f0_dielectric: Vec<f32>,
}

/// Load a .rmesh file (RMESH003 chunked, or gzip-compressed RMESH001/RMESH002).
pub fn load_rmesh(data: &[u8]) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
    if data.starts_with(rmesh003::MAGIC_RMESH003) {
        return rmesh003::load_rmesh003(data);
    }
    let decompressed = decompress_gzip(data)?;
    parse_rmesh(&decompressed)
}

/// Load a raw (uncompressed) .rmesh binary.
pub fn load_rmesh_raw(data: &[u8]) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
    if data.starts_with(rmesh003::MAGIC_RMESH003) {
        return rmesh003::load_rmesh003(data);
    }
    parse_rmesh(data)
}

fn decompress_gzip(data: &[u8]) -> Result<Vec<u8>> {
    if data.len() >= 2 && data[0] == 0x1f && data[1] == 0x8b {
        log::info!("Decompressing gzip ({:.1} MB)...", data.len() as f64 / 1e6);
        let t0 = web_time::Instant::now();
        let mut decoder = GzDecoder::new(data);
        let mut decompressed = Vec::new();
        decoder
            .read_to_end(&mut decompressed)
            .context("Failed to decompress gzip data")?;
        log::info!(
            "Decompressed: {:.1} MB in {:.2}s",
            decompressed.len() as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );
        Ok(decompressed)
    } else {
        Ok(data.to_vec())
    }
}

// ---------------------------------------------------------------------------
// Zero-copy slice readers
// ---------------------------------------------------------------------------

/// Read a contiguous &[f32] from LE byte buffer (zero-copy on LE platforms).
fn slice_f32(data: &[u8], off: &mut usize, count: usize) -> Vec<f32> {
    let byte_len = count * 4;
    let bytes = &data[*off..*off + byte_len];
    *off += byte_len;
    // bytemuck can cast aligned slices directly; fall back to per-element for safety
    if (bytes.as_ptr() as usize).is_multiple_of(4) {
        bytemuck::cast_slice::<u8, f32>(bytes).to_vec()
    } else {
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// Read a contiguous &[u32] from LE byte buffer.
fn slice_u32(data: &[u8], off: &mut usize, count: usize) -> Vec<u32> {
    let byte_len = count * 4;
    let bytes = &data[*off..*off + byte_len];
    *off += byte_len;
    if (bytes.as_ptr() as usize).is_multiple_of(4) {
        bytemuck::cast_slice::<u8, u32>(bytes).to_vec()
    } else {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// Bulk f16 → f32 conversion with parallelism for large arrays.
fn slice_f16_to_f32(data: &[u8], off: &mut usize, count: usize) -> Vec<f32> {
    let byte_len = count * 2;
    let bytes = &data[*off..*off + byte_len];
    *off += byte_len;
    // For large arrays (>100K elements), use parallel conversion when available
    if count > 100_000 {
        let mut out = vec![0.0f32; count];
        par_chunks_for_each!(out, 8192, |(chunk_idx, chunk): (usize, &mut [f32])| {
            let start = chunk_idx * 8192;
            for (i, val) in chunk.iter_mut().enumerate() {
                let bi = (start + i) * 2;
                *val = f16::from_le_bytes(bytes[bi..bi + 2].try_into().unwrap()).to_f32();
            }
        });
        out
    } else {
        bytes
            .chunks_exact(2)
            .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
            .collect()
    }
}

fn read_u32_val(data: &[u8], off: &mut usize) -> u32 {
    let val = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    val
}

fn read_f32_val(data: &[u8], off: &mut usize) -> f32 {
    let val = f32::from_le_bytes(data[*off..*off + 4].try_into().unwrap());
    *off += 4;
    val
}

// ---------------------------------------------------------------------------
// Main parser
// ---------------------------------------------------------------------------

fn parse_rmesh(data: &[u8]) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
    let t_total = web_time::Instant::now();
    anyhow::ensure!(data.len() >= 48, "Truncated rmesh header");
    let compact = data.starts_with(b"RMESH002");
    anyhow::ensure!(!data.starts_with(b"RMESH") || compact, "Unsupported rmesh container version");
    let mut offset = 0usize;

    // Header
    if compact { offset = 8; }
    let vertex_count = read_u32_val(data, &mut offset);
    let tet_count = read_u32_val(data, &mut offset);
    let sh_degree = if compact { 0 } else { read_u32_val(data, &mut offset) };
    let k_components = if compact { 0 } else { read_u32_val(data, &mut offset) };
    let geometry_end = 48u64 + vertex_count as u64 * 12 + tet_count as u64 * 16;
    anyhow::ensure!(geometry_end <= data.len() as u64, "Truncated rmesh geometry");

    log::info!(
        "rmesh: {} vertices, {} tets, SH degree {}, {} PCA components",
        vertex_count,
        tet_count,
        sh_degree,
        k_components
    );

    // Start pose (8 floats: x, y, z, qx, qy, qz, qw, _pad)
    let mut start_pose = [0.0f32; 7];
    for value in &mut start_pose {
        *value = read_f32_val(data, &mut offset);
    }
    let _pad = read_f32_val(data, &mut offset);

    // Vertices [N × 3] f32 — zero-copy
    let t0 = web_time::Instant::now();
    let vertices = slice_f32(data, &mut offset, (vertex_count * 3) as usize);
    let indices = slice_u32(data, &mut offset, (tet_count * 4) as usize);
    if compact {
        anyhow::ensure!(vertices.iter().all(|v| v.is_finite()), "Nonfinite energy vertices");
        anyhow::ensure!(indices.iter().all(|&i| i < vertex_count), "Invalid energy vertex index");
    }
    log::info!(
        "Vertices + indices: {:.2}s ({:.1} MB)",
        t0.elapsed().as_secs_f64(),
        (vertices.len() * 4 + indices.len() * 4) as f64 / 1e6
    );

    // Densities [M] u8, log-encoded → parallel decode
    let t0 = web_time::Instant::now();
    log::debug!(
        "Parse offsets: after verts+indices = {} / {} bytes",
        offset,
        data.len()
    );
    let mut densities = vec![0.0f32; tet_count as usize];
    if !compact {
        let densities_u8 = &data[offset..offset + tet_count as usize];
        offset += tet_count as usize;
        par_chunks_for_each!(densities, 8192, |(ci, chunk): (usize, &mut [f32])| {
            let start = ci * 8192;
            for (i, d) in chunk.iter_mut().enumerate() {
                *d = ((densities_u8[start + i] as f32 - 100.0) / 20.0).exp();
            }
        });
    }

    // Align to 4 bytes
    offset = (offset + 3) & !3;

    // SH data: PCA-compressed
    log::debug!(
        "Parse offsets: after densities+align = {} / {} bytes",
        offset,
        data.len()
    );
    let num_coeffs = ((sh_degree + 1) * (sh_degree + 1)) as usize;
    let total_dims = num_coeffs * 3;

    // PCA can only produce min(k, total_dims) components — old files may claim k=12 with total_dims=3
    let effective_k = (k_components as usize).min(total_dims);
    log::debug!(
        "SH: num_coeffs={}, total_dims={}, k={} (effective={})",
        num_coeffs,
        total_dims,
        k_components,
        effective_k
    );

    // Locate the tagged extension block before consuming anything else. Where it
    // sits tells us which legacy blocks this file actually contains — a PBR
    // export may omit the SH block, the color_grads block, or both, and reading
    // them unconditionally would consume tagged data and desync the parse.
    let scan_start = offset;
    let sh_bytes =
        (total_dims + effective_k * total_dims + tet_count as usize * effective_k) * 2;
    let sh_end = (scan_start + sh_bytes + 3) & !3;
    let color_grads_count = tet_count as usize * 3;
    let color_grads_bytes = color_grads_count * 2;
    let cg_end = (sh_end + color_grads_bytes + 3) & !3;

    let tagged_at = if compact { Some(scan_start) } else { find_tagged_magic(data, scan_start) };
    // A block that starts before a legacy section would end means that section
    // is absent from the file.
    let has_sh = !compact && tagged_at.is_none_or(|p| p >= sh_end);
    let has_color_grads = !compact && tagged_at.is_none_or(|p| p >= cg_end);
    if let Some(p) = tagged_at {
        if !has_sh || !has_color_grads {
            log::info!(
                "Tagged sections at offset {} — this file omits legacy blocks (SH: {}, color_grads: {}). \
                 Substituting zeros for the missing ones.",
                p,
                if has_sh { "present" } else { "ABSENT" },
                if has_color_grads { "present" } else { "ABSENT" },
            );
        }
    }

    // SH Mean + Basis are small, Weights + Grads are large → parallel f16 conversion
    let (mean, basis, weights) = if has_sh {
        let mean = slice_f16_to_f32(data, &mut offset, total_dims);
        let basis = slice_f16_to_f32(data, &mut offset, effective_k * total_dims);
        let weights = slice_f16_to_f32(data, &mut offset, tet_count as usize * effective_k);
        (mean, basis, weights)
    } else {
        // No SH block: leave base colors at zero. For a PBR file this is
        // harmless — the renderer takes albedo from the tagged sections.
        (
            vec![0.0f32; total_dims],
            vec![0.0f32; effective_k * total_dims],
            vec![0.0f32; tet_count as usize * effective_k],
        )
    };
    log::debug!(
        "Parse offsets: after SH weights = {} / {} bytes ({:.1} MB remaining)",
        offset,
        data.len(),
        (data.len() - offset) as f64 / 1e6
    );

    offset = (offset + 3) & !3;
    let color_grads = if !has_color_grads {
        vec![0.0f32; color_grads_count]
    } else if offset + color_grads_bytes <= data.len() {
        slice_f16_to_f32(data, &mut offset, color_grads_count)
    } else {
        log::warn!(
            "Partial color_grads in file (need {} bytes at offset {}, but data len is {}). Reading what's available.",
            color_grads_bytes, offset, data.len()
        );
        let available = (data.len() - offset) / 2; // number of f16 values available
        let mut grads = slice_f16_to_f32(data, &mut offset, available);
        grads.resize(color_grads_count, 0.0);
        grads
    };
    log::info!(
        "Densities + SH + gradients: {:.2}s",
        t0.elapsed().as_secs_f64()
    );

    // --- Parallel PCA decompression ---
    // result[tet][feat] = mean[feat] + Σ_k(weight[tet][k] * basis[k][feat])
    log::info!(
        "Decompressing PCA ({} tets × {} dims × {} components)...",
        tet_count,
        total_dims,
        effective_k
    );
    let t0 = web_time::Instant::now();
    let k = effective_k;
    let mut sh_coeffs = vec![0.0f32; tet_count as usize * total_dims];

    par_chunks_for_each!(sh_coeffs, total_dims, |(tet, chunk): (
        usize,
        &mut [f32]
    )| {
        let w_base = tet * k;
        for feat in 0..total_dims {
            let mut val = mean[feat];
            for ki in 0..k {
                val += weights[w_base + ki] * basis[ki * total_dims + feat];
            }
            chunk[feat] = val;
        }
    });
    log::info!("PCA decompression: {:.2}s", t0.elapsed().as_secs_f64());

    // --- Parallel circumsphere computation ---
    log::info!("Computing circumspheres ({} tets)...", tet_count);
    let t0 = web_time::Instant::now();
    let circumdata = compute_circumspheres_parallel(&vertices, &indices, tet_count as usize);
    log::info!("Circumspheres: {:.2}s", t0.elapsed().as_secs_f64());

    // --- Parse tagged extension sections (if present) ---
    // Resync to the scanned position: the legacy blocks above may have consumed
    // a different number of bytes than this file actually stores.
    if let Some(p) = tagged_at {
        if p != ((offset + 3) & !3) {
            log::warn!(
                "Tagged sections start at offset {} but legacy parsing ended at {} \
                 (delta {}). Resyncing — legacy block sizes in this file don't match the header.",
                p,
                (offset + 3) & !3,
                p as i64 - (((offset + 3) & !3) as i64),
            );
        }
        offset = p;
    }
    let energy = tagged_at.map(|p| energy_format::parse(data, p, vertex_count as usize, tet_count as usize)).transpose()?.flatten();
    anyhow::ensure!(!compact || energy.is_some(), "RMESH002 requires energy materials");
    let (mut pbr_data, visibility) = parse_tagged_extensions(data, &mut offset);
    if let Some(energy) = energy {
        anyhow::ensure!(indices.iter().all(|&i| i < vertex_count), "Invalid energy vertex index");
        anyhow::ensure!(vertices.iter().all(|x| x.is_finite()), "Nonfinite energy vertices");
        densities = energy.density;
        let pbr = pbr_data.as_mut().context("Energy export missing materials")?;
        pbr.energy_material = energy.material;
        pbr.energy_lut = energy.lut;
        pbr.geom_normals = energy.geom_normals;
        pbr.render_min_t = Some(energy.min_t);
        pbr.empty_indices = energy.empty_indices;
        pbr.face_textures = energy.face_textures;
        pbr.lod = energy.lod;
        // Existing runtime APIs expect vertex_normals. Both names refer to
        // geometric normals for compact energy assets; only one is serialized.
        if compact { pbr.vertex_normals = pbr.geom_normals.clone(); }
    }
    if let Some(pbr) = &pbr_data {
        if !pbr.energy_material.is_empty() {
            anyhow::ensure!(pbr.energy_material.len() == tet_count as usize * 5
                && pbr.albedo.len() == tet_count as usize * 3
                && pbr.vertex_normals.len() == vertex_count as usize * 3,
                "Energy materials require one 5-float row per tet, albedo and vertex normals");
            anyhow::ensure!(pbr.energy_material.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "Energy material values must be finite and in [0,1]");
        }
    }
    if pbr_data.is_some() {
        log::info!("Found PBR tagged extension sections");
    } else if data.len().saturating_sub(offset) > 64 {
        // Never drop PBR silently: a model that has tagged data but fails to
        // parse it renders as a plain non-PBR mesh, which is easy to mistake for
        // a shading bug rather than a load failure.
        log::warn!(
            "No PBR tagged sections parsed, but {} bytes remain unconsumed at offset {}. \
             If this model is supposed to be PBR, its section block was not found.",
            data.len() - offset,
            offset,
        );
    }
    if let Some(v) = &visibility {
        log::info!(
            "Found visibility (occlusion PVS) section: {} regions × {} tets",
            v.num_regions, v.tet_count
        );
    }

    log::info!("Total parse time: {:.2}s", t_total.elapsed().as_secs_f64());

    let sh = ShCoeffs {
        coeffs: sh_coeffs,
        degree: sh_degree,
    };

    Ok((
        SceneData {
            vertices,
            indices,
            densities,
            color_grads,
            circumdata,
            start_pose,
            vertex_count,
            tet_count,
            visibility,
        },
        sh,
        pbr_data,
    ))
}

// ---------------------------------------------------------------------------
// Tagged extension section parser
// ---------------------------------------------------------------------------

/// Try to parse PBR tagged extensions from remaining data after gradients.
fn parse_tagged_extensions(
    data: &[u8],
    offset: &mut usize,
) -> (Option<PbrData>, Option<VisibilityData>) {
    // Align to 4 bytes
    *offset = (*offset + 3) & !3;

    // Need at least 8 bytes for magic + section count
    if *offset + 8 > data.len() {
        return (None, None);
    }

    let magic = match data[*offset..*offset + 4].try_into() {
        Ok(b) => u32::from_le_bytes(b),
        Err(_) => return (None, None),
    };
    if magic != TAGGED_MAGIC {
        return (None, None);
    }
    *offset += 4;

    let num_sections = match data[*offset..*offset + 4].try_into() {
        Ok(b) => u32::from_le_bytes(b) as usize,
        Err(_) => return (None, None),
    };
    *offset += 4;

    log::info!("Parsing {} tagged extension sections...", num_sections);

    let mut energy_material = Vec::new();
    let mut roughness = Vec::new();
    let mut env_feature = Vec::new();
    let mut albedo = Vec::new();
    let mut vertex_normals = Vec::new();
    let mut tone_curve = Vec::new();
    let mut metallic = Vec::new();
    let mut f0_dielectric = Vec::new();
    // Visibility (occlusion PVS) sections.
    let mut vis_masks: Vec<u8> = Vec::new();
    let mut vis_shape: Vec<u32> = Vec::new();
    let mut region_centroids: Vec<f32> = Vec::new();
    let mut region_radii: Vec<f32> = Vec::new();

    for _ in 0..num_sections {
        if *offset + 16 > data.len() {
            log::warn!("Truncated tagged section header");
            break;
        }

        // Tag: 16 bytes null-padded ASCII
        let tag_bytes = &data[*offset..*offset + 16];
        let tag = std::str::from_utf8(tag_bytes)
            .unwrap_or("")
            .trim_end_matches('\0')
            .to_string();
        *offset += 16;

        let dtype = read_u32_val(data, offset);
        let shape_rank = read_u32_val(data, offset) as usize;
        let mut shape = Vec::with_capacity(shape_rank);
        for _ in 0..shape_rank {
            shape.push(read_u32_val(data, offset));
        }
        let data_bytes = read_u32_val(data, offset) as usize;

        if *offset + data_bytes > data.len() {
            log::warn!("Truncated tagged section payload for '{}'", tag);
            break;
        }

        let payload = &data[*offset..*offset + data_bytes];
        *offset += data_bytes;
        // Align to 4 bytes
        *offset = (*offset + 3) & !3;

        log::info!(
            "  section '{}': dtype={}, shape={:?}, {} bytes",
            tag,
            dtype,
            shape,
            data_bytes
        );

        match tag.as_str() {
            "energy_material" => { energy_material = f16_payload_to_f32(payload, dtype); }
            "roughness" => {
                roughness = if dtype == 2 {
                    payload.iter().map(|&x| 0.04 + 0.96 * (x as f32 / 255.0)).collect()
                } else { f16_payload_to_f32(payload, dtype) };
            }
            "env_feature" => {
                env_feature = f16_payload_to_f32(payload, dtype);
            }
            "albedo" => {
                albedo = if dtype == 2 {
                    payload.iter().map(|&x| x as f32 / 255.0).collect()
                } else { f16_payload_to_f32(payload, dtype) };
            }
            "vertex_normals" => {
                vertex_normals = f16_payload_to_f32(payload, dtype);
            }
            "tone_curve" => {
                tone_curve = f16_payload_to_f32(payload, dtype);
            }
            "metallic" => {
                metallic = f16_payload_to_f32(payload, dtype);
            }
            "f0_dielectric" => {
                f0_dielectric = f16_payload_to_f32(payload, dtype);
            }
            "tet_visibility" => {
                // Raw u8 mask [K × M]; dtype must be 2 (u8). Copy verbatim.
                if dtype == 2 {
                    vis_masks = payload.to_vec();
                    vis_shape = shape.clone();
                } else {
                    log::warn!("tet_visibility expected dtype=2 (u8), got {}", dtype);
                }
            }
            "region_centroids" => {
                region_centroids = f16_payload_to_f32(payload, dtype);
            }
            "region_radii" => {
                region_radii = f16_payload_to_f32(payload, dtype);
            }
            other => {
                log::info!("  skipping unknown section '{}'", other);
            }
        }
    }

    // PbrData only if we got at least one material channel.
    let pbr = if roughness.is_empty() && env_feature.is_empty() && albedo.is_empty() {
        None
    } else {
        Some(PbrData {
            energy_material,
            energy_lut: Vec::new(),
            geom_normals: Vec::new(),
            render_min_t: None,
            empty_indices: Vec::new(),
            face_textures: None,
            lod: None,
            roughness,
            env_feature,
            albedo,
            vertex_normals,
            tone_curve,
            metallic,
            f0_dielectric,
        })
    };

    // VisibilityData only if a well-formed [K × M] mask was present.
    let visibility = if !vis_masks.is_empty() && vis_shape.len() == 2 {
        let num_regions = vis_shape[0];
        let tet_count = vis_shape[1];
        if vis_masks.len() == (num_regions as usize) * (tet_count as usize) {
            Some(VisibilityData {
                num_regions,
                tet_count,
                masks: vis_masks,
                region_centroids,
                region_radii,
            })
        } else {
            log::warn!(
                "tet_visibility size {} != K*M {}*{}; ignoring",
                vis_masks.len(), num_regions, tet_count
            );
            None
        }
    } else {
        None
    };

    (pbr, visibility)
}

/// Convert tagged section payload to f32 based on dtype code.
fn f16_payload_to_f32(payload: &[u8], dtype: u32) -> Vec<f32> {
    match dtype {
        0 => {
            // f16
            let _count = payload.len() / 2;
            payload
                .chunks_exact(2)
                .map(|c| f16::from_le_bytes(c.try_into().unwrap()).to_f32())
                .collect()
        }
        1 => {
            // f32
            payload
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        }
        _ => Vec::new(),
    }
}

/// Parallel circumsphere computation using rayon.
/// Matches stable_power.slang: double precision + degenerate tet handling.
pub fn compute_circumspheres_parallel(vertices: &[f32], indices: &[u32], tet_count: usize) -> Vec<f32> {
    use glam::DVec3;

    let mut circumdata = vec![0.0f32; tet_count * 4];

    par_chunks_for_each!(circumdata, 4, |(i, out): (usize, &mut [f32])| {
        let i0 = indices[i * 4] as usize;
        let i1 = indices[i * 4 + 1] as usize;
        let i2 = indices[i * 4 + 2] as usize;
        let i3 = indices[i * 4 + 3] as usize;

        // Double precision to match stable_power.slang
        let v0 = DVec3::new(
            vertices[i0 * 3] as f64,
            vertices[i0 * 3 + 1] as f64,
            vertices[i0 * 3 + 2] as f64,
        );
        let v1 = DVec3::new(
            vertices[i1 * 3] as f64,
            vertices[i1 * 3 + 1] as f64,
            vertices[i1 * 3 + 2] as f64,
        );
        let v2 = DVec3::new(
            vertices[i2 * 3] as f64,
            vertices[i2 * 3 + 1] as f64,
            vertices[i2 * 3 + 2] as f64,
        );
        let v3 = DVec3::new(
            vertices[i3 * 3] as f64,
            vertices[i3 * 3 + 1] as f64,
            vertices[i3 * 3 + 2] as f64,
        );

        let a = v1 - v0;
        let b = v2 - v0;
        let c = v3 - v0;

        let aa = a.dot(a);
        let bb = b.dot(b);
        let cc = c.dot(c);

        let cross_bc = b.cross(c);
        let cross_ca = c.cross(a);
        let cross_ab = a.cross(b);

        let denom = 2.0 * a.dot(cross_bc);

        if denom.abs() < 1e-10 {
            // Degenerate tet — match stable_power.slang logic
            let max_dist = (v1 - v0)
                .length()
                .max((v2 - v0).length())
                .max((v3 - v0).length())
                .max((v2 - v1).length())
                .max((v3 - v1).length())
                .max((v3 - v2).length());

            if max_dist < 1e-7 {
                // Tiny tet: use centroid, radius = min vertex distance
                let center = 0.25 * (v0 + v1 + v2 + v3);
                let r = (v0 - center)
                    .length()
                    .min((v1 - center).length())
                    .min((v2 - center).length())
                    .min((v3 - center).length());
                out[0] = center.x as f32;
                out[1] = center.y as f32;
                out[2] = center.z as f32;
                out[3] = (r * r) as f32;
            } else {
                // Near-planar tet: mark invalid (centroid, r²=-1e20)
                // Sort key = |diff|² - r² will be huge → sorted to back
                let center = 0.25 * (v0 + v1 + v2 + v3);
                out[0] = center.x as f32;
                out[1] = center.y as f32;
                out[2] = center.z as f32;
                out[3] = 1e20_f32; // huge r² → power always very negative → back of sort
            }
        } else {
            let rel = (aa * cross_bc + bb * cross_ca + cc * cross_ab) / denom;
            let center = v0 + rel;
            out[0] = center.x as f32;
            out[1] = center.y as f32;
            out[2] = center.z as f32;
            out[3] = rel.dot(rel) as f32;
        }
    });

    circumdata
}

// ---------------------------------------------------------------------------
// PLY loader
// ---------------------------------------------------------------------------

/// Load a binary PLY file written by `BaseModel.save2ply()`.
///
/// Format:
///   element vertex N: (float x, float y, float z)
///   element tetrahedron M: (list uchar int indices, float s,
///     float grd_x, grd_y, grd_z, float sh_0_r, sh_0_g, sh_0_b, ...)
///
/// The SH coefficients in the PLY are stored **interleaved by coefficient**:
///   [sh_0_r, sh_0_g, sh_0_b, sh_1_r, sh_1_g, sh_1_b, ...]
/// but the viewer/renderer expects **planar by channel**:
///   [sh_0_r, sh_1_r, ..., sh_N_r, sh_0_g, sh_1_g, ..., sh_N_g, sh_0_b, ...]
pub fn load_ply(data: &[u8]) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
    let t_total = web_time::Instant::now();

    // --- Parse ASCII header ---
    let header_end = find_header_end(data).context("Missing end_header in PLY")?;
    let header = std::str::from_utf8(&data[..header_end]).context("Invalid PLY header")?;

    let mut vertex_count = 0u32;
    let mut tet_count = 0u32;
    let mut num_sh = 0u32; // number of SH coefficient groups (sh_0, sh_1, ..., sh_N)
    let mut is_binary_le = false;
    let mut in_tet_element = false;

    for line in header.lines() {
        let line = line.trim();
        if line == "format binary_little_endian 1.0" {
            is_binary_le = true;
        } else if let Some(stripped) = line.strip_prefix("element vertex ") {
            vertex_count = stripped.trim().parse().context("Bad vertex count")?;
            in_tet_element = false;
        } else if let Some(stripped) = line.strip_prefix("element tetrahedron ") {
            tet_count = stripped.trim().parse().context("Bad tet count")?;
            in_tet_element = true;
        } else if line.starts_with("element ") {
            in_tet_element = false;
        } else if in_tet_element && line.starts_with("property float sh_") && line.ends_with("_r") {
            num_sh += 1;
        }
    }

    anyhow::ensure!(is_binary_le, "Only binary_little_endian PLY is supported");
    anyhow::ensure!(vertex_count > 0 && tet_count > 0, "Empty PLY");

    let sh_degree = (num_sh as f64).sqrt() as u32 - 1;
    let nc = (sh_degree + 1) * (sh_degree + 1);
    anyhow::ensure!(nc == num_sh, "SH count {num_sh} is not a perfect square");

    log::info!(
        "PLY: {} vertices, {} tets, {} SH coefficients (degree {})",
        vertex_count,
        tet_count,
        num_sh,
        sh_degree,
    );

    let mut offset = header_end;

    // --- Read vertices: N × 12 bytes (contiguous f32 x,y,z) ---
    let t0 = web_time::Instant::now();
    let vertices = slice_f32(data, &mut offset, (vertex_count * 3) as usize);
    log::info!("Vertices: {:.2}s", t0.elapsed().as_secs_f64());

    // --- Read tet data in parallel ---
    // Each tet record: [u8:count=4][i32×4:indices][f32:density][f32×3:grad][f32×3×num_sh:SH]
    let num_scalar_props = 1 + 3 + num_sh as usize * 3; // density + grad(3) + SH
    let tet_stride = 1 + 4 * 4 + num_scalar_props * 4; // 1 byte list prefix + indices + floats
    let tet_data = &data[offset..offset + tet_stride * tet_count as usize];

    log::info!(
        "Parsing {} tets ({:.1} MB, {} bytes/tet)...",
        tet_count,
        tet_data.len() as f64 / 1e6,
        tet_stride,
    );
    let t0 = web_time::Instant::now();

    let nc_usize = nc as usize;
    let total_dims = nc_usize * 3; // SH floats per tet in planar layout

    // Allocate output arrays
    let mut indices = vec![0u32; tet_count as usize * 4];
    let mut densities = vec![0.0f32; tet_count as usize];
    let mut color_grads = vec![0.0f32; tet_count as usize * 3];
    let mut sh_coeffs = vec![0.0f32; tet_count as usize * total_dims];

    // Parallel parse: indices (4 u32 per tet)
    let _n_tets = tet_count as usize;
    par_chunks_for_each!(indices, 4, |(t, idx): (usize, &mut [u32])| {
        let rec = &tet_data[t * tet_stride + 1..]; // skip list count byte
        for k in 0..4 {
            idx[k] = i32::from_le_bytes(rec[k * 4..k * 4 + 4].try_into().unwrap()) as u32;
        }
    });

    // Parallel parse: density + gradients + SH (all scalar properties)
    // Scalar props start at offset 17 within each tet record (1 list_count + 16 indices)
    let scalar_off = 17usize;

    par_chunks_for_each!(densities, 1, |(t, d): (usize, &mut [f32])| {
        let off = t * tet_stride + scalar_off;
        d[0] = f32::from_le_bytes(tet_data[off..off + 4].try_into().unwrap());
    });

    par_chunks_for_each!(color_grads, 3, |(t, g): (usize, &mut [f32])| {
        let off = t * tet_stride + scalar_off + 4;
        for k in 0..3 {
            g[k] = f32::from_le_bytes(tet_data[off + k * 4..off + k * 4 + 4].try_into().unwrap());
        }
    });

    // SH: interleaved [sh_0_r, sh_0_g, sh_0_b, sh_1_r, ...] → planar [R..., G..., B...]
    let sh_byte_off = scalar_off + 16; // density(4) + grad(12)
    par_chunks_for_each!(sh_coeffs, total_dims, |(t, sh_out): (usize, &mut [f32])| {
        let off = t * tet_stride + sh_byte_off;
        for coeff in 0..nc_usize {
            for ch in 0..3usize {
                let src = off + (coeff * 3 + ch) * 4;
                sh_out[ch * nc_usize + coeff] =
                    f32::from_le_bytes(tet_data[src..src + 4].try_into().unwrap());
            }
        }
    });

    log::info!("Tet parsing: {:.2}s", t0.elapsed().as_secs_f64());

    // --- Compute circumspheres ---
    log::info!("Computing circumspheres ({} tets)...", tet_count);
    let t0 = web_time::Instant::now();
    let circumdata = compute_circumspheres_parallel(&vertices, &indices, tet_count as usize);
    log::info!("Circumspheres: {:.2}s", t0.elapsed().as_secs_f64());

    log::info!(
        "Total PLY parse time: {:.2}s",
        t_total.elapsed().as_secs_f64()
    );

    let sh = ShCoeffs {
        coeffs: sh_coeffs,
        degree: sh_degree,
    };

    Ok((
        SceneData {
            vertices,
            indices,
            densities,
            color_grads,
            circumdata,
            start_pose: [0.0; 7],
            vertex_count,
            tet_count,
            visibility: None,
        },
        sh,
        None, // PLY files don't have tagged extensions
    ))
}

/// Find the byte offset just past `end_header\n`.
fn find_header_end(data: &[u8]) -> Option<usize> {
    let marker = b"end_header\n";
    data.windows(marker.len())
        .position(|w| w == marker)
        .map(|pos| pos + marker.len())
}

/// Load a ground truth image for training.
pub fn load_image(path: &std::path::Path) -> Result<(Vec<f32>, u32, u32)> {
    let img = image::open(path)
        .with_context(|| format!("Failed to load image: {}", path.display()))?
        .to_rgb32f();
    let (w, h) = img.dimensions();
    let data: Vec<f32> = img.into_raw();
    Ok((data, w, h))
}
