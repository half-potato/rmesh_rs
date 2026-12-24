//! RMESH003: Compact, 2D-WebP-atlas compressed, HTTP-Range streamable radiance mesh decoder.
//!
//! Supports both:
//!   - Direct single-call loading via [`load_rmesh003`] (used transparently by `rmesh_data::load_rmesh`)
//!   - Progressive HTTP-Range chunked streaming via [`Rmesh003Stream`], where every tier prefix
//!     `0..=k` assembles a complete, cavity-free valid 3D Delaunay triangulation ready for rendering
//!     and light baking, and face-texture atlas chunks attach incrementally as they arrive.

use anyhow::{bail, ensure, Context, Result};
use flate2::read::ZlibDecoder;
use std::collections::BTreeMap;
use std::io::Read;

use crate::{compute_circumspheres_parallel, FaceTextureData, LodData, PbrData, SceneData, ShCoeffs};

pub const MAGIC_RMESH003: &[u8; 8] = b"RMESH003";
const MAGIC_MANIFEST: u32 = 0x4D334D52; // "RM3M"
const FORMAT_VERSION: u32 = 1;

pub const FLAG_HAS_LOD: u32 = 1 << 0;
pub const FLAG_HAS_FT_ALBEDO: u32 = 1 << 1;
pub const FLAG_HAS_FT_MATERIAL: u32 = 1 << 2;
pub const FLAG_HAS_FT_NORMAL: u32 = 1 << 3;
pub const FLAG_HAS_EMPTY_HULL: u32 = 1 << 4;
pub const FLAG_FT_SRGB_WEBP: u32 = 1 << 5;
pub const FLAG_RETRO_CUBIC: u32 = 1 << 6;

fn srgb_u8_to_lin_u8(v: u8) -> u8 {
    let u = v as f64 / 255.0;
    let lin = if u <= 0.04045 {
        u / 12.92
    } else {
        ((u + 0.055) / 1.055).powf(2.4)
    };
    (lin.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn build_srgb_to_lin_lut() -> [u8; 256] {
    let mut lut = [0u8; 256];
    for i in 0..256 {
        lut[i] = srgb_u8_to_lin_u8(i as u8);
    }
    lut
}

pub const CODEC_RAW: u32 = 0;
pub const CODEC_DEFLATE: u32 = 1;
pub const CODEC_BROTLI: u32 = 2;

pub const KIND_GEOM_TIER: u32 = 0;
pub const KIND_LOD_GRAPH: u32 = 1;
pub const KIND_FT_ALBEDO: u32 = 2;
pub const KIND_FT_MATERIAL: u32 = 3;
pub const KIND_FT_NORMAL: u32 = 4;
pub const KIND_EMPTY_HULL: u32 = 5;

const MAX_ATLAS_PAGE_HEIGHT: u32 = 8192;
const DENSITY_LOG_MIN: f64 = -12.0;
const DENSITY_LOG_SPAN: f64 = 28.0;
const DENSITY_LOG_MAX_Q: f64 = 4094.0; // 4095 - 1

#[derive(Clone, Debug)]
pub struct Rmesh003Header {
    pub version: u32,
    pub flags: u32,
    pub manifest_off: u64,
    pub manifest_len: u32,
    pub manifest_codec: u32,
}

#[derive(Clone, Debug)]
pub struct TierDesc {
    pub tier_id: u32,
    pub vert_prefix: u32,
    pub tet_prefix: u32,
    pub cut_tets: u32,
    pub min_node_lvl: u32,
    pub max_active: u32,
}

#[derive(Clone, Debug)]
pub struct ChunkDesc {
    pub chunk_id: u32,
    pub kind: u32,
    pub tier: u32,
    pub codec: u32,
    pub offset: u64,
    pub compressed_len: u32,
    pub raw_len: u32,
    pub v_start: u32,
    pub v_count: u32,
    pub t_start: u32,
    pub t_count: u32,
    pub meta0: u32,
    pub meta1: u32,
}

#[derive(Clone, Debug)]
pub struct Rmesh003Manifest {
    pub flags: u32,
    pub start_pose: [f32; 7],
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub min_t: [f32; 2],
    pub total_verts: u32,
    pub total_tets: u32,
    pub base_tets: u32,
    pub max_active_tets: u32,
    pub lod_num_nodes: u32,
    pub lod_num_levels: u32,
    pub num_tiers: u32,
    pub v_quant_bits: u32,
    pub n_quant_bits: u32,
    pub energy_meta: Vec<u8>,
    pub tone_curve: Vec<f32>,
    pub energy_lut: Vec<f32>,
    pub tiers: Vec<TierDesc>,
    pub chunks: Vec<ChunkDesc>,
}

// ---------------------------------------------------------------------------
// Low-level readers & decompressors
// ---------------------------------------------------------------------------

fn decompress_chunk(data: &[u8], codec: u32) -> Result<Vec<u8>> {
    match codec {
        CODEC_RAW => Ok(data.to_vec()),
        CODEC_DEFLATE => {
            let mut dec = ZlibDecoder::new(data);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .context("Failed to inflate RMESH003 deflate chunk")?;
            Ok(out)
        }
        CODEC_BROTLI => {
            let mut dec = brotli_decompressor::Decompressor::new(data, 16 * 1024);
            let mut out = Vec::new();
            dec.read_to_end(&mut out)
                .context("Failed to decompress RMESH003 brotli chunk")?;
            Ok(out)
        }
        _ => bail!("Unsupported RMESH003 codec {codec}"),
    }
}

fn read_u32(data: &[u8], p: &mut usize) -> Result<u32> {
    let b = data.get(*p..*p + 4).context("Truncated RMESH003 u32")?;
    *p += 4;
    Ok(u32::from_le_bytes(b.try_into().unwrap()))
}

fn read_u64(data: &[u8], p: &mut usize) -> Result<u64> {
    let b = data.get(*p..*p + 8).context("Truncated RMESH003 u64")?;
    *p += 8;
    Ok(u64::from_le_bytes(b.try_into().unwrap()))
}

fn read_f32(data: &[u8], p: &mut usize) -> Result<f32> {
    Ok(f32::from_bits(read_u32(data, p)?))
}

fn unbyte_plane_u32(data: &[u8], p: &mut usize, count: usize) -> Result<Vec<u32>> {
    let nbytes = count.checked_mul(4).context("u32 plane size overflow")?;
    let sl = data.get(*p..*p + nbytes).context("Truncated u32 byte planes")?;
    *p += nbytes;
    let p0 = &sl[0..count];
    let p1 = &sl[count..2 * count];
    let p2 = &sl[2 * count..3 * count];
    let p3 = &sl[3 * count..4 * count];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push(
            (p0[i] as u32)
                | ((p1[i] as u32) << 8)
                | ((p2[i] as u32) << 16)
                | ((p3[i] as u32) << 24),
        );
    }
    Ok(out)
}

fn unbyte_plane_u16(data: &[u8], p: &mut usize, count: usize) -> Result<Vec<u16>> {
    let nbytes = count.checked_mul(2).context("u16 plane size overflow")?;
    let sl = data.get(*p..*p + nbytes).context("Truncated u16 byte planes")?;
    *p += nbytes;
    let p0 = &sl[0..count];
    let p1 = &sl[count..2 * count];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        out.push((p0[i] as u16) | ((p1[i] as u16) << 8));
    }
    Ok(out)
}

fn unbyte_plane_i24(data: &[u8], p: &mut usize, count: usize) -> Result<Vec<i32>> {
    let nbytes = count.checked_mul(3).context("i24 plane size overflow")?;
    let sl = data.get(*p..*p + nbytes).context("Truncated i24 byte planes")?;
    *p += nbytes;
    let p0 = &sl[0..count];
    let p1 = &sl[count..2 * count];
    let p2 = &sl[2 * count..3 * count];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let sign = if (p2[i] & 0x80) != 0 { 0xFF00_0000u32 } else { 0 };
        let u = (p0[i] as u32) | ((p1[i] as u32) << 8) | ((p2[i] as u32) << 16) | sign;
        out.push(u as i32);
    }
    Ok(out)
}

fn delta_u8_decode(data: &[u8], p: &mut usize, count: usize) -> Result<Vec<u8>> {
    let sl = data.get(*p..*p + count).context("Truncated delta u8")?;
    *p += count;
    let mut out = Vec::with_capacity(count);
    let mut acc: u8 = 0;
    for &d in sl {
        acc = acc.wrapping_add(d);
        out.push(acc);
    }
    Ok(out)
}

fn decode_density_log12(q: u16) -> f32 {
    if q == 0 {
        0.0
    } else {
        let t = (q as f64 - 1.0) / DENSITY_LOG_MAX_Q;
        (DENSITY_LOG_MIN + t * DENSITY_LOG_SPAN).exp() as f32
    }
}

fn oct_decode(ox: i16, oy: i16, bits: u32) -> [f32; 3] {
    let qmax = ((1i32 << (bits - 1)) - 1) as f32;
    let fx = (ox as f32 / qmax).clamp(-1.0, 1.0);
    let fy = (oy as f32 / qmax).clamp(-1.0, 1.0);
    let z = 1.0 - fx.abs() - fy.abs();
    let t = (-z).max(0.0);
    let x = fx + if fx >= 0.0 { -t } else { t };
    let y = fy + if fy >= 0.0 { -t } else { t };
    let len = (x * x + y * y + z * z).sqrt().max(1e-8);
    [x / len, y / len, z / len]
}

// ---------------------------------------------------------------------------
// Deterministic 2D WebP Face-Texture Atlas Unpacker
// ---------------------------------------------------------------------------

struct AtlasPlacement {
    r: u32,
    pair_start: u32,
    pairs_here: u32,
    y_off: u32,
    tiles_per_row: u32,
}

struct AtlasPagePlan {
    _height: u32,
    placements: Vec<AtlasPlacement>,
}

fn plan_atlas_pages(res_counts: &[u32], atlas_width: u32) -> Result<Vec<AtlasPagePlan>> {
    let mut pages = Vec::new();
    let mut cur_y = 0u32;
    let mut cur_placements = Vec::new();

    for (r_idx, &cnt) in res_counts.iter().enumerate().skip(1) {
        if cnt == 0 {
            continue;
        }
        let r = r_idx as u32;
        let n_pairs = cnt.div_ceil(2);
        let tile_w = r;
        let tile_h = r + 1;
        let tiles_per_row = atlas_width / tile_w;
        ensure!(
            tiles_per_row >= 1,
            "Atlas width {atlas_width} too small for chart resolution {r}"
        );
        let mut pair_idx = 0u32;
        while pair_idx < n_pairs {
            if cur_y + tile_h > MAX_ATLAS_PAGE_HEIGHT && cur_y > 0 {
                pages.push(AtlasPagePlan {
                    _height: cur_y,
                    placements: std::mem::take(&mut cur_placements),
                });
                cur_y = 0;
            }
            let max_rows = ((MAX_ATLAS_PAGE_HEIGHT - cur_y) / tile_h).max(1);
            let rem_pairs = n_pairs - pair_idx;
            let rows_here = rem_pairs.div_ceil(tiles_per_row).min(max_rows);
            let pairs_here = rem_pairs.min(rows_here * tiles_per_row);
            cur_placements.push(AtlasPlacement {
                r,
                pair_start: pair_idx,
                pairs_here,
                y_off: cur_y,
                tiles_per_row,
            });
            cur_y += rows_here * tile_h;
            pair_idx += pairs_here;
        }
    }
    if cur_y > 0 {
        pages.push(AtlasPagePlan {
            _height: cur_y,
            placements: cur_placements,
        });
    }
    Ok(pages)
}

fn decode_webp_rgb(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>)> {
    let img = image::load_from_memory_with_format(bytes, image::ImageFormat::WebP)
        .context("Failed to decode RMESH003 WebP atlas page")?;
    let rgb = img.to_rgb8();
    let (w, h) = rgb.dimensions();
    Ok((w, h, rgb.into_raw()))
}

/// Unpack WebP atlas pages into packed site u32s (`rgb8` when `luma_only == false`, or raw `u8`
/// in low byte when `luma_only == true`). Also computes `(site_offset, res)` chart table.
fn decode_atlas_rgb_pages(
    webp_pages: &[&[u8]],
    res_counts: &[u32],
    atlas_width: u32,
    luma_only: bool,
) -> Result<(Vec<[u8; 3]>, Vec<[i32; 2]>)> {
    let plans = plan_atlas_pages(res_counts, atlas_width)?;
    ensure!(
        plans.len() == webp_pages.len(),
        "RMESH003 atlas page count mismatch: expected {}, got {}",
        plans.len(),
        webp_pages.len()
    );

    let total_charts: usize = res_counts.iter().map(|&c| c as usize).sum();
    let mut charts = Vec::with_capacity(total_charts);
    let mut res_chart_start = vec![0usize; res_counts.len() + 1];
    let mut cur_s = 0usize;
    for (r, &cnt) in res_counts.iter().enumerate() {
        res_chart_start[r] = charts.len();
        if cnt > 0 && r > 0 {
            let n_sites = r * (r + 1) / 2;
            for _ in 0..cnt {
                charts.push([cur_s as i32, r as i32]);
                cur_s += n_sites;
            }
        }
    }
    let mut sites = vec![[0u8; 3]; cur_s];

    for (plan, &wbytes) in plans.iter().zip(webp_pages.iter()) {
        let (w, _h, rgb) = decode_webp_rgb(wbytes)?;
        ensure!(
            w == atlas_width,
            "RMESH003 atlas width mismatch: expected {atlas_width}, got {w}"
        );
        let stride = w as usize * 3;
        for pl in &plan.placements {
            let r = pl.r as usize;
            let c_base = res_chart_start[r];
            let c_cnt = res_counts[r] as usize;
            for local_p in 0..pl.pairs_here as usize {
                let p_id = pl.pair_start as usize + local_p;
                let tx = (local_p % pl.tiles_per_row as usize) * r;
                let ty = pl.y_off as usize + (local_p / pl.tiles_per_row as usize) * (r + 1);

                let c0 = c_base + 2 * p_id;
                let off0 = charts[c0][0] as usize;
                let mut k = 0usize;
                for j in 0..r {
                    let row_off = (ty + j) * stride;
                    for i in 0..(r - j) {
                        let px = row_off + (tx + i) * 3;
                        sites[off0 + k] = if luma_only {
                            [rgb[px + 1], 0, 0]
                        } else {
                            [rgb[px], rgb[px + 1], rgb[px + 2]]
                        };
                        k += 1;
                    }
                }

                let c1 = c0 + 1;
                if 2 * p_id + 1 < c_cnt {
                    let off1 = charts[c1][0] as usize;
                    let mut k1 = 0usize;
                    for j in 0..r {
                        let row_off = (ty + (r - j)) * stride;
                        for i in 0..(r - j) {
                            let px = row_off + (tx + (r - 1 - i)) * 3;
                            sites[off1 + k1] = if luma_only {
                                [rgb[px + 1], 0, 0]
                            } else {
                                [rgb[px], rgb[px + 1], rgb[px + 2]]
                            };
                            k1 += 1;
                        }
                    }
                }
            }
        }
    }

    Ok((sites, charts))
}

// ---------------------------------------------------------------------------
// Header & Manifest parsing
// ---------------------------------------------------------------------------

pub fn parse_header(data: &[u8]) -> Result<Rmesh003Header> {
    ensure!(data.len() >= 32, "Truncated RMESH003 header");
    ensure!(&data[0..8] == MAGIC_RMESH003, "Invalid RMESH003 magic");
    let mut p = 8usize;
    let version = read_u32(data, &mut p)?;
    ensure!(version == FORMAT_VERSION, "Unsupported RMESH003 version {version}");
    let flags = read_u32(data, &mut p)?;
    let manifest_off = read_u64(data, &mut p)?;
    let manifest_len = read_u32(data, &mut p)?;
    let manifest_codec = read_u32(data, &mut p)?;
    Ok(Rmesh003Header {
        version,
        flags,
        manifest_off,
        manifest_len,
        manifest_codec,
    })
}

pub fn parse_manifest(header: &Rmesh003Header, compressed_manifest: &[u8]) -> Result<Rmesh003Manifest> {
    let raw = decompress_chunk(compressed_manifest, header.manifest_codec)?;
    let mut p = 0usize;
    let magic = read_u32(&raw, &mut p)?;
    let ver = read_u32(&raw, &mut p)?;
    ensure!(
        magic == MAGIC_MANIFEST && ver == FORMAT_VERSION,
        "Invalid RMESH003 manifest header"
    );

    let mut sp8 = [0.0f32; 8];
    for v in &mut sp8 {
        *v = read_f32(&raw, &mut p)?;
    }
    let mut bbox_min = [0.0f32; 3];
    for v in &mut bbox_min {
        *v = read_f32(&raw, &mut p)?;
    }
    let mut bbox_max = [0.0f32; 3];
    for v in &mut bbox_max {
        *v = read_f32(&raw, &mut p)?;
    }
    let min_t = [read_f32(&raw, &mut p)?, read_f32(&raw, &mut p)?];

    let total_verts = read_u32(&raw, &mut p)?;
    let total_tets = read_u32(&raw, &mut p)?;
    let base_tets = read_u32(&raw, &mut p)?;
    let max_active_tets = read_u32(&raw, &mut p)?;
    let lod_num_nodes = read_u32(&raw, &mut p)?;
    let lod_num_levels = read_u32(&raw, &mut p)?;
    let num_tiers = read_u32(&raw, &mut p)?;
    let num_chunks = read_u32(&raw, &mut p)?;
    let v_quant_bits = read_u32(&raw, &mut p)?;
    let n_quant_bits = read_u32(&raw, &mut p)?;
    ensure!(num_tiers >= 1 && v_quant_bits >= 8 && v_quant_bits <= 24, "Invalid RMESH003 quant/tier params");
    ensure!(n_quant_bits >= 4 && n_quant_bits <= 16, "Invalid RMESH003 normal quant bits");

    let meta_len = read_u32(&raw, &mut p)? as usize;
    let energy_meta = raw
        .get(p..p + meta_len)
        .context("Truncated energy_meta")?
        .to_vec();
    p = (p + meta_len + 3) & !3;

    let tc_len = read_u32(&raw, &mut p)? as usize;
    let mut tone_curve = Vec::with_capacity(tc_len);
    for _ in 0..tc_len {
        tone_curve.push(read_f32(&raw, &mut p)?);
    }

    let mut table = Vec::with_capacity(2 * 65 * 65);
    for _ in 0..(2 * 65 * 65) {
        table.push(read_f32(&raw, &mut p)?);
    }
    let mut avg = Vec::with_capacity(2 * 65);
    for _ in 0..(2 * 65) {
        avg.push(read_f32(&raw, &mut p)?);
    }
    let mut energy_lut = Vec::with_capacity(65 * 65 * 4);
    for y in 0..65 {
        for x in 0..65 {
            energy_lut.extend_from_slice(&[
                table[y * 65 + x],
                table[65 * 65 + y * 65 + x],
                avg[y],
                avg[65 + y],
            ]);
        }
    }

    let mut tiers = Vec::with_capacity(num_tiers as usize);
    for _ in 0..num_tiers {
        tiers.push(TierDesc {
            tier_id: read_u32(&raw, &mut p)?,
            vert_prefix: read_u32(&raw, &mut p)?,
            tet_prefix: read_u32(&raw, &mut p)?,
            cut_tets: read_u32(&raw, &mut p)?,
            min_node_lvl: read_u32(&raw, &mut p)?,
            max_active: read_u32(&raw, &mut p)?,
        });
    }

    let mut chunks = Vec::with_capacity(num_chunks as usize);
    for _ in 0..num_chunks {
        chunks.push(ChunkDesc {
            chunk_id: read_u32(&raw, &mut p)?,
            kind: read_u32(&raw, &mut p)?,
            tier: read_u32(&raw, &mut p)?,
            codec: read_u32(&raw, &mut p)?,
            offset: read_u64(&raw, &mut p)?,
            compressed_len: read_u32(&raw, &mut p)?,
            raw_len: read_u32(&raw, &mut p)?,
            v_start: read_u32(&raw, &mut p)?,
            v_count: read_u32(&raw, &mut p)?,
            t_start: read_u32(&raw, &mut p)?,
            t_count: read_u32(&raw, &mut p)?,
            meta0: read_u32(&raw, &mut p)?,
            meta1: read_u32(&raw, &mut p)?,
        });
    }

    let mut start_pose = [0.0f32; 7];
    start_pose.copy_from_slice(&sp8[..7]);

    Ok(Rmesh003Manifest {
        flags: header.flags,
        start_pose,
        bbox_min,
        bbox_max,
        min_t,
        total_verts,
        total_tets,
        base_tets,
        max_active_tets,
        lod_num_nodes,
        lod_num_levels,
        num_tiers,
        v_quant_bits,
        n_quant_bits,
        energy_meta,
        tone_curve,
        energy_lut,
        tiers,
        chunks,
    })
}

// ---------------------------------------------------------------------------
// Stateful Progressive Stream Decoder
// ---------------------------------------------------------------------------

struct GeomTierData {
    verts: Vec<f32>,
    geom_normals: Vec<f32>,
    indices: Vec<u32>,
    densities: Vec<f32>,
    albedo: Vec<u8>,
    fresnel: Vec<u8>,
    roughness: Vec<u8>,
    backscatter: Vec<u8>,
    lod_bd: Vec<[i32; 2]>,
}

struct FtTierAlbedo {
    t_start: usize,
    t_count: usize,
    face_ids: Vec<i32>,
    res_counts: Vec<u32>,
    atlas_width: u32,
    charts: Vec<[i32; 2]>,
    albedo_rgb: Vec<[u8; 3]>,
}

struct FtTierMaterial {
    f0_rgb: Vec<[u8; 3]>,
    roughness: Vec<u8>,
    retro: Vec<u8>,
}

struct FtTierNormal {
    normal_dn: Vec<[u8; 3]>,
}

pub struct Rmesh003Stream {
    pub manifest: Rmesh003Manifest,
    geom_tiers: BTreeMap<u32, GeomTierData>,
    lod_nodes: Option<Vec<[f32; 5]>>,
    node_levels: Option<Vec<u8>>,
    ft_albedo: BTreeMap<u32, FtTierAlbedo>,
    ft_material: BTreeMap<u32, FtTierMaterial>,
    ft_normal: BTreeMap<u32, FtTierNormal>,
    empty_indices: Vec<u32>,
    chunks_applied: Vec<bool>,
}

impl Rmesh003Stream {
    pub fn new(header: &Rmesh003Header, compressed_manifest: &[u8]) -> Result<Self> {
        let manifest = parse_manifest(header, compressed_manifest)?;
        let n_chunks = manifest.chunks.len();
        Ok(Self {
            manifest,
            geom_tiers: BTreeMap::new(),
            lod_nodes: None,
            node_levels: None,
            ft_albedo: BTreeMap::new(),
            ft_material: BTreeMap::new(),
            ft_normal: BTreeMap::new(),
            empty_indices: Vec::new(),
            chunks_applied: vec![false; n_chunks],
        })
    }

    pub fn has_chunk(&self, chunk_id: u32) -> bool {
        self.chunks_applied
            .get(chunk_id as usize)
            .copied()
            .unwrap_or(false)
    }

    /// Returns the highest contiguous geometry tier `0..=k` currently loaded.
    pub fn loaded_max_tier(&self) -> Option<u32> {
        let mut best = None;
        for t in 0..self.manifest.num_tiers {
            if self.geom_tiers.contains_key(&t) {
                best = Some(t);
            } else {
                break;
            }
        }
        best
    }

    /// Compute the recommended maximum progressive tier (`0..num_tiers-1`) that fits within a
    /// device's `max_storage_buffer_binding_size` (e.g. 128 MB on mobile WebGPU).
    pub fn max_tier_for_storage_limit(&self, max_storage_bytes: u64, mobile_cap: bool) -> u32 {
        let mut best = 0u32;
        for td in &self.manifest.tiers {
            // Largest per-tet storage buffer in rmesh_rs is 32 bytes/tet (e.g. sort/interval buffers
            // sized to max_active, plus tet_indices 16B/tet * tet_prefix). Keep generous safety margin.
            let pool_bytes = td.tet_prefix as u64 * 16;
            let active_bytes = td.max_active as u64 * 48;
            let fits_buf = pool_bytes.max(active_bytes) < (max_storage_bytes * 85 / 100);
            if !fits_buf {
                break;
            }
            best = td.tier_id;
            if mobile_cap && td.cut_tets >= 1_200_000 {
                break;
            }
        }
        best
    }

    /// Decode and integrate a single chunk (from HTTP Range fetch or local slice).
    pub fn apply_chunk(&mut self, chunk_id: u32, compressed: &[u8]) -> Result<()> {
        let ch = self
            .manifest
            .chunks
            .get(chunk_id as usize)
            .cloned()
            .with_context(|| format!("Invalid RMESH003 chunk_id {chunk_id}"))?;
        ensure!(
            compressed.len() == ch.compressed_len as usize,
            "Chunk {chunk_id} size mismatch: expected {}, got {}",
            ch.compressed_len,
            compressed.len()
        );

        let bbox_min = [
            self.manifest.bbox_min[0] as f64,
            self.manifest.bbox_min[1] as f64,
            self.manifest.bbox_min[2] as f64,
        ];
        let span = [
            ((self.manifest.bbox_max[0] - self.manifest.bbox_min[0]) as f64).max(1e-6),
            ((self.manifest.bbox_max[1] - self.manifest.bbox_min[1]) as f64).max(1e-6),
            ((self.manifest.bbox_max[2] - self.manifest.bbox_min[2]) as f64).max(1e-6),
        ];

        match ch.kind {
            KIND_LOD_GRAPH => {
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let nn = ch.meta0 as usize;
                let levels = raw.get(p..p + nn).context("Truncated node_levels")?.to_vec();
                p += nn;
                let cx_d = unbyte_plane_u16(&raw, &mut p, nn)?;
                let cy_d = unbyte_plane_u16(&raw, &mut p, nn)?;
                let cz_d = unbyte_plane_u16(&raw, &mut p, nn)?;
                let rad_u = unbyte_plane_u32(&raw, &mut p, nn)?;
                let err_u = unbyte_plane_u32(&raw, &mut p, nn)?;
                let mut nodes = Vec::with_capacity(nn);
                let (mut ax, mut ay, mut az) = (0u16, 0u16, 0u16);
                for i in 0..nn {
                    ax = ax.wrapping_add(cx_d[i]);
                    ay = ay.wrapping_add(cy_d[i]);
                    az = az.wrapping_add(cz_d[i]);
                    nodes.push([
                        (bbox_min[0] + (ax as f64 / 65535.0) * span[0]) as f32,
                        (bbox_min[1] + (ay as f64 / 65535.0) * span[1]) as f32,
                        (bbox_min[2] + (az as f64 / 65535.0) * span[2]) as f32,
                        f32::from_bits(rad_u[i]),
                        f32::from_bits(err_u[i]),
                    ]);
                }
                self.node_levels = Some(levels);
                self.lod_nodes = Some(nodes);
            }

            KIND_GEOM_TIER => {
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let vc = ch.v_count as usize;
                let tc = ch.t_count as usize;
                let has_lod = (self.manifest.flags & FLAG_HAS_LOD) != 0;
                let vq_max = ((1u32 << self.manifest.v_quant_bits) - 1) as f64;
                let nbits = self.manifest.n_quant_bits;

                let mut verts = Vec::with_capacity(vc * 3);
                let mut geom_normals = Vec::with_capacity(vc * 3);
                if vc > 0 {
                    let dx = unbyte_plane_i24(&raw, &mut p, vc)?;
                    let dy = unbyte_plane_i24(&raw, &mut p, vc)?;
                    let dz = unbyte_plane_i24(&raw, &mut p, vc)?;
                    let (mut qx, mut qy, mut qz) = (0i64, 0i64, 0i64);
                    for i in 0..vc {
                        qx += dx[i] as i64;
                        qy += dy[i] as i64;
                        qz += dz[i] as i64;
                        verts.push((bbox_min[0] + (qx as f64 / vq_max) * span[0]) as f32);
                        verts.push((bbox_min[1] + (qy as f64 / vq_max) * span[1]) as f32);
                        verts.push((bbox_min[2] + (qz as f64 / vq_max) * span[2]) as f32);
                    }
                    let ox_d = unbyte_plane_u16(&raw, &mut p, vc)?;
                    let oy_d = unbyte_plane_u16(&raw, &mut p, vc)?;
                    let (mut ax, mut ay) = (0u16, 0u16);
                    for i in 0..vc {
                        ax = ax.wrapping_add(ox_d[i]);
                        ay = ay.wrapping_add(oy_d[i]);
                        let n = oct_decode(ax as i16, ay as i16, nbits);
                        geom_normals.extend_from_slice(&n);
                    }
                }

                let mut indices = Vec::with_capacity(tc * 4);
                let mut densities = Vec::with_capacity(tc);
                let mut albedo = Vec::with_capacity(tc * 3);
                let mut fresnel = Vec::with_capacity(tc * 3);
                let mut roughness = Vec::with_capacity(tc);
                let mut backscatter = Vec::with_capacity(tc);
                let mut lod_bd = Vec::with_capacity(if has_lod { tc } else { 0 });

                if tc > 0 {
                    let dv0 = unbyte_plane_u32(&raw, &mut p, tc)?;
                    let d1 = unbyte_plane_u32(&raw, &mut p, tc)?;
                    let d2 = unbyte_plane_u32(&raw, &mut p, tc)?;
                    let d3 = unbyte_plane_u32(&raw, &mut p, tc)?;
                    let mut v0 = 0u32;
                    for i in 0..tc {
                        v0 = v0.wrapping_add(dv0[i]);
                        indices.push(v0);
                        indices.push(v0.wrapping_add(d1[i]));
                        indices.push(v0.wrapping_add(d2[i]));
                        indices.push(v0.wrapping_add(d3[i]));
                    }

                    let dq = unbyte_plane_u16(&raw, &mut p, tc)?;
                    for q in dq {
                        densities.push(decode_density_log12(q));
                    }

                    let alb_r = delta_u8_decode(&raw, &mut p, tc)?;
                    let alb_g = delta_u8_decode(&raw, &mut p, tc)?;
                    let alb_b = delta_u8_decode(&raw, &mut p, tc)?;
                    for i in 0..tc {
                        albedo.push(alb_r[i]);
                        albedo.push(alb_g[i]);
                        albedo.push(alb_b[i]);
                    }
                    let f0_r = delta_u8_decode(&raw, &mut p, tc)?;
                    let f0_g = delta_u8_decode(&raw, &mut p, tc)?;
                    let f0_b = delta_u8_decode(&raw, &mut p, tc)?;
                    for i in 0..tc {
                        fresnel.push(f0_r[i]);
                        fresnel.push(f0_g[i]);
                        fresnel.push(f0_b[i]);
                    }
                    roughness = delta_u8_decode(&raw, &mut p, tc)?;
                    backscatter = delta_u8_decode(&raw, &mut p, tc)?;

                    if has_lod {
                        let b_u = unbyte_plane_u32(&raw, &mut p, tc)?;
                        let d_u = unbyte_plane_u32(&raw, &mut p, tc)?;
                        for i in 0..tc {
                            lod_bd.push([b_u[i] as i32, d_u[i] as i32]);
                        }
                    }
                }

                self.geom_tiers.insert(
                    ch.tier,
                    GeomTierData {
                        verts,
                        geom_normals,
                        indices,
                        densities,
                        albedo,
                        fresnel,
                        roughness,
                        backscatter,
                        lod_bd,
                    },
                );
            }

            KIND_FT_ALBEDO => {
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let fids_codec = read_u32(&raw, &mut p)?;
                let fids_clen = read_u32(&raw, &mut p)? as usize;
                let _fids_rlen = read_u32(&raw, &mut p)? as usize;
                let max_r = read_u32(&raw, &mut p)? as usize;
                let atlas_width = read_u32(&raw, &mut p)?;
                let num_pages = read_u32(&raw, &mut p)? as usize;

                let mut res_counts = Vec::with_capacity(max_r + 1);
                for _ in 0..=max_r {
                    res_counts.push(read_u32(&raw, &mut p)?);
                }
                let fids_comp = raw
                    .get(p..p + fids_clen)
                    .context("Truncated FT_ALBEDO face_ids")?;
                p = (p + fids_clen + 3) & !3;
                let fids_raw = decompress_chunk(fids_comp, fids_codec)?;
                let mut fp = 0usize;
                let fids_u = unbyte_plane_u32(&fids_raw, &mut fp, ch.t_count as usize * 4)?;
                let face_ids: Vec<i32> = fids_u.into_iter().map(|u| u as i32).collect();

                let mut page_slices = Vec::with_capacity(num_pages);
                for _ in 0..num_pages {
                    let plen = read_u32(&raw, &mut p)? as usize;
                    let sl = raw
                        .get(p..p + plen)
                        .context("Truncated FT_ALBEDO WebP page")?;
                    p = (p + plen + 3) & !3;
                    page_slices.push(sl);
                }
                let (mut albedo_rgb, charts) = if page_slices.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    decode_atlas_rgb_pages(&page_slices, &res_counts, atlas_width, false)?
                };
                if (self.manifest.flags & FLAG_FT_SRGB_WEBP) != 0 {
                    let lut = build_srgb_to_lin_lut();
                    for px in &mut albedo_rgb {
                        px[0] = lut[px[0] as usize];
                        px[1] = lut[px[1] as usize];
                        px[2] = lut[px[2] as usize];
                    }
                }
                self.ft_albedo.insert(
                    ch.tier,
                    FtTierAlbedo {
                        t_start: ch.t_start as usize,
                        t_count: ch.t_count as usize,
                        face_ids,
                        res_counts,
                        atlas_width,
                        charts,
                        albedo_rgb,
                    },
                );
            }

            KIND_FT_MATERIAL => {
                let alb = self
                    .ft_albedo
                    .get(&ch.tier)
                    .with_context(|| format!("FT_MATERIAL tier {} arrived before FT_ALBEDO", ch.tier))?;
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let num_pages = read_u32(&raw, &mut p)? as usize;
                let mut p_f0 = Vec::with_capacity(num_pages);
                let mut p_rgh = Vec::with_capacity(num_pages);
                let mut p_ret = Vec::with_capacity(num_pages);
                for _ in 0..num_pages {
                    let l0 = read_u32(&raw, &mut p)? as usize;
                    let l1 = read_u32(&raw, &mut p)? as usize;
                    let l2 = read_u32(&raw, &mut p)? as usize;
                    p_f0.push(raw.get(p..p + l0).context("Truncated FT_MATERIAL f0")?);
                    p = (p + l0 + 3) & !3;
                    p_rgh.push(raw.get(p..p + l1).context("Truncated FT_MATERIAL rgh")?);
                    p = (p + l1 + 3) & !3;
                    p_ret.push(raw.get(p..p + l2).context("Truncated FT_MATERIAL ret")?);
                    p = (p + l2 + 3) & !3;
                }
                let (mut f0_rgb, _) =
                    decode_atlas_rgb_pages(&p_f0, &alb.res_counts, alb.atlas_width, false)?;
                if (self.manifest.flags & FLAG_FT_SRGB_WEBP) != 0 {
                    let lut = build_srgb_to_lin_lut();
                    for px in &mut f0_rgb {
                        px[0] = lut[px[0] as usize];
                        px[1] = lut[px[1] as usize];
                        px[2] = lut[px[2] as usize];
                    }
                }
                let (rgh_rgb, _) =
                    decode_atlas_rgb_pages(&p_rgh, &alb.res_counts, alb.atlas_width, true)?;
                let (ret_rgb, _) =
                    decode_atlas_rgb_pages(&p_ret, &alb.res_counts, alb.atlas_width, true)?;
                let roughness: Vec<u8> = rgh_rgb.into_iter().map(|v| v[0]).collect();
                let retro: Vec<u8> = ret_rgb.into_iter().map(|v| v[0]).collect();
                self.ft_material.insert(
                    ch.tier,
                    FtTierMaterial {
                        f0_rgb,
                        roughness,
                        retro,
                    },
                );
            }

            KIND_FT_NORMAL => {
                let alb = self
                    .ft_albedo
                    .get(&ch.tier)
                    .with_context(|| format!("FT_NORMAL tier {} arrived before FT_ALBEDO", ch.tier))?;
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let num_pages = read_u32(&raw, &mut p)? as usize;
                let mut pages = Vec::with_capacity(num_pages);
                for _ in 0..num_pages {
                    let plen = read_u32(&raw, &mut p)? as usize;
                    pages.push(raw.get(p..p + plen).context("Truncated FT_NORMAL WebP")?);
                    p = (p + plen + 3) & !3;
                }
                let (normal_dn, _) =
                    decode_atlas_rgb_pages(&pages, &alb.res_counts, alb.atlas_width, false)?;
                self.ft_normal.insert(ch.tier, FtTierNormal { normal_dn });
            }

            KIND_EMPTY_HULL => {
                let raw = decompress_chunk(compressed, ch.codec)?;
                let mut p = 0usize;
                let ne = ch.meta0 as usize;
                let edv0 = unbyte_plane_u32(&raw, &mut p, ne)?;
                let ed1 = unbyte_plane_u32(&raw, &mut p, ne)?;
                let ed2 = unbyte_plane_u32(&raw, &mut p, ne)?;
                let ed3 = unbyte_plane_u32(&raw, &mut p, ne)?;
                let mut emp = Vec::with_capacity(ne * 4);
                let mut v0 = 0u32;
                for i in 0..ne {
                    v0 = v0.wrapping_add(edv0[i]);
                    emp.push(v0);
                    emp.push(v0.wrapping_add(ed1[i]));
                    emp.push(v0.wrapping_add(ed2[i]));
                    emp.push(v0.wrapping_add(ed3[i]));
                }
                self.empty_indices = emp;
            }

            other => bail!("Unknown RMESH003 chunk kind {other}"),
        }

        self.chunks_applied[chunk_id as usize] = true;
        Ok(())
    }

    /// Assemble a complete, valid `(SceneData, ShCoeffs, Option<PbrData>)` from all currently
    /// loaded chunks. Works cleanly at Tier 0 (instant coarse preview), intermediate tiers,
    /// and full resolution.
    pub fn build_scene(&self) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
        let max_tier = self
            .loaded_max_tier()
            .context("RMESH003: Tier 0 geometry has not been loaded yet")?;
        let td = &self.manifest.tiers[max_tier as usize];
        let nv = td.vert_prefix as usize;
        let nt = td.tet_prefix as usize;
        let has_lod = (self.manifest.flags & FLAG_HAS_LOD) != 0;
        let is_full_tiers = max_tier + 1 == self.manifest.num_tiers;

        // Concatenate contiguous geometry tiers 0..=max_tier
        let mut vertices = Vec::with_capacity(nv * 3);
        let mut geom_normals = Vec::with_capacity(nv * 3);
        let mut raw_indices = Vec::with_capacity(nt * 4);
        let mut raw_dens = Vec::with_capacity(nt);
        let mut raw_alb = Vec::with_capacity(nt * 3);
        let mut raw_f0 = Vec::with_capacity(nt * 3);
        let mut raw_rgh = Vec::with_capacity(nt);
        let mut raw_ret = Vec::with_capacity(nt);
        let mut raw_bd = Vec::with_capacity(if has_lod { nt } else { 0 });

        for t in 0..=max_tier {
            let g = self
                .geom_tiers
                .get(&t)
                .with_context(|| format!("Missing geometry tier {t}"))?;
            vertices.extend_from_slice(&g.verts);
            geom_normals.extend_from_slice(&g.geom_normals);
            raw_indices.extend_from_slice(&g.indices);
            raw_dens.extend_from_slice(&g.densities);
            raw_alb.extend_from_slice(&g.albedo);
            raw_f0.extend_from_slice(&g.fresnel);
            raw_rgh.extend_from_slice(&g.roughness);
            raw_ret.extend_from_slice(&g.backscatter);
            if has_lod {
                raw_bd.extend_from_slice(&g.lod_bd);
            }
        }
        ensure!(vertices.len() == nv * 3 && raw_dens.len() == nt, "RMESH003 tier prefix count mismatch");

        // Determine finest-cut-first tet permutation for the loaded tier prefix
        let min_unlocked_lvl = td.min_node_lvl as u8;
        let use_lod = has_lod && max_tier > 0 && self.lod_nodes.is_some() && self.node_levels.is_some();

        let (perm, base_tets_out, lod_out) = if use_lod {
            let levels = self.node_levels.as_ref().unwrap();
            let nodes = self.lod_nodes.as_ref().unwrap();
            let mut base_idx = Vec::with_capacity(td.cut_tets as usize);
            let mut coarse_idx = Vec::with_capacity(nt.saturating_sub(td.cut_tets as usize));
            let mut b_eff = Vec::with_capacity(nt);
            for (i, &[b, d]) in raw_bd.iter().enumerate() {
                let be = if b >= 0 && levels[b as usize] < min_unlocked_lvl {
                    -1
                } else {
                    b
                };
                b_eff.push(be);
                let d_ok = d < 0 || levels[d as usize] >= min_unlocked_lvl;
                if be < 0 && d_ok {
                    base_idx.push(i);
                } else {
                    coarse_idx.push(i);
                }
            }
            let base_cnt = base_idx.len() as u32;
            let mut perm = base_idx;
            perm.extend_from_slice(&coarse_idx);
            let mut tet_bd = Vec::with_capacity(nt);
            for &i in &perm {
                tet_bd.push([b_eff[i], raw_bd[i][1]]);
            }
            let max_act = if is_full_tiers {
                self.manifest.max_active_tets.min(nt as u32)
            } else {
                td.max_active.max(base_cnt).min(nt as u32)
            };
            let lod = LodData {
                base_tet_count: base_cnt,
                max_active_tets: max_act,
                num_nodes: nodes.len() as u32,
                num_levels: self.manifest.lod_num_levels,
                nodes: nodes.clone(),
                tet_bd,
            };
            (Some(perm), base_cnt, Some(lod))
        } else {
            (None, nt as u32, None)
        };

        let retro_cubic = (self.manifest.flags & FLAG_RETRO_CUBIC) != 0;
        let decode_retro = |u: u8| -> f32 {
            let v = u as f32 / 255.0;
            if retro_cubic { v * v * v } else { v }
        };

        // Reorder per-tet arrays if LOD finest-cut-first permutation applies
        let (indices, densities, albedo_f32, energy_material, roughness_f32) =
            if let Some(ref perm) = perm {
                let mut indices = Vec::with_capacity(nt * 4);
                let mut densities = Vec::with_capacity(nt);
                let mut albedo_f32 = Vec::with_capacity(nt * 3);
                let mut energy_material = Vec::with_capacity(nt * 5);
                let mut roughness_f32 = Vec::with_capacity(nt);
                for &i in perm {
                    indices.extend_from_slice(&raw_indices[i * 4..i * 4 + 4]);
                    densities.push(raw_dens[i]);
                    albedo_f32.push(raw_alb[i * 3] as f32 / 255.0);
                    albedo_f32.push(raw_alb[i * 3 + 1] as f32 / 255.0);
                    albedo_f32.push(raw_alb[i * 3 + 2] as f32 / 255.0);
                    let r = 0.04 + 0.96 * (raw_rgh[i] as f32 / 255.0);
                    roughness_f32.push(r);
                    energy_material.push(r);
                    energy_material.push(raw_f0[i * 3] as f32 / 255.0);
                    energy_material.push(raw_f0[i * 3 + 1] as f32 / 255.0);
                    energy_material.push(raw_f0[i * 3 + 2] as f32 / 255.0);
                    energy_material.push(decode_retro(raw_ret[i]));
                }
                (indices, densities, albedo_f32, energy_material, roughness_f32)
            } else {
                let mut albedo_f32 = Vec::with_capacity(nt * 3);
                let mut energy_material = Vec::with_capacity(nt * 5);
                let mut roughness_f32 = Vec::with_capacity(nt);
                for i in 0..nt {
                    albedo_f32.push(raw_alb[i * 3] as f32 / 255.0);
                    albedo_f32.push(raw_alb[i * 3 + 1] as f32 / 255.0);
                    albedo_f32.push(raw_alb[i * 3 + 2] as f32 / 255.0);
                    let r = 0.04 + 0.96 * (raw_rgh[i] as f32 / 255.0);
                    roughness_f32.push(r);
                    energy_material.push(r);
                    energy_material.push(raw_f0[i * 3] as f32 / 255.0);
                    energy_material.push(raw_f0[i * 3 + 1] as f32 / 255.0);
                    energy_material.push(raw_f0[i * 3 + 2] as f32 / 255.0);
                    energy_material.push(decode_retro(raw_ret[i]));
                }
                (raw_indices, raw_dens, albedo_f32, energy_material, roughness_f32)
            };

        // Assemble face textures from all loaded contiguous FT_ALBEDO tiers <= max_tier
        let mut loaded_ft_tiers = Vec::new();
        for t in 0..=max_tier {
            if self.ft_albedo.contains_key(&t) {
                loaded_ft_tiers.push(t);
            }
        }
        let face_textures = if !loaded_ft_tiers.is_empty() {
            let mut raw_fids = vec![-1i32; nt * 4];
            let mut charts_flat = Vec::new();
            let mut albedo_rgb8 = Vec::new();
            let mut site_cursor = 0i32;

            // Check if all loaded FT tiers that have charts also have material / normal chunks
            let all_have_mat = loaded_ft_tiers
                .iter()
                .all(|t| self.ft_albedo[t].charts.is_empty() || self.ft_material.contains_key(t));
            let all_have_norm = loaded_ft_tiers
                .iter()
                .all(|t| self.ft_albedo[t].charts.is_empty() || self.ft_normal.contains_key(t));
            let mut material_f0_retro8 = Vec::new();
            let mut normal_dn8 = Vec::new();

            for &t in &loaded_ft_tiers {
                let fa = &self.ft_albedo[&t];
                let dst0 = fa.t_start * 4;
                let dst1 = (fa.t_start + fa.t_count) * 4;
                if dst1 <= raw_fids.len() {
                    raw_fids[dst0..dst1].copy_from_slice(&fa.face_ids);
                }
                for &[off, res] in &fa.charts {
                    charts_flat.push(off + site_cursor);
                    charts_flat.push(res);
                }
                let fm_opt = if all_have_mat { self.ft_material.get(&t) } else { None };
                let fn_opt = if all_have_norm { self.ft_normal.get(&t) } else { None };
                for (si, rgb) in fa.albedo_rgb.iter().enumerate() {
                    let mut packed = (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16);
                    if let Some(fm) = fm_opt {
                        packed |= (fm.roughness[si] as u32) << 24;
                        let f0 = fm.f0_rgb[si];
                        material_f0_retro8.push(
                            (f0[0] as u32)
                                | ((f0[1] as u32) << 8)
                                | ((f0[2] as u32) << 16)
                                | ((fm.retro[si] as u32) << 24),
                        );
                    }
                    albedo_rgb8.push(packed);
                    if let Some(fnrm) = fn_opt {
                        let dn = fnrm.normal_dn[si];
                        normal_dn8.push(
                            (dn[0] as u32) | ((dn[1] as u32) << 8) | ((dn[2] as u32) << 16),
                        );
                    }
                }
                site_cursor += fa.albedo_rgb.len() as i32;
            }

            let num_charts = (charts_flat.len() / 2) as i32;
            // Clamp any reference to charts from not-yet-loaded tiers safely to -1
            for fid in &mut raw_fids {
                if *fid >= num_charts || *fid < -1 {
                    *fid = -1;
                }
            }
            let face_ids = if let Some(ref perm) = perm {
                let mut out = Vec::with_capacity(nt * 4);
                for &i in perm {
                    out.extend_from_slice(&raw_fids[i * 4..i * 4 + 4]);
                }
                out
            } else {
                raw_fids
            };
            if num_charts > 0 {
                Some(FaceTextureData {
                    face_ids,
                    charts: charts_flat,
                    albedo_rgb8,
                    material_f0_retro8,
                    normal_dn8,
                    retro_cubic,
                })
            } else {
                None
            }
        } else {
            None
        };

        let empty_indices = if is_full_tiers && !self.empty_indices.is_empty() {
            // Validate indices are within loaded nv
            if self.empty_indices.iter().all(|&i| (i as usize) < nv) {
                self.empty_indices.clone()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let circumdata = compute_circumspheres_parallel(&vertices, &indices, nt);
        let scene = SceneData {
            vertices,
            indices,
            densities,
            color_grads: vec![0.0f32; nt * 3],
            circumdata,
            start_pose: self.manifest.start_pose,
            vertex_count: nv as u32,
            tet_count: nt as u32,
            visibility: None,
        };
        let sh = ShCoeffs::zero(nt as u32);
        let pbr = PbrData {
            energy_material,
            energy_lut: self.manifest.energy_lut.clone(),
            geom_normals: geom_normals.clone(),
            render_min_t: Some(self.manifest.min_t[0]),
            empty_indices,
            face_textures,
            lod: lod_out,
            roughness: roughness_f32,
            env_feature: Vec::new(),
            albedo: albedo_f32,
            vertex_normals: geom_normals,
            tone_curve: self.manifest.tone_curve.clone(),
            metallic: Vec::new(),
            f0_dielectric: Vec::new(),
        };
        let _ = base_tets_out;
        Ok((scene, sh, Some(pbr)))
    }
}

/// Load a complete in-memory RMESH003 file using the same streaming decoder.
pub fn load_rmesh003(data: &[u8]) -> Result<(SceneData, ShCoeffs, Option<PbrData>)> {
    let t0 = web_time::Instant::now();
    let header = parse_header(data)?;
    let m0 = header.manifest_off as usize;
    let m1 = m0
        .checked_add(header.manifest_len as usize)
        .context("Manifest offset overflow")?;
    let manifest_slice = data.get(m0..m1).context("Truncated RMESH003 manifest")?;
    let mut stream = Rmesh003Stream::new(&header, manifest_slice)?;
    let chunks = stream.manifest.chunks.clone();
    for ch in &chunks {
        let c0 = ch.offset as usize;
        let c1 = c0
            .checked_add(ch.compressed_len as usize)
            .context("Chunk offset overflow")?;
        let sl = data
            .get(c0..c1)
            .with_context(|| format!("Truncated RMESH003 chunk {}", ch.chunk_id))?;
        stream.apply_chunk(ch.chunk_id, sl)?;
    }
    let result = stream.build_scene()?;
    log::info!(
        "Loaded RMESH003 ({} verts, {} tets, {} chunks) in {:.2}s",
        result.0.vertex_count,
        result.0.tet_count,
        chunks.len(),
        t0.elapsed().as_secs_f64()
    );
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helpers_roundtrip_i24_log12_and_oct() {
        // Test signed 24-bit plane unpack (positive, negative, zero)
        let vals = [0i32, 12345, -12345, 1_048_575, -1_048_575];
        let mut planes = vec![0u8; vals.len() * 3];
        for (i, &v) in vals.iter().enumerate() {
            let b = v.to_le_bytes();
            planes[i] = b[0];
            planes[vals.len() + i] = b[1];
            planes[2 * vals.len() + i] = b[2];
        }
        let mut p = 0;
        let dec = unbyte_plane_i24(&planes, &mut p, vals.len()).unwrap();
        assert_eq!(dec, vals);

        // Density log12 covers 0.0 and extreme >65504 densities cleanly
        assert_eq!(decode_density_log12(0), 0.0);
        assert!(decode_density_log12(4095) > 5_000_000.0);
        assert!(decode_density_log12(1) > 1e-6 && decode_density_log12(1) < 1e-4);

        // Octahedral unit normal sanity
        let n = oct_decode(0, 0, 12);
        assert!((n[2] - 1.0).abs() < 1e-5);
        let n2 = oct_decode(2047, 0, 12);
        assert!((n2[0] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn cross_language_rmesh003_stream_and_full_load() {
        let Ok(path) = std::env::var("RMESH003_TEST_FILE") else {
            return;
        };
        let bytes = std::fs::read(&path).expect("read RMESH003_TEST_FILE");
        let header = parse_header(&bytes).expect("parse_header");
        let m0 = header.manifest_off as usize;
        let m1 = m0 + header.manifest_len as usize;
        let mut stream = Rmesh003Stream::new(&header, &bytes[m0..m1]).expect("parse_manifest");

        // Progressive Tier 0 -> all tiers
        let chunks = stream.manifest.chunks.clone();
        let t0_chunk = chunks
            .iter()
            .find(|c| c.kind == KIND_GEOM_TIER && c.tier == 0)
            .expect("Tier 0 chunk");
        let c0 = t0_chunk.offset as usize;
        stream
            .apply_chunk(t0_chunk.chunk_id, &bytes[c0..c0 + t0_chunk.compressed_len as usize])
            .expect("apply Tier 0");
        let (sc0, _, pbr0) = stream.build_scene().expect("build Tier 0 scene");
        assert!(sc0.vertex_count > 0 && sc0.tet_count > 0);
        assert!(pbr0.is_some());

        // Apply all remaining chunks and verify full load parity
        for ch in &chunks {
            if !stream.has_chunk(ch.chunk_id) {
                let s = ch.offset as usize;
                stream
                    .apply_chunk(ch.chunk_id, &bytes[s..s + ch.compressed_len as usize])
                    .expect("apply chunk");
            }
        }
        let (sc_stream, _, pbr_stream) = stream.build_scene().expect("build full streamed scene");
        let (sc_full, _, pbr_full) = crate::load_rmesh(&bytes).expect("load_rmesh RMESH003");
        assert_eq!(sc_stream.vertex_count, sc_full.vertex_count);
        assert_eq!(sc_stream.tet_count, sc_full.tet_count);
        assert_eq!(sc_stream.indices, sc_full.indices);
        assert_eq!(
            pbr_stream.as_ref().and_then(|p| p.face_textures.as_ref()).map(|f| f.albedo_rgb8.len()),
            pbr_full.as_ref().and_then(|p| p.face_textures.as_ref()).map(|f| f.albedo_rgb8.len())
        );
        // Verify storage-limit budget calculation for mobile (128 MB) vs desktop (2 GB)
        let mob = stream.max_tier_for_storage_limit(128 * 1024 * 1024, true);
        let desk = stream.max_tier_for_storage_limit(2 * 1024 * 1024 * 1024, false);
        assert!(mob <= desk && desk < stream.manifest.num_tiers);
    }
}
