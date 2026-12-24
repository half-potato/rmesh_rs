//! Strict decoder for the versioned energy export. Legacy readers must not
//! silently render a newer energy model with old PBR semantics.
use anyhow::{bail, ensure, Context, Result};
use std::collections::BTreeMap;

pub struct EnergyData {
    pub density: Vec<f32>,
    pub material: Vec<f32>,
    pub geom_normals: Vec<f32>,
    pub lut: Vec<f32>,
    pub min_t: f32,
    pub empty_indices: Vec<u32>,
    pub face_textures: Option<crate::FaceTextureData>,
    pub lod: Option<crate::LodData>,
}
struct Section<'a> {
    dtype: u32,
    shape: Vec<usize>,
    bytes: &'a [u8],
}
pub fn parse(data: &[u8], offset: usize, nv: usize, nt: usize) -> Result<Option<EnergyData>> {
    let mut p = offset;
    fn word(data: &[u8], p: &mut usize) -> Result<u32> {
        let b = data
            .get(*p..*p + 4)
            .context("Truncated energy section header")?;
        *p += 4;
        Ok(u32::from_le_bytes(b.try_into()?))
    }
    ensure!(word(data, &mut p)? == 0x524d5458, "Invalid tagged magic");
    let count = word(data, &mut p)?;
    let mut sections = BTreeMap::new();
    for _ in 0..count {
        let tag = std::str::from_utf8(data.get(p..p + 16).context("Truncated section tag")?)?
            .trim_end_matches('\0');
        p += 16;
        let dtype = word(data, &mut p)?;
        let rank = word(data, &mut p)?;
        ensure!(rank <= 8, "Invalid rank for {tag}");
        let shape = (0..rank)
            .map(|_| word(data, &mut p).map(|v| v as usize))
            .collect::<Result<Vec<_>>>()?;
        let len = word(data, &mut p)? as usize;
        let bytes = data
            .get(p..p.checked_add(len).context("Section size overflow")?)
            .context("Truncated section payload")?;
        p = (p + len + 3) & !3;
        // Unknown sections are skipped by byte count, even for future dtypes.
        if dtype <= 3 {
            let width = match dtype {
                0 => 2,
                2 => 1,
                _ => 4,
            };
            let elements = shape
                .iter()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .context("Shape overflow")?;
            ensure!(
                elements.checked_mul(width) == Some(len),
                "Section size/shape mismatch: {tag}"
            );
        }
        ensure!(
            sections
                .insert(
                    tag,
                    Section {
                        dtype,
                        shape,
                        bytes
                    }
                )
                .is_none(),
            "Duplicate section: {tag}"
        );
    }
    if data.starts_with(b"RMESH002") {
        ensure!(p == data.len(), "Trailing or truncated RMESH002 data");
        for tag in ["vertex_normals", "env_feature", "plaster_rgb", "plaster_grad", "metallic", "f0_dielectric"] {
            ensure!(!sections.contains_key(tag), "Legacy field {tag} is not part of RMESH002");
        }
        ensure!(sections.contains_key("tone_curve"), "Missing tone_curve");
    }
    let Some(version) = sections.get("energy_version") else {
        return Ok(None);
    };
    ensure!(
        version.dtype == 3 && version.shape == [3],
        "Invalid energy_version section"
    );
    let version: Vec<i32> = version
        .bytes
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let retro_cubic = version == [1, 4, 3];
    ensure!(
        version == [1, 4, 1]
            || ((version == [1, 4, 2] || version == [1, 4, 3]) && data.starts_with(b"RMESH002")),
        "Unsupported energy version {version:?}; expected [1,4,1] or RMESH002 [1,4,2]/[1,4,3]"
    );
    let values = |tag: &str, shape: &[usize]| -> Result<Vec<f32>> {
        let s = sections
            .get(tag)
            .with_context(|| format!("Missing energy section {tag}"))?;
        ensure!(
            s.dtype == 1 && s.shape == shape,
            "Invalid dtype/shape for {tag}"
        );
        let v: Vec<f32> = s
            .bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(v.iter().all(|x| x.is_finite()), "Nonfinite {tag}");
        Ok(v)
    };
    let density = values("density_f32", &[nt])?;
    ensure!(density.iter().all(|&x| x >= 0.0), "Negative density");
    let material_values = |tag: &str, shape: &[usize]| -> Result<Vec<f32>> {
        if version == [1, 4, 1] { return values(tag, shape); }
        let s = sections.get(tag).with_context(|| format!("Missing energy section {tag}"))?;
        ensure!(s.dtype == 2 && s.shape == shape, "Invalid UNORM8 dtype/shape for {tag}");
        Ok(s.bytes.iter().map(|&x| {
            let value = x as f32 / 255.0;
            if tag == "roughness" {
                0.04 + 0.96 * value
            } else if tag == "backscatter" && retro_cubic {
                value * value * value
            } else {
                value
            }
        }).collect())
    };
    let roughness = material_values("roughness", &[nt])?;
    let f0 = material_values("fresnel_rgb", &[nt, 3])?;
    let retro = material_values("backscatter", &[nt])?;
    let albedo = material_values("albedo", &[nt, 3])?;
    ensure!(
        roughness.iter().all(|x| (0.04..=1.0).contains(x)),
        "Invalid energy roughness"
    );
    ensure!(
        f0.iter()
            .chain(&retro)
            .chain(&albedo)
            .all(|x| (0.0..=1.0).contains(x)),
        "Invalid energy material range"
    );
    let geom_normals = values("geom_normals", &[nv, 3])?;
    if sections.contains_key("vertex_normals") {
        values("vertex_normals", &[nv, 3])?;
    }
    // Older exports include captured-illumination fields unused by the
    // explicit-light energy renderer. Compact exports omit these sections.
    // Still validate them when present, preserving malformed-file checks.
    for (tag, channels) in [("env_feature", 4), ("plaster_rgb", 3), ("plaster_grad", 3)] {
        if sections.contains_key(tag) {
            values(tag, &[nt, channels])?;
        }
    }
    let near = values("min_t", &[2])?;
    ensure!(near.iter().all(|&x| x >= 0.0), "Invalid min_t");
    let table = values("ggx_table", &[2, 65, 65])?;
    let avg = values("ggx_average", &[2, 65])?;
    let mut lut = Vec::with_capacity(65 * 65 * 4);
    for y in 0..65 {
        for x in 0..65 {
            lut.extend_from_slice(&[
                table[y * 65 + x],
                table[65 * 65 + y * 65 + x],
                avg[y],
                avg[65 + y],
            ]);
        }
    }
    if !sections.contains_key("energy_meta") {
        bail!("Missing energy_meta");
    }
    let mut material = Vec::with_capacity(nt * 5);
    for i in 0..nt {
        material.extend_from_slice(&[
            roughness[i],
            f0[3 * i],
            f0[3 * i + 1],
            f0[3 * i + 2],
            retro[i],
        ]);
    }
    let empty_indices = if let Some(s) = sections.get("empty_indices") {
        ensure!(
            s.dtype == 3 && s.shape.len() == 2 && s.shape[1] == 4,
            "Invalid dtype/shape for empty_indices"
        );
        let idx: Vec<u32> = s
            .bytes
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(
            idx.iter().all(|&i| (i as usize) < nv),
            "Invalid vertex index in empty_indices"
        );
        idx
    } else {
        Vec::new()
    };
    let has_ft = sections.contains_key("ft_face_ids")
        || sections.contains_key("ft_charts")
        || sections.contains_key("ft_albedo");
    let face_textures = if has_ft {
        let s_ids = sections
            .get("ft_face_ids")
            .context("Incomplete face textures: missing ft_face_ids")?;
        let s_charts = sections
            .get("ft_charts")
            .context("Incomplete face textures: missing ft_charts")?;
        let s_alb = sections
            .get("ft_albedo")
            .context("Incomplete face textures: missing ft_albedo")?;
        ensure!(
            s_ids.dtype == 3 && s_ids.shape == [nt, 4],
            "Invalid dtype/shape for ft_face_ids"
        );
        ensure!(
            s_charts.dtype == 3 && s_charts.shape.len() == 2 && s_charts.shape[1] == 2,
            "Invalid dtype/shape for ft_charts"
        );
        ensure!(
            s_alb.dtype == 2 && s_alb.shape.len() == 2 && s_alb.shape[1] == 3,
            "Invalid dtype/shape for ft_albedo"
        );
        let num_charts = s_charts.shape[0];
        let num_sites = s_alb.shape[0];
        let face_ids: Vec<i32> = s_ids
            .bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        ensure!(
            face_ids
                .iter()
                .all(|&c| c == -1 || (c >= 0 && (c as usize) < num_charts)),
            "Out-of-bounds chart id in ft_face_ids"
        );
        let charts: Vec<i32> = s_charts
            .bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        for ch in charts.chunks_exact(2) {
            let off = ch[0];
            let res = ch[1];
            ensure!(off >= 0 && res >= 1, "Invalid ft_charts offset/resolution");
            let count = (res as usize)
                .checked_mul(res as usize + 1)
                .map(|v| v / 2)
                .context("ft_charts site count overflow")?;
            let end = (off as usize)
                .checked_add(count)
                .context("ft_charts site range overflow")?;
            ensure!(end <= num_sites, "ft_charts site range exceeds ft_albedo");
        }
        let mut albedo_rgb8: Vec<u32> = s_alb
            .bytes
            .chunks_exact(3)
            .map(|rgb| (rgb[0] as u32) | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16))
            .collect();
        let material_f0_retro8 = if let Some(s_mat) = sections.get("ft_material") {
            ensure!(
                s_mat.dtype == 2 && s_mat.shape == [num_sites, 5],
                "Invalid dtype/shape for ft_material"
            );
            let mut out = Vec::with_capacity(num_sites);
            for (alb_slot, m) in albedo_rgb8.iter_mut().zip(s_mat.bytes.chunks_exact(5)) {
                // Pack roughness UNORM8 into unused byte 3 of ft_albedo (0 extra reads in shader).
                *alb_slot |= (m[0] as u32) << 24;
                out.push(
                    (m[1] as u32)
                        | ((m[2] as u32) << 8)
                        | ((m[3] as u32) << 16)
                        | ((m[4] as u32) << 24),
                );
            }
            out
        } else {
            Vec::new()
        };
        let normal_dn8 = if let Some(s_norm) = sections.get("ft_normal") {
            ensure!(
                s_norm.dtype == 2 && s_norm.shape == [num_sites, 3],
                "Invalid dtype/shape for ft_normal"
            );
            s_norm
                .bytes
                .chunks_exact(3)
                .map(|dn| (dn[0] as u32) | ((dn[1] as u32) << 8) | ((dn[2] as u32) << 16))
                .collect()
        } else {
            Vec::new()
        };
        Some(crate::FaceTextureData {
            face_ids,
            charts,
            albedo_rgb8,
            material_f0_retro8,
            normal_dn8,
            retro_cubic,
        })
    } else {
        None
    };
    let has_lod = sections.contains_key("lod_meta")
        || sections.contains_key("lod_nodes")
        || sections.contains_key("lod_tet_bd");
    let lod = if has_lod {
        let s_meta = sections
            .get("lod_meta")
            .context("Incomplete LOD data: missing lod_meta")?;
        let s_nodes = sections
            .get("lod_nodes")
            .context("Incomplete LOD data: missing lod_nodes")?;
        let s_bd = sections
            .get("lod_tet_bd")
            .context("Incomplete LOD data: missing lod_tet_bd")?;
        ensure!(
            s_meta.dtype == 3 && s_meta.shape == [5],
            "Invalid dtype/shape for lod_meta"
        );
        let meta: Vec<i32> = s_meta
            .bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let base_tet_count = usize::try_from(meta[0]).context("Negative lod base_tet_count")?;
        let pool_tet_count = usize::try_from(meta[1]).context("Negative lod pool_tet_count")?;
        let max_active_tets = usize::try_from(meta[2]).context("Negative lod max_active_tets")?;
        let num_nodes = usize::try_from(meta[3]).context("Negative lod num_nodes")?;
        let num_levels = usize::try_from(meta[4]).context("Negative lod num_levels")?;
        ensure!(
            pool_tet_count == nt && base_tet_count <= pool_tet_count && max_active_tets <= pool_tet_count && max_active_tets >= base_tet_count,
            "Invalid lod_meta counts: base={base_tet_count}, pool={pool_tet_count}, max_active={max_active_tets}, nt={nt}"
        );
        ensure!(
            s_nodes.dtype == 1 && s_nodes.shape == [num_nodes, 5],
            "Invalid dtype/shape for lod_nodes"
        );
        ensure!(
            s_bd.dtype == 3 && s_bd.shape == [nt, 2],
            "Invalid dtype/shape for lod_tet_bd"
        );
        let mut nodes = Vec::with_capacity(num_nodes);
        for chunk in s_nodes.bytes.chunks_exact(20) {
            let row = [
                f32::from_le_bytes(chunk[0..4].try_into().unwrap()),
                f32::from_le_bytes(chunk[4..8].try_into().unwrap()),
                f32::from_le_bytes(chunk[8..12].try_into().unwrap()),
                f32::from_le_bytes(chunk[12..16].try_into().unwrap()),
                f32::from_le_bytes(chunk[16..20].try_into().unwrap()),
            ];
            ensure!(
                row.iter().all(|v| v.is_finite()) && row[3] >= 0.0 && row[4] >= 0.0,
                "Invalid nonfinite/negative value in lod_nodes"
            );
            nodes.push(row);
        }
        let mut tet_bd = Vec::with_capacity(nt);
        let max_nid = num_nodes as i32;
        for chunk in s_bd.bytes.chunks_exact(8) {
            let b = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let d = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
            ensure!(
                (b == -1 || (b >= 0 && b < max_nid)) && (d == -1 || (d >= 0 && d < max_nid)),
                "Out-of-bounds node id in lod_tet_bd: ({b}, {d}) vs {max_nid}"
            );
            tet_bd.push([b, d]);
        }
        Some(crate::LodData {
            base_tet_count: base_tet_count as u32,
            max_active_tets: max_active_tets as u32,
            num_nodes: num_nodes as u32,
            num_levels: num_levels as u32,
            nodes,
            tet_bd,
        })
    } else {
        None
    };
    Ok(Some(EnergyData {
        density,
        material,
        geom_normals,
        lut,
        min_t: near[1],
        empty_indices,
        face_textures,
        lod,
    }))
}

#[cfg(test)]
mod tests {
    fn fixture(version: [i32; 3], density: f32) -> Vec<u8> {
        fixture_with_optional_fields(version, density, true)
    }
    fn fixture_with_optional_fields(version: [i32; 3], density: f32, full: bool) -> Vec<u8> {
        let mut bytes = vec![];
        for x in [4u32, 1, 0, 0] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend([0u8; 32]);
        for x in [0f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.] {
            bytes.extend(x.to_le_bytes());
        }
        for x in [0u32, 1, 2, 3] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend([0u8; 4]); // Compatibility density is deliberately wrong.
        let mut tags: Vec<(&str, u32, Vec<u32>, Vec<u8>)> = vec![];
        tags.push((
            "energy_version",
            3,
            vec![3],
            version.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
        for (tag, shape, values) in [
            ("density_f32", vec![1], vec![density]),
            ("roughness", vec![1], vec![0.04]),
            ("fresnel_rgb", vec![1, 3], vec![0.1, 0.2, 0.3]),
            ("backscatter", vec![1], vec![0.2]),
            ("albedo", vec![1, 3], vec![0.5; 3]),
            ("geom_normals", vec![4, 3], vec![0.; 12]),
            ("vertex_normals", vec![4, 3], vec![0.; 12]),
            ("env_feature", vec![1, 4], vec![0.; 4]),
            ("plaster_rgb", vec![1, 3], vec![1.; 3]),
            ("plaster_grad", vec![1, 3], vec![0.; 3]),
            ("min_t", vec![2], vec![1.6; 2]),
            ("ggx_table", vec![2, 65, 65], vec![0.; 2 * 65 * 65]),
            ("ggx_average", vec![2, 65], vec![0.; 130]),
        ] {
            tags.push((
                tag,
                1,
                shape,
                values.iter().flat_map(|v: &f32| v.to_le_bytes()).collect(),
            ));
        }
        tags.push(("energy_meta", 2, vec![2], b"{}".to_vec()));
        tags.push(("future_scalar", 3, vec![], 7i32.to_le_bytes().to_vec()));
        if !full {
            tags.retain(|(tag, _, _, _)| !matches!(*tag, "env_feature" | "plaster_rgb" | "plaster_grad"));
        }
        bytes.extend(0x524d5458u32.to_le_bytes());
        bytes.extend((tags.len() as u32).to_le_bytes());
        for (tag, dtype, shape, data) in tags {
            let mut name = [0u8; 16];
            name[..tag.len()].copy_from_slice(tag.as_bytes());
            bytes.extend(name);
            bytes.extend(dtype.to_le_bytes());
            bytes.extend((shape.len() as u32).to_le_bytes());
            for d in shape {
                bytes.extend(d.to_le_bytes());
            }
            bytes.extend((data.len() as u32).to_le_bytes());
            bytes.extend(data);
            while bytes.len() % 4 != 0 {
                bytes.push(0);
            }
        }
        bytes
    }
    #[test]
    fn energy_overrides_density_without_reordering() {
        for density in [0., 1e-9, 123.456] {
            let (scene, _, pbr) = crate::load_rmesh_raw(&fixture([1, 4, 1], density)).unwrap();
            assert_eq!(scene.densities, [density]);
            assert_eq!(scene.indices, [0, 1, 2, 3]);
            let pbr = pbr.unwrap();
            assert_eq!(pbr.energy_material, [0.04, 0.1, 0.2, 0.3, 0.2]);
            assert_eq!(pbr.render_min_t, Some(1.6));
        }
    }
    #[test]
    fn compact_energy_preserves_render_inputs() {
        let (old_scene, _, old_pbr) = crate::load_rmesh_raw(&fixture([1, 4, 1], 2.)).unwrap();
        let (scene, _, pbr) = crate::load_rmesh_raw(
            &fixture_with_optional_fields([1, 4, 1], 2., false)).unwrap();
        let old = old_pbr.unwrap();
        let new = pbr.unwrap();
        assert_eq!(scene.densities, old_scene.densities);
        assert_eq!(scene.indices, old_scene.indices);
        assert_eq!(new.energy_material, old.energy_material);
        assert_eq!(new.albedo, old.albedo);
        assert_eq!(new.geom_normals, old.geom_normals);
        assert_eq!(new.render_min_t, old.render_min_t);
        assert!(new.env_feature.is_empty());
    }
    fn v2_fixture(quantized: bool) -> Vec<u8> {
        let legacy = fixture([1, 4, 1], 2.);
        // Fixture: 48-byte header, four vertices, one tet, four density bytes.
        let mut v2 = b"RMESH002".to_vec();
        v2.extend(&legacy[..8]);
        v2.extend(&legacy[16..112]);
        let mut p = 116;
        let count = u32::from_le_bytes(legacy[p+4..p+8].try_into().unwrap());
        p += 8;
        let mut records = vec![];
        for _ in 0..count {
            let start = p;
            let tag = std::str::from_utf8(&legacy[p..p+16]).unwrap().trim_end_matches('\0');
            let rank = u32::from_le_bytes(legacy[p+20..p+24].try_into().unwrap()) as usize;
            p += 24 + 4*rank;
            let size = u32::from_le_bytes(legacy[p..p+4].try_into().unwrap()) as usize;
            p = (p + 4 + size + 3) & !3;
            if !matches!(tag, "vertex_normals" | "env_feature" | "plaster_rgb" | "plaster_grad") {
                let mut record = legacy[start..p].to_vec();
                if quantized && matches!(tag, "albedo" | "roughness" | "fresnel_rgb" | "backscatter") {
                    let payload: &[u8] = match tag {
                        "roughness" => &[0], "backscatter" => &[255], _ => &[0,128,255],
                    };
                    record.truncate(24+4*rank);
                    record[16..20].copy_from_slice(&2u32.to_le_bytes());
                    record.extend((payload.len() as u32).to_le_bytes());
                    record.extend(payload);
                    while record.len()%4 != 0 { record.push(0); }
                }
                if quantized && tag == "energy_version" { record[40..44].copy_from_slice(&2i32.to_le_bytes()); }
                records.push(record);
            }
        }
        let mut tone = b"tone_curve\0\0\0\0\0\0".to_vec();
        for x in [0u32, 1, 5, 10] { tone.extend(x.to_le_bytes()); }
        tone.extend([0u8; 12]);
        records.push(tone);
        v2.extend(0x524d5458u32.to_le_bytes());
        v2.extend((records.len() as u32).to_le_bytes());
        for record in records { v2.extend(record); }
        v2
    }
    #[test]
    fn v2_unorm8_materials_decode_and_reject_mismatched_encoding() {
        let bytes = v2_fixture(true);
        let (scene, _, pbr) = crate::load_rmesh_raw(&bytes).unwrap();
        let pbr = pbr.unwrap();
        assert_eq!(scene.densities, [2.]);
        assert_eq!(pbr.albedo, [0., 128./255., 1.]);
        assert_eq!(pbr.roughness, [0.04]);
        assert_eq!(pbr.energy_material, [0.04, 0., 128./255., 1., 1.]);
        let mut wrong = bytes;
        let tag = wrong.windows(16).position(|w| w == b"energy_version\0\0").unwrap();
        wrong[tag+40..tag+44].copy_from_slice(&1i32.to_le_bytes());
        assert!(crate::load_rmesh_raw(&wrong).is_err());
    }
    #[test]
    fn v2_container_has_only_authoritative_fields() {
        let v2 = v2_fixture(false);
        let (scene, sh, pbr) = crate::load_rmesh_raw(&v2).unwrap();
        assert_eq!(scene.densities, [2.]);
        assert!(scene.color_grads.iter().all(|&x| x == 0.));
        assert!(sh.coeffs.iter().all(|&x| x == 0.));
        let pbr = pbr.unwrap();
        assert_eq!(pbr.vertex_normals, pbr.geom_normals);
        assert!(pbr.env_feature.is_empty());
        assert!(pbr.metallic.is_empty());
        let mut bad = v2.clone();
        bad[7] = b'3';
        assert!(crate::load_rmesh_raw(&bad).is_err());
        assert!(crate::load_rmesh_raw(&v2[..v2.len()-1]).is_err());
        // Geometry indices are rejected before circumsphere computation.
        let mut bad = v2;
        bad[96..100].copy_from_slice(&99u32.to_le_bytes());
        assert!(crate::load_rmesh_raw(&bad).is_err());
    }
    #[test]
    fn rejects_unknown_semantics_and_invalid_density() {
        assert!(crate::load_rmesh_raw(&fixture([2, 4, 1], 1.))
            .err()
            .unwrap()
            .to_string()
            .contains("Unsupported energy version"));
        assert!(crate::load_rmesh_raw(&fixture([1, 3, 1], 1.)).is_err());
        assert!(crate::load_rmesh_raw(&fixture([1, 4, 1], f32::NAN)).is_err());
        assert!(crate::load_rmesh_raw(&fixture([1, 4, 1], -1.)).is_err());
        let mut broken = fixture([1, 4, 1], 1.);
        broken.truncate(broken.len() - 1);
        assert!(crate::load_rmesh_raw(&broken).is_err());
    }
    #[test]
    fn face_textures_decode_and_reject_invalid() {
        let append_tags = |base: &[u8], extra: &[(&str, u32, &[u32], &[u8])]| -> Vec<u8> {
            let mut out = base.to_vec();
            let magic = 0x524d5458u32.to_le_bytes();
            let pos = out.windows(4).position(|w| w == magic).unwrap();
            let count = u32::from_le_bytes(out[pos + 4..pos + 8].try_into().unwrap());
            out[pos + 4..pos + 8].copy_from_slice(&(count + extra.len() as u32).to_le_bytes());
            for (tag, dtype, shape, data) in extra {
                let mut name = [0u8; 16];
                name[..tag.len()].copy_from_slice(tag.as_bytes());
                out.extend(name);
                out.extend(dtype.to_le_bytes());
                out.extend((shape.len() as u32).to_le_bytes());
                for d in *shape {
                    out.extend(d.to_le_bytes());
                }
                out.extend((data.len() as u32).to_le_bytes());
                out.extend(*data);
                while out.len() % 4 != 0 {
                    out.push(0);
                }
            }
            out
        };
        let base = v2_fixture(true);
        let ids: Vec<u8> = [-1i32, -1, -1, 0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let charts: Vec<u8> = [0i32, 2].iter().flat_map(|v| v.to_le_bytes()).collect();
        let alb: Vec<u8> = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
        let valid = append_tags(
            &base,
            &[
                ("ft_face_ids", 3, &[1, 4], &ids),
                ("ft_charts", 3, &[1, 2], &charts),
                ("ft_albedo", 2, &[3, 3], &alb),
            ],
        );
        let (_, _, pbr) = crate::load_rmesh_raw(&valid).unwrap();
        let ft = pbr.unwrap().face_textures.expect("face textures decoded");
        assert_eq!(ft.face_ids, [-1, -1, -1, 0]);
        assert_eq!(ft.charts, [0, 2]);
        assert_eq!(ft.albedo_rgb8, [0x0000ff, 0x00ff00, 0xff0000]);
        assert!(ft.material_f0_retro8.is_empty());
        assert!(ft.normal_dn8.is_empty());

        // Optional ft_material + ft_normal sections decode and pack roughness into albedo byte 3
        let mat: Vec<u8> = vec![
            10, 20, 30, 40, 50,
            60, 70, 80, 90, 100,
            110, 120, 130, 140, 150,
        ];
        let norm: Vec<u8> = vec![128, 128, 128, 140, 116, 128, 100, 150, 200];
        let with_ext = append_tags(
            &base,
            &[
                ("ft_face_ids", 3, &[1, 4], &ids),
                ("ft_charts", 3, &[1, 2], &charts),
                ("ft_albedo", 2, &[3, 3], &alb),
                ("ft_material", 2, &[3, 5], &mat),
                ("ft_normal", 2, &[3, 3], &norm),
            ],
        );
        let (_, _, pbr_ext) = crate::load_rmesh_raw(&with_ext).unwrap();
        let ft_ext = pbr_ext.unwrap().face_textures.expect("extended ft decoded");
        assert_eq!(ft_ext.albedo_rgb8[0], 0x0000ff | (10u32 << 24));
        assert_eq!(ft_ext.albedo_rgb8[1], 0x00ff00 | (60u32 << 24));
        assert_eq!(ft_ext.albedo_rgb8[2], 0xff0000 | (110u32 << 24));
        assert_eq!(
            ft_ext.material_f0_retro8,
            [
                20 | (30 << 8) | (40 << 16) | (50 << 24),
                70 | (80 << 8) | (90 << 16) | (100 << 24),
                120 | (130 << 8) | (140 << 16) | (150 << 24),
            ]
        );
        assert_eq!(
            ft_ext.normal_dn8,
            [
                128 | (128 << 8) | (128 << 16),
                140 | (116 << 8) | (128 << 16),
                100 | (150 << 8) | (200 << 16),
            ]
        );

        // Missing ft_albedo -> error
        let incomplete = append_tags(
            &base,
            &[
                ("ft_face_ids", 3, &[1, 4], &ids),
                ("ft_charts", 3, &[1, 2], &charts),
            ],
        );
        assert!(crate::load_rmesh_raw(&incomplete).is_err());

        // Out-of-bounds chart id -> error
        let bad_ids: Vec<u8> = [-1i32, -1, -1, 1].iter().flat_map(|v| v.to_le_bytes()).collect();
        let oob_id = append_tags(
            &base,
            &[
                ("ft_face_ids", 3, &[1, 4], &bad_ids),
                ("ft_charts", 3, &[1, 2], &charts),
                ("ft_albedo", 2, &[3, 3], &alb),
            ],
        );
        assert!(crate::load_rmesh_raw(&oob_id).is_err());

        // Chart site count exceeds ft_albedo -> error
        let bad_charts: Vec<u8> = [0i32, 3].iter().flat_map(|v| v.to_le_bytes()).collect();
        let oob_sites = append_tags(
            &base,
            &[
                ("ft_face_ids", 3, &[1, 4], &ids),
                ("ft_charts", 3, &[1, 2], &bad_charts),
                ("ft_albedo", 2, &[3, 3], &alb),
            ],
        );
        assert!(crate::load_rmesh_raw(&oob_sites).is_err());
    }

    #[test]
    fn v3_cubic_retro_decodes_small_backscatter_accurately() {
        // Patch a v2 fixture to energy_version=[1,4,3] and backscatter u8=21 -> (21/255)^3 ≈ 0.0005586.
        let mut v3 = v2_fixture(true);
        let ev_tag = b"energy_version\0\0";
        let pos = v3
            .windows(ev_tag.len())
            .position(|w| w == ev_tag)
            .expect("energy_version tag");
        assert_eq!(&v3[pos + 32..pos + 44], bytemuck::cast_slice(&[1i32, 4, 2]));
        v3[pos + 32..pos + 44].copy_from_slice(bytemuck::cast_slice(&[1i32, 4, 3]));
        let bs_tag = b"backscatter\0\0\0\0\0";
        let bpos = v3
            .windows(bs_tag.len())
            .position(|w| w == bs_tag)
            .expect("backscatter tag");
        // Tag(16) + dtype(4) + rank(4) + shape[0](4) + len(4) = 32 bytes before u8 payload
        v3[bpos + 32] = 21u8;
        let (_, _, pbr) = crate::load_rmesh_raw(&v3).unwrap();
        let pbr = pbr.unwrap();
        let expected = (21.0f32 / 255.0).powi(3);
        assert!(
            (pbr.energy_material[4] - expected).abs() < 1e-7,
            "expected cubic retro {expected}, got {}",
            pbr.energy_material[4]
        );
    }
}
