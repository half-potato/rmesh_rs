//! Common glTF geometry/material upload for desktop and browser viewers.
use rmesh_anim::GltfScene;
use rmesh_compositor::{
    MaterialDef, MaterialRegistry, PrimitiveGeometry, PrimitiveVertex, TextureData,
};

/// Upload packs in order, returning each pack's mesh/material base indices.
/// Skinned meshes are uploaded in compact indexed form so per-frame CPU skinning
/// updates only unique vertices.
pub fn upload_models(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    geometry: &mut PrimitiveGeometry,
    registry: &mut MaterialRegistry,
    models: &[&GltfScene],
) -> Vec<(usize, usize)> {
    let mut mesh_verts: Vec<Vec<PrimitiveVertex>> = Vec::new();
    let mut mesh_indices: Vec<Option<Vec<u32>>> = Vec::new();
    let mut textures = Vec::new();
    let mut materials = Vec::new();
    let mut bases = Vec::new();
    for model in models {
        bases.push((mesh_verts.len(), materials.len()));
        for m in &model.meshes {
            if let Some(ref sk) = m.skinned {
                let verts = (0..sk.bind_positions.len())
                    .map(|i| PrimitiveVertex {
                        position: sk.bind_positions[i],
                        normal: sk.bind_normals[i],
                        uv: sk.uvs.get(i).copied().unwrap_or([0.0; 2]),
                        tangent: sk.bind_tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]),
                    })
                    .collect();
                mesh_verts.push(verts);
                mesh_indices.push(Some(sk.indices.clone()));
            } else {
                let verts = (0..m.vertices.len())
                    .map(|i| PrimitiveVertex {
                        position: m.vertices[i],
                        normal: m.normals[i],
                        uv: m.uvs.get(i).copied().unwrap_or([0.0; 2]),
                        tangent: m.tangents.get(i).copied().unwrap_or([1.0, 0.0, 0.0, 1.0]),
                    })
                    .collect();
                mesh_verts.push(verts);
                mesh_indices.push(None);
            }
        }
        let base = textures.len();
        textures.extend(model.textures.iter().map(|t| TextureData {
            width: t.width,
            height: t.height,
            pixels: t.pixels.clone(),
        }));
        materials.extend(model.materials.iter().map(|m| MaterialDef {
            base_color_factor: m.base_color_factor,
            roughness_factor: m.roughness_factor,
            metallic_factor: m.metallic_factor,
            occlusion_strength: m.occlusion_strength,
            normal_scale: m.normal_scale,
            base_color_texture: m.base_color_texture.map(|i| i + base),
            metallic_roughness_texture: m.metallic_roughness_texture.map(|i| i + base),
            normal_texture: m.normal_texture.map(|i| i + base),
            occlusion_texture: m.occlusion_texture.map(|i| i + base),
        }));
    }
    let pairs: Vec<(&[PrimitiveVertex], Option<&[u32]>)> = mesh_verts
        .iter()
        .zip(&mesh_indices)
        .map(|(v, idx)| (v.as_slice(), idx.as_deref()))
        .collect();
    geometry.set_custom_meshes_indexed(device, &pairs);
    registry.upload(device, queue, &textures, &materials);
    bases
}

/// Scratch workspace for per-frame CPU skeletal skinning into `PrimitiveGeometry`.
#[derive(Default)]
pub struct SkinningScratch {
    joint_mats: Vec<glam::Mat4>,
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    tangents: Vec<[f32; 4]>,
    vertices: Vec<PrimitiveVertex>,
    /// Maximum world-space Z (lowest foot/sole vertex in COLMAP -Z up) from the most recent `update_skinned_model`.
    pub last_max_z: f32,
}

/// Evaluate skeletal skinning for every skinned mesh node in `model` and upload
/// the updated vertices to `geometry`. `mesh_base` is the base custom mesh ID
/// returned by [`upload_models`] for `model`.
pub fn update_skinned_model(
    queue: &wgpu::Queue,
    geometry: &PrimitiveGeometry,
    model: &GltfScene,
    mesh_base: usize,
    scratch: &mut SkinningScratch,
) {
    if !model.scene.has_skins() {
        return;
    }
    scratch.last_max_z = f32::NEG_INFINITY;
    for node in &model.scene.nodes {
        let (Some(rmesh_interact::PrimitiveKind::CustomMesh(global_mesh_id)), Some(skin_idx)) =
            (node.mesh_kind, node.skin_index)
        else {
            continue;
        };
        if global_mesh_id < mesh_base {
            continue;
        }
        let local_mesh_id = global_mesh_id - mesh_base;
        let Some(sk) = model.meshes.get(local_mesh_id).and_then(|m| m.skinned.as_ref()) else {
            continue;
        };
        model
            .scene
            .compute_skin_matrices(skin_idx, &mut scratch.joint_mats);
        sk.skin_into(
            &scratch.joint_mats,
            &mut scratch.positions,
            &mut scratch.normals,
            &mut scratch.tangents,
        );
        scratch.vertices.clear();
        scratch.vertices.reserve(scratch.positions.len());
        for i in 0..scratch.positions.len() {
            if scratch.positions[i][2] > scratch.last_max_z {
                scratch.last_max_z = scratch.positions[i][2];
            }
            scratch.vertices.push(PrimitiveVertex {
                position: scratch.positions[i],
                normal: scratch.normals[i],
                uv: sk.uvs.get(i).copied().unwrap_or([0.0; 2]),
                tangent: scratch.tangents[i],
            });
        }
        geometry.update_custom_mesh_vertices(queue, global_mesh_id, &scratch.vertices);
    }
}

pub fn offset_scene(scene: &mut rmesh_anim::AnimatedScene, mesh_base: usize, material_base: usize) {
    for node in &mut scene.nodes {
        if let Some(rmesh_interact::PrimitiveKind::CustomMesh(ref mut index)) = node.mesh_kind {
            *index += mesh_base;
        }
        if let Some(ref mut index) = node.material_index {
            *index += material_base;
        }
    }
}
