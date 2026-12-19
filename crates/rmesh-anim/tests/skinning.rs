use rmesh_anim::gltf_loader::load_gltf_bytes;

#[test]
fn soldier_glb_loads_skins_and_walks_upright_in_colmap() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../assets/soldier/soldier.glb");
    let data = std::fs::read(&path).expect("assets/soldier/soldier.glb should exist");
    let mut loaded = load_gltf_bytes(&data, "Soldier").expect("load Soldier.glb");

    assert!(loaded.scene.has_skins(), "Soldier.glb must have skins");
    assert_eq!(loaded.meshes.len(), 2);
    assert!(loaded.meshes[0].skinned.is_some());
    assert!(loaded.scene.find_clip("Idle").is_some());
    assert!(loaded.scene.find_clip("Walk").is_some());
    assert!(loaded.scene.find_clip("Run").is_some());

    // Switch to Walk clip and evaluate at t = 0.25s
    let walk_idx = loaded.scene.find_clip("Walk").unwrap();
    loaded.scene.transition_to_clip(walk_idx, 0.0);
    loaded.scene.update(0.25);

    let mut joint_mats = Vec::new();
    let mut pos = Vec::new();
    let mut nor = Vec::new();
    let mut tan = Vec::new();
    let mut min_p = glam::Vec3::splat(f32::INFINITY);
    let mut max_p = glam::Vec3::splat(f32::NEG_INFINITY);

    for node in &loaded.scene.nodes {
        if let (Some(rmesh_interact::PrimitiveKind::CustomMesh(mid)), Some(sid)) =
            (node.mesh_kind, node.skin_index)
        {
            let sk = loaded.meshes[mid].skinned.as_ref().unwrap();
            loaded.scene.compute_skin_matrices(sid, &mut joint_mats);
            sk.skin_into(&joint_mats, &mut pos, &mut nor, &mut tan);
            assert_eq!(pos.len(), sk.bind_positions.len());
            for &p in &pos {
                let v = glam::Vec3::from(p);
                assert!(v.is_finite());
                min_p = min_p.min(v);
                max_p = max_p.max(v);
            }
            for &n in &nor {
                let nv = glam::Vec3::from(n);
                assert!(nv.is_finite() && (nv.length() - 1.0).abs() < 1e-3);
            }
        }
    }

    // In COLMAP (-Z up), character height is along Z, standing upright with feet near z=0 and head at negative z
    let extent = max_p - min_p;
    assert!(
        extent.z > 1.2 && extent.z < 2.2,
        "Expected ~1.7m height along Z, got extent={extent:?} (min={min_p:?}, max={max_p:?})"
    );
    assert!(
        min_p.z < -1.0 && max_p.z.abs() < 0.3,
        "Expected head at negative Z and feet near Z=0, got z in [{}, {}]",
        min_p.z,
        max_p.z
    );

    // Verify smooth cross-fade Idle -> Walk -> Run preserves root placement
    let custom_root = rmesh_interact::Transform {
        position: glam::Vec3::new(3.0, -2.0, 1.5),
        rotation: glam::Quat::from_rotation_z(0.7),
        scale: glam::Vec3::splat(0.4),
    };
    loaded.scene.nodes[0].local_transform = custom_root;
    let run_idx = loaded.scene.find_clip("Run").unwrap();
    loaded.scene.transition_to_clip(run_idx, 0.2);
    loaded.scene.update(0.1);
    assert!(loaded.scene.blend.is_some());
    assert_eq!(loaded.scene.nodes[0].local_transform.position, custom_root.position);
    assert_eq!(loaded.scene.nodes[0].local_transform.scale, custom_root.scale);
    loaded.scene.update(0.15);
    assert!(loaded.scene.blend.is_none());
}
